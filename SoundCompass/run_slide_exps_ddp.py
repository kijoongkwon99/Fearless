import os
import math
import itertools
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.utils.checkpoint as cp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.models.deepasa.tse_sed import TSE
from src.training.metric.tse_metrics import final_metrics
from train_obj_splitter import (
    load_asa_split,
    group_sources_by_doa,
    si_sdr_noise_loss,
    sed_losses_perm,
    sisnr_single,
)


def sa_sdr_loss_perm_equal(est_obj: torch.Tensor, gt_obj: torch.Tensor, mic_weight: str = "equal", eps: float = 1e-8) -> torch.Tensor:
    """
    est_obj, gt_obj: [J, M, L] (J=2, M=4)
    mic_weight == 'equal': 4개 마이크 채널 동일 가중치 (1:1:1:1) 평균 -> ILD/IPD/ITD 보존 강화
    mic_weight == 'mic0': 기존 가중치 (1.0 : 0.1 : 0.1 : 0.1)
    """
    sig_energy = gt_obj.pow(2).sum(dim=(0, 2))
    err_energy = (est_obj - gt_obj).pow(2).sum(dim=(0, 2))
    sdr_per_mic = 10.0 * torch.log10((sig_energy + eps) / (err_energy + eps))
    if mic_weight == "equal":
        return -sdr_per_mic.mean()
    return -(1.0 * sdr_per_mic[0] + 0.1 * sdr_per_mic[1:].sum()) / 1.3


def compute_pit_loss_custom(out, batch, groups, loss_mode="full", mic_weight="equal", n_obj=2, n_cls=13):
    mix = batch["mixture"][0]              # [M, L]
    ane_all = batch["anechoic_all"][0]     # [S, M, L]
    rev_all = batch["reverb_all"][0]       # [S, M, L]
    cls_all = batch["cls_label"][0]        # [S, C]
    tcls_all = batch["time_cls_label"][0]  # [S, T', C] or [S, C, T']

    perms = list(itertools.permutations(range(n_obj)))
    total_audio_loss = 0.0
    total_sed_loss = 0.0
    total_noise_loss = 0.0
    n_dirs = len(groups)

    for d_idx, grp in enumerate(groups):
        est_ane = out["anechoic_obj"][d_idx]  # [J, M, L]
        est_rev = out["reverb_obj"][d_idx]    # [J, M, L]
        act_p = out["act_obj"][d_idx]         # [J, T']
        sed_p = out["sed_obj"][d_idx]         # [J, T', C] or [J, C, T']
        cls_p = out["cls_obj"][d_idx]         # [J, C]
        T_sed = act_p.shape[-1]

        # sed_p 차원 정렬: [J, T', C]
        if sed_p.shape[-1] != n_cls and sed_p.shape[1] == n_cls:
            sed_p = sed_p.transpose(1, 2).contiguous()

        gt_ane = torch.zeros_like(est_ane)
        gt_rev = torch.zeros_like(est_rev)
        gt_act = torch.zeros((n_obj, T_sed), device=mix.device, dtype=mix.dtype)
        gt_sed = torch.zeros((n_obj, T_sed, n_cls), device=mix.device, dtype=mix.dtype)
        gt_cls = torch.full((n_obj, n_cls), 1.0 / n_cls, device=mix.device, dtype=mix.dtype)

        for j_i, s_idx in enumerate(grp[:n_obj]):
            gt_ane[j_i] = ane_all[s_idx]
            gt_rev[j_i] = rev_all[s_idx]
            gt_cls[j_i] = cls_all[s_idx]

            tc = tcls_all[s_idx]
            if tc.shape[0] == n_cls and tc.shape[-1] != n_cls:
                tc = tc.transpose(0, 1)  # [T_orig, C]
            if tc.shape[0] != T_sed:
                tc = F.interpolate(tc.transpose(0, 1).unsqueeze(0), size=T_sed, mode="nearest").squeeze(0).transpose(0, 1)
            gt_sed[j_i] = tc
            gt_act[j_i] = (tc.sum(dim=-1) > 0.0).float()

        best_tot = None
        best_a = None
        best_s = None

        for p in perms:
            p_idx = list(p)
            l_a = sa_sdr_loss_perm_equal(est_ane, gt_ane[p_idx], mic_weight=mic_weight) + \
                  sa_sdr_loss_perm_equal(est_rev, gt_rev[p_idx], mic_weight=mic_weight)
            if loss_mode == "audio_only":
                l_s = torch.zeros_like(l_a)
                cand = l_a
            else:
                l_s = sed_losses_perm(act_p, sed_p, cls_p, gt_act[p_idx], gt_sed[p_idx], gt_cls[p_idx])
                cand = l_a + l_s

            if best_tot is None or cand < best_tot:
                best_tot = cand
                best_a = l_a
                best_s = l_s

        total_audio_loss = total_audio_loss + best_a
        total_sed_loss = total_sed_loss + best_s

        if loss_mode == "full" and "noise" in out and out["noise"] is not None:
            est_noise = out["noise"][d_idx]
            gt_noise = mix - (gt_ane.sum(dim=0) + gt_rev.sum(dim=0))
            total_noise_loss = total_noise_loss + si_sdr_noise_loss(est_noise, gt_noise)

    total_audio_loss = total_audio_loss / n_dirs
    total_sed_loss = total_sed_loss / n_dirs
    total_noise_loss = total_noise_loss / n_dirs if isinstance(total_noise_loss, torch.Tensor) else 0.0

    total_loss = total_audio_loss + total_sed_loss + 0.01 * total_noise_loss
    return total_loss, float(total_audio_loss.item()), float(total_sed_loss.item())


class LoRALinear(nn.Module):
    def __init__(self, orig_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.weight = orig_linear.weight
        self.bias = orig_linear.bias
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.randn(r, self.in_features) * (1.0 / math.sqrt(r)))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


class LoRAConv1d(nn.Module):
    def __init__(self, orig_conv: nn.Conv1d, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.orig_conv = orig_conv
        for p in self.orig_conv.parameters():
            p.requires_grad = False
        ks, pad, stride, dil = orig_conv.kernel_size[0], orig_conv.padding[0], orig_conv.stride[0], orig_conv.dilation[0]
        self.scale = alpha / r
        self.lora_A = nn.Conv1d(orig_conv.in_channels, r, kernel_size=ks, stride=stride, padding=pad, dilation=dil, bias=False)
        self.lora_B = nn.Conv1d(r, orig_conv.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.orig_conv(x) + self.lora_B(self.lora_A(x)) * self.scale


def inject_lora_into_submodules(root_mod: nn.Module, r: int = 8, alpha: float = 16.0):
    for name, child in list(root_mod.named_children()):
        if isinstance(child, nn.Linear):
            setattr(root_mod, name, LoRALinear(child, r=r, alpha=alpha))
        elif isinstance(child, nn.Conv1d) and child.groups == 1:
            setattr(root_mod, name, LoRAConv1d(child, r=r, alpha=alpha))
        else:
            inject_lora_into_submodules(child, r=r, alpha=alpha)


class CheckpointedBlock(nn.Module):
    def __init__(self, blk: nn.Module):
        super().__init__()
        self.blk = blk

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.requires_grad:
            return cp.checkpoint(self.blk, x, use_reentrant=False)
        return self.blk(x)


def build_experiment_model(exp_mode: str, init_ckpt: str, device: torch.device, lora_r: int = 8, lora_alpha: float = 16.0):
    model = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
    )

    ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    raw_sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model_sd = model.state_dict()
    clean_sd = {}
    for k, v in raw_sd.items():
        cands = [k, k.replace("model.", "", 1), k.replace("audionet.", "", 1), k.replace("module.", "", 1)]
        if "." in k:
            cands.append(k.split(".", 1)[1])
        for c in cands:
            if c in model_sd and model_sd[c].shape == v.shape:
                clean_sd[c] = v
                break
    model.load_state_dict(clean_sd, strict=False)

    for p in model.parameters():
        p.requires_grad = False

    unfreeze_keys = ["object_splitter", "ane_conv", "rev_conv", "noise_conv", "onoff_decoder"]
    for name, p in model.named_parameters():
        if any(k in name for k in unfreeze_keys) and "atst" not in name:
            p.requires_grad = True

    if exp_mode == "exp1_splitter":
        pass
    elif exp_mode == "exp2_full_ft":
        for i in range(len(model.blocks)):
            for p in model.blocks[i].parameters():
                p.requires_grad = True
            model.blocks[i] = CheckpointedBlock(model.blocks[i])
    elif exp_mode == "exp3_lora_ft":
        for i in range(len(model.blocks)):
            blk = model.blocks[i]
            for sub_name in ["intra_inv", "intra_att", "intra_ffw", "inter_inv", "inter_att", "inter_ffw"]:
                inject_lora_into_submodules(getattr(blk, sub_name), r=lora_r, alpha=lora_alpha)
            model.blocks[i] = CheckpointedBlock(blk)
    elif exp_mode == "exp4_lora_f":
        for i in range(len(model.blocks)):
            blk = model.blocks[i]
            for sub_name in ["intra_inv", "intra_att", "intra_ffw"]:
                inject_lora_into_submodules(getattr(blk, sub_name), r=lora_r, alpha=lora_alpha)
            model.blocks[i] = CheckpointedBlock(blk)

    model.to(device)
    return model


def get_valid_indices_safe(batch, device):
    cls_b = batch["cls_label"][0]
    tot_b = batch["anechoic_all"][0] + batch["reverb_all"][0]
    valid = (cls_b.sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
    idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        idx = torch.zeros(1, dtype=torch.long, device=device)
    return idx


def freeze_unused_for_ddp(model, sample_batch, device, loss_mode, mic_weight):
    b = {k: sample_batch[k].to(device) for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all", "time_cls_label"]}
    out = model({"mixture": b["mixture"], "cls_label": b["cls_label"][:, [0]], "sh_label": b["sh_label"][:, [0]]})
    loss, _, _ = compute_pit_loss_custom(out, b, [[0]], loss_mode=loss_mode, mic_weight=mic_weight, n_obj=2, n_cls=13)
    loss.backward()
    for _, p in model.named_parameters():
        if p.requires_grad and p.grad is None:
            p.requires_grad = False
    model.zero_grad(set_to_none=True)


@torch.no_grad()
def evaluate_fast_val_ddp(model, val_ds, collate_fn, device, rank, world_size, tag):
    model.eval()
    raw_m = model.module if isinstance(model, DDP) else model
    indices = list(range(rank, len(val_ds), world_size))
    loader = DataLoader(Subset(val_ds, indices), batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)
    acc = torch.zeros(6, dtype=torch.float64, device=device)
    it = tqdm(loader, desc=f"Val [{tag}]", leave=False) if rank == 0 else loader

    for batch in it:
        for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]:
            batch[k] = batch[k].to(device)
        v_idx = get_valid_indices_safe(batch, device)
        groups = group_sources_by_doa(batch["sh_label"][0, v_idx], v_idx, max_groups=10)
        rep = [g[0] for g in groups]
        out = raw_m({"mixture": batch["mixture"], "cls_label": batch["cls_label"][:, rep], "sh_label": batch["sh_label"][:, rep]})
        mix_b = batch["mixture"]

        for d_i, grp in enumerate(groups):
            e_tot = out["anechoic_obj"][d_i] + out["reverb_obj"][d_i]  # [2, 4, L]
            if len(grp) >= 2:
                g0 = batch["anechoic_all"][0, grp[0]] + batch["reverb_all"][0, grp[0]]
                g1 = batch["anechoic_all"][0, grp[1]] + batch["reverb_all"][0, grp[1]]
                in_s = 0.5 * (sisnr_single(mix_b[0], g0).mean() + sisnr_single(mix_b[0], g1).mean()).item()
                p0 = 0.5 * (sisnr_single(e_tot[0], g0).mean() + sisnr_single(e_tot[1], g1).mean()).item()
                p1 = 0.5 * (sisnr_single(e_tot[1], g0).mean() + sisnr_single(e_tot[0], g1).mean()).item()
                b_s = max(p0, p1)
                acc[0] += b_s; acc[1] += (b_s - in_s); acc[2] += 1.0
            else:
                g0 = batch["anechoic_all"][0, grp[0]] + batch["reverb_all"][0, grp[0]]
                in_s = sisnr_single(mix_b[0], g0).mean().item()
                b_s = max(sisnr_single(e_tot[0], g0).mean().item(), sisnr_single(e_tot[1], g0).mean().item())
                acc[3] += b_s; acc[4] += (b_s - in_s); acc[5] += 1.0

    if world_size > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    return acc[0].item() / max(acc[2].item(), 1.0), acc[1].item() / max(acc[2].item(), 1.0), acc[4].item() / max(acc[5].item(), 1.0)


@torch.no_grad()
def evaluate_slide_table_ddp(model, test_ds, collate_fn, device, rank, world_size, tag):
    model.eval()
    raw_m = model.module if isinstance(model, DDP) else model
    indices = list(range(rank, len(test_ds), world_size))
    loader = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)
    buckets = {"sg": torch.zeros(6, dtype=torch.float64, device=device), "ov": torch.zeros(6, dtype=torch.float64, device=device)}
    it = tqdm(loader, desc=f"Test Official [{tag}]", leave=False) if rank == 0 else loader

    for batch in it:
        for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]:
            batch[k] = batch[k].to(device)
        cls_b = batch["cls_label"][0]
        tot_b = batch["anechoic_all"][0] + batch["reverb_all"][0]
        valid = (cls_b.sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if v_idx.numel() == 0:
            continue

        groups = group_sources_by_doa(batch["sh_label"][0, v_idx], v_idx, max_groups=10)
        rep = [g[0] for g in groups]
        out = raw_m({"mixture": batch["mixture"], "cls_label": batch["cls_label"][:, rep], "sh_label": batch["sh_label"][:, rep]})
        mix_b = batch["mixture"]

        for d_i, grp in enumerate(groups):
            e_ane, e_rev = out["anechoic_obj"][d_i], out["reverb_obj"][d_i]
            if len(grp) >= 2:
                s0, s1 = grp[0], grp[1]
                g_ane = torch.stack([batch["anechoic_all"][0, s0], batch["anechoic_all"][0, s1]], dim=0)
                g_rev = torch.stack([batch["reverb_all"][0, s0], batch["reverb_all"][0, s1]], dim=0)
                m0 = final_metrics({"mixture": mix_b.expand(2, -1, -1)}, {"anechoic": e_ane[[0, 1]], "reverb": e_rev[[0, 1]]}, {"anechoic": g_ane, "reverb": g_rev})
                m1 = final_metrics({"mixture": mix_b.expand(2, -1, -1)}, {"anechoic": e_ane[[1, 0]], "reverb": e_rev[[1, 0]]}, {"anechoic": g_ane, "reverb": g_rev})
                res = m0 if m0["SI-SNRi"].mean().item() >= m1["SI-SNRi"].mean().item() else m1
                for idx_s in range(2):
                    vec = torch.tensor([res["SNRi"][idx_s].item(), res["SI-SNRi"][idx_s].item(), res["ILD_avg"][idx_s].item(), res["IPD_avg"][idx_s].item(), res["ITD_gccphat_avg"][idx_s].item(), 1.0], dtype=torch.float64, device=device)
                    if not torch.isnan(vec).any() and not torch.isinf(vec).any():
                        buckets["ov"] += vec
            else:
                s0 = grp[0]
                g_ane, g_rev = batch["anechoic_all"][:, s0], batch["reverb_all"][:, s0]
                m0 = final_metrics({"mixture": mix_b}, {"anechoic": e_ane[0:1], "reverb": e_rev[0:1]}, {"anechoic": g_ane, "reverb": g_rev})
                m1 = final_metrics({"mixture": mix_b}, {"anechoic": e_ane[1:2], "reverb": e_rev[1:2]}, {"anechoic": g_ane, "reverb": g_rev})
                res = m0 if m0["SI-SNRi"].item() >= m1["SI-SNRi"].item() else m1
                vec = torch.tensor([res["SNRi"][0].item(), res["SI-SNRi"][0].item(), res["ILD_avg"][0].item(), res["IPD_avg"][0].item(), res["ITD_gccphat_avg"][0].item(), 1.0], dtype=torch.float64, device=device)
                if not torch.isnan(vec).any() and not torch.isinf(vec).any():
                    buckets["sg"] += vec

    if world_size > 1:
        for k in buckets:
            dist.all_reduce(buckets[k], op=dist.ReduceOp.SUM)
    return {k: [v[i].item() / max(v[5].item(), 1.0) for i in range(5)] for k, v in buckets.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_mode", type=str, default="exp1_splitter", choices=["exp1_splitter", "exp2_full_ft", "exp3_lora_ft", "exp4_lora_f"])
    parser.add_argument("--mic_weight", type=str, default="equal", choices=["equal", "mic0"])
    parser.add_argument("--init_ckpt", type=str, default="../ckpts/tse_sphe_harm_sed/last.ckpt")
    parser.add_argument("--loss_mode", type=str, default="full")
    parser.add_argument("--n_train", type=int, default=10000)
    parser.add_argument("--n_val", type=int, default=2000)
    parser.add_argument("--n_test", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--max_groups", type=int, default=3)
    parser.add_argument("--accum_steps", type=int, default=2)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    train_ds, collate_fn = load_asa_split("overlap_fix_train", args.n_train)
    val_ds, _ = load_asa_split("overlap_fix_dev", args.n_val)
    test_ds, _ = load_asa_split("overlap_fix_test", args.n_test)

    model = build_experiment_model(args.exp_mode, args.init_ckpt, device, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    freeze_unused_for_ddp(model, collate_fn([train_ds[0]]), device, args.loss_mode, args.mic_weight)

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fa_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "blocks." in n)

    tag = f"slide_{args.exp_mode}_{args.mic_weight}_tr{len(train_ds)}"
    save_dir = f"../ckpts/tse_{tag}"
    if rank == 0:
        os.makedirs(save_dir, exist_ok=True)
        print(f"\n=== [{tag}] GPUs: {world_size} | MicWeight: {args.mic_weight} | Total Trainable: {total_trainable:,} ({total_trainable/1e6:.2f}M) | FA Trainable: {fa_trainable:,} ({fa_trainable/1e6:.3f}M) ===", flush=True)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=(sampler is None), sampler=sampler, num_workers=2, collate_fn=collate_fn)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * math.ceil(len(train_loader) / args.accum_steps), eta_min=2e-5)

    best_ov_snri = -999.0
    for ep in range(1, args.epochs + 1):
        model.train()
        if sampler is not None:
            sampler.set_epoch(ep)
        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{args.epochs} [{tag}]") if rank == 0 else train_loader

        for step, batch in enumerate(pbar, 1):
            for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all", "time_cls_label"]:
                batch[k] = batch[k].to(device, non_blocking=True)
            v_idx = get_valid_indices_safe(batch, device)
            groups = group_sources_by_doa(batch["sh_label"][0, v_idx], v_idx, max_groups=args.max_groups)
            rep = [g[0] for g in groups]

            if (step - 1) % args.accum_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            out = model({"mixture": batch["mixture"], "cls_label": batch["cls_label"][:, rep], "sh_label": batch["sh_label"][:, rep]})
            loss, a_l, s_l = compute_pit_loss_custom(out, batch, groups, loss_mode=args.loss_mode, mic_weight=args.mic_weight, n_obj=2, n_cls=13)
            (loss / args.accum_steps).backward()
            if step % args.accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
                optimizer.step()
                scheduler.step()

            if rank == 0 and step % 10 == 0:
                pbar.set_postfix(a_loss=f"{a_l:.2f}", s_loss=f"{s_l:.2f}")

        ov_snr, ov_snri, sg_snri = evaluate_fast_val_ddp(model, val_ds, collate_fn, device, rank, world_size, tag)
        if rank == 0:
            print(f"[VAL Ep {ep}/{args.epochs} | {tag}] 4ch Overlap SI-SNRi: {ov_snri:.2f} dB (SI-SNR: {ov_snr:.2f} dB) | Single SI-SNRi: {sg_snri:.2f} dB", flush=True)
            raw_sd = (model.module if isinstance(model, DDP) else model).state_dict()
            torch.save({"state_dict": raw_sd, "total_trainable": total_trainable, "fa_trainable": fa_trainable}, f"{save_dir}/last.ckpt")
            if ov_snri > best_ov_snri:
                best_ov_snri = ov_snri
                torch.save({"state_dict": raw_sd, "total_trainable": total_trainable, "fa_trainable": fa_trainable}, f"{save_dir}/best.ckpt")
        if world_size > 1:
            dist.barrier()

    best_sd = torch.load(f"{save_dir}/best.ckpt", map_location=device, weights_only=False)["state_dict"]
    (model.module if isinstance(model, DDP) else model).load_state_dict(best_sd)
    slide_m = evaluate_slide_table_ddp(model, test_ds, collate_fn, device, rank, world_size, tag)

    if rank == 0:
        sg, ov = slide_m["sg"], slide_m["ov"]
        row_str = f"| {tag} | {sg[0]:.3f} | {sg[1]:.3f} | {sg[2]:.3f} | {sg[3]:.3f} | {sg[4]:.3f} | {ov[0]:.3f} | {ov[1]:.3f} | {ov[2]:.3f} | {ov[3]:.3f} | {ov[4]:.3f} | {total_trainable/1e6:.2f}M (FA: {fa_trainable/1e6:.2f}M) |"
        print(f"\n================ [SLIDE TABLE ROW: {tag}] ================")
        print(row_str, flush=True)
        with open("slide_experiments_equal_mic_report.md", "a", encoding="utf-8") as f:
            f.write(row_str + "\n")

    if world_size > 1:
        dist.destroy_process_group()
    os._exit(0)


if __name__ == "__main__":
    main()
