import os, sys, math, itertools, argparse, torch
import numpy as np
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.models.deepasa.tse_sed_splitnet import TSE_SplitNet
from train_obj_splitter import load_asa_split, group_sources_by_doa, si_sdr_noise_loss
from run_slide_exps_ddp import get_valid_indices_safe, evaluate_fast_val_ddp, evaluate_slide_table_ddp

INIT_CKPT_UFA0 = "../ckpts/tse_obj_splitter_full_ufa0_tr10000/best.ckpt"


def sa_sdr_single_4ch(est: torch.Tensor, gt: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # est, gt: [M, L]
    sig_e = gt.pow(2).sum(dim=-1)
    err_e = (est - gt).pow(2).sum(dim=-1)
    return -(10.0 * torch.log10((sig_e + eps) / (err_e + eps))).mean()


def sisnr_single_4ch_clip(est: torch.Tensor, gt: torch.Tensor, clip_db: float = 30.0, eps: float = 1e-8) -> torch.Tensor:
    # est, gt: [M, L]
    e_zm = est - est.mean(dim=-1, keepdim=True)
    g_zm = gt - gt.mean(dim=-1, keepdim=True)
    dot = (e_zm * g_zm).sum(dim=-1, keepdim=True)
    g_e = g_zm.pow(2).sum(dim=-1, keepdim=True) + eps
    proj = (dot / g_e) * g_zm
    noise = e_zm - proj
    snr = 10.0 * torch.log10((proj.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps))
    return -torch.clamp(snr, min=-clip_db, max=clip_db).mean()


def silence_penalty_4ch(est: torch.Tensor, mix: torch.Tensor, tau: float = 1e-3, eps: float = 1e-8) -> torch.Tensor:
    # est, mix: [M, L] -> pushes empty slot toward -30 dB relative to mixture
    mix_e = mix.pow(2).sum(dim=-1) + eps
    est_e = est.pow(2).sum(dim=-1)
    return (10.0 * torch.log10((est_e + tau * mix_e) / mix_e)).mean()


def compute_hybrid_pit_loss(out, batch, groups, n_obj=2, n_cls=13):
    mix = batch["mixture"][0]              # [M, L]
    ane_all = batch["anechoic_all"][0]     # [S, M, L]
    rev_all = batch["reverb_all"][0]       # [S, M, L]
    cls_all = batch["cls_label"][0]        # [S, C]
    tcls_all = batch["time_cls_label"][0]  # [S, T', C] or [S, C, T']
    noise_out = out.get("noise_wav", out.get("noise", None))

    perms = list(itertools.permutations(range(n_obj)))
    tot_a, tot_s, tot_n = 0.0, 0.0, 0.0
    n_dirs = len(groups)

    for d_idx, grp in enumerate(groups):
        est_ane = out["anechoic_obj"][d_idx]  # [J, M, L]
        est_rev = out["reverb_obj"][d_idx]    # [J, M, L]
        act_p = out["act_obj"][d_idx]         # [J, T']
        sed_p = out["sed_obj"][d_idx]         # [J, T', C] or [J, C, T']
        cls_p = out["cls_obj"][d_idx]         # [J, C]
        T_sed = act_p.shape[-1]
        if sed_p.shape[-1] != n_cls and sed_p.shape[1] == n_cls:
            sed_p = sed_p.transpose(1, 2).contiguous()

        gt_ane = torch.zeros_like(est_ane)
        gt_rev = torch.zeros_like(est_rev)
        gt_act = torch.zeros((n_obj, T_sed), device=mix.device, dtype=mix.dtype)
        gt_sed = torch.zeros((n_obj, T_sed, n_cls), device=mix.device, dtype=mix.dtype)
        gt_cls = torch.zeros((n_obj, n_cls), device=mix.device, dtype=mix.dtype)
        active_flags = [False] * n_obj

        for j_i, s_idx in enumerate(grp[:n_obj]):
            active_flags[j_i] = True
            gt_ane[j_i] = ane_all[s_idx]
            gt_rev[j_i] = rev_all[s_idx]
            gt_cls[j_i] = cls_all[s_idx]
            tc = tcls_all[s_idx]
            if tc.shape[0] == n_cls and tc.shape[-1] != n_cls:
                tc = tc.transpose(0, 1)
            if tc.shape[0] != T_sed:
                tc = F.interpolate(tc.transpose(0, 1).unsqueeze(0), size=T_sed, mode="nearest").squeeze(0).transpose(0, 1)
            gt_sed[j_i] = tc
            gt_act[j_i] = (tc.sum(dim=-1) > 0.0).float()

        best_tot, best_a, best_s = None, None, None
        for p in perms:
            pi = list(p)
            act_losses, sil_losses, active_slots = [], [], []
            for j_slot in range(n_obj):
                src_j = pi[j_slot]
                if active_flags[src_j]:
                    active_slots.append(j_slot)
                    la_sdr = sa_sdr_single_4ch(est_ane[j_slot], gt_ane[src_j]) + sa_sdr_single_4ch(est_rev[j_slot], gt_rev[src_j])
                    la_si = sisnr_single_4ch_clip(est_ane[j_slot], gt_ane[src_j]) + sisnr_single_4ch_clip(est_rev[j_slot], gt_rev[src_j])
                    act_losses.append(0.5 * la_sdr + 0.5 * la_si)
                else:
                    lsil = silence_penalty_4ch(est_ane[j_slot], mix) + silence_penalty_4ch(est_rev[j_slot], mix)
                    sil_losses.append(lsil)

            l_a = torch.stack(act_losses).mean()
            if sil_losses:
                l_a = l_a + 0.15 * torch.stack(sil_losses).mean()

            # Masked SED loss: Act & Frame BCE on all slots, Clip Cls CE strictly on active slots
            l_act_bce = F.binary_cross_entropy_with_logits(act_p, gt_act[pi])
            l_sed_bce = F.binary_cross_entropy_with_logits(sed_p, gt_sed[pi])
            cls_tgt = gt_cls[pi][active_slots]
            cls_tgt = cls_tgt / (cls_tgt.sum(dim=-1, keepdim=True) + 1e-8)
            l_cls_ce = -(cls_tgt * F.log_softmax(cls_p[active_slots], dim=-1)).sum(dim=-1).mean()
            l_s = l_act_bce + 0.25 * l_sed_bce + l_cls_ce

            cand = l_a + l_s
            if best_tot is None or cand < best_tot:
                best_tot, best_a, best_s = cand, l_a, l_s

        tot_a = tot_a + best_a
        tot_s = tot_s + best_s
        if noise_out is not None:
            est_noise = noise_out[d_idx]
            gt_noise = mix - (gt_ane.sum(dim=0) + gt_rev.sum(dim=0))
            tot_n = tot_n + si_sdr_noise_loss(est_noise, gt_noise)

    tot_a = tot_a / n_dirs
    tot_s = tot_s / n_dirs
    tot_n = (tot_n / n_dirs) if isinstance(tot_n, torch.Tensor) else 0.0
    return tot_a + tot_s + 0.01 * tot_n, float(tot_a.item()), float(tot_s.item())


def eval_counting_and_ssr(model, te_ds, dev, n_clips=200):
    """Evaluates Single-DoA realistic source counting accuracy & empty-slot silence suppression ratio (dB)."""
    raw_m = model.module if isinstance(model, DDP) else model
    raw_m.eval()
    sg_correct, sg_total, ov_correct, ov_total = 0, 0, 0, 0
    ssr_list = []
    with torch.inference_mode():
        for idx in range(n_clips):
            item = te_ds[idx]
            b = {k: (v.unsqueeze(0).to(dev) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
            v_idx = get_valid_indices_safe(b, dev)
            if v_idx.numel() == 0:
                continue
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=10)
            rep = [g[0] for g in grps]
            out = raw_m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
            for d_i, grp in enumerate(grps):
                probs = torch.sigmoid(out["act_obj"][d_i])  # [2, T']
                active_cnt = int((probs.max(dim=-1).values > 0.5).sum().item())
                if len(grp) == 1:
                    sg_total += 1
                    if active_cnt == 1:
                        sg_correct += 1
                    tot_w = out["anechoic_obj"][d_i] + out["reverb_obj"][d_i]  # [2, M, L]
                    e0, e1 = tot_w[0].pow(2).sum().item(), tot_w[1].pow(2).sum().item()
                    hi, lo = max(e0, e1), min(e0, e1)
                    ssr_list.append(10.0 * math.log10((hi + 1e-8) / (lo + 1e-8)))
                else:
                    ov_total += 1
                    if active_cnt == 2:
                        ov_correct += 1
    return (
        100.0 * sg_correct / max(1, sg_total),
        100.0 * ov_correct / max(1, ov_total),
        float(np.mean(ssr_list)) if ssr_list else 0.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_idx", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--pre_lr_ratio", type=float, default=0.3)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    ws = int(os.environ.get("WORLD_SIZE", 1))
    rk = int(os.environ.get("RANK", 0))
    lrk = int(os.environ.get("LOCAL_RANK", 0))
    if ws > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(lrk)
    dev = torch.device(f"cuda:{lrk}")

    m = TSE_SplitNet(
        split_idx=args.split_idx,
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
    )
    missing, unexpected = m.load_and_upgrade(INIT_CKPT_UFA0, "cpu")
    m.configure_trainable_params()
    m.to(dev)

    pipe = m.base.object_splitter
    tot_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    fa_p = sum(p.numel() for p in pipe.blocks.parameters() if p.requires_grad)
    new_p = sum(p.numel() for p in pipe.mid_splitter.parameters()) + \
            sum(p.numel() for p in pipe.interactors.parameters()) + \
            sum(p.numel() for p in pipe.term_interactor.parameters())

    if args.dry_run:
        m.train()
        torch.cuda.reset_peak_memory_stats(dev)
        dummy = {
            "mixture": torch.randn(1, 4, 64000, device=dev),
            "cls_label": torch.ones(1, 3, 13, device=dev),
            "sh_label": torch.randn(1, 3, 72, device=dev),
        }
        out = m(dummy)
        loss = sum(v.float().mean() for v in out.values() if isinstance(v, torch.Tensor) and v.requires_grad)
        loss.backward()
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        b0_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in pipe.blocks[0].parameters())
        b5_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in pipe.blocks[5].parameters())
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        print(
            f"[DRY-RUN OK] SplitNet(k*={args.split_idx}) | Total Trainable: {tot_p/1e6:.2f}M "
            f"(FA x6: {fa_p/1e6:.2f}M, New Mid/Interactors: {new_p/1e6:.3f}M)\n"
            f"  Worst-Case (D=3, BJ=6) Peak VRAM: {peak_gb:.2f} GiB / 19.68 GiB | "
            f"B1 Grad: {b0_grad} | B6 Grad: {b5_grad} | Unused Trainable: {len(unused)}",
            flush=True,
        )
        if unused:
            print("  Unused names:", unused[:10], flush=True)
        return

    if args.smoke:
        args.epochs, args.accum = 1, 2
    tag = f"slide_exp5_splitnet_k{args.split_idx}_perslot_tr10000"
    sdir = "/tmp/smoke_splitnet_ckpt" if args.smoke else f"../ckpts/tse_{tag}"
    if rk == 0:
        os.makedirs(sdir, exist_ok=True)
        print(
            f"=== [{tag}{' (SMOKE)' if args.smoke else ''}] GPUs: {ws} (6,7 ONLY) | Ep={args.epochs}, accum={args.accum} (EffBS={ws*args.accum}) "
            f"| Total: {tot_p/1e6:.2f}M (FA x6: {fa_p/1e6:.2f}M, Added: {new_p/1e6:.3f}M) ===",
            flush=True,
        )

    if ws > 1:
        m = DDP(m, device_ids=[lrk], find_unused_parameters=False)

    tr_ds, col = load_asa_split("overlap_fix_train", 10000)
    va_ds, _ = load_asa_split("overlap_fix_dev", 2000)
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    if args.smoke:
        tr_ds = Subset(tr_ds, list(range(8)))
        va_ds = Subset(va_ds, list(range(4)))
        te_ds = Subset(te_ds, list(range(4)))
    smp = DistributedSampler(tr_ds, num_replicas=ws, rank=rk, shuffle=True) if ws > 1 else None
    ldr = DataLoader(tr_ds, batch_size=1, shuffle=(smp is None), sampler=smp, num_workers=2, collate_fn=col)

    raw_m = m.module if isinstance(m, DDP) else m
    start_ep = 1
    best_ov = -999.0
    if args.resume:
        rck = torch.load(args.resume, map_location=dev, weights_only=False)
        raw_m.load_state_dict(rck["state_dict"], strict=True)
        start_ep = int(rck.get("epoch", 0)) + 1
        best_ov = float(rck.get("val_ov", -999.0))
        best_path = os.path.join(sdir, "best.ckpt")
        if os.path.exists(best_path):
            bck = torch.load(best_path, map_location="cpu", weights_only=False)
            best_ov = max(best_ov, float(bck.get("val_ov", -999.0)))

    param_groups = raw_m.get_param_groups(lr_main=args.lr, lr_pre_ratio=args.pre_lr_ratio, weight_decay=1e-4)
    opt = torch.optim.AdamW(param_groups)
    steps_per_ep = math.ceil(len(ldr) / args.accum)
    for pg in opt.param_groups:
        pg.setdefault("initial_lr", pg["lr"])
    init_step = (start_ep - 1) * steps_per_ep - 1 if start_ep > 1 else -1
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs * steps_per_ep), eta_min=2e-5, last_epoch=init_step
    )
    if args.resume and rk == 0:
        lrs = [f"{pg['lr']:.2e}" for pg in opt.param_groups]
        print(f"[RESUME OK] Loaded {args.resume} | Starting Ep {start_ep}/{args.epochs} | best_ov={best_ov:.2f} dB | LRs={lrs}", flush=True)

    for ep in range(start_ep, args.epochs + 1):
        m.train()
        if smp is not None:
            smp.set_epoch(ep)
        opt.zero_grad(set_to_none=True)
        pbar = tqdm(ldr, desc=f"Epoch {ep}/{args.epochs} [{tag}]") if rk == 0 else ldr
        for st, b in enumerate(pbar, 1):
            for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all", "time_cls_label"]:
                b[k] = b[k].to(dev, non_blocking=True)
            v_idx = get_valid_indices_safe(b, dev)
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=3)
            rep = [g[0] for g in grps]
            out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
            loss, a_l, s_l = compute_hybrid_pit_loss(out, b, grps)
            (loss / args.accum).backward()
            if st % args.accum == 0 or st == len(ldr):
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
            if rk == 0 and (st % 15 == 0 or args.smoke):
                pbar.set_postfix(a_loss=f"{a_l:.2f}", s_loss=f"{s_l:.2f}")

        torch.cuda.empty_cache()
        ov_snr, ov_snri, sg_snri = evaluate_fast_val_ddp(m, va_ds, col, dev, rk, ws, tag)
        if rk == 0:
            print(
                f"[VAL Ep {ep}/{args.epochs} | {tag}] 4ch Overlap SI-SNRi: {ov_snri:.2f} dB "
                f"(Abs SI-SNR: {ov_snr:.2f} dB, Pure Sep vs Oracle: {ov_snri - 10.963:+.2f} dB) | Single SI-SNRi: {sg_snri:.2f} dB",
                flush=True,
            )
            sd_save = raw_m.state_dict()
            torch.save({"epoch": ep, "state_dict": sd_save, "val_ov": ov_snri}, os.path.join(sdir, "last.ckpt"))
            if ov_snri > best_ov:
                best_ov = ov_snri
                torch.save({"epoch": ep, "state_dict": sd_save, "val_ov": ov_snri}, os.path.join(sdir, "best.ckpt"))
        if ws > 1:
            dist.barrier()

    torch.cuda.empty_cache()
    best_ck = torch.load(os.path.join(sdir, "best.ckpt"), map_location=dev, weights_only=False)
    raw_m.load_state_dict(best_ck["state_dict"], strict=True)
    res = evaluate_slide_table_ddp(m, te_ds, col, dev, rk, ws, tag)

    if rk == 0:
        sg, ov = res["sg"], res["ov"]
        row = (
            f"| {tag} | {sg[0]:.3f} | {sg[1]:.3f} | {sg[2]:.3f} | {sg[3]:.3f} | {sg[4]:.3f} | "
            f"{ov[0]:.3f} | {ov[1]:.3f} | {ov[2]:.3f} | {ov[3]:.3f} | {ov[4]:.3f} | "
            f"{tot_p/1e6:.2f}M (FA: {fa_p/1e6:.2f}M) |"
        )
        print(f"\n================ [SLIDE TABLE ROW: {tag}] ================\n" + row, flush=True)
        if not args.smoke:
            with open("slide_experiments_equal_mic_report.md", "a", encoding="utf-8") as f:
                f.write(row + "\n")
        sg_acc, ov_acc, ssr_db = eval_counting_and_ssr(raw_m, te_ds, dev, n_clips=4 if args.smoke else 200)
        print(
            f"[REALISTIC INFERENCE CHECK | {tag}] Single Counting Acc: {sg_acc:.1f}% | "
            f"Overlap Counting Acc: {ov_acc:.1f}% | Empty-Slot SSR: {ssr_db:.2f} dB",
            flush=True,
        )
    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()
    os._exit(0)


if __name__ == "__main__":
    main()
