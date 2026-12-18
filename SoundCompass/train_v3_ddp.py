import os
import itertools
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.models.deepasa.tse_sed_v3 import TSE_V3
from train_obj_splitter import (
    load_asa_split,
    group_sources_by_doa,
    sa_sdr_loss_perm,
    si_sdr_noise_loss,
    sisnr_single
)


def get_valid_active_indices(cls_label_b: torch.Tensor, anechoic_all_b: torch.Tensor) -> torch.Tensor:
    has_label = (cls_label_b.sum(dim=-1) > 0.0)
    has_audio = (anechoic_all_b[:, 0, :].std(dim=-1) > 1e-3)
    valid_mask = has_label & has_audio
    if valid_mask.sum() == 0:
        valid_mask = has_label
    idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        idx = torch.zeros(1, dtype=torch.long, device=cls_label_b.device)
    return idx


def dual_domain_leakage_loss(est_ref: torch.Tensor, gt_ref: torch.Tensor, win: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    e0, e1 = est_ref[0] - est_ref[0].mean(), est_ref[1] - est_ref[1].mean()
    g0, g1 = gt_ref[0] - gt_ref[0].mean(), gt_ref[1] - gt_ref[1].mean()

    g1_orth = g1 - (torch.sum(g1 * g0) / (torch.sum(g0 * g0) + eps)) * g0
    g0_orth = g0 - (torch.sum(g0 * g1) / (torch.sum(g1 * g1) + eps)) * g1

    t_leak_0 = torch.abs(torch.sum(e0 * g1_orth)) / (torch.norm(e0) * torch.norm(g1_orth) + eps)
    t_leak_1 = torch.abs(torch.sum(e1 * g0_orth)) / (torch.norm(e1) * torch.norm(g0_orth) + eps)
    time_leak = 0.5 * (t_leak_0 + t_leak_1)

    specs = torch.stft(torch.stack([e0, e1, g0, g1], dim=0), n_fft=512, hop_length=256, win_length=512, window=win, return_complex=True)
    mags = specs.abs()
    me0, me1, mg0, mg1 = mags[0], mags[1], mags[2], mags[3]

    dom_1_mask = (mg1 / (mg0 + mg1 + 1e-6) > 0.75).float()
    dom_0_mask = (mg0 / (mg0 + mg1 + 1e-6) > 0.75).float()

    tf_bleed_0 = (me0 * dom_1_mask).mean() / (mg0.mean() + 1e-5)
    tf_bleed_1 = (me1 * dom_0_mask).mean() / (mg1.mean() + 1e-5)
    spec_leak = 0.5 * (tf_bleed_0 + tf_bleed_1)

    return time_leak + 0.5 * spec_leak


def compute_v3_loss(out, batch, groups, device, stft_win):
    B_dir = len(groups)
    L = batch['mixture'].shape[-1]
    T_sed = batch['time_cls_label'].shape[-2]
    perms = list(itertools.permutations(range(2)))

    total_audio_loss = 0.0
    total_sed_loss = 0.0
    total_leak_val = 0.0

    for d_idx, grp in enumerate(groups):
        gt_ane = torch.zeros(2, 4, L, device=device)
        gt_rev = torch.zeros(2, 4, L, device=device)
        gt_sed = torch.zeros(2, T_sed, 13, device=device)
        gt_act = torch.zeros(2, T_sed, device=device)
        gt_cls = torch.full((2, 13), 1.0 / 13, device=device)

        n_active = min(len(grp), 2)
        for m, s_idx in enumerate(grp[:2]):
            gt_ane[m] = batch['anechoic_all'][0, s_idx]
            gt_rev[m] = batch['reverb_all'][0, s_idx]
            gt_sed[m] = batch['time_cls_label'][0, s_idx]
            gt_act[m] = (gt_sed[m].sum(dim=-1) > 0.0).float()
            gt_cls[m] = batch['cls_label'][0, s_idx]

        est_ane = out['anechoic_obj'][d_idx]
        est_rev = out['reverb_obj'][d_idx]
        est_act = out['act_obj'][d_idx]
        est_sed = out['sed_obj'][d_idx]
        est_cls = out['cls_obj'][d_idx]

        best_tot, best_a, best_s, best_perm = None, None, None, None
        for p in perms:
            p_idx = list(p)
            ga, gr = gt_ane[p_idx], gt_rev[p_idx]

            l_dir_sa = sa_sdr_loss_perm(est_ane, ga)
            l_rev_sa = sa_sdr_loss_perm(est_rev, gr)

            if n_active == 2:
                s0_snr = torch.clamp(sisnr_single(est_ane[0, 0], ga[0, 0]), min=-30.0, max=30.0)
                s1_snr = torch.clamp(sisnr_single(est_ane[1, 0], ga[1, 0]), min=-30.0, max=30.0)
                l_indiv_dir = -0.5 * (s0_snr + s1_snr)
                l_dir = 0.3 * l_dir_sa + 0.7 * l_indiv_dir
            else:
                l_dir = l_dir_sa

            l_a = l_dir + l_rev_sa
            l_act = F.binary_cross_entropy_with_logits(est_act, gt_act[p_idx])
            l_sed = F.mse_loss(torch.sigmoid(est_sed), gt_sed[p_idx])
            l_cls = -(gt_cls[p_idx] * F.log_softmax(est_cls, dim=-1)).sum(dim=-1).mean()
            l_s = l_act + l_sed + l_cls

            tot = l_a + l_s
            if best_tot is None or tot.item() < best_tot.item():
                best_tot, best_a, best_s, best_perm = tot, l_a, l_s, p_idx

        if n_active == 2:
            ga_best = gt_ane[best_perm]
            l_leak = dual_domain_leakage_loss(est_ane[:, 0], ga_best[:, 0], stft_win)
            l_consist = sa_sdr_loss_perm(est_ane.sum(dim=0, keepdim=True), ga_best.sum(dim=0, keepdim=True))
            best_a = best_a + 0.15 * l_consist + 4.0 * l_leak
            total_leak_val += l_leak.item() / B_dir

        total_audio_loss = total_audio_loss + best_a / B_dir
        total_sed_loss = total_sed_loss + best_s / B_dir

    fg_sum = batch['anechoic_all'].sum(dim=1) + batch['reverb_all'].sum(dim=1)
    l_noise = si_sdr_noise_loss(out['noise_wav'], batch['mixture'] - fg_sum)
    total_loss = total_audio_loss + total_sed_loss + 0.01 * l_noise
    return total_loss, total_audio_loss.item(), total_sed_loss.item(), total_leak_val


@torch.no_grad()
def evaluate_ddp(model, ds, collate_fn, device, rank, world_size, tag, epoch_str):
    model.eval()
    indices = list(range(rank, len(ds), world_size))
    sub_loader = DataLoader(Subset(ds, indices), batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)

    ov_snr_sum, ov_snri_sum, ov_cnt = 0.0, 0.0, 0
    sg_snr_sum, sg_snri_sum, sg_cnt = 0.0, 0.0, 0
    cls_correct, cls_total = 0, 0

    iterator = tqdm(sub_loader, desc=f"Eval [{tag}]", leave=False) if rank == 0 else sub_loader
    raw_model = model.module if isinstance(model, DDP) else model

    for batch in iterator:
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all']:
            batch[k] = batch[k].to(device)

        valid_indices = get_valid_active_indices(batch['cls_label'][0], batch['anechoic_all'][0])
        if valid_indices.numel() == 0:
            continue
        groups = group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10)
        rep_indices = [g[0] for g in groups]

        out = raw_model({
            'mixture': batch['mixture'],
            'cls_label': batch['cls_label'][:, rep_indices],
            'sh_label': batch['sh_label'][:, rep_indices]
        })

        mix_ref = batch['mixture'][0, 0]
        for d_idx, grp in enumerate(groups):
            est_ane = out['anechoic_obj'][d_idx]
            est_cls = out['cls_obj'][d_idx]
            if len(grp) >= 2:
                s0, s1 = grp[0], grp[1]
                g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
                in_s = 0.5 * (sisnr_single(mix_ref, g0) + sisnr_single(mix_ref, g1)).item()
                p0 = 0.5 * (sisnr_single(est_ane[0, 0], g0) + sisnr_single(est_ane[1, 0], g1)).item()
                p1 = 0.5 * (sisnr_single(est_ane[1, 0], g0) + sisnr_single(est_ane[0, 0], g1)).item()
                best_s = max(p0, p1)
                ov_snr_sum += best_s
                ov_snri_sum += (best_s - in_s)
                ov_cnt += 1

                c0, c1 = batch['cls_label'][0, s0].argmax().item(), batch['cls_label'][0, s1].argmax().item()
                pred_order = [0, 1] if p0 >= p1 else [1, 0]
                cls_correct += int(est_cls[pred_order[0]].argmax().item() == c0)
                cls_correct += int(est_cls[pred_order[1]].argmax().item() == c1)
                cls_total += 2
            else:
                s0 = grp[0]
                g0 = batch['anechoic_all'][0, s0, 0]
                in_s = sisnr_single(mix_ref, g0).item()
                s_a, s_b = sisnr_single(est_ane[0, 0], g0).item(), sisnr_single(est_ane[1, 0], g0).item()
                best_s = max(s_a, s_b)
                sg_snr_sum += best_s
                sg_snri_sum += (best_s - in_s)
                sg_cnt += 1
                best_slot = 0 if s_a >= s_b else 1
                cls_correct += int(est_cls[best_slot].argmax().item() == batch['cls_label'][0, s0].argmax().item())
                cls_total += 1

    stats = torch.tensor([ov_snr_sum, ov_snri_sum, ov_cnt, sg_snr_sum, sg_snri_sum, sg_cnt, cls_correct, cls_total], dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    ov_snr_m = (stats[0] / stats[2].clamp(min=1)).item()
    ov_snri_m = (stats[1] / stats[2].clamp(min=1)).item()
    sg_snr_m = (stats[3] / stats[5].clamp(min=1)).item()
    sg_snri_m = (stats[4] / stats[5].clamp(min=1)).item()
    acc = (100.0 * stats[6] / stats[7].clamp(min=1)).item()

    if rank == 0:
        print(f"\n[{epoch_str} | {tag}]")
        print(f" - Overlap DoA | SI-SNR: {ov_snr_m:.2f} dB | SI-SNRi: {ov_snri_m:.2f} dB")
        print(f" - Single  DoA | SI-SNR: {sg_snr_m:.2f} dB | SI-SNRi: {sg_snri_m:.2f} dB")
        print(f" - SED Class Accuracy: {acc:.1f}%", flush=True)
    return ov_snri_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_ckpt", type=str, default="../ckpts/tse_obj_splitter_v2_postsplit_tr10000/best.ckpt")
    parser.add_argument("--n_train", type=int, default=15000)
    parser.add_argument("--n_val", type=int, default=2000)
    parser.add_argument("--n_test", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--unfreeze_pre_fa", type=int, default=1)
    parser.add_argument("--max_groups", type=int, default=2)
    parser.add_argument("--sanity_only", action="store_true")
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    model = TSE_V3(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
    )
    init_path = args.init_ckpt if os.path.exists(args.init_ckpt) else "../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt"
    model.load_checkpoint_and_upgrade(init_path, device)
    model.configure_trainable_params(unfreeze_pre_fa=args.unfreeze_pre_fa)

    stft_win = torch.hann_window(512, device=device)
    tag = f"v3_exclmask_ddp_tr{args.n_train}"

    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"=== Tag: {tag} | World Size: {world_size} GPUs | Init: {init_path} | Trainable Params: {n_params:,} ===", flush=True)

    if args.sanity_only:
        ds, collate_fn = load_asa_split("overlap_fix_train", max_samples=6)
        for s_i in range(len(ds)):
            batch = collate_fn([ds[s_i]])
            for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'reverb_all', 'time_cls_label']:
                batch[k] = batch[k].to(device)
            valid_indices = get_valid_active_indices(batch['cls_label'][0], batch['anechoic_all'][0])
            all_g = group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10)
            all_g.sort(key=lambda g: len(g), reverse=True)
            groups = all_g[:args.max_groups]
            if any(len(g) >= 2 for g in groups):
                break
        rep_indices = [g[0] for g in groups]
        out = model({'mixture': batch['mixture'], 'cls_label': batch['cls_label'][:, rep_indices], 'sh_label': batch['sh_label'][:, rep_indices]})
        loss, a_l, s_l, lk_l = compute_v3_loss(out, batch, groups, device, stft_win)
        loss.backward()
        mamba_grad = sum(p.grad.abs().mean().item() for p in model.base.object_splitter.post_split_mamba.parameters() if p.grad is not None)
        mask_grad = sum(p.grad.abs().mean().item() for p in model.base.ane_conv.mask_estimator.parameters() if p.grad is not None)
        print(f"[V3 Sanity Check Passed!] Step 0 a_loss={a_l:.2f}, s_loss={s_l:.3f}, leak={lk_l:.3f} | Mamba Grad={mamba_grad:.6f} | Mask Grad={mask_grad:.6f}")
        os._exit(0)

    if world_size > 1:
        _ds_tmp, _cfn_tmp = load_asa_split("overlap_fix_train", max_samples=2)
        _b_tmp = _cfn_tmp([_ds_tmp[0]])
        for _k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all", "time_cls_label"]:
            _b_tmp[_k] = _b_tmp[_k].to(device)
        _out_tmp = model({"mixture": _b_tmp["mixture"], "cls_label": _b_tmp["cls_label"][:, [0]], "sh_label": _b_tmp["sh_label"][:, [0]]})
        _l_tmp, _, _, _ = compute_v3_loss(_out_tmp, _b_tmp, [[0]], device, stft_win)
        _l_tmp.backward()
        for _n, _p in model.named_parameters():
            if _p.requires_grad and _p.grad is None:
                _p.requires_grad = False
        model.zero_grad(set_to_none=True)
        del _ds_tmp, _b_tmp, _out_tmp, _l_tmp
        torch.cuda.empty_cache()
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    train_ds, collate_fn = load_asa_split("overlap_fix_train", max_samples=args.n_train)
    val_ds, _ = load_asa_split("overlap_fix_dev", max_samples=args.n_val)
    test_ds, _ = load_asa_split("overlap_fix_test", max_samples=args.n_test)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=(train_sampler is None), sampler=train_sampler, num_workers=2, collate_fn=collate_fn)

    v3_keys = ["cross_slot", "post_split_mamba", "mamba_out_proj", "mask_estimator", "sed_tf_net", "time_gate_proj"]
    v3_params = [p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in v3_keys)]
    base_params = [p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in v3_keys)]

    optimizer = torch.optim.AdamW([
        {"params": base_params, "lr": args.lr * 0.3},
        {"params": v3_params, "lr": args.lr * 1.2}
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader), eta_min=2e-5)

    ckpt_dir = f"../ckpts/tse_obj_splitter_{tag}"
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
    best_snri = -999.0

    for ep in range(1, args.epochs + 1):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(ep)

        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{args.epochs} [{tag}]") if rank == 0 else train_loader
        for step_i, batch in enumerate(pbar):
            for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'reverb_all', 'time_cls_label']:
                batch[k] = batch[k].to(device)

            valid_indices = get_valid_active_indices(batch['cls_label'][0], batch['anechoic_all'][0])
            if valid_indices.numel() == 0:
                continue
            all_g = group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10)
            all_g.sort(key=lambda g: len(g), reverse=True)
            groups = all_g[:args.max_groups]
            rep_indices = [g[0] for g in groups]

            optimizer.zero_grad(set_to_none=True)
            out = model({
                'mixture': batch['mixture'],
                'cls_label': batch['cls_label'][:, rep_indices],
                'sh_label': batch['sh_label'][:, rep_indices]
            })
            loss, a_l, s_l, lk_l = compute_v3_loss(out, batch, groups, device, stft_win)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=5.0)
            optimizer.step()
            scheduler.step()

            if rank == 0 and step_i % 5 == 0:
                pbar.set_postfix(a_loss=f"{a_l:.2f}", s_loss=f"{s_l:.2f}", leak=f"{lk_l:.2f}")

        val_snri = evaluate_ddp(model, val_ds, collate_fn, device, rank, world_size, tag, f"VAL Epoch {ep}/{args.epochs}")
        if rank == 0:
            raw_sd = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
            torch.save({"state_dict": raw_sd, "epoch": ep, "val_snri": val_snri}, f"{ckpt_dir}/last.ckpt")
            if val_snri > best_snri:
                best_snri = val_snri
                torch.save({"state_dict": raw_sd, "epoch": ep, "val_snri": val_snri}, f"{ckpt_dir}/best.ckpt")
        if world_size > 1:
            dist.barrier()

    best_ckpt = torch.load(f"{ckpt_dir}/best.ckpt", map_location=device, weights_only=False)
    if isinstance(model, DDP):
        model.module.load_state_dict(best_ckpt["state_dict"])
    else:
        model.load_state_dict(best_ckpt["state_dict"])

    if rank == 0:
        print(f"\n================ [FINAL TEST RESULT ({args.n_test} samples) | {tag}] ================", flush=True)
    evaluate_ddp(model, test_ds, collate_fn, device, rank, world_size, tag, "FINAL TEST")

    if world_size > 1:
        dist.destroy_process_group()
    os._exit(0)


if __name__ == "__main__":
    main()
