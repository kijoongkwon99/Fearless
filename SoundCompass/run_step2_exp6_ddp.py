import os, sys, math, random, itertools, argparse, torch
import numpy as np
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.models.deepasa.tse_sed_splitnet_exp6 import TSE_SplitNet_Exp6
from train_obj_splitter import load_asa_split, group_sources_by_doa, si_sdr_noise_loss
from run_slide_exps_ddp import get_valid_indices_safe, evaluate_fast_val_ddp, evaluate_slide_table_ddp
from run_step1_splitnet_clean_ddp import (
    sa_sdr_single_4ch,
    mc_sisnr_shared_scale_4ch,
    ild_and_energy_loss_4ch,
    silence_penalty_4ch,
    eval_counting_and_ssr,
)

INIT_CKPT_UFA0 = "../ckpts/tse_obj_splitter_full_ufa0_tr10000/best.ckpt"
EXP5_CLEAN_CKPT = "../ckpts/tse_slide_exp5_splitnet_k3_clean_tr10000/best.ckpt"


def apply_dynamic_same_doa_mixing(b: dict, groups: list, n_cls: int = 13):
    """
    Physically RIR-consistent online Same-DoA augmentation:
      1) SIR balancing (-6 to +6 dB) on overlap pairs (p=0.75)
      2) SED-frame-aligned circular time shift on one source in overlap pairs (p=0.50)
      3) Random polarity inversion per overlap source (p=0.50)
      4) Global clip gain jitter [0.80, 1.25] (p=0.50)
    Updates mixture linearly so mix = sum(ane + rev) + bg_noise and 4-mic ITD/IPD/ILD stay exact.
    """
    mix = b["mixture"][0].clone()          # [4, L]
    ane = b["anechoic_all"][0].clone()     # [S, 4, L]
    rev = b["reverb_all"][0].clone()       # [S, 4, L]
    tcls = b["time_cls_label"][0].clone()  # [S, T', C] or [S, C, T']
    L = mix.shape[-1]
    t_axis = 1 if (tcls.shape[1] != n_cls) else 2
    T_sed = tcls.shape[t_axis]
    hop_sed = L // T_sed if (T_sed > 0 and L % T_sed == 0) else 0

    for grp in groups:
        if len(grp) < 2:
            continue
        sa, sb = int(grp[0]), int(grp[1])
        old_a = ane[sa] + rev[sa]
        old_b = ane[sb] + rev[sb]
        ea = float(old_a.pow(2).sum().item())
        eb = float(old_b.pow(2).sum().item())
        if ea < 1e-8 or eb < 1e-8:
            continue

        new_ane_a, new_rev_a = ane[sa], rev[sa]
        new_ane_b, new_rev_b = ane[sb], rev[sb]

        # (1) Random SIR balancing (-6 to +6 dB)
        if random.random() < 0.75:
            target_sir_db = random.uniform(-6.0, 6.0)
            cur_sir_db = 10.0 * math.log10((ea + 1e-12) / (eb + 1e-12))
            delta_db = cur_sir_db - target_sir_db
            g_b = float(np.clip(10.0 ** (delta_db / 20.0), 0.35, 2.80))
            new_ane_b = new_ane_b * g_b
            new_rev_b = new_rev_b * g_b

        # (2) Frame-aligned circular time shift on sb (creates fresh overlap timing)
        if hop_sed > 0 and random.random() < 0.50:
            shift_f = random.randint(-15, 15)
            if shift_f != 0:
                shift_s = shift_f * hop_sed
                new_ane_b = torch.roll(new_ane_b, shifts=shift_s, dims=-1)
                new_rev_b = torch.roll(new_rev_b, shifts=shift_s, dims=-1)
                tcls[sb] = torch.roll(tcls[sb], shifts=shift_f, dims=t_axis - 1)

        # (3) Random polarity flip (100% preserves ITD/IPD/ILD)
        if random.random() < 0.50:
            new_ane_a, new_rev_a = -new_ane_a, -new_rev_a
        if random.random() < 0.50:
            new_ane_b, new_rev_b = -new_ane_b, -new_rev_b

        ane[sa], rev[sa] = new_ane_a, new_rev_a
        ane[sb], rev[sb] = new_ane_b, new_rev_b
        mix = mix - (old_a + old_b) + (new_ane_a + new_rev_a + new_ane_b + new_rev_b)

    # (4) Mild global clip gain jitter
    if random.random() < 0.50:
        g_all = random.uniform(0.80, 1.25)
        mix = mix * g_all
        ane = ane * g_all
        rev = rev * g_all

    b["mixture"] = mix.unsqueeze(0)
    b["anechoic_all"] = ane.unsqueeze(0)
    b["reverb_all"] = rev.unsqueeze(0)
    b["time_cls_label"] = tcls.unsqueeze(0)
    return b


def compute_exp6_pit_loss(out, batch, groups, n_obj=2, n_cls=13):
    mix = batch["mixture"][0]
    ane_all = batch["anechoic_all"][0]
    rev_all = batch["reverb_all"][0]
    cls_all = batch["cls_label"][0]
    tcls_all = batch["time_cls_label"][0]
    noise_out = out.get("noise_wav", out.get("noise", None))

    perms = list(itertools.permutations(range(n_obj)))
    tot_a, tot_s, tot_n = 0.0, 0.0, 0.0
    n_dirs = len(groups)

    for d_idx, grp in enumerate(groups):
        est_ane = out["anechoic_obj"][d_idx]
        est_rev = out["reverb_obj"][d_idx]
        act_p = out["act_obj"][d_idx]
        sed_p = out["sed_obj"][d_idx]
        cls_p = out["cls_obj"][d_idx]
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
            act_losses, sil_losses, active_slots, empty_slots = [], [], [], []
            for j_slot in range(n_obj):
                src_j = pi[j_slot]
                if active_flags[src_j]:
                    active_slots.append(j_slot)
                    la_sdr = sa_sdr_single_4ch(est_ane[j_slot], gt_ane[src_j]) + sa_sdr_single_4ch(est_rev[j_slot], gt_rev[src_j])
                    la_si = mc_sisnr_shared_scale_4ch(est_ane[j_slot], gt_ane[src_j]) + mc_sisnr_shared_scale_4ch(est_rev[j_slot], gt_rev[src_j])
                    l_ild, l_eng = ild_and_energy_loss_4ch(
                        est_ane[j_slot] + est_rev[j_slot],
                        gt_ane[src_j] + gt_rev[src_j],
                    )
                    act_losses.append(0.75 * la_sdr + 0.25 * la_si + 0.40 * l_ild + 0.15 * l_eng)
                else:
                    empty_slots.append(j_slot)
                    lsil = silence_penalty_4ch(est_ane[j_slot], mix) + silence_penalty_4ch(est_rev[j_slot], mix)
                    sil_losses.append(lsil)

            l_a = torch.stack(act_losses).mean()
            if sil_losses:
                l_a = l_a + 0.08 * torch.stack(sil_losses).mean()

            # Balanced Act BCE (1.4x on empty slot + 0.15x max-frame spike suppression)
            act_bce_slot = F.binary_cross_entropy_with_logits(act_p, gt_act[pi], reduction="none").mean(dim=-1)
            slot_w = torch.tensor(
                [1.0 if active_flags[pi[j]] else 1.4 for j in range(n_obj)],
                device=mix.device, dtype=mix.dtype,
            )
            l_act_bce = (act_bce_slot * slot_w).sum() / slot_w.sum()
            if empty_slots:
                max_emp = act_p[empty_slots].max(dim=-1).values
                l_act_bce = l_act_bce + 0.15 * F.binary_cross_entropy_with_logits(max_emp, torch.zeros_like(max_emp))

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--phase2_ep", type=int, default=3)
    ap.add_argument("--accum", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ws = int(os.environ.get("WORLD_SIZE", 1))
    rk = int(os.environ.get("RANK", 0))
    lrk = int(os.environ.get("LOCAL_RANK", 0))
    if ws > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(lrk)
    dev = torch.device(f"cuda:{lrk}")

    m = TSE_SplitNet_Exp6(
        split_idx=3,
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
    )
    m.load_exp5_and_upgrade(INIT_CKPT_UFA0, EXP5_CLEAN_CKPT, map_location="cpu")
    m.configure_trainable_params(enable_phase2_enc=True)
    m.to(dev)

    pipe = m.base.object_splitter
    tot_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    fa_p = sum(p.numel() for p in pipe.blocks.parameters() if p.requires_grad)
    enc_p = sum(p.numel() for p in m.base.up_conv.parameters()) + sum(p.numel() for p in m.base.doa_bandsplit_embedding.parameters())
    head_p = sum(p.numel() for p in m.base.ane_conv.parameters()) + sum(p.numel() for p in m.base.rev_conv.parameters())

    if args.smoke:
        args.epochs, args.phase2_ep, args.accum = 2, 2, 2
    tag = "slide_exp6_splitnet_final_tr10000"
    sdir = "/tmp/smoke_exp6_ckpt" if args.smoke else f"../ckpts/tse_{tag}"
    if rk == 0:
        os.makedirs(sdir, exist_ok=True)
        print(
            f"=== [{tag}{' (SMOKE)' if args.smoke else ''}] GPUs: {ws} (6,7 ONLY) | Ep={args.epochs} (Phase2 Unlock @ Ep {args.phase2_ep}), accum={args.accum} (EffBS={ws*args.accum}) "
            f"| Total: {tot_p/1e6:.2f}M (FA x6: {fa_p/1e6:.2f}M, Enc+Fus: {enc_p/1e6:.2f}M, MaskHeads: {head_p/1e6:.2f}M) ===",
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
    param_groups = raw_m.get_exp6_param_groups(
        lr_head=2.5e-4, lr_core=1.0e-4, lr_pre=3.0e-5, lr_enc=1.5e-5, weight_decay=1e-4
    )
    opt = torch.optim.AdamW(param_groups)
    steps_per_ep = math.ceil(len(ldr) / args.accum)
    total_steps = max(1, args.epochs * steps_per_ep)
    p2_start_step = (args.phase2_ep - 1) * steps_per_ep
    p2_steps = max(1, total_steps - p2_start_step)

    def lr_lambda_enc(step):
        if step < p2_start_step:
            return 0.0
        prog = min(1.0, (step - p2_start_step) / p2_steps)
        return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def lr_lambda_cos(step):
        prog = min(1.0, step / total_steps)
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=[lr_lambda_enc, lr_lambda_cos, lr_lambda_cos, lr_lambda_cos])
    enc_params_list = param_groups[0]["params"]

    best_ov = -999.0
    for ep in range(1, args.epochs + 1):
        m.train()
        if smp is not None:
            smp.set_epoch(ep)
        phase2_active = (ep >= args.phase2_ep)
        if rk == 0:
            lrs = [f"{pg['name']}={pg['lr']:.2e}" for pg in opt.param_groups]
            print(f"--- [Ep {ep}/{args.epochs} | Phase2 Enc/Fus Unlock={phase2_active}] LRs: {', '.join(lrs)} ---", flush=True)

        opt.zero_grad(set_to_none=True)
        pbar = tqdm(ldr, desc=f"Epoch {ep}/{args.epochs} [{tag}]") if rk == 0 else ldr
        for st, b in enumerate(pbar, 1):
            for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all", "time_cls_label"]:
                b[k] = b[k].to(dev, non_blocking=True)
            v_idx = get_valid_indices_safe(b, dev)
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=3)
            b = apply_dynamic_same_doa_mixing(b, grps)
            rep = [g[0] for g in grps]
            out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
            loss, a_l, s_l = compute_exp6_pit_loss(out, b, grps)
            (loss / args.accum).backward()
            if st % args.accum == 0 or st == len(ldr):
                if not phase2_active:
                    for p in enc_params_list:
                        p.grad = None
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
        sg_m, ov_m, sg_f3, ov_f3, ssr_db = eval_counting_and_ssr(raw_m, te_ds, dev, n_clips=4 if args.smoke else 200)
        print(
            f"[REALISTIC INFERENCE CHECK | {tag}] max>0.5 (Sg/Ov): {sg_m:.1f}% / {ov_m:.1f}% | "
            f"frames>=3 (Sg/Ov): {sg_f3:.1f}% / {ov_f3:.1f}% | Empty-Slot SSR: {ssr_db:.2f} dB",
            flush=True,
        )
    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()
    os._exit(0)


if __name__ == "__main__":
    main()
