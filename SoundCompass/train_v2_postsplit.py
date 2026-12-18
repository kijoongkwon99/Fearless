import os
import time
import itertools
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.deepasa.tse_sed_v2 import TSE_V2
from train_obj_splitter import (
    load_asa_split,
    group_sources_by_doa,
    sa_sdr_loss_perm,
    si_sdr_noise_loss,
    sisnr_single
)


def get_valid_active_indices(cls_label_b: torch.Tensor, anechoic_all_b: torch.Tensor) -> torch.Tensor:
    """
    메타데이터(cls_label)뿐만 아니라 실제 무향 정답 파형(anechoic_all)의 표준편차가 1e-3 초과인
    진짜 활성 음원만 필터링 (sample27과 같은 무음 레이블 아티팩트 제거)
    """
    has_label = (cls_label_b.sum(dim=-1) > 0.0)
    has_audio = (anechoic_all_b[:, 0, :].std(dim=-1) > 1e-3)
    valid_mask = has_label & has_audio
    if valid_mask.sum() == 0:
        valid_mask = has_label
    return torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)


def cross_leakage_loss(est_ref: torch.Tensor, gt_ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    est_ref: [2, L] (예측 슬롯 0, 1의 기준 마이크 파형)
    gt_ref:  [2, L] (최적 순열 매칭된 정답 슬롯 0, 1의 기준 마이크 파형)
    슬롯 0 예측 파형에 남아있는 정답 1의 직교 성분(g1_orth) 코사인 유사도와
    슬롯 1 예측 파형에 남아있는 정답 0의 직교 성분(g0_orth) 코사인 유사도를 페널티로 부과
    """
    e0 = est_ref[0] - est_ref[0].mean()
    e1 = est_ref[1] - est_ref[1].mean()
    g0 = gt_ref[0] - gt_ref[0].mean()
    g1 = gt_ref[1] - gt_ref[1].mean()

    # g1에서 g0와 평행한 성분을 뺀 순수 직교 성분 g1_orth 계산 (반대도 동일)
    proj_1_on_0 = (torch.sum(g1 * g0) / (torch.sum(g0 * g0) + eps)) * g0
    g1_orth = g1 - proj_1_on_0

    proj_0_on_1 = (torch.sum(g0 * g1) / (torch.sum(g1 * g1) + eps)) * g1
    g0_orth = g0 - proj_0_on_1

    leak_0_from_1 = torch.abs(torch.sum(e0 * g1_orth)) / (torch.norm(e0) * torch.norm(g1_orth) + eps)
    leak_1_from_0 = torch.abs(torch.sum(e1 * g0_orth)) / (torch.norm(e1) * torch.norm(g0_orth) + eps)
    return 0.5 * (leak_0_from_1 + leak_1_from_0)


def compute_v2_loss(out, batch, groups, device):
    B_dir = len(groups)
    L = batch['mixture'].shape[-1]
    T_sed = batch['time_cls_label'].shape[-2]
    perms = list(itertools.permutations(range(2)))

    total_audio_loss = 0.0
    total_sed_loss = 0.0
    total_leak_loss = 0.0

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

        best_tot = None
        best_a = None
        best_s = None
        best_perm = None

        for p in perms:
            p_idx = list(p)
            ga = gt_ane[p_idx]
            gr = gt_rev[p_idx]

            l_dir_sa = sa_sdr_loss_perm(est_ane, ga)
            l_rev_sa = sa_sdr_loss_perm(est_rev, gr)

            # 중첩 그룹(n_active == 2)에서는 저에너지 음원도 동등하게 분리하도록 개별 슬롯 SI-SDR 50% 결합
            if n_active == 2:
                l_indiv_dir = -0.5 * (sisnr_single(est_ane[0, 0], ga[0, 0]) + sisnr_single(est_ane[1, 0], ga[1, 0]))
                l_dir = 0.5 * l_dir_sa + 0.5 * l_indiv_dir
            else:
                l_dir = l_dir_sa

            l_a = l_dir + l_rev_sa
            l_act = F.binary_cross_entropy_with_logits(est_act, gt_act[p_idx])
            l_sed = F.mse_loss(torch.sigmoid(est_sed), gt_sed[p_idx])
            l_cls = -(gt_cls[p_idx] * F.log_softmax(est_cls, dim=-1)).sum(dim=-1).mean()
            l_s = l_act + l_sed + l_cls

            tot = l_a + l_s
            if best_tot is None or tot.item() < best_tot.item():
                best_tot = tot
                best_a = l_a
                best_s = l_s
                best_perm = p_idx

        # 중첩 음원 그룹에 대해 교차 누출 억제 손실(Cross-Leakage Penalty) 및 합의 보존 손실 추가
        if n_active == 2:
            ga_best = gt_ane[best_perm]
            l_leak = cross_leakage_loss(est_ane[:, 0], ga_best[:, 0])
            # 두 슬롯의 합이 타겟 방향 전체 무향음 합을 보존하도록 강제
            sum_est = est_ane.sum(dim=0, keepdim=True)
            sum_gt = ga_best.sum(dim=0, keepdim=True)
            l_consist = sa_sdr_loss_perm(sum_est, sum_gt)
            best_a = best_a + 0.15 * l_consist + 2.0 * l_leak
            total_leak_loss += l_leak.item() / B_dir

        total_audio_loss = total_audio_loss + best_a / B_dir
        total_sed_loss = total_sed_loss + best_s / B_dir

    fg_sum = batch['anechoic_all'].sum(dim=1) + batch['reverb_all'].sum(dim=1)
    l_noise = si_sdr_noise_loss(out['noise_wav'], batch['mixture'] - fg_sum)
    total_loss = total_audio_loss + total_sed_loss + 0.01 * l_noise

    return total_loss, total_audio_loss.item(), total_sed_loss.item(), total_leak_loss


@torch.no_grad()
def evaluate(model, loader, device, tag, epoch_str):
    model.eval()
    ov_snr, ov_snri, sg_snr, sg_snri, cls_correct, cls_total = [], [], [], [], 0, 0

    for batch in tqdm(loader, desc=f"Eval [{tag}]", leave=False):
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all']:
            batch[k] = batch[k].to(device)

        valid_indices = get_valid_active_indices(batch['cls_label'][0], batch['anechoic_all'][0])
        if valid_indices.numel() == 0:
            continue
        groups = group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10)
        rep_indices = [g[0] for g in groups]

        out = model({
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
                ov_snr.append(best_s)
                ov_snri.append(best_s - in_s)

                c0, c1 = batch['cls_label'][0, s0].argmax().item(), batch['cls_label'][0, s1].argmax().item()
                pred_order = [0, 1] if p0 >= p1 else [1, 0]
                cls_correct += int(est_cls[pred_order[0]].argmax().item() == c0)
                cls_correct += int(est_cls[pred_order[1]].argmax().item() == c1)
                cls_total += 2
            else:
                s0 = grp[0]
                g0 = batch['anechoic_all'][0, s0, 0]
                in_s = sisnr_single(mix_ref, g0).item()
                s_a = sisnr_single(est_ane[0, 0], g0).item()
                s_b = sisnr_single(est_ane[1, 0], g0).item()
                best_s = max(s_a, s_b)
                sg_snr.append(best_s)
                sg_snri.append(best_s - in_s)
                best_slot = 0 if s_a >= s_b else 1
                cls_correct += int(est_cls[best_slot].argmax().item() == batch['cls_label'][0, s0].argmax().item())
                cls_total += 1

    m_ov_snr = sum(ov_snr) / max(1, len(ov_snr))
    m_ov_snri = sum(ov_snri) / max(1, len(ov_snri))
    m_sg_snr = sum(sg_snr) / max(1, len(sg_snr))
    m_sg_snri = sum(sg_snri) / max(1, len(sg_snri))
    acc = 100.0 * cls_correct / max(1, cls_total)

    print(f"\n[{epoch_str} | {tag}]")
    print(f" - Overlap DoA | SI-SNR: {m_ov_snr:.2f} dB | SI-SNRi: {m_ov_snri:.2f} dB")
    print(f" - Single  DoA | SI-SNR: {m_sg_snr:.2f} dB | SI-SNRi: {m_sg_snri:.2f} dB")
    print(f" - SED Class Accuracy: {acc:.1f}%", flush=True)
    return m_ov_snri


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_ckpt", type=str, default="../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt")
    parser.add_argument("--n_train", type=int, default=10000)
    parser.add_argument("--n_val", type=int, default=2000)
    parser.add_argument("--n_test", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--unfreeze_pre_fa", type=int, default=1)
    parser.add_argument("--max_groups", type=int, default=2)
    parser.add_argument("--sanity_only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TSE_V2(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
    )
    model.load_ufa2_and_upgrade(args.init_ckpt, device)
    model.configure_trainable_params(unfreeze_pre_fa=args.unfreeze_pre_fa)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable_params)
    tag = f"v2_postsplit_tr{args.n_train}"
    print(f"=== Tag: {tag} | Train: {args.n_train} | Val: {args.n_val} | Test: {args.n_test} | Trainable Params: {n_params:,} ===", flush=True)

    if args.sanity_only:
        train_ds, collate_fn = load_asa_split("overlap_fix_train", max_samples=4)
        batch = collate_fn([train_ds[0]])
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'reverb_all', 'time_cls_label']:
            batch[k] = batch[k].to(device)
        valid_indices = get_valid_active_indices(batch['cls_label'][0], batch['anechoic_all'][0])
        groups = group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=args.max_groups)
        rep_indices = [g[0] for g in groups]
        out = model({'mixture': batch['mixture'], 'cls_label': batch['cls_label'][:, rep_indices], 'sh_label': batch['sh_label'][:, rep_indices]})
        loss, a_l, s_l, lk_l = compute_v2_loss(out, batch, groups, device)
        loss.backward()
        print(f"[Sanity Check Passed!] Forward+Backward OK | a_loss={a_l:.2f}, s_loss={s_l:.3f}, leak_loss={lk_l:.3f}")
        os._exit(0)

    train_ds, collate_fn = load_asa_split("overlap_fix_train", max_samples=args.n_train)
    val_ds, _ = load_asa_split("overlap_fix_dev", max_samples=args.n_val)
    test_ds, _ = load_asa_split("overlap_fix_test", max_samples=args.n_test)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)

    new_keys = ["slot_mask_net", "mask_strength", "post_split_mamba", "post_mamba_gate", "sed_conditioner"]
    v2_params = [p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in new_keys)]
    base_params = [p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in new_keys)]
    optimizer = torch.optim.AdamW([
        {"params": base_params, "lr": args.lr * 0.35},
        {"params": v2_params, "lr": args.lr * 1.5}
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader), eta_min=2e-5)

    ckpt_dir = f"../ckpts/tse_obj_splitter_{tag}"
    os.makedirs(ckpt_dir, exist_ok=True)
    best_snri = -999.0

    for ep in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{args.epochs} [{tag}]")
        for batch in pbar:
            for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'reverb_all', 'time_cls_label']:
                batch[k] = batch[k].to(device)

            valid_indices = get_valid_active_indices(batch['cls_label'][0], batch['anechoic_all'][0])
            if valid_indices.numel() == 0:
                continue
            groups = group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=args.max_groups)
            rep_indices = [g[0] for g in groups]

            optimizer.zero_grad(set_to_none=True)
            out = model({
                'mixture': batch['mixture'],
                'cls_label': batch['cls_label'][:, rep_indices],
                'sh_label': batch['sh_label'][:, rep_indices]
            })
            loss, a_l, s_l, lk_l = compute_v2_loss(out, batch, groups, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            optimizer.step()
            scheduler.step()

            pbar.set_postfix(a_loss=f"{a_l:.2f}", s_loss=f"{s_l:.2f}", leak=f"{lk_l:.2f}")

        val_snri = evaluate(model, val_loader, device, tag, f"VAL Epoch {ep}/{args.epochs}")
        torch.save({"state_dict": model.state_dict(), "epoch": ep, "val_snri": val_snri}, f"{ckpt_dir}/last.ckpt")
        if val_snri > best_snri:
            best_snri = val_snri
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "val_snri": val_snri}, f"{ckpt_dir}/best.ckpt")

    # 최종 Test 평가 (Best Checkpoint 로드)
    best_ckpt = torch.load(f"{ckpt_dir}/best.ckpt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    print(f"\n================ [FINAL TEST RESULT ({args.n_test} samples) | {tag}] ================")
    evaluate(model, test_loader, device, tag, "FINAL TEST")
    os._exit(0)


if __name__ == "__main__":
    main()
