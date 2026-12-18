import os
import argparse
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from natsort import natsorted
from tqdm import tqdm

from src.models.deepasa.tse_sed import TSE
from src.datamodules.dataset.tse.tse import AuditorySceneAnalysisDataset

def load_asa_split(split_name, max_samples=None):
    ds = AuditorySceneAnalysisDataset(
        asa_dir="../ASA_dataset/ASA", dataset=split_name,
        sample_rate=16000, num_speakers=10, audio_time_len=4.0,
        n_classes=13, d_model=36, alpha=18, sh_order=5, n_select=10
    )
    sorted_files = natsorted([f for f in ds.files if f.endswith(".wav")])
    ds.files = sorted_files
    ds.wav_files = sorted_files
    if max_samples is not None and max_samples < len(sorted_files):
        return Subset(ds, range(0, max_samples)), ds.collate_fn
    return ds, ds.collate_fn

def sisnr_single(est, gt, eps=1e-8):
    est = est - est.mean(dim=-1, keepdim=True)
    gt = gt - gt.mean(dim=-1, keepdim=True)
    alpha = (est * gt).sum(dim=-1, keepdim=True) / (gt.pow(2).sum(dim=-1, keepdim=True) + eps)
    target = alpha * gt
    noise = est - target
    return 10 * torch.log10((target.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps))

def sa_sdr_loss_perm(est_obj, gt_obj, eps=1e-8):
    sig_energy = gt_obj.pow(2).sum(dim=(0, 2))
    err_energy = (est_obj - gt_obj).pow(2).sum(dim=(0, 2))
    sdr_per_mic = 10.0 * torch.log10((sig_energy + eps) / (err_energy + eps))
    weighted_sdr = (1.0 * sdr_per_mic[0] + 0.1 * sdr_per_mic[1:].sum()) / 1.3
    return -weighted_sdr

def si_sdr_noise_loss(est_noise, gt_noise, eps=1e-8):
    est = est_noise - est_noise.mean(dim=-1, keepdim=True)
    gt = gt_noise - gt_noise.mean(dim=-1, keepdim=True)
    alpha = (est * gt).sum(dim=-1, keepdim=True) / (gt.pow(2).sum(dim=-1, keepdim=True) + eps)
    target = alpha * gt
    noise = est - target
    sisdr = 10.0 * torch.log10((target.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps))
    return -sisdr.mean()

def sed_losses_perm(act_logits, sed_logits, cls_logits, gt_act, gt_sed, gt_cls):
    loss_act = F.binary_cross_entropy_with_logits(act_logits, gt_act)
    loss_sed = F.mse_loss(torch.sigmoid(sed_logits), gt_sed)
    log_probs = F.log_softmax(cls_logits, dim=-1)
    loss_cls = -(gt_cls * log_probs).sum(dim=-1).mean()
    return loss_cls + loss_act + loss_sed

def group_sources_by_doa(sh_valid, valid_indices, max_groups=3):
    groups, visited = [], set()
    N = len(valid_indices)
    for i in range(N):
        if i in visited:
            continue
        grp = [valid_indices[i].item()]
        visited.add(i)
        for j in range(i + 1, N):
            if j not in visited and (sh_valid[i] - sh_valid[j]).abs().max().item() < 1e-4:
                grp.append(valid_indices[j].item())
                visited.add(j)
        groups.append(grp)

    ov_groups = [g for g in groups if len(g) >= 2]
    sg_groups = [g for g in groups if len(g) == 1]
    if len(sg_groups) > 1:
        perm = torch.randperm(len(sg_groups)).tolist()
        sg_groups = [sg_groups[p] for p in perm]
    return (ov_groups + sg_groups)[:max_groups]

def compute_pit_loss(out, batch, groups, loss_mode="full", n_obj=2, n_cls=13):
    device = batch['mixture'].device
    B_dir = len(groups)
    L = batch['mixture'].shape[-1]
    T_sed = batch['time_cls_label'].shape[-2]
    perms = list(itertools.permutations(range(n_obj)))

    total_audio_loss, total_sed_loss = 0.0, 0.0
    for d_idx, grp in enumerate(groups):
        gt_ane = torch.zeros(n_obj, 4, L, device=device)
        gt_rev = torch.zeros(n_obj, 4, L, device=device)
        gt_sed = torch.zeros(n_obj, T_sed, n_cls, device=device)
        gt_act = torch.zeros(n_obj, T_sed, device=device)
        gt_cls = torch.full((n_obj, n_cls), 1.0 / n_cls, device=device)

        for m, s_idx in enumerate(grp[:n_obj]):
            gt_ane[m] = batch['anechoic_all'][0, s_idx]
            gt_rev[m] = batch['reverb_all'][0, s_idx]
            gt_sed[m] = batch['time_cls_label'][0, s_idx]
            gt_act[m] = (gt_sed[m].sum(dim=-1) > 0.0).float()
            gt_cls[m] = batch['cls_label'][0, s_idx]

        est_ane, est_rev = out['anechoic_obj'][d_idx], out['reverb_obj'][d_idx]
        est_act, est_sed, est_cls = out['act_obj'][d_idx], out['sed_obj'][d_idx], out['cls_obj'][d_idx]

        best_perm_loss, best_a_loss, best_s_loss = None, None, None
        for p in perms:
            p_idx = list(p)
            l_audio = sa_sdr_loss_perm(est_ane, gt_ane[p_idx]) + sa_sdr_loss_perm(est_rev, gt_rev[p_idx])
            l_sed = sed_losses_perm(est_act, est_sed, est_cls, gt_act[p_idx], gt_sed[p_idx], gt_cls[p_idx])
            cand_loss = l_audio if loss_mode == "audio_only" else (l_audio + l_sed)
            if best_perm_loss is None or cand_loss < best_perm_loss:
                best_perm_loss, best_a_loss, best_s_loss = cand_loss, l_audio, l_sed

        total_audio_loss = total_audio_loss + best_a_loss / B_dir
        total_sed_loss = total_sed_loss + best_s_loss / B_dir

    total_loss = total_audio_loss + (total_sed_loss if loss_mode in ["audio_sed", "full"] else 0.0)
    if loss_mode == "full" and out['noise_wav'] is not None:
        fg_sum = batch['anechoic_all'].sum(dim=1) + batch['reverb_all'].sum(dim=1)
        l_noise = si_sdr_noise_loss(out['noise_wav'], batch['mixture'] - fg_sum)
        total_loss = total_loss + 0.01 * l_noise

    return total_loss, total_audio_loss.item(), total_sed_loss.item()

@torch.no_grad()
def evaluate_split(model, loader, device, desc="Eval"):
    model.eval()
    ov_snrs, ov_snris, sg_snrs, sg_snris, sed_accs = [], [], [], [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'time_cls_label']:
            batch[k] = batch[k].to(device)
        mix_ref = batch['mixture'][0, 0]
        valid_mask = (batch['cls_label'][0].sum(dim=-1) > 0.0)
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        groups = group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10)
        rep_indices = [g[0] for g in groups]
        out = model({k: batch[k][:, rep_indices] if k != 'mixture' else batch[k] for k in ['mixture', 'cls_label', 'sh_label']})

        for d_idx, grp in enumerate(groups):
            est_ane, est_cls = out['anechoic_obj'][d_idx], out['cls_obj'][d_idx]
            if len(grp) >= 2:
                s0, s1 = grp[0], grp[1]
                g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
                c0, c1 = batch['cls_label'][0, s0].argmax().item(), batch['cls_label'][0, s1].argmax().item()
                in_snr = 0.5 * (sisnr_single(mix_ref, g0) + sisnr_single(mix_ref, g1)).item()
                snr_p0 = 0.5 * (sisnr_single(est_ane[0, 0], g0) + sisnr_single(est_ane[1, 0], g1)).item()
                snr_p1 = 0.5 * (sisnr_single(est_ane[1, 0], g0) + sisnr_single(est_ane[0, 0], g1)).item()
                best_snr = max(snr_p0, snr_p1)
                ov_snrs.append(best_snr)
                ov_snris.append(best_snr - in_snr)
                if snr_p0 >= snr_p1:
                    sed_accs.append(0.5 * (float(est_cls[0].argmax().item() == c0) + float(est_cls[1].argmax().item() == c1)))
                else:
                    sed_accs.append(0.5 * (float(est_cls[1].argmax().item() == c0) + float(est_cls[0].argmax().item() == c1)))
            else:
                s0 = grp[0]
                g0, c0 = batch['anechoic_all'][0, s0, 0], batch['cls_label'][0, s0].argmax().item()
                in_snr = sisnr_single(mix_ref, g0).item()
                best_j = est_ane[:, 0].pow(2).sum(dim=-1).argmax().item()
                out_snr = sisnr_single(est_ane[best_j, 0], g0).item()
                sg_snrs.append(out_snr)
                sg_snris.append(out_snr - in_snr)
                sed_accs.append(float(est_cls[best_j].argmax().item() == c0))

    model.train()
    avg = lambda lst: sum(lst) / len(lst) if lst else 0.0
    return avg(ov_snrs), avg(ov_snris), avg(sg_snrs), avg(sg_snris), avg(sed_accs) * 100.0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss_mode", type=str, default="full", choices=["audio_only", "audio_sed", "full"])
    parser.add_argument("--unfreeze_fa", type=int, default=0)
    parser.add_argument("--n_train", type=int, default=10000)
    parser.add_argument("--n_val", type=int, default=2000)
    parser.add_argument("--n_test", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max_groups", type=int, default=3)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--init_ckpt", type=str, default="../ckpts/tse_sphe_harm_sed/last.ckpt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, collate_fn = load_asa_split("overlap_fix_train", args.n_train)
    val_ds, _ = load_asa_split("overlap_fix_dev", args.n_val)
    test_ds, _ = load_asa_split("overlap_fix_test", args.n_test)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)

    model = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
    ).to(device)

    print(f"Loading weights from: {args.init_ckpt}")
    ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    sd = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    model.load_state_dict(sd, strict=False)

    unfreeze_keys = ["object_splitter", "ane_conv", "rev_conv", "noise_conv", "onoff_decoder"]
    for idx in range(6 - args.unfreeze_fa, 6):
        unfreeze_keys.append(f"blocks.{idx}.")

    trainable_params = []
    for name, param in model.named_parameters():
        if any(k in name for k in unfreeze_keys) and "atst" not in name:
            param.requires_grad = True
            trainable_params.append(param)
        else:
            param.requires_grad = False

    tag = f"{args.loss_mode}_ufa{args.unfreeze_fa}_tr{len(train_ds)}"
    save_dir = f"../ckpts/tse_obj_splitter_{tag}"
    os.makedirs(save_dir, exist_ok=True)
    print(f"=== Tag: {tag} | Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)} | Params: {sum(p.numel() for p in trainable_params):,} ===")

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    accum_steps = 4
    best_ov_snr = -999.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [{tag}]")
        for step, batch in enumerate(pbar, 1):
            for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'reverb_all', 'time_cls_label']:
                batch[k] = batch[k].to(device, non_blocking=True)
            valid_mask = (batch['cls_label'][0].sum(dim=-1) > 0.0)
            valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            groups = group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=args.max_groups)
            rep_indices = [g[0] for g in groups]
            out = model({k: batch[k][:, rep_indices] if k != 'mixture' else batch[k] for k in ['mixture', 'cls_label', 'sh_label']})

            loss, a_l, s_l = compute_pit_loss(out, batch, groups, loss_mode=args.loss_mode, n_obj=2, n_cls=13)
            (loss / accum_steps).backward()

            if step % accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
                optimizer.step()
                optimizer.zero_grad()
            pbar.set_postfix(a_loss=f"{a_l:.2f}", s_loss=f"{s_l:.2f}")

        torch.cuda.empty_cache()
        ov_snr, ov_snri, sg_snr, sg_snri, cls_acc = evaluate_split(model, val_loader, device, desc="Validating")
        torch.cuda.empty_cache()
        print(f"\n[VAL Epoch {epoch}/{args.epochs} | {tag}]")
        print(f" - Overlap DoA | SI-SNR: {ov_snr:.2f} dB | SI-SNRi: {ov_snri:.2f} dB")
        print(f" - Single  DoA | SI-SNR: {sg_snr:.2f} dB | SI-SNRi: {sg_snri:.2f} dB")
        print(f" - SED Class Accuracy: {cls_acc:.1f}%\n")

        ckpt_dict = {"state_dict": {"model." + k: v for k, v in model.state_dict().items()}}
        torch.save(ckpt_dict, f"{save_dir}/last.ckpt")
        if ov_snr > best_ov_snr:
            best_ov_snr = ov_snr
            torch.save(ckpt_dict, f"{save_dir}/best.ckpt")

    best_ckpt = torch.load(f"{save_dir}/best.ckpt", map_location=device, weights_only=False)
    model.load_state_dict({k.replace("model.", ""): v for k, v in best_ckpt["state_dict"].items()})
    t_ov_snr, t_ov_snri, t_sg_snr, t_sg_snri, t_cls_acc = evaluate_split(model, test_loader, device, desc="Testing")
    print(f"\n================ [FINAL TEST RESULT ({ len(test_ds) } samples) | {tag}] ================")
    print(f" - Overlap DoA | SI-SNR: {t_ov_snr:.2f} dB | SI-SNRi: {t_ov_snri:.2f} dB")
    print(f" - Single  DoA | SI-SNR: {t_sg_snr:.2f} dB | SI-SNRi: {t_sg_snri:.2f} dB")
    print(f" - SED Class Accuracy: {t_cls_acc:.1f}%")
    print("========================================================================\n")

if __name__ == "__main__":
    main()
    os._exit(0)
