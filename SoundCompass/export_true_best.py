import os
import torch
import torch.nn.functional as F
import numpy as np
import scipy.io.wavfile as wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.deepasa.tse_sed import TSE
from train_obj_splitter import load_asa_split, group_sources_by_doa, sisnr_single

def save_wav(path, sig):
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.9
    wavfile.write(path, 16000, (sig * 32767).astype(np.int16))

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds, collate_fn = load_asa_split("overlap_fix_test", max_samples=150)

    model = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
    ).to(device)

    ckpt = torch.load("../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt", map_location=device, weights_only=False)
    model.load_state_dict({k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()})
    model.eval()

    os.makedirs("demo_best_and_gated", exist_ok=True)

    # 150개 샘플 중 실제 SI-SNRi(개선량) 기준 상위 샘플 탐색
    scored = []
    for idx in range(len(test_ds)):
        batch = collate_fn([test_ds[idx]])
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all']:
            batch[k] = batch[k].to(device)
        valid_indices = torch.nonzero(batch['cls_label'][0].sum(dim=-1) > 0.0, as_tuple=False).squeeze(-1)
        ov_groups = [g for g in group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10) if len(g) >= 2]
        if not ov_groups:
            continue
        grp = ov_groups[0]
        s0, s1 = grp[0], grp[1]
        c0, c1 = batch['cls_label'][0, s0].argmax().item(), batch['cls_label'][0, s1].argmax().item()
        if c0 == c1:
            continue

        out = model({'mixture': batch['mixture'], 'cls_label': batch['cls_label'][:, [s0]], 'sh_label': batch['sh_label'][:, [s0]]})
        est_ane = out['anechoic_obj'][0]
        g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
        in_snr = 0.5 * (sisnr_single(batch['mixture'][0, 0], g0) + sisnr_single(batch['mixture'][0, 0], g1)).item()
        snr_p0 = 0.5 * (sisnr_single(est_ane[0, 0], g0) + sisnr_single(est_ane[1, 0], g1)).item()
        snr_p1 = 0.5 * (sisnr_single(est_ane[1, 0], g0) + sisnr_single(est_ane[0, 0], g1)).item()
        best_snr = max(snr_p0, snr_p1)
        snri = best_snr - in_snr
        scored.append((snri, best_snr, idx))

    scored.sort(reverse=True)
    # 상위 3개 + 아까 본 sample3(SED 게이팅 비교용) 추출
    target_indices = [x[2] for x in scored[:3]] + [3]

    for rank, idx in enumerate(target_indices, 1):
        batch = collate_fn([test_ds[idx]])
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'time_cls_label']:
            batch[k] = batch[k].to(device)
        valid_indices = torch.nonzero(batch['cls_label'][0].sum(dim=-1) > 0.0, as_tuple=False).squeeze(-1)
        grp = [g for g in group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10) if len(g) >= 2][0]
        s0, s1 = grp[0], grp[1]
        c0, c1 = batch['cls_label'][0, s0].argmax().item(), batch['cls_label'][0, s1].argmax().item()

        out = model({'mixture': batch['mixture'], 'cls_label': batch['cls_label'][:, [s0]], 'sh_label': batch['sh_label'][:, [s0]]})
        est_ane = out['anechoic_obj'][0]
        est_cls = out['cls_obj'][0]
        est_act = torch.sigmoid(out['act_obj'][0])  # [2, 40]

        g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
        in_snr = 0.5 * (sisnr_single(batch['mixture'][0, 0], g0) + sisnr_single(batch['mixture'][0, 0], g1)).item()
        snr_p0 = 0.5 * (sisnr_single(est_ane[0, 0], g0) + sisnr_single(est_ane[1, 0], g1)).item()
        snr_p1 = 0.5 * (sisnr_single(est_ane[1, 0], g0) + sisnr_single(est_ane[0, 0], g1)).item()
        if snr_p1 > snr_p0:
            est_ane, est_cls, est_act = est_ane[[1, 0]], est_cls[[1, 0]], est_act[[1, 0]]
        best_snr = max(snr_p0, snr_p1)
        snri = best_snr - in_snr

        # SED Onset/Offset Gate (40 프레임을 64000 샘플로 보간하여 비활성 구간 누출 차단)
        gate = F.interpolate(est_act.unsqueeze(1), size=64000, mode='linear', align_corners=False).squeeze(1)
        gated_e0 = (est_ane[0, 0] * (gate[0] > 0.25).float()).cpu().numpy()
        gated_e1 = (est_ane[1, 0] * (gate[1] > 0.25).float()).cpu().numpy()

        tag = f"TOP{rank}_sample{idx}" if idx != 3 else f"GATED_sample3"
        prefix = f"demo_best_and_gated/{tag}"
        save_wav(f"{prefix}_mixture.wav", batch['mixture'][0, 0].cpu().numpy())
        save_wav(f"{prefix}_gt1_cls{c0}.wav", g0.cpu().numpy())
        save_wav(f"{prefix}_gt2_cls{c1}.wav", g1.cpu().numpy())
        save_wav(f"{prefix}_est1_raw.wav", est_ane[0, 0].cpu().numpy())
        save_wav(f"{prefix}_est2_raw.wav", est_ane[1, 0].cpu().numpy())
        save_wav(f"{prefix}_est1_sed_gated.wav", gated_e0)
        save_wav(f"{prefix}_est2_sed_gated.wav", gated_e1)

        print(f"[{tag}] Class ({c0} + {c1}) | SI-SNRi: {snri:.2f} dB (Out SI-SNR: {best_snr:.2f} dB, In: {in_snr:.2f} dB)")

if __name__ == "__main__":
    main()
