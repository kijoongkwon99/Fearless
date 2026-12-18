import os
import torch
import numpy as np
import scipy.io.wavfile as wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.deepasa.tse_sed import TSE
from train_obj_splitter import load_asa_split, group_sources_by_doa, sisnr_single

CLASS_NAMES = [
    "Telephone", "Water_tap", "Instrument", "Knock", "Footsteps",
    "Domestic", "Laughter", "Door", "Male_speech", "Music",
    "Female_speech", "Bell", "Clapping"
]

def save_wav(path, sig):
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.9
    wavfile.write(path, 16000, (sig * 32767).astype(np.int16))

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds, collate_fn = load_asa_split("overlap_fix_test", max_samples=100)

    model = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
    ).to(device)

    ckpt = torch.load("../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt", map_location=device, weights_only=False)
    model.load_state_dict({k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()})
    model.eval()

    candidates = []
    for idx in range(len(test_ds)):
        batch = collate_fn([test_ds[idx]])
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all']:
            batch[k] = batch[k].to(device)

        valid_mask = (batch['cls_label'][0].sum(dim=-1) > 0.0)
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        groups = group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10)
        ov_groups = [g for g in groups if len(g) >= 2]
        if not ov_groups:
            continue

        grp = ov_groups[0]
        s0, s1 = grp[0], grp[1]
        c0, c1 = batch['cls_label'][0, s0].argmax().item(), batch['cls_label'][0, s1].argmax().item()
        if c0 == c1:
            continue

        out = model({
            'mixture': batch['mixture'],
            'cls_label': batch['cls_label'][:, [s0]],
            'sh_label': batch['sh_label'][:, [s0]]
        })
        est_ane = out['anechoic_obj'][0]
        g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
        in_snr = 0.5 * (sisnr_single(batch['mixture'][0, 0], g0) + sisnr_single(batch['mixture'][0, 0], g1)).item()
        snr_p0 = 0.5 * (sisnr_single(est_ane[0, 0], g0) + sisnr_single(est_ane[1, 0], g1)).item()
        snr_p1 = 0.5 * (sisnr_single(est_ane[1, 0], g0) + sisnr_single(est_ane[0, 0], g1)).item()
        best_snr = max(snr_p0, snr_p1)
        snri = best_snr - in_snr
        candidates.append((idx, best_snr, snri, abs(best_snr - (-2.37))))

    # 1. Best (SI-SNR 최고점), 2. Average (Test 평균 -2.37 dB에 가장 가까운 샘플), 3. Hard (하위 15% 부근)
    by_snr = sorted(candidates, key=lambda x: x[1], reverse=True)
    best_item = by_snr[0]
    hard_item = by_snr[int(len(by_snr) * 0.85)]
    avg_item = sorted(candidates, key=lambda x: x[3])[0]

    os.makedirs("demo_tiers", exist_ok=True)
    for tier_name, (idx, _, _, _) in [("1_BEST", best_item), ("2_AVERAGE", avg_item), ("3_HARD", hard_item)]:
        batch = collate_fn([test_ds[idx]])
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'time_cls_label']:
            batch[k] = batch[k].to(device)
        valid_indices = torch.nonzero(batch['cls_label'][0].sum(dim=-1) > 0.0, as_tuple=False).squeeze(-1)
        grp = [g for g in group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10) if len(g) >= 2][0]
        s0, s1 = grp[0], grp[1]
        c0, c1 = batch['cls_label'][0, s0].argmax().item(), batch['cls_label'][0, s1].argmax().item()

        out = model({'mixture': batch['mixture'], 'cls_label': batch['cls_label'][:, [s0]], 'sh_label': batch['sh_label'][:, [s0]]})
        est_ane, est_cls, est_act = out['anechoic_obj'][0], out['cls_obj'][0], torch.sigmoid(out['act_obj'][0])
        g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
        in_snr = 0.5 * (sisnr_single(batch['mixture'][0, 0], g0) + sisnr_single(batch['mixture'][0, 0], g1)).item()
        snr_p0 = 0.5 * (sisnr_single(est_ane[0, 0], g0) + sisnr_single(est_ane[1, 0], g1)).item()
        snr_p1 = 0.5 * (sisnr_single(est_ane[1, 0], g0) + sisnr_single(est_ane[0, 0], g1)).item()
        if snr_p1 > snr_p0:
            est_ane, est_cls, est_act = est_ane[[1, 0]], est_cls[[1, 0]], est_act[[1, 0]]
        best_snr = max(snr_p0, snr_p1)

        prefix = f"demo_tiers/{tier_name}_sample{idx}"
        save_wav(f"{prefix}_mixture.wav", batch['mixture'][0, 0].cpu().numpy())
        save_wav(f"{prefix}_gt1_{CLASS_NAMES[c0]}.wav", g0.cpu().numpy())
        save_wav(f"{prefix}_gt2_{CLASS_NAMES[c1]}.wav", g1.cpu().numpy())
        save_wav(f"{prefix}_est1_{CLASS_NAMES[est_cls[0].argmax().item()]}.wav", est_ane[0, 0].cpu().numpy())
        save_wav(f"{prefix}_est2_{CLASS_NAMES[est_cls[1].argmax().item()]}.wav", est_ane[1, 0].cpu().numpy())
        print(f"[{tier_name}] sample #{idx:02d} ({CLASS_NAMES[c0]} + {CLASS_NAMES[c1]}) | SI-SNR: {best_snr:.2f} dB | SI-SNRi: {best_snr - in_snr:.2f} dB")

if __name__ == "__main__":
    main()
