import os
import glob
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

def make_plot(prefix, title_tag):
    _, gt1 = wavfile.read(glob.glob(f"{prefix}_gt1_*.wav")[0])
    _, gt2 = wavfile.read(glob.glob(f"{prefix}_gt2_*.wav")[0])
    _, raw1 = wavfile.read(f"{prefix}_est1_raw.wav")
    _, raw2 = wavfile.read(f"{prefix}_est2_raw.wav")
    _, gate1 = wavfile.read(f"{prefix}_est1_sed_gated.wav")
    _, gate2 = wavfile.read(f"{prefix}_est2_sed_gated.wav")

    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    pairs = [
        (gt1, "GT Object 1", gt2, "GT Object 2"),
        (raw1, "Pred Object 1 (Raw Audio Decoder)", raw2, "Pred Object 2 (Raw Audio Decoder)"),
        (gate1, "Pred Object 1 (+ SED Time Gating)", gate2, "Pred Object 2 (+ SED Time Gating)")
    ]
    for r, (w1, t1, w2, t2) in enumerate(pairs):
        for c, (w, t) in enumerate([(w1, t1), (w2, t2)]):
            w_f = w.astype(np.float32) / 32768.0 + 1e-7
            axes[r, c].specgram(w_f, NFFT=512, Fs=16000, noverlap=256, cmap="magma", vmin=-110, vmax=-20)
            axes[r, c].set_title(f"[{title_tag}] {t}")
            axes[r, c].set_ylabel("Freq (Hz)")
            if r == 2:
                axes[r, c].set_xlabel("Time (s)")

    plt.tight_layout()
    out_img = f"{prefix}_spec_comparison.png"
    plt.savefig(out_img, dpi=150)
    plt.close()
    print(f"[Saved Plot] {out_img}")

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

    scored = []
    for idx in range(len(test_ds)):
        # 이미 추출된 샘플(103, 50, 3) 및 무음 오류 샘플(27) 제외
        if idx in [27, 103, 50, 3]:
            continue
        batch = collate_fn([test_ds[idx]])
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'time_cls_label']:
            batch[k] = batch[k].to(device)

        valid_indices = torch.nonzero(batch['cls_label'][0].sum(dim=-1) > 0.0, as_tuple=False).squeeze(-1)
        ov_groups = [g for g in group_sources_by_doa(batch['sh_label'][0, valid_indices], valid_indices, max_groups=10) if len(g) >= 2]
        if not ov_groups:
            continue

        s0, s1 = ov_groups[0][0], ov_groups[0][1]
        c0, c1 = batch['cls_label'][0, s0].argmax().item(), batch['cls_label'][0, s1].argmax().item()
        g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
        act0 = (batch['time_cls_label'][0, s0].sum(dim=-1) > 0).sum().item()
        act1 = (batch['time_cls_label'][0, s1].sum(dim=-1) > 0).sum().item()

        # 두 정답 음원 모두 서로 다른 클래스이고, 실제 파형 표준편차(>0.005)와 활성 프레임(>=5)이 충분한 샘플만 통과
        if c0 == c1 or g0.std().item() < 0.005 or g1.std().item() < 0.005 or act0 < 5 or act1 < 5:
            continue

        out = model({'mixture': batch['mixture'], 'cls_label': batch['cls_label'][:, [s0]], 'sh_label': batch['sh_label'][:, [s0]]})
        est_ane = out['anechoic_obj'][0]
        in_snr = 0.5 * (sisnr_single(batch['mixture'][0, 0], g0) + sisnr_single(batch['mixture'][0, 0], g1)).item()
        snr_p0 = 0.5 * (sisnr_single(est_ane[0, 0], g0) + sisnr_single(est_ane[1, 0], g1)).item()
        snr_p1 = 0.5 * (sisnr_single(est_ane[1, 0], g0) + sisnr_single(est_ane[0, 0], g1)).item()
        best_snr = max(snr_p0, snr_p1)
        snri = best_snr - in_snr
        scored.append((snri, best_snr, in_snr, idx, s0, s1, c0, c1))

    scored.sort(reverse=True)
    snri, best_snr, in_snr, idx, s0, s1, c0, c1 = scored[0]

    batch = collate_fn([test_ds[idx]])
    for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all']:
        batch[k] = batch[k].to(device)

    out = model({'mixture': batch['mixture'], 'cls_label': batch['cls_label'][:, [s0]], 'sh_label': batch['sh_label'][:, [s0]]})
    est_ane = out['anechoic_obj'][0]
    est_act = torch.sigmoid(out['act_obj'][0])

    g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
    snr_p0 = 0.5 * (sisnr_single(est_ane[0, 0], g0) + sisnr_single(est_ane[1, 0], g1)).item()
    snr_p1 = 0.5 * (sisnr_single(est_ane[1, 0], g0) + sisnr_single(est_ane[0, 0], g1)).item()
    if snr_p1 > snr_p0:
        est_ane, est_act = est_ane[[1, 0]], est_act[[1, 0]]

    gate = F.interpolate(est_act.unsqueeze(1), size=64000, mode='linear', align_corners=False).squeeze(1)
    gated_e0 = (est_ane[0, 0] * (gate[0] > 0.25).float()).cpu().numpy()
    gated_e1 = (est_ane[1, 0] * (gate[1] > 0.25).float()).cpu().numpy()

    tag = f"TOP1_sample{idx}"
    prefix = f"demo_best_and_gated/{tag}"
    save_wav(f"{prefix}_mixture.wav", batch['mixture'][0, 0].cpu().numpy())
    save_wav(f"{prefix}_gt1_cls{c0}.wav", g0.cpu().numpy())
    save_wav(f"{prefix}_gt2_cls{c1}.wav", g1.cpu().numpy())
    save_wav(f"{prefix}_est1_raw.wav", est_ane[0, 0].cpu().numpy())
    save_wav(f"{prefix}_est2_raw.wav", est_ane[1, 0].cpu().numpy())
    save_wav(f"{prefix}_est1_sed_gated.wav", gated_e0)
    save_wav(f"{prefix}_est2_sed_gated.wav", gated_e1)

    print(f"\n[Replaced TOP1 -> {tag}] Class ({c0} + {c1}) | SI-SNRi: {snri:.2f} dB (Out SI-SNR: {best_snr:.2f} dB, In: {in_snr:.2f} dB)")
    make_plot(prefix, tag)

if __name__ == "__main__":
    main()
    os._exit(0)
