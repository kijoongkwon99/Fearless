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

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds, collate_fn = load_asa_split("overlap_fix_test", max_samples=50)

    model = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
    ).to(device)

    ckpt = torch.load("../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt", map_location=device, weights_only=False)
    model.load_state_dict({k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()})
    model.eval()

    os.makedirs("demo_outputs", exist_ok=True)

    saved_cnt = 0
    for idx in range(50):
        sample = test_ds[idx]
        batch = collate_fn([sample])
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'time_cls_label']:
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

        est_ane = out['anechoic_obj'][0]  # [2, 4, L]
        est_cls = out['cls_obj'][0]       # [2, 13]
        est_act = torch.sigmoid(out['act_obj'][0])  # [2, 40]

        g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
        snr_p0 = 0.5 * (sisnr_single(est_ane[0, 0], g0) + sisnr_single(est_ane[1, 0], g1)).item()
        snr_p1 = 0.5 * (sisnr_single(est_ane[1, 0], g0) + sisnr_single(est_ane[0, 0], g1)).item()

        if snr_p1 > snr_p0:
            est_ane = est_ane[[1, 0]]
            est_cls = est_cls[[1, 0]]
            est_act = est_act[[1, 0]]

        best_snr = max(snr_p0, snr_p1)
        in_snr = 0.5 * (sisnr_single(batch['mixture'][0, 0], g0) + sisnr_single(batch['mixture'][0, 0], g1)).item()

        if best_snr > 0.0:
            mix_np = batch['mixture'][0, 0].cpu().numpy()
            gt0_np, gt1_np = g0.cpu().numpy(), g1.cpu().numpy()
            e0_np, e1_np = est_ane[0, 0].cpu().numpy(), est_ane[1, 0].cpu().numpy()

            def save_wav(path, sig):
                sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.9
                wavfile.write(path, 16000, (sig * 32767).astype(np.int16))

            save_wav(f"demo_outputs/sample{idx}_mixture.wav", mix_np)
            save_wav(f"demo_outputs/sample{idx}_gt_obj1_{CLASS_NAMES[c0]}.wav", gt0_np)
            save_wav(f"demo_outputs/sample{idx}_gt_obj2_{CLASS_NAMES[c1]}.wav", gt1_np)
            save_wav(f"demo_outputs/sample{idx}_est_obj1_{CLASS_NAMES[est_cls[0].argmax().item()]}.wav", e0_np)
            save_wav(f"demo_outputs/sample{idx}_est_obj2_{CLASS_NAMES[est_cls[1].argmax().item()]}.wav", e1_np)

            fig, axes = plt.subplots(3, 2, figsize=(12, 9))
            for col, (gt_w, est_w, gt_c, pred_c, act_curve, s_id) in enumerate([
                (gt0_np, e0_np, c0, est_cls[0].argmax().item(), est_act[0].cpu().numpy(), s0),
                (gt1_np, e1_np, c1, est_cls[1].argmax().item(), est_act[1].cpu().numpy(), s1)
            ]):
                axes[0, col].specgram(gt_w, NFFT=512, Fs=16000, noverlap=256, cmap="magma")
                axes[0, col].set_title(f"GT Object {col+1}: {CLASS_NAMES[gt_c]}")
                axes[1, col].specgram(est_w, NFFT=512, Fs=16000, noverlap=256, cmap="magma")
                axes[1, col].set_title(f"Pred Object {col+1}: {CLASS_NAMES[pred_c]} (SI-SNRi: {best_snr - in_snr:.1f} dB)")
                gt_act = (batch['time_cls_label'][0, s_id].sum(dim=-1) > 0).float().cpu().numpy()
                t_axis = np.linspace(0, 4.0, 40)
                axes[2, col].step(t_axis, gt_act, label="GT Active", where="mid", linewidth=2)
                axes[2, col].plot(t_axis, act_curve, label="Pred Prob", linestyle="--", linewidth=2)
                axes[2, col].set_ylim(-0.05, 1.05)
                axes[2, col].set_title(f"Object {col+1} Onset/Offset Activation")
                axes[2, col].legend(loc="lower right")

            plt.tight_layout()
            plt.savefig(f"demo_outputs/sample{idx}_comparison.png", dpi=150)
            plt.close()
            print(f"[Saved Demo Sample #{idx}] {CLASS_NAMES[c0]} + {CLASS_NAMES[c1]} | Overlap SI-SNR: {best_snr:.2f} dB (SI-SNRi: {best_snr - in_snr:.2f} dB)")
            saved_cnt += 1
            if saved_cnt >= 3:
                break

if __name__ == "__main__":
    main()
