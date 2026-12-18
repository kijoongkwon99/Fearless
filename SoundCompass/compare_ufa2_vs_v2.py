import os, re
import torch
import torch.nn.functional as F
import numpy as np
import scipy.io.wavfile as wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.deepasa.tse_sed import TSE
from src.models.deepasa.tse_sed_v2 import TSE_V2
from train_v2_postsplit import load_asa_split, get_valid_active_indices, group_sources_by_doa, sisnr_single


def save_wav(path, sig):
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.9
    wavfile.write(path, 16000, (sig * 32767).astype(np.int16))


@torch.no_grad()
def export_comparison():
    v2_ckpt_path = "../ckpts/tse_obj_splitter_v2_postsplit_tr10000/best.ckpt"
    if not os.path.exists(v2_ckpt_path):
        print("[안내] best.ckpt 파일이 존재하지 않습니다.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds, collate_fn = load_asa_split("overlap_fix_test", max_samples=150)

    tse_kwargs = dict(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
    )

    # 1. 기존 full_ufa2 로드
    m_ufa2 = TSE(**tse_kwargs).to(device)
    c1 = torch.load("../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt", map_location=device, weights_only=False)
    m_ufa2.load_state_dict({k.replace("model.", ""): v for k, v in c1["state_dict"].items()})
    m_ufa2.eval()

    # 2. 신규 TSE_V2 (Epoch 4 Best) 로드
    m_v2 = TSE_V2(**tse_kwargs)
    m_v2.load_ufa2_and_upgrade(v2_ckpt_path, device)
    m_v2.eval()

    os.makedirs("demo_v2_comparison", exist_ok=True)
    target_indices = [3, 103, 143, 50]

    print("\n================ [대표 샘플 4종 (Epoch 4 Best 기준): full_ufa2 vs TSE_V2] ================")
    for idx in target_indices:
        batch = collate_fn([test_ds[idx]])
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all']:
            batch[k] = batch[k].to(device)

        valid_idx = get_valid_active_indices(batch['cls_label'][0], batch['anechoic_all'][0])
        grp = [g for g in group_sources_by_doa(batch['sh_label'][0, valid_idx], valid_idx, max_groups=10) if len(g) >= 2][0]
        s0, s1 = grp[0], grp[1]
        c0 = batch['cls_label'][0, s0].argmax().item()
        c1_cls = batch['cls_label'][0, s1].argmax().item()

        mix_wav = batch['mixture'][0, 0]
        g0, g1 = batch['anechoic_all'][0, s0, 0], batch['anechoic_all'][0, s1, 0]
        inp = {'mixture': batch['mixture'], 'cls_label': batch['cls_label'][:, [s0]], 'sh_label': batch['sh_label'][:, [s0]]}

        in_snr = 0.5 * (sisnr_single(mix_wav, g0) + sisnr_single(mix_wav, g1)).item()

        def run_and_align(m):
            out = m(inp)
            e = out['anechoic_obj'][0]
            act = torch.sigmoid(out['act_obj'][0])
            p0 = 0.5 * (sisnr_single(e[0, 0], g0) + sisnr_single(e[1, 0], g1)).item()
            p1 = 0.5 * (sisnr_single(e[1, 0], g0) + sisnr_single(e[0, 0], g1)).item()
            if p1 > p0:
                e, act = e[[1, 0]], act[[1, 0]]
            gate = F.interpolate(act.unsqueeze(1), size=64000, mode='linear', align_corners=False).squeeze(1)
            e_gated = e[:, 0] * (gate > 0.25).float()
            return max(p0, p1) - in_snr, e[:, 0], e_gated

        snri_u2, raw_u2, gate_u2 = run_and_align(m_ufa2)
        snri_v2, raw_v2, gate_v2 = run_and_align(m_v2)
        print(f"Sample {idx:3d} (cls {c0}+{c1_cls}) | full_ufa2: {snri_u2:6.2f} dB ---> TSE_V2 (Ep4): {snri_v2:6.2f} dB (차이: {snri_v2 - snri_u2:+5.2f} dB)")

        prefix = f"demo_v2_comparison/sample{idx}"
        # 1) 입력 혼합음(mixture) 및 정답(GT 1, 2) 저장
        save_wav(f"{prefix}_mixture.wav", mix_wav.cpu().numpy())
        save_wav(f"{prefix}_gt1_cls{c0}.wav", g0.cpu().numpy())
        save_wav(f"{prefix}_gt2_cls{c1_cls}.wav", g1.cpu().numpy())
        # 2) 기존 full_ufa2 결과 저장
        save_wav(f"{prefix}_ufa2_est1_gated.wav", gate_u2[0].cpu().numpy())
        save_wav(f"{prefix}_ufa2_est2_gated.wav", gate_u2[1].cpu().numpy())
        # 3) 신규 TSE_V2 (raw 및 gated) 결과 저장
        save_wav(f"{prefix}_v2_est1_raw.wav", raw_v2[0].cpu().numpy())
        save_wav(f"{prefix}_v2_est2_raw.wav", raw_v2[1].cpu().numpy())
        save_wav(f"{prefix}_v2_est1_gated.wav", gate_v2[0].cpu().numpy())
        save_wav(f"{prefix}_v2_est2_gated.wav", gate_v2[1].cpu().numpy())

        fig, axes = plt.subplots(3, 2, figsize=(12, 9))
        rng = np.random.default_rng(0)
        rows = [
            (g0.cpu().numpy(), f"GT Object 1 (cls {c0})", g1.cpu().numpy(), f"GT Object 2 (cls {c1_cls})"),
            (gate_u2[0].cpu().numpy(), f"full_ufa2 Obj 1 ({snri_u2:.2f} dB)", gate_u2[1].cpu().numpy(), f"full_ufa2 Obj 2 ({snri_u2:.2f} dB)"),
            (gate_v2[0].cpu().numpy(), f"TSE_V2 Obj 1 ({snri_v2:.2f} dB)", gate_v2[1].cpu().numpy(), f"TSE_V2 Obj 2 ({snri_v2:.2f} dB)")
        ]
        for r, (w1, t1, w2, t2) in enumerate(rows):
            for c, (w, t) in enumerate([(w1, t1), (w2, t2)]):
                # 완전 0 구간 log10 경고 방지를 위한 극미세 dither 추가
                w_safe = w + rng.normal(0, 1e-7, size=w.shape)
                axes[r, c].specgram(w_safe, NFFT=512, Fs=16000, noverlap=256, cmap="magma", vmin=-110, vmax=-20)
                axes[r, c].set_title(f"[Sample {idx}] {t}")
                axes[r, c].set_ylabel("Freq (Hz)")
                if r == 2:
                    axes[r, c].set_xlabel("Time (s)")
        plt.tight_layout()
        plt.savefig(f"{prefix}_ufa2_vs_v2.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    export_comparison()
    os._exit(0)
