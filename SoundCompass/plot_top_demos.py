import glob, re, os
import scipy.io.wavfile as wavfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    print(f"Saved plot: {out_img}")

if __name__ == "__main__":
    for mix_path in sorted(glob.glob("demo_best_and_gated/*_mixture.wav")):
        prefix = mix_path.replace("_mixture.wav", "")
        tag = os.path.basename(prefix)
        make_plot(prefix, tag)
