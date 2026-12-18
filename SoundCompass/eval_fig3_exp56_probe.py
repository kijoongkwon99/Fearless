import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_mentor_analyses import sim_metrics_4
from run_step0_probe import ridge_cv_r2

z0, z1 = np.load("step0_probe_part0.npz"), np.load("step0_probe_part1.npz")
D = {k: np.concatenate([z0[k], z1[k]], axis=0) for k in z0.files}

nz0, nz1 = np.load("mentor_cka_exp56_part0.npz"), np.load("mentor_cka_exp56_part1.npz")
E = {k: np.concatenate([nz0[k], nz1[k]], axis=0) for k in nz0.files}

layers = ["L0", "B1", "B2", "B3", "B4", "B5", "B6"]
ov_gid, sg_gid = D["meta__ov_gid"], D["meta__sg_gid"]
ov_log_s1, ov_irm_s1 = D["meta__ov_log_s1"], D["meta__ov_irm_s1"]
sg_log = D["meta__sg_log"]

assert len(ov_gid) == E["exp5_splitnet__mix_ov__L0"].shape[0], (
    f"Token mismatch: step0={len(ov_gid)}, exp56={E['exp5_splitnet__mix_ov__L0'].shape[0]}"
)

def get_feat(mk, ln):
    if mk in ("exp1", "exp2"):
        return D[f"{mk}__mix_ov__{ln}"]
    sub = "mix_ov" if ln in ("L0", "B1", "B2", "B3") else "mix_ov_sec"
    return E[f"{mk}__{sub}__{ln}"]

# Left panel: Single-DoA Control vs Overlapped s1 PwCCA
c_sg_pw, c_ov_pw, c_ratio = [], [], []
c_sg_log = []
for ln in layers:
    m_sg = sim_metrics_4(D[f"exp1__clean_sg__{ln}"], D[f"exp1__mix_sg__{ln}"])["PwCCA"]
    m_ov = sim_metrics_4(D[f"exp1__s1_ov__{ln}"], D[f"exp1__mix_ov__{ln}"])["PwCCA"]
    c_sg_pw.append(m_sg)
    c_ov_pw.append(m_ov)
    c_ratio.append(m_ov / (m_sg + 1e-12))
    c_sg_log.append(ridge_cv_r2(D[f"exp1__mix_sg__{ln}"], sg_log, sg_gid))

# Right panel: Linear Probe R2 across EXP 1, EXP 2, EXP 5, EXP 6 (exact 64-dim fair comparison)
models = ["exp1", "exp2", "exp5_splitnet", "exp6_final"]
log_r2 = {m: [] for m in models}
irm_r2 = {m: [] for m in models}

for ln in layers:
    for mk in models:
        X = get_feat(mk, ln)
        log_r2[mk].append(ridge_cv_r2(X, ov_log_s1, ov_gid))
        irm_r2[mk].append(ridge_cv_r2(X, ov_irm_s1, ov_gid))

print("\n" + "=" * 112)
print(f" [ANALYSIS 3] 5-FOLD CLIP-GROUPED RIDGE LINEAR PROBE R2 (Ov Tokens={len(ov_gid)}, Exact 64-Dim Fair Comparison)")
print("=" * 112)
print("| Layer | EXP1 LogMag | EXP2 LogMag | EXP5 LogMag | EXP6 LogMag || EXP1 IRM | EXP2 IRM | EXP5 IRM (Slot s1) | EXP6 IRM (Slot s1) |")
print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for i, ln in enumerate(layers):
    print(
        f"| {ln:4s} | {log_r2['exp1'][i]:.4f} | {log_r2['exp2'][i]:.4f} | {log_r2['exp5_splitnet'][i]:.4f} | {log_r2['exp6_final'][i]:.4f} "
        f"|| {irm_r2['exp1'][i]:+.4f} | {irm_r2['exp2'][i]:+.4f} | {irm_r2['exp5_splitnet'][i]:+.4f} | {irm_r2['exp6_final'][i]:+.4f} |"
    )

# Plot mentor_fig3_control_probe_v3.png (3-panel or crisp 2-panel)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0

lx = np.arange(len(layers))
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=240,
                         gridspec_kw={"width_ratios": [1.0, 1.05, 1.15], "wspace": 0.24})
fig.patch.set_facecolor("white")

# (a) Single-DoA Control vs Overlapped s1 PwCCA
axes[0].axvline(3.0, color="#0D9488", linestyle="--", lw=1.4, alpha=0.8)
axes[0].plot(lx, c_sg_pw, "o--", lw=2.0, color="#16A34A", label="Single-DoA Control PwCCA")
axes[0].plot(lx, c_ov_pw, "D-",  lw=2.1, color="#DC2626", label="Overlapped Weak s1 PwCCA")
axes[0].plot(lx, c_ratio, "s-",  lw=2.2, color="#1E3A5F", label="Relative Survival Ratio (Ov/Sg)")
axes[0].set_xticks(lx); axes[0].set_xticklabels(layers, fontsize=9.0, fontweight="bold")
axes[0].set_ylabel("PwCCA Similarity / Ratio", fontsize=9.5, fontweight="bold")
axes[0].set_title("(a) B6 Drop = Coord Transform (Not Info Loss)", fontsize=10.3, fontweight="bold", pad=10)
axes[0].legend(fontsize=7.8, loc="center left", frameon=True, facecolor="white", edgecolor="#E2E8F0")
axes[0].grid(True, linestyle=":", alpha=0.5)
axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

# (b) Weak Source Energy Preservation (s1 LogMag R2)
axes[1].axvline(3.0, color="#0D9488", linestyle="--", lw=1.4, alpha=0.8)
axes[1].plot(lx, c_sg_log, "o--", lw=1.8, color="#94A3B8", label="EXP 1: Single-DoA Ctrl")
axes[1].plot(lx, log_r2["exp1"], "D:", lw=1.9, color="#64748B", label="EXP 1 (Frozen): s1 LogMag")
axes[1].plot(lx, log_r2["exp2"], "s-", lw=2.0, color="#F97316", label="EXP 2 (Full FT): s1 LogMag")
axes[1].plot(lx, log_r2["exp5_splitnet"], "^-", lw=2.2, color="#0D9488", label="EXP 5 (SplitNet): Slot s1")
axes[1].plot(lx, log_r2["exp6_final"], "*-", lw=2.4, markersize=8, color="#2563EB", label="EXP 6 (Final): Slot s1")
axes[1].annotate(f"{log_r2['exp6_final'][-1]:.3f}", (6, log_r2["exp6_final"][-1]), textcoords="offset points", xytext=(-18, 7), fontsize=8.3, fontweight="bold", color="#1D4ED8")
axes[1].annotate(f"{log_r2['exp2'][-1]:.3f}", (6, log_r2["exp2"][-1]), textcoords="offset points", xytext=(-20, -13), fontsize=8.1, fontweight="bold", color="#C2410C")
axes[1].set_xticks(lx); axes[1].set_xticklabels(layers, fontsize=9.0, fontweight="bold")
axes[1].set_ylabel("5-Fold Ridge Probe R2 (LogMag)", fontsize=9.5, fontweight="bold")
axes[1].set_title("(b) Weak Source Energy Preservation (s1 LogMag)", fontsize=10.3, fontweight="bold", pad=10)
axes[1].legend(fontsize=7.7, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0")
axes[1].grid(True, linestyle=":", alpha=0.5)
axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

# (c) Linear Separation Boundary Decodability (s1 IRM R2) — The 64ch Bottleneck Proof!
axes[2].axvspan(3.0, 6.0, color="#F0FDFA", alpha=0.55, zorder=0)
axes[2].axvline(3.0, color="#0D9488", linestyle="--", lw=1.5, zorder=1)
axes[2].axhline(0.0, color="#475569", linestyle=":", lw=1.2, zorder=1)
axes[2].plot(lx, irm_r2["exp1"], "D:", lw=1.9, color="#94A3B8", label="EXP 1 (Frozen 64ch)")
axes[2].plot(lx, irm_r2["exp2"], "s-", lw=2.1, color="#DC2626", label="EXP 2 (Full FT 64ch)")
axes[2].plot(lx, irm_r2["exp5_splitnet"], "^-", lw=2.3, color="#0D9488", label="EXP 5 (SplitNet Slot s1)")
axes[2].plot(lx, irm_r2["exp6_final"], "*-", lw=2.5, markersize=8, color="#2563EB", label="EXP 6 (Final Slot s1)")

for mk, col, dy in [("exp2", "#DC2626", -13), ("exp5_splitnet", "#0F766E", -13), ("exp6_final", "#1D4ED8", 7)]:
    v = irm_r2[mk][-1]
    axes[2].annotate(f"{v:+.4f}", (6, v), textcoords="offset points", xytext=(-24, dy), fontsize=8.3, fontweight="bold", color=col)

axes[2].set_xticks(lx); axes[2].set_xticklabels(layers, fontsize=9.0, fontweight="bold")
axes[2].set_ylabel("5-Fold Ridge Probe R2 (s1 IRM)", fontsize=9.5, fontweight="bold")
axes[2].set_title("(c) Separation Mask Decodability (s1 IRM R2)", fontsize=10.3, fontweight="bold", pad=10)
axes[2].legend(fontsize=7.9, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0")
axes[2].grid(True, linestyle=":", alpha=0.5)
axes[2].spines["top"].set_visible(False); axes[2].spines["right"].set_visible(False)

fig.subplots_adjust(left=0.05, right=0.985, top=0.90, bottom=0.12, wspace=0.24)
plt.savefig("mentor_fig3_control_probe_v3.png", dpi=240, facecolor="white")
plt.close(fig)
print("\n[DONE] Saved mentor_fig3_control_probe_v3.png")
