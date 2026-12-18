import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_mentor_analyses import sim_metrics_4

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0

# === 1. Replot Fig 1 (Zero overlapping labels) ===
p0, p1 = json.load(open("mentor_itd_part0.json")), json.load(open("mentor_itd_part1.json"))
p0.update(json.load(open("mentor_itd_exp56_part0.json")))
p1.update(json.load(open("mentor_itd_exp56_part1.json")))

pkeys = ["oracle_sum", "soundcompass", "exp1", "exp2", "exp3", "exp4", "exp5_splitnet", "exp6_final"]
plbls = ["Oracle", "Base", "EXP 1", "EXP 2", "EXP 3", "EXP 4", "EXP 5", "EXP 6"]

itd_gcc, itd_cc = {}, {}
for k in pkeys:
    rows = np.array(p0[k]["ov"] + p1[k]["ov"], dtype=np.float64)
    itd_gcc[k] = rows[:, 4]
    itd_cc[k]  = rows[:, 5]

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), dpi=240,
                         gridspec_kw={"width_ratios": [1.15, 1.25, 1.10], "wspace": 0.24})
fig.patch.set_facecolor("white")
x = np.arange(len(pkeys))

# (a) GCC-PHAT Mean vs Median
means = [np.mean(itd_gcc[k]) for k in pkeys]
meds  = [np.median(itd_gcc[k]) for k in pkeys]
w = 0.36
b1 = axes[0].bar(x - w/2, means, width=w, label="GCC-PHAT Mean", color="#E04F3E", zorder=3)
b2 = axes[0].bar(x + w/2, meds,  width=w, label="GCC-PHAT Median", color="#3B82F6", zorder=3)
for rect, v in zip(b1, means):
    axes[0].text(rect.get_x() + rect.get_width()/2, v + 0.65, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991B1B")
axes[0].text(x[5] + w/2, meds[5] + 0.65, f"{meds[5]:.1f}",
             ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1D4ED8")
axes[0].set_xticks(x); axes[0].set_xticklabels(plbls, fontsize=8.6, fontweight="bold", rotation=25, ha="right")
axes[0].set_ylim(0, max(means) * 1.16)
axes[0].set_ylabel("GCC-PHAT ITD Error (us, ↓)", fontsize=9.6, fontweight="bold")
axes[0].set_title("(a) GCC-PHAT Mean vs Median (N=200 clips)", fontsize=10.6, fontweight="bold", pad=10)
axes[0].legend(fontsize=8.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")
axes[0].grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

# (b) Heavy-Tail Empirical CDF
cdf_specs = [
    ("soundcompass",  "Baseline (SC)",          "#64748B", "--", 2.0),
    ("exp2",          "EXP 2 (Full FT)",        "#F97316", "-",  2.0),
    ("exp3",          "EXP 3 (LoRA F+T)",       "#84CC16", "-",  1.7),
    ("exp4",          "EXP 4 (LoRA F-Only)",    "#DC2626", "-",  2.0),
    ("exp5_splitnet", "EXP 5 (SplitNet k*=3)",  "#0D9488", "-",  2.3),
    ("exp6_final",    "EXP 6 (SplitNet Final)", "#2563EB", "-",  2.5),
]
for k, nm, col, ls, lw in cdf_specs:
    vals = np.sort(np.clip(itd_gcc[k], 0.1, 1500.0))
    cdf = np.arange(1, len(vals) + 1) / len(vals)
    axes[1].plot(vals, cdf, ls, lw=lw, label=nm, color=col)
axes[1].set_xscale("log")
axes[1].set_xlabel("ITD_gccphat Error (us, log scale)", fontsize=9.6, fontweight="bold")
axes[1].set_ylabel("Empirical CDF", fontsize=9.6, fontweight="bold")
axes[1].set_title("(b) Heavy-Tail GCC-PHAT Peak-Jump CDF", fontsize=10.6, fontweight="bold", pad=10)
axes[1].legend(fontsize=8.0, loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
axes[1].grid(True, which="both", linestyle=":", alpha=0.45)
axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

# (c) Energy-Weighted CC ITD
cc_ms = [np.mean(itd_cc[k]) for k in pkeys]
c_clrs = ["#94A3B8", "#64748B", "#FCA5A5", "#F97316", "#84CC16", "#DC2626", "#0D9488", "#2563EB"]
b3 = axes[2].bar(x, cc_ms, width=0.58, color=c_clrs, zorder=3)
for rect, v in zip(b3, cc_ms):
    axes[2].text(rect.get_x() + rect.get_width()/2, v + 10, f"{v:.0f}",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0F172A")
axes[2].set_xticks(x); axes[2].set_xticklabels(plbls, fontsize=8.6, fontweight="bold", rotation=25, ha="right")
axes[2].set_ylim(0, max(cc_ms) * 1.15)
axes[2].set_ylabel("Energy-Weighted CC ITD (us, ↓)", fontsize=9.6, fontweight="bold")
axes[2].set_title("(c) Energy-Weighted CC ITD (Full-Lag)", fontsize=10.6, fontweight="bold", pad=10)
axes[2].grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
axes[2].spines["top"].set_visible(False); axes[2].spines["right"].set_visible(False)

fig.subplots_adjust(left=0.05, right=0.985, top=0.90, bottom=0.16, wspace=0.22)
plt.savefig("mentor_fig1_itd_paradox_v3.png", dpi=240, facecolor="white")
plt.close(fig)

# === 2. Replot Fig 2 (Clean (a) Pretrained k*=3 Diagnosis + (b) Drift w/ EXP 5 & 6) ===
z0, z1 = np.load("mentor_cka_part0.npz"), np.load("mentor_cka_part1.npz")
nz0, nz1 = np.load("mentor_cka_exp56_part0.npz"), np.load("mentor_cka_exp56_part1.npz")
feats = {}
for a, b in [(z0, z1), (nz0, nz1)]:
    for key in a.files:
        mk, gk, lk = key.split("__")
        feats.setdefault(mk, {}).setdefault(gk, {})[lk] = np.concatenate([a[key], b[key]], axis=0)

layers = ["L0", "B1", "B2", "B3", "B4", "B5", "B6"]
lx = np.arange(len(layers))

c_dom, c_sup, c_sec = [], [], []
drift = {k: [] for k in ["exp2", "exp3", "exp4", "exp5_avg", "exp5_s1", "exp6_avg", "exp6_s1"]}
for ln in layers:
    ref = feats["exp1"]["mix_ov"][ln]
    f_s0 = feats["exp1"]["s0_ov"][ln]
    f_s1 = feats["exp1"]["s1_ov"][ln]
    c_dom.append(sim_metrics_4(f_s0, ref)["PwCCA"])
    c_sup.append(sim_metrics_4(f_s0 + f_s1, ref)["PwCCA"])
    c_sec.append(sim_metrics_4(f_s1, ref)["PwCCA"])

    drift["exp2"].append(sim_metrics_4(ref, feats["exp2"]["mix_ov"][ln])["PwCCA"])
    drift["exp3"].append(sim_metrics_4(ref, feats["exp3"]["mix_ov"][ln])["PwCCA"])
    drift["exp4"].append(sim_metrics_4(ref, feats["exp4"]["mix_ov"][ln])["PwCCA"])
    if ln in ["L0", "B1", "B2", "B3"]:
        v5 = sim_metrics_4(ref, feats["exp5_splitnet"]["mix_ov"][ln])["PwCCA"]
        v6 = sim_metrics_4(ref, feats["exp6_final"]["mix_ov"][ln])["PwCCA"]
        drift["exp5_avg"].append(v5); drift["exp5_s1"].append(v5)
        drift["exp6_avg"].append(v6); drift["exp6_s1"].append(v6)
    else:
        drift["exp5_avg"].append(sim_metrics_4(ref, feats["exp5_splitnet"]["mix_ov_avg"][ln])["PwCCA"])
        drift["exp5_s1"].append(sim_metrics_4(ref, feats["exp5_splitnet"]["mix_ov_sec"][ln])["PwCCA"])
        drift["exp6_avg"].append(sim_metrics_4(ref, feats["exp6_final"]["mix_ov_avg"][ln])["PwCCA"])
        drift["exp6_s1"].append(sim_metrics_4(ref, feats["exp6_final"]["mix_ov_sec"][ln])["PwCCA"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1), dpi=240)
fig.patch.set_facecolor("white")

# (a) Pretrained Backbone Source Subspace Survival ONLY (Crystal-clear k*=3 proof)
ax1.axvspan(0, 3.0, color="#EFF6FF", alpha=0.50, zorder=0)
ax1.axvspan(3.0, 6.0, color="#F0FDFA", alpha=0.45, zorder=0)
ax1.axvline(3.0, color="#0D9488", linestyle="--", lw=1.6, zorder=1)
ax1.text(3.10, 0.215, "Optimal Split\nk* = 3 (Peak)", fontsize=8.8, fontweight="bold", color="#0F766E")

ax1.plot(lx, c_sup, "s--", lw=2.2, color="#16A34A", label="Linear Superposition (s0+s1)")
ax1.plot(lx, c_dom, "o-",  lw=2.3, color="#1E3A5F", label="Dominant Source (s0)")
ax1.plot(lx, c_sec, "D-",  lw=2.3, color="#DC2626", label="Secondary / Weak Source (s1)")

ax1.annotate(f"{c_sup[3]:.3f}", (3, c_sup[3]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.6, fontweight="bold", color="#15803D")
ax1.annotate(f"{c_dom[3]:.3f}", (3, c_dom[3]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.6, fontweight="bold", color="#1E3A5F")
ax1.annotate(f"{c_sec[3]:.3f}", (3, c_sec[3]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.6, fontweight="bold", color="#DC2626")

ax1.set_xticks(lx); ax1.set_xticklabels(layers, fontsize=9.5, fontweight="bold")
ax1.set_ylim(0.16, 0.49)
ax1.set_ylabel("PwCCA Similarity (Pretrained Backbone)", fontsize=9.8, fontweight="bold")
ax1.set_title("(a) Pretrained Backbone: Source Subspace Survival (Why k*=3)", fontsize=10.8, fontweight="bold", pad=10)
ax1.legend(fontsize=8.6, loc="lower center", frameon=True, facecolor="white", edgecolor="#E2E8F0")
ax1.grid(True, linestyle=":", alpha=0.5)
ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

# (b) Representation Drift Across FA Blocks (EXP 2~6)
ax2.axvspan(0, 3.0, color="#EFF6FF", alpha=0.50, zorder=0)
ax2.axvspan(3.0, 6.0, color="#FEF2F2", alpha=0.30, zorder=0)
ax2.axvline(3.0, color="#0D9488", linestyle="--", lw=1.6, zorder=1)

ax2.text(1.45, 0.936, "B1-B3 Protected (0.3x LR)\nEXP 5/6 (0.979) >> EXP 2 (0.955)",
         ha="center", fontsize=8.2, fontweight="bold", color="#1D4ED8",
         bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#BFDBFE", alpha=0.95))
ax2.text(4.65, 0.985, "B4-B6 Asymmetric Split\nSlot s1 diverges for weak source\nwhile Stream Avg stays 0.911",
         ha="center", fontsize=8.0, fontweight="bold", color="#0F766E",
         bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#99F6E4", alpha=0.95))

for mk, nm, col, ls, lw in [
    ("exp2",     "EXP 2 (Full FT)",         "#DC2626", "o-",  2.2),
    ("exp3",     "EXP 3 (LoRA F+T)",        "#16A34A", "s-",  1.8),
    ("exp4",     "EXP 4 (LoRA F-Only)",     "#F97316", "^--", 1.8),
    ("exp5_avg", "EXP 5 (SplitNet, Avg)",   "#0D9488", "D-",  2.3),
    ("exp5_s1",  "EXP 5 (SplitNet, Slot s1)","#0F766E","v:",  1.9),
    ("exp6_avg", "EXP 6 (Final, Avg)",      "#2563EB", "*-",  2.4),
    ("exp6_s1",  "EXP 6 (Final, Slot s1)",  "#7C3AED", "v:",  1.9),
]:
    ax2.plot(lx, drift[mk], ls, lw=lw, label=nm, color=col)

ax2.set_xticks(lx); ax2.set_xticklabels(layers, fontsize=9.5, fontweight="bold")
ax2.set_ylim(0.855, 1.015)
ax2.set_ylabel("PwCCA with Pretrained Backbone (EXP 1)", fontsize=9.8, fontweight="bold")
ax2.set_title("(b) Representation Drift: Pre-Split Protection & Post-Split Split", fontsize=10.8, fontweight="bold", pad=10)
ax2.legend(fontsize=7.9, loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0")
ax2.grid(True, linestyle=":", alpha=0.5)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

fig.subplots_adjust(left=0.06, right=0.985, top=0.91, bottom=0.11, wspace=0.20)
plt.savefig("mentor_fig2_block_similarity_v3.png", dpi=240, facecolor="white")
plt.close(fig)
print("[DONE] Saved mentor_fig1_itd_paradox_v3.png & mentor_fig2_block_similarity_v3.png")
