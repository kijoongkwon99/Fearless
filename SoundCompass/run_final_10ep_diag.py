import os, sys, gc, json, math, argparse, torch
import numpy as np
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import get_valid_indices_safe
from run_final_ablation_10ep_ddp import build_ablation_model

MIC_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
LAYERS = ["L0", "B1", "B2", "B3", "B4", "B5", "B6"]

MODEL_SPECS = [
    ("pretrained_base",   "Pretrained (Frozen 64ch)", None,                                                         "#64748B", "--", "o"),
    ("exp2_fullft_10ep",  "(1) EXP 2 (Full FT)",      "../ckpts/tse_final_exp2_fullft_10ep_tr10000/best.ckpt",      "#DC2626", "-",  "s"),
    ("exp5_nocsi_10ep",   "(2) EXP 5 w/o CSI",        "../ckpts/tse_final_exp5_nocsi_10ep_tr10000/best.ckpt",       "#D97706", "-",  "^"),
    ("exp5_full_10ep",    "(3) EXP 5 Full (+CSI)",    "../ckpts/tse_final_exp5_full_10ep_tr10000/best.ckpt",        "#0D9488", "-",  "D"),
    ("exp5_sedgate_10ep", "(4) EXP 5 + SED-Gated",    "../ckpts/tse_final_exp5_sedgate_10ep_tr10000/best.ckpt",     "#2563EB", "-",  "*"),
]


def load_model_for_diag(key: str, ckpt_path, dev: torch.device):
    build_key = "exp2_fullft_10ep" if key == "pretrained_base" else key
    m, _, _ = build_ablation_model(build_key, dev)
    if ckpt_path is not None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        m.load_state_dict(sd, strict=True)
        print(f"[LOADED] {key} (ep={ck.get('epoch', '?')}, val_ov={ck.get('val_ov', 'N/A')}) from {ckpt_path}", flush=True)
    else:
        print(f"[LOADED] {key} (INIT_CKPT_UFA0 pretrained reference)", flush=True)
    m.eval()
    return m


def get_fa_blocks(m):
    if hasattr(m, "base") and hasattr(m.base, "object_splitter") and hasattr(m.base.object_splitter, "blocks"):
        return m.base.object_splitter.blocks, True
    if hasattr(m, "blocks"):
        return m.blocks, False
    raise RuntimeError("Could not locate 6 FA blocks in model.")


def _to_4d_nctf(x):
    if isinstance(x, (tuple, list)):
        x = x[0]
    if x.dim() == 5:
        x = x.reshape(-1, x.shape[2], x.shape[3], x.shape[4])
    if x.shape[2] == 321 and x.shape[3] != 321:
        x = x.permute(0, 1, 3, 2).contiguous()
    return x


def sisnr_4ch_scalar(est: torch.Tensor, gt: torch.Tensor, eps: float = 1e-8) -> float:
    e = est - est.mean(dim=-1, keepdim=True)
    g = gt - gt.mean(dim=-1, keepdim=True)
    dot = (e * g).sum()
    ge = g.pow(2).sum() + eps
    proj = (dot / ge) * g
    noise = e - proj
    return float((10.0 * torch.log10((proj.pow(2).sum() + eps) / (noise.pow(2).sum() + eps))).item())


def compute_itd_errors_us(est_4ch: torch.Tensor, gt_4ch: torch.Tensor,
                          fs: float = 16000.0, max_lag_phat: int = 32, max_lag_cc: int = 800):
    L = est_4ch.shape[-1]
    n_fft = 1 << (2 * L - 1).bit_length()
    E = torch.fft.rfft(est_4ch.float(), n=n_fft, dim=-1)
    G = torch.fft.rfft(gt_4ch.float(), n=n_fft, dim=-1)

    phat_errs, cc_errs = [], []
    us_per_sample = 1e6 / fs
    for p, q in MIC_PAIRS:
        Re = E[p] * torch.conj(E[q])
        Rg = G[p] * torch.conj(G[q])

        # 1) GCC-PHAT within physical lag window (±2 ms)
        ce_p = torch.fft.irfft(Re / (Re.abs() + 1e-8), n=n_fft)
        cg_p = torch.fft.irfft(Rg / (Rg.abs() + 1e-8), n=n_fft)
        we_p = torch.cat([ce_p[-max_lag_phat:], ce_p[:max_lag_phat + 1]])
        wg_p = torch.cat([cg_p[-max_lag_phat:], cg_p[:max_lag_phat + 1]])
        lag_e_p = int(torch.argmax(we_p).item()) - max_lag_phat
        lag_g_p = int(torch.argmax(wg_p).item()) - max_lag_phat
        phat_errs.append(abs(lag_e_p - lag_g_p) * us_per_sample)

        # 2) Energy-Weighted Full-Lag CC (±50 ms, no PHAT whitening)
        ce_c = torch.fft.irfft(Re, n=n_fft)
        cg_c = torch.fft.irfft(Rg, n=n_fft)
        we_c = torch.cat([ce_c[-max_lag_cc:], ce_c[:max_lag_cc + 1]])
        wg_c = torch.cat([cg_c[-max_lag_cc:], cg_c[:max_lag_cc + 1]])
        lag_e_c = int(torch.argmax(we_c).item()) - max_lag_cc
        lag_g_c = int(torch.argmax(wg_c).item()) - max_lag_cc
        cc_errs.append(abs(lag_e_c - lag_g_c) * us_per_sample)

    return float(np.mean(phat_errs)), float(np.mean(cc_errs))


def pwcca_similarity(X_ref: np.ndarray, Y_cmp: np.ndarray, reg: float = 1e-4) -> float:
    """Projection-Weighted CCA (Morcos et al., NeurIPS 2018), weighted by X_ref."""
    Xc = X_ref.astype(np.float64)
    Yc = Y_cmp.astype(np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)
    N, D = Xc.shape

    Cxx = (Xc.T @ Xc) / N + reg * np.eye(D)
    Cyy = (Yc.T @ Yc) / N + reg * np.eye(D)
    Cxy = (Xc.T @ Yc) / N

    ex, vx = np.linalg.eigh(Cxx)
    ey, vy = np.linalg.eigh(Cyy)
    inv_sq_x = vx @ np.diag(1.0 / np.sqrt(np.maximum(ex, 1e-8))) @ vx.T
    inv_sq_y = vy @ np.diag(1.0 / np.sqrt(np.maximum(ey, 1e-8))) @ vy.T

    M = inv_sq_x @ Cxy @ inv_sq_y
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    s = np.clip(s, 0.0, 1.0)

    H = Xc @ (inv_sq_x @ U)
    H = H / (np.linalg.norm(H, axis=0, keepdims=True) + 1e-12)
    alpha = np.abs(H.T @ Xc).sum(axis=1)
    alpha = alpha / (alpha.sum() + 1e-12)
    return float(np.sum(alpha * s))


def ridge_5fold_r2(X: np.ndarray, y: np.ndarray, clip_ids: np.ndarray, alpha: float = 10.0) -> float:
    """5-Fold Clip-Grouped Ridge Linear Probe R^2."""
    X = X.astype(np.float64)
    y = y.astype(np.float64)
    uniq = sorted(set(int(c) for c in clip_ids))
    n_folds = min(5, max(2, len(uniq)))
    fold_map = {cid: (i % n_folds) for i, cid in enumerate(uniq)}
    folds = np.array([fold_map[int(c)] for c in clip_ids])

    preds = np.zeros_like(y)
    D = X.shape[1]
    eye_d = np.eye(D, dtype=np.float64)
    for k in range(n_folds):
        va_m = (folds == k)
        tr_m = ~va_m
        mu = X[tr_m].mean(axis=0, keepdims=True)
        sd = X[tr_m].std(axis=0, keepdims=True) + 1e-6
        Xtr = (X[tr_m] - mu) / sd
        Xva = (X[va_m] - mu) / sd
        y_mu = y[tr_m].mean()
        w = np.linalg.solve(Xtr.T @ Xtr + alpha * eye_d, Xtr.T @ (y[tr_m] - y_mu))
        preds[va_m] = Xva @ w + y_mu

    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def build_clip_metadata(te_ds, n_clips: int):
    """Collect deterministic overlap clip list with energy-ordered (s0=dominant, s1=weak)."""
    meta = []
    for idx in range(min(n_clips, len(te_ds))):
        item = te_ds[idx]
        cls_b = item["cls_label"]
        tot_b = item["anechoic_all"] + item["reverb_all"]
        valid = (cls_b.sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if v_idx.numel() == 0:
            continue
        grps = group_sources_by_doa(item["sh_label"][v_idx], v_idx, max_groups=10)
        ov_list = []
        for d_i, grp in enumerate(grps):
            if len(grp) >= 2:
                s_a, s_b = int(grp[0]), int(grp[1])
                e_a = float(tot_b[s_a].pow(2).sum().item())
                e_b = float(tot_b[s_b].pow(2).sum().item())
                if e_b > e_a:
                    s_a, s_b = s_b, s_a
                ov_list.append((d_i, s_a, s_b))
        if ov_list:
            meta.append((idx, [int(g[0]) for g in grps], ov_list))
    return meta


def extract_probe_targets(te_ds, clip_meta, n_t: int = 12, n_f: int = 12):
    """Precompute identical TF-grid targets (s1 LogMag & s1 IRM) and clip IDs."""
    win = torch.hann_window(640)
    logmag_list, irm_list, cid_list = [], [], []
    for idx, _, ov_list in clip_meta:
        item = te_ds[idx]
        tot_b = item["anechoic_all"] + item["reverb_all"]  # [S, 4, L]
        for _, s0, s1 in ov_list:
            st0 = torch.stft(tot_b[s0], n_fft=640, hop_length=320, win_length=640, window=win, return_complex=True)
            st1 = torch.stft(tot_b[s1], n_fft=640, hop_length=320, win_length=640, window=win, return_complex=True)
            m0 = st0.abs().pow(2).mean(dim=0).sqrt().T  # [T, F]
            m1 = st1.abs().pow(2).mean(dim=0).sqrt().T  # [T, F]
            T, F_dim = m0.shape
            t_idx = torch.linspace(4, T - 5, steps=n_t).long()
            f_idx = torch.linspace(4, F_dim - 5, steps=n_f).long()
            m0_g = m0[t_idx][:, f_idx].reshape(-1).numpy()
            m1_g = m1[t_idx][:, f_idx].reshape(-1).numpy()
            logmag_list.append(np.log(m1_g + 1e-5))
            irm_list.append(m1_g / (m0_g + m1_g + 1e-8))
            cid_list.append(np.full(n_t * n_f, idx, dtype=np.int32))
    return (
        np.concatenate(logmag_list, axis=0),
        np.concatenate(irm_list, axis=0),
        np.concatenate(cid_list, axis=0),
    )


def run_model_diagnostics(key: str, ckpt_path, te_ds, cka_meta, itd_meta, dev: torch.device, n_t: int = 12, n_f: int = 12):
    m = load_model_for_diag(key, ckpt_path, dev)
    blocks, is_splitnet = get_fa_blocks(m)

    # Register hooks on 6 FA blocks
    captured = {}
    handles = []
    def pre_hook(_mod, inp):
        captured["L0"] = _to_4d_nctf(inp[0]).detach()
    handles.append(blocks[0].register_forward_pre_hook(pre_hook))
    for i in range(6):
        lname = f"B{i+1}"
        def _make_post(nm):
            def post_hook(_mod, _inp, out):
                captured[nm] = _to_4d_nctf(out).detach()
            return post_hook
        handles.append(blocks[i].register_forward_hook(_make_post(lname)))

    cka_idx_set = {x[0] for x in cka_meta}
    feats_avg = {l: [] for l in LAYERS}
    feats_s1 = {l: [] for l in LAYERS}
    itd_phat_list, itd_cc_list = [], []

    with torch.inference_mode():
        for st, (idx, rep, ov_list) in enumerate(tqdm(itd_meta, desc=f"Diag [{key}]")):
            item = te_ds[idx]
            b = {k: item[k].unsqueeze(0).to(dev) for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]}
            captured.clear()
            out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
            n_dirs = len(rep)
            est_ane_all = out["anechoic_obj"][0] if out["anechoic_obj"].dim() == 5 else out["anechoic_obj"]
            est_rev_all = out["reverb_obj"][0] if out["reverb_obj"].dim() == 5 else out["reverb_obj"]

            for d_i, s0, s1 in ov_list:
                est_tot = est_ane_all[d_i] + est_rev_all[d_i]  # [2, 4, L]
                gt0 = b["anechoic_all"][0, s0] + b["reverb_all"][0, s0]
                gt1 = b["anechoic_all"][0, s1] + b["reverb_all"][0, s1]

                # 2-slot PIT matching by SI-SNR
                sc01 = sisnr_4ch_scalar(est_tot[0], gt0) + sisnr_4ch_scalar(est_tot[1], gt1)
                sc10 = sisnr_4ch_scalar(est_tot[1], gt0) + sisnr_4ch_scalar(est_tot[0], gt1)
                slot_s0, slot_s1 = (0, 1) if sc01 >= sc10 else (1, 0)

                # ITD decomposition for both matched sources
                for e_w, g_w in [(est_tot[slot_s0], gt0), (est_tot[slot_s1], gt1)]:
                    ep, ec = compute_itd_errors_us(e_w, g_w)
                    if not (math.isnan(ep) or math.isnan(ec)):
                        itd_phat_list.append(ep)
                        itd_cc_list.append(ec)

                # Feature extraction on cka_meta subset (N=120 clips)
                if idx in cka_idx_set:
                    for lname in LAYERS:
                        t = captured[lname]  # [N_stream, C, T, F]
                        N_s, C, T, F_dim = t.shape
                        t_idx = torch.linspace(4, T - 5, steps=n_t, device=t.device).long()
                        f_idx = torch.linspace(4, F_dim - 5, steps=n_f, device=t.device).long()
                        if N_s == 2 * n_dirs:
                            t2 = t.reshape(n_dirs, 2, C, T, F_dim)
                            f_avg = 0.5 * (t2[d_i, 0] + t2[d_i, 1])
                            f_w = t2[d_i, slot_s1]
                        else:
                            f_avg = t[d_i]
                            f_w = t[d_i]
                        g_avg = f_avg[:, t_idx][:, :, f_idx].reshape(C, -1).T.float().cpu().numpy()
                        g_w = f_w[:, t_idx][:, :, f_idx].reshape(C, -1).T.float().cpu().numpy()
                        feats_avg[lname].append(g_avg)
                        feats_s1[lname].append(g_w)

            if (st + 1) % 30 == 0:
                torch.cuda.empty_cache()

    for h in handles:
        h.remove()
    del m
    gc.collect()
    torch.cuda.empty_cache()

    feats_avg_cat = {l: np.concatenate(feats_avg[l], axis=0) for l in LAYERS}
    feats_s1_cat = {l: np.concatenate(feats_s1[l], axis=0) for l in LAYERS}
    return feats_avg_cat, feats_s1_cat, np.array(itd_phat_list), np.array(itd_cc_list), is_splitnet


def plot_figures(results, out_dir: str):
    plt.rcParams["font.family"] = "DejaVu Sans"
    x = np.arange(len(LAYERS))

    # ==========================================================================
    # Figure 1: (a) Representation Drift | (b) s1 LogMag R^2 | (c) s1 IRM R^2
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Representation Drift (PwCCA vs Pretrained)
    ax = axes[0]
    for key, label, _, color, ls, mk in MODEL_SPECS:
        if key == "pretrained_base" or key not in results:
            continue
        r = results[key]
        ax.plot(x, [r["drift_avg"][l] for l in LAYERS], color=color, linestyle="-", marker=mk, lw=2.1, ms=5.5, label=f"{label} (Avg)")
        if r["is_splitnet"]:
            ax.plot(x, [r["drift_s1"][l] for l in LAYERS], color=color, linestyle=":", marker="v", lw=1.7, ms=4.8, alpha=0.85, label=f"{label} (Slot s1)")
    ax.axvline(3, color="#0D9488", linestyle="--", lw=1.3, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(LAYERS, fontweight="bold")
    ax.set_ylabel("PwCCA with Pretrained Backbone", fontweight="bold")
    ax.set_title("(a) Representation Drift (B1–B3 Protection & B4–B6 Split)", fontweight="bold", fontsize=10.3)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.4, loc="lower left", framealpha=0.92)

    # (b) Weak Source Energy Preservation (s1 LogMag R^2)
    ax = axes[1]
    for key, label, _, color, ls, mk in MODEL_SPECS:
        if key not in results:
            continue
        r = results[key]
        ax.plot(x, [r["probe_logmag"][l] for l in LAYERS], color=color, linestyle=ls, marker=mk, lw=2.1, ms=5.5, label=label)
    ax.axvline(3, color="#0D9488", linestyle="--", lw=1.3, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(LAYERS, fontweight="bold")
    ax.set_ylabel("5-Fold Ridge Probe R² (s1 LogMag)", fontweight="bold")
    ax.set_title("(b) Weak Source Energy Preservation (s1 LogMag)", fontweight="bold", fontsize=10.3)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

    # (c) Separation Mask Decodability (s1 IRM R^2)
    ax = axes[2]
    for key, label, _, color, ls, mk in MODEL_SPECS:
        if key not in results:
            continue
        r = results[key]
        ax.plot(x, [r["probe_irm"][l] for l in LAYERS], color=color, linestyle=ls, marker=mk, lw=2.1, ms=5.5, label=label)
    ax.axvline(3, color="#0D9488", linestyle="--", lw=1.3, alpha=0.8)
    ax.axhline(0.0, color="#475569", linestyle=":", lw=1.1)
    ax.axvspan(3, 6, color="#CCFBF1", alpha=0.22)
    ax.set_xticks(x); ax.set_xticklabels(LAYERS, fontweight="bold")
    ax.set_ylabel("5-Fold Ridge Probe R² (s1 IRM)", fontweight="bold")
    ax.set_title("(c) Separation Mask Decodability (s1 IRM)", fontweight="bold", fontsize=10.3)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

    plt.tight_layout()
    p1 = os.path.join(out_dir, "diag_10ep_fig1_drift_probe.png")
    plt.savefig(p1, dpi=300, facecolor="white")
    plt.close(fig)

    # ==========================================================================
    # Figure 2: (a) GCC-PHAT Mean/Median | (b) Heavy-Tail CDF | (c) Full-Lag CC ITD
    # ==========================================================================
    active_specs = [s for s in MODEL_SPECS if s[0] in results]
    short_names = [s[1].replace(" (Frozen 64ch)", "").replace(" (Full FT)", "\nFull FT").replace(" w/o CSI", "\nw/o CSI").replace(" Full (+CSI)", "\nFull").replace(" + SED-Gated", "\n+SED-Gate") for s in active_specs]
    colors = [s[3] for s in active_specs]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) GCC-PHAT Mean vs Median
    ax = axes[0]
    bx = np.arange(len(active_specs))
    means = [results[s[0]]["itd_phat_mean"] for s in active_specs]
    meds = [results[s[0]]["itd_phat_median"] for s in active_specs]
    b1 = ax.bar(bx - 0.18, means, width=0.35, color="#DC2626", alpha=0.88, label="GCC-PHAT Mean")
    b2 = ax.bar(bx + 0.18, meds, width=0.35, color="#2563EB", alpha=0.88, label="GCC-PHAT Median")
    for bar, val in zip(b1, means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991B1B")
    for bar, val in zip(b2, meds):
        if val > 0.1:
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E40AF")
    ax.set_xticks(bx); ax.set_xticklabels(short_names, fontsize=8.2, fontweight="bold")
    ax.set_ylabel("GCC-PHAT ITD Error (us, ↓)", fontweight="bold")
    ax.set_title("(a) GCC-PHAT Mean vs Median (Overlap)", fontweight="bold", fontsize=10.3)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2)

    # (b) Heavy-Tail GCC-PHAT Empirical CDF
    ax = axes[1]
    for key, label, _, color, ls, _ in active_specs:
        arr = np.sort(np.maximum(results[key]["itd_phat_raw"], 0.1))
        cdf = np.arange(1, len(arr) + 1) / len(arr)
        ax.step(arr, cdf, where="post", color=color, linestyle=ls, lw=2.0, label=f"{label} (>50us: {results[key]['itd_tail50_pct']:.1f}%)")
    ax.set_xscale("log")
    ax.set_xlabel("ITD_gccphat Error (us, log scale)", fontweight="bold")
    ax.set_ylabel("Empirical CDF", fontweight="bold")
    ax.set_title("(b) Heavy-Tail GCC-PHAT Peak-Jump CDF", fontweight="bold", fontsize=10.3)
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(fontsize=7.3, loc="lower right", framealpha=0.92)

    # (c) Energy-Weighted Full-Lag CC ITD
    ax = axes[2]
    ccs = [results[s[0]]["itd_cc_mean"] for s in active_specs]
    bars = ax.bar(bx, ccs, width=0.55, color=colors, alpha=0.88)
    for bar, val in zip(bars, ccs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 6, f"{val:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.set_xticks(bx); ax.set_xticklabels(short_names, fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Energy-Weighted CC ITD (us, ↓)", fontweight="bold")
    ax.set_title("(c) Energy-Weighted CC ITD (Full-Lag)", fontweight="bold", fontsize=10.3)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    p2 = os.path.join(out_dir, "diag_10ep_fig2_itd_decomp.png")
    plt.savefig(p2, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[SAVED FIGURES]\n  - {p1}\n  - {p2}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_cka", type=int, default=120)
    ap.add_argument("--n_itd", type=int, default=200)
    ap.add_argument("--out_dir", type=str, default="diag_final_10ep")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_cka, args.n_itd = 8, 10
        args.out_dir = "/tmp/smoke_diag_final_10ep"

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    itd_meta = build_clip_metadata(te_ds, args.n_itd)
    cka_meta = [m for m in itd_meta if m[0] < args.n_cka]
    print(f"=== [10-Epoch Final Diagnostics] CKA/Probe clips={len(cka_meta)} (from first {args.n_cka}) | ITD clips={len(itd_meta)} ===", flush=True)

    y_logmag, y_irm, clip_ids = extract_probe_targets(te_ds, cka_meta)

    results = {}
    ref_feats_avg = None

    for key, label, ckpt_path, _, _, _ in MODEL_SPECS:
        if ckpt_path is not None and not os.path.exists(ckpt_path):
            print(f"[SKIP] {key}: checkpoint missing ({ckpt_path})", flush=True)
            continue
        f_avg, f_s1, itd_p, itd_c, is_split = run_model_diagnostics(key, ckpt_path, te_ds, cka_meta, itd_meta, dev)
        if key == "pretrained_base":
            ref_feats_avg = f_avg

        drift_avg = {l: (1.0 if key == "pretrained_base" else pwcca_similarity(ref_feats_avg[l], f_avg[l])) for l in LAYERS}
        drift_s1 = {l: (1.0 if key == "pretrained_base" else pwcca_similarity(ref_feats_avg[l], f_s1[l])) for l in LAYERS}
        probe_logmag = {l: ridge_5fold_r2(f_s1[l], y_logmag, clip_ids) for l in LAYERS}
        probe_irm = {l: ridge_5fold_r2(f_s1[l], y_irm, clip_ids) for l in LAYERS}

        results[key] = {
            "label": label,
            "is_splitnet": is_split,
            "drift_avg": drift_avg,
            "drift_s1": drift_s1,
            "probe_logmag": probe_logmag,
            "probe_irm": probe_irm,
            "itd_phat_mean": float(np.mean(itd_p)),
            "itd_phat_median": float(np.median(itd_p)),
            "itd_tail50_pct": float(100.0 * np.mean(itd_p > 50.0)),
            "itd_cc_mean": float(np.mean(itd_c)),
            "itd_phat_raw": itd_p.tolist(),
        }

    # Save JSON (without raw arrays in concise summary, full in raw file)
    with open(os.path.join(args.out_dir, "diag_10ep_full.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Save clean Markdown summary tables
    md_lines = [
        f"# 10-Epoch Final Ablation Diagnostics (CKA/Probe N={args.n_cka}, ITD N={args.n_itd})\n",
        "## 1. Representation Drift (PwCCA vs Pretrained, Avg / Slot s1)",
        "| Model | B1 | B2 | B3 | B4 (Avg/s1) | B5 (Avg/s1) | B6 (Avg/s1) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, label, _, _, _, _ in MODEL_SPECS:
        if key not in results or key == "pretrained_base":
            continue
        r = results[key]
        da, ds = r["drift_avg"], r["drift_s1"]
        fmt = lambda l: f"{da[l]:.3f}/{ds[l]:.3f}" if r["is_splitnet"] else f"{da[l]:.3f}"
        md_lines.append(f"| {label} | {da['B1']:.3f} | {da['B2']:.3f} | {da['B3']:.3f} | {fmt('B4')} | {fmt('B5')} | {fmt('B6')} |")

    md_lines += [
        "\n## 2. 5-Fold Ridge Linear Probe R² (s1 LogMag & s1 IRM)",
        "| Model | LogMag B3 | LogMag B6 | IRM B3 | IRM B4 | IRM B5 | IRM B6 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, label, _, _, _, _ in MODEL_SPECS:
        if key not in results:
            continue
        r = results[key]
        lm, ir = r["probe_logmag"], r["probe_irm"]
        md_lines.append(f"| {label} | {lm['B3']:.4f} | {lm['B6']:.4f} | {ir['B3']:+.4f} | {ir['B4']:+.4f} | {ir['B5']:+.4f} | {ir['B6']:+.4f} |")

    md_lines += [
        "\n## 3. Overlap ITD Distribution Decomposition",
        "| Model | GCC-PHAT Mean (us) | GCC-PHAT Median (us) | Tail >50us (%) | Energy-Weighted CC ITD (us) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for key, label, _, _, _, _ in MODEL_SPECS:
        if key not in results:
            continue
        r = results[key]
        md_lines.append(f"| {label} | {r['itd_phat_mean']:.2f} | {r['itd_phat_median']:.2f} | {r['itd_tail50_pct']:.2f}% | {r['itd_cc_mean']:.1f} |")

    md_text = "\n".join(md_lines) + "\n"
    md_path = os.path.join(args.out_dir, "diag_10ep_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    print("\n" + md_text, flush=True)

    plot_figures(results, args.out_dir)


if __name__ == "__main__":
    main()
