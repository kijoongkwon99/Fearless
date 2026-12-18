import os, sys, gc, torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from run_mentor_analyses import (
    load_named_model, sample_tf_grid, sim_metrics_4,
    load_asa_split, group_sources_by_doa
)

def wav_to_grid_mag(wav_4ch, T_feat, F_feat, n_t=8, n_f=8):
    w = torch.hann_window(640, device=wav_4ch.device)
    spec = torch.stft(wav_4ch, n_fft=640, hop_length=320, win_length=640, window=w, return_complex=True)
    mag = spec.abs().mean(dim=0).transpose(0, 1)  # [T_s, F_s]
    if mag.shape[0] != T_feat or mag.shape[1] != F_feat:
        mag = F.interpolate(mag[None, None], size=(T_feat, F_feat), mode="bilinear", align_corners=False)[0, 0]
    ti = torch.linspace(0, T_feat - 1, n_t, device=wav_4ch.device).long()
    fi = torch.linspace(0, F_feat - 1, n_f, device=wav_4ch.device).long()
    return mag.index_select(0, ti).index_select(1, fi).reshape(-1).detach().cpu().float().numpy()

def run_worker(rk, ws, n_clips=120):
    dev = torch.device("cuda:0")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    indices = list(range(rk, n_clips, ws))

    clip_meta = []
    for idx in indices:
        item = te_ds[idx]
        tot_b = item["anechoic_all"] + item["reverb_all"]
        valid = (item["cls_label"].sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if v_idx.numel() == 0:
            continue
        grps = group_sources_by_doa(item["sh_label"][v_idx], v_idx, max_groups=10)
        ov_list, sg_list = [], []
        for d_i, grp in enumerate(grps):
            if len(grp) >= 2:
                sa, sb = int(grp[0]), int(grp[1])
                if float(tot_b[sb].pow(2).sum()) > float(tot_b[sa].pow(2).sum()):
                    sa, sb = sb, sa
                ov_list.append((d_i, sa, sb))
            else:
                sg_list.append((d_i, int(grp[0])))
        if ov_list or sg_list:
            clip_meta.append((idx, [int(g[0]) for g in grps], ov_list, sg_list[:1]))

    out_arrays = {}
    layers = ["L0", "B1", "B2", "B3", "B4", "B5", "B6"]

    for mkey in ["exp1", "exp2"]:
        m = load_named_model(mkey, dev)
        cache, hooks = {}, []

        def pre_b0(mod, inp):
            cache["L0"] = sample_tf_grid(inp[0])
            cache["tf_shape"] = (inp[0].shape[2], inp[0].shape[3])
        hooks.append(m.blocks[0].register_forward_pre_hook(pre_b0))
        for b_i, blk in enumerate(m.blocks):
            def make_hk(name):
                return lambda mod, inp, out: cache.__setitem__(name, sample_tf_grid(out))
            hooks.append(blk.register_forward_hook(make_hk(f"B{b_i+1}")))

        buf = {k: {ln: [] for ln in layers} for k in ["mix_ov", "s1_ov", "mix_sg", "clean_sg"]}
        meta = {"ov_gid": [], "ov_log_s1": [], "ov_irm_s1": [], "sg_gid": [], "sg_log": [], "sg_irm": []}

        it = tqdm(clip_meta, desc=f"Step0 Probe [{mkey}]") if rk == 0 else clip_meta
        with torch.inference_mode():
            for idx, rep, ov_list, sg_list in it:
                item = te_ds[idx]
                mix = item["mixture"].unsqueeze(0).to(dev)
                cls_l = item["cls_label"].unsqueeze(0).to(dev)
                sh_l = item["sh_label"].unsqueeze(0).to(dev)

                cache.clear()
                _ = m({"mixture": mix, "cls_label": cls_l[:, rep], "sh_label": sh_l[:, rep]})
                Tf, Ff = cache["tf_shape"]

                if mkey == "exp1":
                    mag_mix = wav_to_grid_mag(mix[0], Tf, Ff)

                for d_i, s_dom, s_sec in ov_list:
                    for ln in layers:
                        buf["mix_ov"][ln].append(cache[ln][d_i])
                    if mkey == "exp1":
                        w0 = (item["anechoic_all"][s_dom] + item["reverb_all"][s_dom]).to(dev)
                        w1 = (item["anechoic_all"][s_sec] + item["reverb_all"][s_sec]).to(dev)
                        m0 = wav_to_grid_mag(w0, Tf, Ff)
                        m1 = wav_to_grid_mag(w1, Tf, Ff)
                        meta["ov_gid"].append(np.full(64, idx, dtype=np.int32))
                        meta["ov_log_s1"].append(np.log1p(m1 * 10.0))
                        meta["ov_irm_s1"].append(m1 / (m0 + m1 + 1e-6))

                for d_i, s_sg in sg_list:
                    for ln in layers:
                        buf["mix_sg"][ln].append(cache[ln][d_i])
                    if mkey == "exp1":
                        ws_t = (item["anechoic_all"][s_sg] + item["reverb_all"][s_sg]).to(dev)
                        ms = wav_to_grid_mag(ws_t, Tf, Ff)
                        meta["sg_gid"].append(np.full(64, idx, dtype=np.int32))
                        meta["sg_log"].append(np.log1p(ms * 10.0))
                        meta["sg_irm"].append(np.clip(ms / (mag_mix + 1e-6), 0.0, 1.0))

                for d_i, s_dom, s_sec in ov_list:
                    w1 = (item["anechoic_all"][s_sec] + item["reverb_all"][s_sec]).unsqueeze(0).to(dev)
                    r_d = [rep[d_i]]
                    cache.clear()
                    _ = m({"mixture": w1, "cls_label": cls_l[:, r_d], "sh_label": sh_l[:, r_d]})
                    for ln in layers:
                        buf["s1_ov"][ln].append(cache[ln][0])

                for d_i, s_sg in sg_list:
                    ws_t = (item["anechoic_all"][s_sg] + item["reverb_all"][s_sg]).unsqueeze(0).to(dev)
                    r_d = [rep[d_i]]
                    cache.clear()
                    _ = m({"mixture": ws_t, "cls_label": cls_l[:, r_d], "sh_label": sh_l[:, r_d]})
                    for ln in layers:
                        buf["clean_sg"][ln].append(cache[ln][0])

        for h in hooks:
            h.remove()
        for gk, ldict in buf.items():
            for ln, arrs in ldict.items():
                out_arrays[f"{mkey}__{gk}__{ln}"] = np.concatenate(arrs, axis=0)
        if mkey == "exp1":
            for mk, arrs in meta.items():
                out_arrays[f"meta__{mk}"] = np.concatenate(arrs, axis=0)
        del m; gc.collect(); torch.cuda.empty_cache()

    np.savez_compressed(f"step0_probe_part{rk}.npz", **out_arrays)

def ridge_cv_r2(X, y, groups, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0), n_folds=5):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    uniq = np.unique(groups)
    folds = np.array_split(uniq, n_folds)
    best_r2 = -1e9
    for alpha in alphas:
        preds = np.zeros_like(y)
        for val_g in folds:
            vm = np.isin(groups, val_g)
            tm = ~vm
            Xtr, Ytr, Xva = X[tm], y[tm], X[vm]
            xm, ym = Xtr.mean(0, keepdims=True), Ytr.mean(0, keepdims=True)
            Xc, Yc = Xtr - xm, Ytr - ym
            W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ Yc)
            preds[vm] = (Xva - xm) @ W + ym
        ss_res = np.sum((y - preds) ** 2)
        ss_tot = np.sum((y - y.mean(0, keepdims=True)) ** 2) + 1e-12
        r2 = float(1.0 - ss_res / ss_tot)
        if r2 > best_r2:
            best_r2 = r2
    return best_r2

def generate_report():
    z0, z1 = np.load("step0_probe_part0.npz"), np.load("step0_probe_part1.npz")
    D = {k: np.concatenate([z0[k], z1[k]], axis=0) for k in z0.files}
    layers = ["L0", "B1", "B2", "B3", "B4", "B5", "B6"]

    ov_gid, sg_gid = D["meta__ov_gid"], D["meta__sg_gid"]
    ov_log_s1, ov_irm_s1 = D["meta__ov_log_s1"], D["meta__ov_irm_s1"]
    sg_log, sg_irm = D["meta__sg_log"], D["meta__sg_irm"]

    print("\n" + "=" * 112)
    print(f" [STEP 0-A] PRETRAINED BACKBONE (EXP 1): SINGLE-DoA CONTROL vs OVERLAPPED WEAK SOURCE (s1)")
    print(f"  (Ov Tokens={len(ov_gid)}, Sg Tokens={len(sg_gid)} | 5-Fold Clip-Grouped Ridge Linear Probe)")
    print("=" * 112)
    print("| Layer | Sg PwCCA (Ctrl) | Ov(s1) PwCCA | Ratio(Ov/Sg) | Probe R2: Sg LogMag | Probe R2: s1 LogMag | Probe R2: s1 IRM | Feat->Feat R2 (s1/Sg) |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    c_sg_pw, c_ov_pw, c_ratio = [], [], []
    c_p_sg, c_p_s1_log, c_p_s1_irm, c_e2_s1_irm, c_e2_s1_log = [], [], [], [], []

    for ln in layers:
        m_sg = sim_metrics_4(D[f"exp1__clean_sg__{ln}"], D[f"exp1__mix_sg__{ln}"])
        m_ov = sim_metrics_4(D[f"exp1__s1_ov__{ln}"], D[f"exp1__mix_ov__{ln}"])
        ratio = m_ov["PwCCA"] / (m_sg["PwCCA"] + 1e-12)

        r2_sg_log = ridge_cv_r2(D[f"exp1__mix_sg__{ln}"], sg_log, sg_gid)
        r2_s1_log = ridge_cv_r2(D[f"exp1__mix_ov__{ln}"], ov_log_s1, ov_gid)
        r2_s1_irm = ridge_cv_r2(D[f"exp1__mix_ov__{ln}"], ov_irm_s1, ov_gid)
        r2_f2f_s1 = ridge_cv_r2(D[f"exp1__mix_ov__{ln}"], D[f"exp1__s1_ov__{ln}"], ov_gid)
        r2_f2f_sg = ridge_cv_r2(D[f"exp1__mix_sg__{ln}"], D[f"exp1__clean_sg__{ln}"], sg_gid)

        c_sg_pw.append(m_sg["PwCCA"]); c_ov_pw.append(m_ov["PwCCA"]); c_ratio.append(ratio)
        c_p_sg.append(r2_sg_log); c_p_s1_log.append(r2_s1_log); c_p_s1_irm.append(r2_s1_irm)

        print(f"| {ln:4s} | {m_sg['PwCCA']:.4f} | {m_ov['PwCCA']:.4f} | {ratio:.4f} | "
              f"{r2_sg_log:.4f} | {r2_s1_log:.4f} | {r2_s1_irm:.4f} | {r2_f2f_s1:.4f} / {r2_f2f_sg:.4f} |")

    print("\n" + "=" * 95)
    print(" [STEP 0-B] FULL FT (EXP 2) DECODABILITY RECOVERY CHECK ACROSS BLOCKS (Linear Probe R2)")
    print("=" * 95)
    print("| Layer | EXP1 s1 LogMag R2 | EXP2 s1 LogMag R2 | EXP1 s1 IRM R2 | EXP2 s1 IRM R2 | EXP2 Ov(s1) PwCCA |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for i, ln in enumerate(layers):
        r2_e2_log = ridge_cv_r2(D[f"exp2__mix_ov__{ln}"], ov_log_s1, ov_gid)
        r2_e2_irm = ridge_cv_r2(D[f"exp2__mix_ov__{ln}"], ov_irm_s1, ov_gid)
        m_e2_ov = sim_metrics_4(D[f"exp2__s1_ov__{ln}"], D[f"exp2__mix_ov__{ln}"])
        c_e2_s1_log.append(r2_e2_log); c_e2_s1_irm.append(r2_e2_irm)
        print(f"| {ln:4s} | {c_p_s1_log[i]:.4f} | {r2_e2_log:.4f} | {c_p_s1_irm[i]:.4f} | {r2_e2_irm:.4f} | {m_e2_ov['PwCCA']:.4f} |")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        lx = np.arange(len(layers))
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
        axes[0].plot(lx, c_sg_pw, "o--", lw=2.0, label="Single-DoA Control PwCCA", color="#2ca02c")
        axes[0].plot(lx, c_ov_pw, "D-", lw=2.2, label="Overlapped Weak Source (s1) PwCCA", color="#d62728")
        axes[0].plot(lx, c_ratio, "s-", lw=2.2, label="Relative Survival Ratio (Ov / Sg)", color="#1f77b4")
        axes[0].set_xticks(lx); axes[0].set_xticklabels(layers)
        axes[0].set_ylabel("Similarity / Ratio")
        axes[0].set_title("(a) Single-DoA Control vs Overlapped s1 Survival")
        axes[0].legend(fontsize=8.5); axes[0].grid(True, alpha=0.3)

        axes[1].plot(lx, c_p_sg, "o--", lw=2.0, label="EXP1: Single-DoA LogMag R2 (Ctrl)", color="#2ca02c")
        axes[1].plot(lx, c_p_s1_log, "D-", lw=2.2, label="EXP1: Weak s1 LogMag R2", color="#d62728")
        axes[1].plot(lx, c_e2_s1_log, "D--", lw=2.0, label="EXP2 (Full FT): Weak s1 LogMag R2", color="#ff7f0e")
        axes[1].plot(lx, c_p_s1_irm, "s-", lw=2.0, label="EXP1: Weak s1 IRM R2", color="#9467bd")
        axes[1].plot(lx, c_e2_s1_irm, "s--", lw=2.0, label="EXP2 (Full FT): Weak s1 IRM R2", color="#1f77b4")
        axes[1].set_xticks(lx); axes[1].set_xticklabels(layers)
        axes[1].set_ylabel("5-Fold Clip-Grouped Ridge Probe R2")
        axes[1].set_title("(b) Coordinate-Invariant Acoustic Decodability (Linear Probe)")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("mentor_fig3_control_probe.png")
        plt.close(fig)
        print("\n[SAVED PLOT] mentor_fig3_control_probe.png", flush=True)
    except Exception as e:
        print(f"[PLOT WARNING] {e}", flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "worker":
        run_worker(int(sys.argv[2]), int(sys.argv[3]))
    else:
        generate_report()
