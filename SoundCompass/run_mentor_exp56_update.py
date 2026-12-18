import os, sys, gc, json, math, torch
import numpy as np
import torch.nn as nn
from tqdm import tqdm

from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import get_valid_indices_safe
from run_mentor_analyses import (
    extract_dir_est, eval_pair_metrics, sample_tf_grid, sim_metrics_4
)
from eval_fix_exp56 import build_exp56_strict

NEW_MODELS = [
    ("exp5_splitnet", "EXP 5 (SplitNet)"),
    ("exp6_final",    "EXP 6 (SplitNet Final)"),
]


def run_itd_exp56_worker(rk: int, ws: int, n_clips: int = 200):
    dev = torch.device("cuda:0")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    indices = list(range(rk, n_clips, ws))
    records = {k: {"sg": [], "ov": []} for k, _ in NEW_MODELS}

    for mkey, mname in NEW_MODELS:
        m, _ = build_exp56_strict(mname, dev)
        it = tqdm(indices, desc=f"ITD [{mkey}]") if rk == 0 else indices
        with torch.inference_mode():
            for st, idx in enumerate(it):
                item = te_ds[idx]
                b = {x: item[x].unsqueeze(0).to(dev) for x in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all", "time_cls_label"]}
                v_idx = get_valid_indices_safe(b, dev)
                if v_idx.numel() == 0:
                    continue
                grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=10)
                rep = [g[0] for g in grps]
                out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
                mix_b = b["mixture"]
                for d_i, grp in enumerate(grps):
                    ea, er = extract_dir_est(out, d_i)
                    if len(grp) >= 2:
                        s0, s1 = grp[0], grp[1]
                        ga = torch.stack([b["anechoic_all"][0, s0], b["anechoic_all"][0, s1]], dim=0)
                        gr = torch.stack([b["reverb_all"][0, s0], b["reverb_all"][0, s1]], dim=0)
                        act0 = float((b["time_cls_label"][0, s0].sum(dim=-1 if b["time_cls_label"].shape[-1] == 13 else 0) > 0).float().mean().item())
                        act1 = float((b["time_cls_label"][0, s1].sum(dim=-1 if b["time_cls_label"].shape[-1] == 13 else 0) > 0).float().mean().item())
                        acts = [act0, act1]
                        p0 = eval_pair_metrics(mix_b, ea[[0, 1]], er[[0, 1]], ga, gr)
                        p1 = eval_pair_metrics(mix_b, ea[[1, 0]], er[[1, 0]], ga, gr)
                        chosen = p0 if (p0[0][1] + p0[1][1]) >= (p1[0][1] + p1[1][1]) else p1
                        for k_i in range(2):
                            if not any(math.isnan(x) or math.isinf(x) for x in chosen[k_i]):
                                records[mkey]["ov"].append(chosen[k_i] + [acts[k_i]])
                    else:
                        s0 = grp[0]
                        ga, gr = b["anechoic_all"][:, s0], b["reverb_all"][:, s0]
                        act0 = float((b["time_cls_label"][0, s0].sum(dim=-1 if b["time_cls_label"].shape[-1] == 13 else 0) > 0).float().mean().item())
                        p0 = eval_pair_metrics(mix_b, ea[0:1], er[0:1], ga, gr)[0]
                        p1 = eval_pair_metrics(mix_b, ea[1:2], er[1:2], ga, gr)[0]
                        chosen = p0 if p0[1] >= p1[1] else p1
                        if not any(math.isnan(x) or math.isinf(x) for x in chosen):
                            records[mkey]["sg"].append(chosen + [act0])
                if st % 25 == 0:
                    torch.cuda.empty_cache()
        del m; gc.collect(); torch.cuda.empty_cache()

    with open(f"mentor_itd_exp56_part{rk}.json", "w") as f:
        json.dump(records, f)
    print(f"[DONE ITD rk={rk}] saved mentor_itd_exp56_part{rk}.json", flush=True)


def _to_4d(x):
    if isinstance(x, (tuple, list)):
        x = x[0]
    if x.dim() == 5:
        x = x.reshape(-1, x.shape[2], x.shape[3], x.shape[4])
    return x


def _unpack_single_dir(arr_list):
    arr = np.concatenate(arr_list, axis=0)  # [1, 64, 64] or [2, 64, 64]
    return arr


def run_cka_exp56_worker(rk: int, ws: int, n_clips: int = 120):
    dev = torch.device("cuda:0")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    indices = list(range(rk, n_clips, ws))

    # Exact same clip_meta & (s_dom, s_sec) ordering as run_mentor_analyses.py
    clip_meta = []
    for idx in indices:
        item = te_ds[idx]
        cls_b = item["cls_label"]
        tot_b = item["anechoic_all"] + item["reverb_all"]
        valid = (cls_b.sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if v_idx.numel() == 0:
            continue
        grps = group_sources_by_doa(item["sh_label"][v_idx], v_idx, max_groups=10)
        ov_list, sg_list = [], []
        for d_i, grp in enumerate(grps):
            if len(grp) >= 2:
                s_a, s_b = int(grp[0]), int(grp[1])
                e_a = float(tot_b[s_a].pow(2).sum().item())
                e_b = float(tot_b[s_b].pow(2).sum().item())
                if e_b > e_a:
                    s_a, s_b = s_b, s_a
                ov_list.append((d_i, s_a, s_b))
            else:
                sg_list.append((d_i, int(grp[0])))
        if ov_list or sg_list:
            clip_meta.append((idx, [int(g[0]) for g in grps], ov_list, sg_list))

    saved_feats = {}
    pre_layers = ["L0", "B1", "B2", "B3"]
    post_layers = ["B4", "B5", "B6"]

    for mkey, mname in NEW_MODELS:
        m, _ = build_exp56_strict(mname, dev)
        pipe = m.base.object_splitter
        assert hasattr(pipe, "blocks") and len(pipe.blocks) == 6, f"Unexpected SplitNet pipe: {type(pipe)}"

        cache = {}
        hooks = []

        def pre_b0(mod, inp):
            cache.setdefault("L0", []).append(sample_tf_grid(_to_4d(inp[0])))
        hooks.append(pipe.blocks[0].register_forward_pre_hook(pre_b0))

        for b_i, blk in enumerate(pipe.blocks):
            bname = f"B{b_i+1}"
            def make_hk(name):
                return lambda mod, inp, out: cache.setdefault(name, []).append(sample_tf_grid(_to_4d(out)))
            hooks.append(blk.register_forward_hook(make_hk(bname)))

        buf = {
            "mix_ov": {ln: [] for ln in pre_layers},
            "mix_ov_dom": {ln: [] for ln in post_layers},
            "mix_ov_sec": {ln: [] for ln in post_layers},
            "mix_ov_avg": {ln: [] for ln in post_layers},
            "s0_ov": {ln: [] for ln in pre_layers + post_layers},
            "s1_ov": {ln: [] for ln in pre_layers + post_layers},
        }

        it = tqdm(clip_meta, desc=f"CKA [{mkey}]") if rk == 0 else clip_meta
        printed_shape = False
        with torch.inference_mode():
            for idx, rep, ov_list, sg_list in it:
                if not ov_list:
                    continue
                item = te_ds[idx]
                mix = item["mixture"].unsqueeze(0).to(dev)
                cls_l = item["cls_label"].unsqueeze(0).to(dev)
                sh_l = item["sh_label"].unsqueeze(0).to(dev)

                # Run 1 direction at a time (n_dirs=1) so dual-stream slot [0]/[1] indexing is 100% unambiguous
                for d_i, s_dom, s_sec in ov_list:
                    r_d = [rep[d_i]]
                    cache.clear()
                    out_mix = m({"mixture": mix, "cls_label": cls_l[:, r_d], "sh_label": sh_l[:, r_d]})

                    if not printed_shape and rk == 0:
                        sh_info = {k: [a.shape for a in v] for k, v in cache.items()}
                        print(f"[HOOK SHAPES {mkey}] {sh_info}", flush=True)
                        printed_shape = True

                    # Align Slot 0/1 to (s_dom, s_sec) via SI-SNRi PIT
                    ea, er = extract_dir_est(out_mix, 0)
                    ga = torch.stack([item["anechoic_all"][s_dom], item["anechoic_all"][s_sec]], dim=0).to(dev)
                    gr = torch.stack([item["reverb_all"][s_dom], item["reverb_all"][s_sec]], dim=0).to(dev)
                    p0 = eval_pair_metrics(mix, ea[[0, 1]], er[[0, 1]], ga, gr)
                    p1 = eval_pair_metrics(mix, ea[[1, 0]], er[[1, 0]], ga, gr)
                    dom_slot, sec_slot = (0, 1) if (p0[0][1] + p0[1][1]) >= (p1[0][1] + p1[1][1]) else (1, 0)

                    for ln in pre_layers:
                        buf["mix_ov"][ln].append(_unpack_single_dir(cache[ln])[0])
                    for ln in post_layers:
                        arr2 = _unpack_single_dir(cache[ln])  # [2, 64, 64]
                        buf["mix_ov_dom"][ln].append(arr2[dom_slot])
                        buf["mix_ov_sec"][ln].append(arr2[sec_slot])
                        buf["mix_ov_avg"][ln].append(0.5 * (arr2[0] + arr2[1]))

                    # Clean s0 & s1 passes (take active slot for B4~B6)
                    for tag, s_idx in [("s0_ov", s_dom), ("s1_ov", s_sec)]:
                        wav_c = (item["anechoic_all"][s_idx] + item["reverb_all"][s_idx]).unsqueeze(0).to(dev)
                        cache.clear()
                        out_c = m({"mixture": wav_c, "cls_label": cls_l[:, r_d], "sh_label": sh_l[:, r_d]})
                        ea_c, er_c = extract_dir_est(out_c, 0)
                        tot_c = ea_c + er_c
                        act_slot = 0 if float(tot_c[0].pow(2).sum()) >= float(tot_c[1].pow(2).sum()) else 1
                        for ln in pre_layers:
                            buf[tag][ln].append(_unpack_single_dir(cache[ln])[0])
                        for ln in post_layers:
                            buf[tag][ln].append(_unpack_single_dir(cache[ln])[act_slot])

        for h in hooks:
            h.remove()
        saved_feats[mkey] = {
            gk: {ln: np.concatenate(arrs, axis=0) for ln, arrs in sub.items() if len(arrs) > 0}
            for gk, sub in buf.items()
        }
        del m; gc.collect(); torch.cuda.empty_cache()

    np.savez_compressed(f"mentor_cka_exp56_part{rk}.npz", **{
        f"{mk}__{gk}__{lk}": arr
        for mk, gd in saved_feats.items()
        for gk, ld in gd.items()
        for lk, arr in ld.items()
    })
    print(f"[DONE CKA rk={rk}] saved mentor_cka_exp56_part{rk}.npz", flush=True)


def generate_updated_report():
    # --- 1. Merge ITD caches (original + new EXP 5/6) ---
    p0 = json.load(open("mentor_itd_part0.json"))
    p1 = json.load(open("mentor_itd_part1.json"))
    n0 = json.load(open("mentor_itd_exp56_part0.json"))
    n1 = json.load(open("mentor_itd_exp56_part1.json"))
    p0.update(n0)
    p1.update(n1)

    order = [
        ("raw_mix",       "Raw Mixture (4ch Input)"),
        ("oracle_sum",    "Oracle Same-DoA Sum (s0+s1)"),
        ("soundcompass",  "SoundCompass (Baseline)"),
        ("exp1",          "EXP 1 (Splitter Only)"),
        ("exp2",          "EXP 2 (Full FT)"),
        ("exp3",          "EXP 3 (LoRA F+T)"),
        ("exp4",          "EXP 4 (LoRA F-Only)"),
        ("exp5_splitnet", "EXP 5 (SplitNet k*=3)"),
        ("exp6_final",    "EXP 6 (SplitNet Final)"),
    ]

    print("\n" + "=" * 110)
    print(" [ANALYSIS 1] OVERLAPPED DoA — ITD OUTLIER & SPATIAL PARADOX (N=200 clips, Updated w/ EXP 5 & EXP 6)")
    print("=" * 110)
    print("| Model / Signal | SI-SNRi | ILD | IPD | ITD_gcc Mean | Median | P90 | P95 | P99 | >50us(%) | >200us(%) | ITD_cc Mean |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    itd_data = {}
    for k, label in order:
        rows = np.array(p0[k]["ov"] + p1[k]["ov"], dtype=np.float64)
        sisnri, ild_v, ipd_v = np.mean(rows[:, 1]), np.mean(rows[:, 2]), np.mean(rows[:, 3])
        gcc, cc_v, acts = rows[:, 4], rows[:, 5], rows[:, 6]
        itd_data[k] = (label, gcc, cc_v, acts, sisnri)
        print(
            f"| {label} | {sisnri:.3f} | {ild_v:.3f} | {ipd_v:.3f} | "
            f"{np.mean(gcc):.3f} | {np.median(gcc):.3f} | {np.percentile(gcc,90):.2f} | "
            f"{np.percentile(gcc,95):.2f} | {np.percentile(gcc,99):.1f} | "
            f"{100.0*np.mean(gcc>50.0):.2f}% | {100.0*np.mean(gcc>200.0):.2f}% | {np.mean(cc_v):.3f} |"
        )

    print("\n--- [Activity-Stratified & 95%-Trimmed ITD_gcc Mean] ---")
    for k in ["soundcompass", "exp1", "exp2", "exp3", "exp4", "exp5_splitnet", "exp6_final"]:
        label, gcc, _, acts, _ = itd_data[k]
        m_sp = np.mean(gcc[acts < 0.40]) if np.any(acts < 0.40) else float("nan")
        m_dn = np.mean(gcc[acts >= 0.40]) if np.any(acts >= 0.40) else float("nan")
        t95 = np.mean(gcc[gcc <= np.percentile(gcc, 95)])
        z_rate = 100.0 * np.mean(gcc < 1.0)
        print(f"  * {label:26s}: Zero-Err(<1us)={z_rate:5.1f}% | Sparse(<40%)={m_sp:6.2f} us | Dense(>=40%)={m_dn:5.2f} us | 95%-Trim={t95:5.2f} us")

    # --- 2. Merge CKA/PwCCA caches ---
    z0, z1 = np.load("mentor_cka_part0.npz"), np.load("mentor_cka_part1.npz")
    nz0, nz1 = np.load("mentor_cka_exp56_part0.npz"), np.load("mentor_cka_exp56_part1.npz")
    feats = {}
    for a, b in [(z0, z1), (nz0, nz1)]:
        for key in a.files:
            mk, gk, lk = key.split("__")
            feats.setdefault(mk, {}).setdefault(gk, {})[lk] = np.concatenate([a[key], b[key]], axis=0)

    layers = ["L0", "B1", "B2", "B3", "B4", "B5", "B6"]
    N_tok = feats["exp1"]["mix_ov"]["L0"].shape[0]
    assert feats["exp5_splitnet"]["mix_ov"]["L0"].shape[0] == N_tok, (
        f"Token count mismatch! orig={N_tok}, exp5_splitnet={feats['exp5_splitnet']['mix_ov']['L0'].shape[0]}"
    )

    # 2-A: Source Subspace Survival (Pretrained vs EXP 2 vs EXP 5 SplitNet vs EXP 6 Final)
    print("\n" + "=" * 110)
    print(f" [ANALYSIS 2-A] SOURCE SUBSPACE SURVIVAL (PwCCA vs Clean Reference, Tokens N={N_tok}, D=64)")
    print("=" * 110)
    print("| Layer | Pretrained Dom(s0) | Pretrained Sup(s0+s1) | Pretrained Weak(s1) | EXP2 Weak(s1) | EXP5 Slot_s1 (vs Pre s1 / Self s1) | EXP6 Slot_s1 (vs Pre s1 / Self s1) |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    c_dom, c_sup, c_sec = [], [], []
    c_e2_sec = []
    c_e5_sec_pre, c_e5_sec_self = [], []
    c_e6_sec_pre, c_e6_sec_self = [], []
    c_e5_dom_pre, c_e6_dom_pre = [], []

    for ln in layers:
        f_mix1 = feats["exp1"]["mix_ov"][ln]
        f_s0_1 = feats["exp1"]["s0_ov"][ln]
        f_s1_1 = feats["exp1"]["s1_ov"][ln]

        pw_dom = sim_metrics_4(f_s0_1, f_mix1)["PwCCA"]
        pw_sup = sim_metrics_4(f_s0_1 + f_s1_1, f_mix1)["PwCCA"]
        pw_sec = sim_metrics_4(f_s1_1, f_mix1)["PwCCA"]
        pw_e2s = sim_metrics_4(feats["exp2"]["s1_ov"][ln], feats["exp2"]["mix_ov"][ln])["PwCCA"]

        c_dom.append(pw_dom); c_sup.append(pw_sup); c_sec.append(pw_sec); c_e2_sec.append(pw_e2s)

        if ln in ["L0", "B1", "B2", "B3"]:
            f5_sec = feats["exp5_splitnet"]["mix_ov"][ln]
            f6_sec = feats["exp6_final"]["mix_ov"][ln]
            f5_dom, f6_dom = f5_sec, f6_sec
        else:
            f5_sec = feats["exp5_splitnet"]["mix_ov_sec"][ln]
            f6_sec = feats["exp6_final"]["mix_ov_sec"][ln]
            f5_dom = feats["exp5_splitnet"]["mix_ov_dom"][ln]
            f6_dom = feats["exp6_final"]["mix_ov_dom"][ln]

        p5_pre  = sim_metrics_4(f_s1_1, f5_sec)["PwCCA"]
        p5_self = sim_metrics_4(feats["exp5_splitnet"]["s1_ov"][ln], f5_sec)["PwCCA"]
        p6_pre  = sim_metrics_4(f_s1_1, f6_sec)["PwCCA"]
        p6_self = sim_metrics_4(feats["exp6_final"]["s1_ov"][ln], f6_sec)["PwCCA"]
        c_e5_sec_pre.append(p5_pre); c_e5_sec_self.append(p5_self)
        c_e6_sec_pre.append(p6_pre); c_e6_sec_self.append(p6_self)
        c_e5_dom_pre.append(sim_metrics_4(feats["exp5_splitnet"]["s0_ov"][ln], f5_dom)["PwCCA"])
        c_e6_dom_pre.append(sim_metrics_4(feats["exp6_final"]["s0_ov"][ln], f6_dom)["PwCCA"])

        print(f"| {ln:4s} | {pw_dom:.4f} | {pw_sup:.4f} | {pw_sec:.4f} | {pw_e2s:.4f} | {p5_pre:.4f} / {p5_self:.4f} | {p6_pre:.4f} / {p6_self:.4f} |")

    # 2-B: Representation Drift vs Pretrained Backbone (EXP 1 mix_ov)
    print("\n" + "=" * 110)
    print(" [ANALYSIS 2-B] REPRESENTATION DRIFT vs PRETRAINED BACKBONE (Overlapped DoA, PwCCA)")
    print("   (EXP 5/6 B4~B6: Stream_Avg | Stream_s0 / Stream_s1 vs Pretrained Single-Stream Mix)")
    print("=" * 110)
    print("| Layer | EXP2 (Full FT) | EXP3 (LoRA F+T) | EXP4 (LoRA F) | EXP5 SplitNet (Avg / s0 / s1) | EXP6 Final (Avg / s0 / s1) |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")

    drift = {k: [] for k in ["exp2", "exp3", "exp4", "exp5_avg", "exp5_s0", "exp5_s1", "exp6_avg", "exp6_s0", "exp6_s1"]}
    for ln in layers:
        ref = feats["exp1"]["mix_ov"][ln]
        d2 = sim_metrics_4(ref, feats["exp2"]["mix_ov"][ln])["PwCCA"]
        d3 = sim_metrics_4(ref, feats["exp3"]["mix_ov"][ln])["PwCCA"]
        d4 = sim_metrics_4(ref, feats["exp4"]["mix_ov"][ln])["PwCCA"]
        drift["exp2"].append(d2); drift["exp3"].append(d3); drift["exp4"].append(d4)

        if ln in ["L0", "B1", "B2", "B3"]:
            d5a = sim_metrics_4(ref, feats["exp5_splitnet"]["mix_ov"][ln])["PwCCA"]
            d6a = sim_metrics_4(ref, feats["exp6_final"]["mix_ov"][ln])["PwCCA"]
            d50 = d51 = d5a
            d60 = d61 = d6a
            s5_str, s6_str = f"{d5a:.4f}", f"{d6a:.4f}"
        else:
            d5a = sim_metrics_4(ref, feats["exp5_splitnet"]["mix_ov_avg"][ln])["PwCCA"]
            d50 = sim_metrics_4(ref, feats["exp5_splitnet"]["mix_ov_dom"][ln])["PwCCA"]
            d51 = sim_metrics_4(ref, feats["exp5_splitnet"]["mix_ov_sec"][ln])["PwCCA"]
            d6a = sim_metrics_4(ref, feats["exp6_final"]["mix_ov_avg"][ln])["PwCCA"]
            d60 = sim_metrics_4(ref, feats["exp6_final"]["mix_ov_dom"][ln])["PwCCA"]
            d61 = sim_metrics_4(ref, feats["exp6_final"]["mix_ov_sec"][ln])["PwCCA"]
            s5_str = f"{d5a:.4f} / {d50:.4f} / {d51:.4f}"
            s6_str = f"{d6a:.4f} / {d60:.4f} / {d61:.4f}"

        drift["exp5_avg"].append(d5a); drift["exp5_s0"].append(d50); drift["exp5_s1"].append(d51)
        drift["exp6_avg"].append(d6a); drift["exp6_s0"].append(d60); drift["exp6_s1"].append(d61)
        print(f"| {ln:4s} | {d2:.4f} | {d3:.4f} | {d4:.4f} | {s5_str} | {s6_str} |")

    # Save upgraded publication plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"

    # === FIGURE 1 (v2): 3-Panel ITD Paradox + CDF + Energy-CC ===
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.25, 1.05], "wspace": 0.26})
    fig.patch.set_facecolor("white")

    pkeys = ["oracle_sum", "soundcompass", "exp1", "exp2", "exp3", "exp4", "exp5_splitnet", "exp6_final"]
    plbls = ["Oracle\nSum", "Base\n(SC)", "EXP 1\n(Split)", "EXP 2\n(FullFT)", "EXP 3\n(LoRA FT)", "EXP 4\n(LoRA F)", "EXP 5\n(SplitNet)", "EXP 6\n(Final)"]
    means = [np.mean(itd_data[k][1]) for k in pkeys]
    meds  = [np.median(itd_data[k][1]) for k in pkeys]
    cc_ms = [np.mean(itd_data[k][2]) for k in pkeys]
    x = np.arange(len(pkeys))

    # (a) GCC-PHAT Mean vs Median (own clean y-axis!)
    w = 0.36
    b1 = axes[0].bar(x - w/2, means, width=w, label="GCC-PHAT Mean", color="#E04F3E", zorder=3)
    b2 = axes[0].bar(x + w/2, meds,  width=w, label="GCC-PHAT Median", color="#3B82F6", zorder=3)
    for rect, v in zip(b1, means):
        axes[0].text(rect.get_x() + rect.get_width()/2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991B1B")
    axes[0].set_xticks(x); axes[0].set_xticklabels(plbls, fontsize=8.0, fontweight="bold")
    axes[0].set_ylim(0, max(means) * 1.16)
    axes[0].set_ylabel("GCC-PHAT ITD Error (us, ↓)", fontsize=9.5, fontweight="bold")
    axes[0].set_title("(a) GCC-PHAT Mean vs Median (N=200 clips)", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.2); axes[0].grid(axis="y", alpha=0.35, zorder=0)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

    # (b) Heavy-Tail Empirical CDF (Log Scale)
    cdf_specs = [
        ("soundcompass",  "Baseline (SC)",        "#64748B", "--", 2.0),
        ("exp2",          "EXP 2 (Full FT)",      "#F97316", "-",  2.0),
        ("exp3",          "EXP 3 (LoRA F+T)",     "#84CC16", "-",  1.7),
        ("exp4",          "EXP 4 (LoRA F-Only)",  "#DC2626", "-",  2.0),
        ("exp5_splitnet", "EXP 5 (SplitNet)",     "#0D9488", "-",  2.3),
        ("exp6_final",    "EXP 6 (SplitNet Final)","#2563EB","-",  2.5),
    ]
    for k, nm, col, ls, lw in cdf_specs:
        vals = np.sort(np.clip(itd_data[k][1], 0.1, 1500.0))
        cdf = np.arange(1, len(vals) + 1) / len(vals)
        axes[1].plot(vals, cdf, ls, lw=lw, label=nm, color=col)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("ITD_gccphat Error (us, log scale)", fontsize=9.5, fontweight="bold")
    axes[1].set_ylabel("Empirical CDF", fontsize=9.5, fontweight="bold")
    axes[1].set_title("(b) Heavy-Tail GCC-PHAT Peak-Jump CDF", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.0, loc="lower right"); axes[1].grid(True, which="both", alpha=0.3)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

    # (c) Energy-Weighted CC ITD Mean
    c_clrs = ["#94A3B8", "#64748B", "#FCA5A5", "#F97316", "#84CC16", "#DC2626", "#0D9488", "#2563EB"]
    b3 = axes[2].bar(x, cc_ms, width=0.58, color=c_clrs, zorder=3)
    for rect, v in zip(b3, cc_ms):
        axes[2].text(rect.get_x() + rect.get_width()/2, v + 10, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
    axes[2].set_xticks(x); axes[2].set_xticklabels(plbls, fontsize=8.0, fontweight="bold")
    axes[2].set_ylim(0, max(cc_ms) * 1.15)
    axes[2].set_ylabel("Energy-Weighted CC ITD (us, ↓)", fontsize=9.5, fontweight="bold")
    axes[2].set_title("(c) Energy-Weighted CC ITD (Full-Lag)", fontsize=10.5, fontweight="bold")
    axes[2].grid(axis="y", alpha=0.35, zorder=0)
    axes[2].spines["top"].set_visible(False); axes[2].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("mentor_fig1_itd_paradox_v2.png", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # === FIGURE 2 (v2): Block-wise Source Subspace Survival & Representation Drift ===
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.1), dpi=220, gridspec_kw={"wspace": 0.24})
    fig.patch.set_facecolor("white")
    lx = np.arange(len(layers))

    # (a) Source Subspace Survival + SplitNet Weak-Source Recovery
    axes[0].axvline(3.0, color="#0D9488", linestyle=":", lw=1.6, alpha=0.85)
    axes[0].text(3.08, 0.145, "Split Point\nk* = 3", fontsize=8.5, fontweight="bold", color="#0F766E")
    axes[0].plot(lx, c_sup, "s--", lw=1.9, color="#64748B", label="Pretrained: Superposition (s0+s1)")
    axes[0].plot(lx, c_dom, "o-",  lw=2.0, color="#1E3A5F", label="Pretrained: Dominant (s0)")
    axes[0].plot(lx, c_sec, "D-",  lw=2.0, color="#DC2626", label="Pretrained: Weak (s1)")
    axes[0].plot(lx, c_e2_sec, "x:", lw=1.8, color="#F97316", label="EXP 2 (Full FT): Weak (s1)")
    axes[0].plot(lx, c_e5_sec_self, "^-", lw=2.3, color="#0D9488", label="EXP 5 (SplitNet): Slot s1 (Self Clean)")
    axes[0].plot(lx, c_e6_sec_self, "*-", lw=2.5, markersize=8, color="#2563EB", label="EXP 6 (Final): Slot s1 (Self Clean)")
    axes[0].set_xticks(lx); axes[0].set_xticklabels(layers, fontweight="bold")
    axes[0].set_ylabel("PwCCA Similarity with Clean Source", fontsize=9.8, fontweight="bold")
    axes[0].set_title("(a) Source Subspace Survival & Dual-Stream Weak-Source Recovery", fontsize=10.8, fontweight="bold")
    axes[0].legend(fontsize=7.8, loc="upper left"); axes[0].grid(True, alpha=0.3)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

    # (b) Representation Drift vs Pretrained Backbone
    axes[1].axvline(3.0, color="#0D9488", linestyle=":", lw=1.6, alpha=0.85)
    axes[1].text(3.08, min(drift["exp2"]) + 0.005, "k* = 3\n(Dual Stream ->)", fontsize=8.4, fontweight="bold", color="#0F766E")
    for mk, nm, col, ls, lw in [
        ("exp2",     "EXP 2 (Full FT)",         "#DC2626", "o-",  2.1),
        ("exp3",     "EXP 3 (LoRA F+T)",        "#16A34A", "s-",  1.9),
        ("exp4",     "EXP 4 (LoRA F-Only)",     "#F97316", "^--", 1.9),
        ("exp5_avg", "EXP 5 (SplitNet, Avg)",   "#0D9488", "D-",  2.3),
        ("exp6_avg", "EXP 6 (Final, Avg)",      "#2563EB", "*-",  2.4),
        ("exp6_s1",  "EXP 6 (Final, Slot s1)",  "#7C3AED", "v:",  1.9),
    ]:
        axes[1].plot(lx, drift[mk], ls, lw=lw, label=nm, color=col)
    axes[1].set_xticks(lx); axes[1].set_xticklabels(layers, fontweight="bold")
    axes[1].set_ylabel("PwCCA with Pretrained Backbone (EXP 1)", fontsize=9.8, fontweight="bold")
    axes[1].set_title("(b) Representation Drift Across FA Blocks (L0–B6)", fontsize=10.8, fontweight="bold")
    axes[1].legend(fontsize=8.0, loc="lower left"); axes[1].grid(True, alpha=0.3)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("mentor_fig2_block_similarity_v2.png", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("\n[SAVED UPDATED PLOTS] mentor_fig1_itd_paradox_v2.png, mentor_fig2_block_similarity_v2.png", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "itd":
        run_itd_exp56_worker(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "cka":
        run_cka_exp56_worker(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "report":
        generate_updated_report()
