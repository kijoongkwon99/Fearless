import os, sys, math, torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm

from src.models.deepasa.tse_sed_splitnet import TSE_SplitNet
from run_mentor_analyses import sample_tf_grid, load_asa_split, group_sources_by_doa
from run_step0_probe import wav_to_grid_mag, ridge_cv_r2
from run_slide_exps_ddp import get_valid_indices_safe

INIT_CKPT_UFA0 = "../ckpts/tse_obj_splitter_full_ufa0_tr10000/best.ckpt"
EXP5_CKPT = "../ckpts/tse_slide_exp5_splitnet_k3_clean_tr10000/best.ckpt"
PAIRS = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]

def sisnr_4ch_np(est, gt):
    # est, gt: [4, L]
    e = est - est.mean(axis=-1, keepdims=True)
    g = gt - gt.mean(axis=-1, keepdims=True)
    alpha = (e * g).sum(axis=-1, keepdims=True) / ((g * g).sum(axis=-1, keepdims=True) + 1e-8)
    proj = alpha * g
    noise = e - proj
    return float(10.0 * np.log10(((proj**2).sum(axis=-1) + 1e-8) / ((noise**2).sum(axis=-1) + 1e-8)).mean())

def ild_err_4ch(est, gt):
    errs = []
    for p, q in PAIRS:
        ie = 10.0 * np.log10((np.sum(est[p]**2) + 1e-12) / (np.sum(est[q]**2) + 1e-12))
        ig = 10.0 * np.log10((np.sum(gt[p]**2) + 1e-12) / (np.sum(gt[q]**2) + 1e-12))
        errs.append(abs(ie - ig))
    return float(np.mean(errs))

def itd_gcc_and_cc(est, gt, fs=16000, max_lag=16):
    L = est.shape[-1]
    nfft = 1 << (2 * L - 1).bit_length()
    Eg = np.fft.rfft(gt, n=nfft, axis=-1)
    Ee = np.fft.rfft(est, n=nfft, axis=-1)
    g_errs, c_errs = [], []
    for p, q in PAIRS:
        for mode, out_list in [("gcc", g_errs), ("cc", c_errs)]:
            re = Ee[p] * np.conj(Ee[q])
            rg = Eg[p] * np.conj(Eg[q])
            if mode == "gcc":
                re = re / (np.abs(re) + 1e-8)
                rg = rg / (np.abs(rg) + 1e-8)
            ce = np.fft.irfft(re, n=nfft)
            cg = np.fft.irfft(rg, n=nfft)
            ce = np.concatenate([ce[-max_lag:], ce[:max_lag + 1]])
            cg = np.concatenate([cg[-max_lag:], cg[:max_lag + 1]])
            lag_e = int(np.argmax(ce)) - max_lag
            lag_g = int(np.argmax(cg)) - max_lag
            out_list.append(abs(lag_e - lag_g) * 1e6 / fs)
    return float(np.mean(g_errs)), float(np.mean(c_errs))

def run_diag():
    dev = torch.device("cuda:0")
    m = TSE_SplitNet(
        split_idx=3, n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
    )
    m.load_and_upgrade(INIT_CKPT_UFA0, "cpu")
    ck = torch.load(EXP5_CKPT, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.to(dev).eval()

    pipe = m.base.object_splitter
    cache = {}
    hooks = []
    def pre_b0(mod, inp):
        cache["tf_shape"] = (inp[0].shape[2], inp[0].shape[3])
    hooks.append(pipe.blocks[0].register_forward_pre_hook(pre_b0))
    for i in range(3):
        hooks.append(pipe.blocks[i].register_forward_hook(lambda mod, inp, out, n=f"B{i+1}": cache.__setitem__(n, sample_tf_grid(out))))
    hooks.append(pipe.mid_splitter.register_forward_hook(lambda mod, inp, out: cache.__setitem__("MidSplit", sample_tf_grid(out.reshape(-1, *out.shape[2:])).reshape(out.shape[0], 2, 64, out.shape[2]))))
    for i in range(3):
        hooks.append(pipe.interactors[i].register_forward_hook(lambda mod, inp, out, n=f"B{i+4}": cache.__setitem__(n, sample_tf_grid(out.reshape(-1, *out.shape[2:])).reshape(out.shape[0], 2, 64, out.shape[2]))))
    hooks.append(pipe.term_interactor.register_forward_hook(lambda mod, inp, out: cache.__setitem__("Term", sample_tf_grid(out.reshape(-1, *out.shape[2:])).reshape(out.shape[0], 2, 64, out.shape[2]))))

    te_ds, _ = load_asa_split("overlap_fix_test", 2000)

    # Metrics containers (N=200 for ILD/ITD/Counting, N=120 for Probe)
    ild_s0, ild_s1, gain_db_s0, gain_db_s1 = [], [], [], []
    itd_gcc_list, itd_cc_list = [], []
    cnt_rules = {"max>0.5": [0,0], "frames>=3(>0.5)": [0,0], "mean>0.15": [0,0], "energy>-15dB": [0,0]}
    ov_cnt_rules = {k: [0,0] for k in cnt_rules}

    probe_layers_pre = ["B1", "B2", "B3"]
    probe_layers_post = ["MidSplit", "B4", "B5", "B6", "Term"]
    feat_pre = {ln: [] for ln in probe_layers_pre}
    feat_post_s1 = {ln: [] for ln in probe_layers_post}
    feat_post_128 = {ln: [] for ln in probe_layers_post}
    ov_gid, ov_log_s1, ov_irm_s1 = [], [], []

    with torch.inference_mode():
        for idx in tqdm(range(200), desc="EXP5 Diagnostic"):
            item = te_ds[idx]
            b = {k: (v.unsqueeze(0).to(dev) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
            v_idx = get_valid_indices_safe(b, dev)
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=10)
            rep = [int(g[0]) for g in grps]
            cache.clear()
            out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
            Tf, Ff = cache["tf_shape"]
            tot_gt = (item["anechoic_all"] + item["reverb_all"]).numpy()

            for d_i, grp in enumerate(grps):
                est = (out["anechoic_obj"][d_i] + out["reverb_obj"][d_i]).cpu().numpy()  # [2, 4, L]
                probs = torch.sigmoid(out["act_obj"][d_i]).cpu().numpy()  # [2, 40]
                e0, e1 = np.sum(est[0]**2), np.sum(est[1]**2)
                hi = max(e0, e1) + 1e-12
                slot_active = {
                    "max>0.5": (probs.max(axis=-1) > 0.5).sum(),
                    "frames>=3(>0.5)": ((probs > 0.5).sum(axis=-1) >= 3).sum(),
                    "mean>0.15": (probs.mean(axis=-1) > 0.15).sum(),
                    "energy>-15dB": (np.array([10*np.log10((e0+1e-12)/hi), 10*np.log10((e1+1e-12)/hi)]) > -15.0).sum(),
                }
                if len(grp) == 1:
                    for k, v in slot_active.items():
                        cnt_rules[k][1] += 1
                        if v == 1: cnt_rules[k][0] += 1
                else:
                    for k, v in slot_active.items():
                        ov_cnt_rules[k][1] += 1
                        if v == 2: ov_cnt_rules[k][0] += 1

                    sa, sb = int(grp[0]), int(grp[1])
                    if np.sum(tot_gt[sb]**2) > np.sum(tot_gt[sa]**2):
                        sa, sb = sb, sa  # sa=dominant(s0), sb=weak(s1)
                    g0, g1 = tot_gt[sa], tot_gt[sb]
                    # PIT match by SI-SNR
                    s_00 = sisnr_4ch_np(est[0], g0) + sisnr_4ch_np(est[1], g1)
                    s_01 = sisnr_4ch_np(est[0], g1) + sisnr_4ch_np(est[1], g0)
                    p0, p1 = (0, 1) if s_00 >= s_01 else (1, 0)

                    ild_s0.append(ild_err_4ch(est[p0], g0))
                    ild_s1.append(ild_err_4ch(est[p1], g1))
                    gain_db_s0.append(10.0 * np.log10((np.sum(est[p0]**2) + 1e-12) / (np.sum(g0**2) + 1e-12)))
                    gain_db_s1.append(10.0 * np.log10((np.sum(est[p1]**2) + 1e-12) / (np.sum(g1**2) + 1e-12)))
                    for e_s, g_s in [(est[p0], g0), (est[p1], g1)]:
                        tg, tc = itd_gcc_and_cc(e_s, g_s)
                        itd_gcc_list.append(tg); itd_cc_list.append(tc)

                    if idx < 120:
                        m0 = wav_to_grid_mag(torch.from_numpy(g0).to(dev), Tf, Ff)
                        m1 = wav_to_grid_mag(torch.from_numpy(g1).to(dev), Tf, Ff)
                        ov_gid.append(np.full(64, idx, dtype=np.int32))
                        ov_log_s1.append(np.log1p(m1 * 10.0))
                        ov_irm_s1.append(m1 / (m0 + m1 + 1e-6))
                        for ln in probe_layers_pre:
                            feat_pre[ln].append(cache[ln][d_i])
                        for ln in probe_layers_post:
                            z2 = cache[ln][d_i]  # [2, 64, 64]
                            feat_post_s1[ln].append(z2[p1])
                            feat_post_128[ln].append(np.concatenate([z2[0], z2[1]], axis=-1))

    for h in hooks: h.remove()

    ild_all = np.array(ild_s0 + ild_s1)
    g0_arr, g1_arr = np.array(gain_db_s0), np.array(gain_db_s1)
    itd_g, itd_c = np.array(itd_gcc_list), np.array(itd_cc_list)

    print("\n" + "="*88)
    print(" [DIAG 1] OVERLAP ILD & AMPLITUDE COLLAPSE ANATOMY (N=200 clips)")
    print("="*88)
    print(f"  ILD Error (All): Mean={ild_all.mean():.3f} dB | Median={np.median(ild_all):.3f} dB | P90={np.percentile(ild_all,90):.3f} | >1.0 dB: {(ild_all>1.0).mean()*100:.1f}%")
    print(f"  ILD Error (s0 Dominant): Mean={np.mean(ild_s0):.3f} | Median={np.median(ild_s0):.3f} dB")
    print(f"  ILD Error (s1 Weak)    : Mean={np.mean(ild_s1):.3f} | Median={np.median(ild_s1):.3f} dB")
    print(f"  Output/GT Gain (s0): Median={np.median(g0_arr):+.2f} dB | <-10dB collapse: {(g0_arr<-10).mean()*100:.1f}%")
    print(f"  Output/GT Gain (s1): Median={np.median(g1_arr):+.2f} dB | <-10dB collapse: {(g1_arr<-10).mean()*100:.1f}%")

    print("\n" + "="*88)
    print(" [DIAG 2] OVERLAP ITD OUTLIER & ENERGY-CC CHECK (vs EXP 2: 9.75 / 5.29% / 450.0)")
    print("="*88)
    print(f"  ITD_gccphat: Mean={itd_g.mean():.3f} us | Median={np.median(itd_g):.3f} us | >50us Outliers={(itd_g>50).mean()*100:.2f}%")
    print(f"  ITD_energy_cc: Mean={itd_c.mean():.2f} us")

    print("\n" + "="*88)
    print(" [DIAG 3] REALISTIC COUNTING ACCURACY BY RULE (N=200 clips)")
    print("="*88)
    for k in cnt_rules:
        sa = 100.0 * cnt_rules[k][0] / max(1, cnt_rules[k][1])
        oa = 100.0 * ov_cnt_rules[k][0] / max(1, ov_cnt_rules[k][1])
        print(f"  Rule [{k:16s}]: Single Acc = {sa:5.1f}% | Overlap Acc = {oa:5.1f}%")

    gid = np.concatenate(ov_gid)
    y_log = np.concatenate(ov_log_s1)
    y_irm = np.concatenate(ov_irm_s1)

    print("\n" + "="*88)
    print(" [DIAG 4] POST-TRAINING LINEAR PROBE R2 (vs EXP 2 B6: s1 LogMag=0.2782, s1 IRM=0.0092)")
    print("="*88)
    print("| Layer | Probe R2: s1 LogMag (64d Slot) | Probe R2: s1 IRM (64d Slot) | Probe R2: s1 IRM (128d Both) |")
    print("| :---: | :---: | :---: | :---: |")
    for ln in probe_layers_pre:
        X = np.concatenate(feat_pre[ln], axis=0)
        print(f"| {ln:8s} | {ridge_cv_r2(X, y_log, gid):.4f} | {ridge_cv_r2(X, y_irm, gid):.4f} | (Pre-Split) |")
    for ln in probe_layers_post:
        X64 = np.concatenate(feat_post_s1[ln], axis=0)
        X128 = np.concatenate(feat_post_128[ln], axis=0)
        print(f"| {ln:8s} | {ridge_cv_r2(X64, y_log, gid):.4f} | {ridge_cv_r2(X64, y_irm, gid):.4f} | {ridge_cv_r2(X128, y_irm, gid):.4f} |")

if __name__ == "__main__":
    run_diag()
