import os, sys, gc, json, math, torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from itertools import combinations
from tqdm import tqdm

from src.models.deepasa.tse_sed import TSE
from src.models.deepasa.tse_sed_v3 import TSE_V3
from src.training.metric.tse_metrics import final_metrics
from src.training.metric.utils import delta_ITD_cc as itd_cc
from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import build_experiment_model, get_valid_indices_safe

INIT_CKPT_UFA0 = "../ckpts/tse_obj_splitter_full_ufa0_tr10000/best.ckpt"
INIT_CKPT_UFA2 = "../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt"

def microbatch_fwd(mod):
    orig = mod.forward
    def wrapped(x, *a, **kw):
        if isinstance(x, torch.Tensor) and x.shape[0] > 1 and not a and not kw:
            outs = [orig(x[i:i+1]) for i in range(x.shape[0])]
            if isinstance(outs[0], torch.Tensor):
                return torch.cat(outs, dim=0)
            if isinstance(outs[0], tuple):
                return tuple(
                    torch.cat([o[k] for o in outs], dim=0) if isinstance(outs[0][k], torch.Tensor) else outs[0][k]
                    for k in range(len(outs[0]))
                )
        return orig(x, *a, **kw)
    mod.forward = wrapped

def merge_lora_for_eval(model):
    for mod in model.modules():
        if type(mod).__name__ == "LoRALinear" and hasattr(mod, "weight"):
            with torch.no_grad():
                mod.weight.data.add_(torch.matmul(mod.lora_B, mod.lora_A) * mod.scale)
            del mod.lora_A, mod.lora_B
            mod.forward = lambda x, _m=mod: F.linear(x, _m.weight, _m.bias)

def apply_eval_mem_guard(base_m, is_v3=False):
    for blk in base_m.blocks:
        if not isinstance(blk, nn.Identity):
            microbatch_fwd(blk)
    if not isinstance(base_m.object_splitter, nn.Identity):
        microbatch_fwd(base_m.object_splitter)
    for cname in ["ane_conv", "rev_conv"]:
        cmod = getattr(base_m, cname, None)
        if cmod is not None:
            microbatch_fwd(cmod.mask_estimator if hasattr(cmod, "mask_estimator") else cmod)
    if hasattr(base_m, "onoff_decoder") and base_m.onoff_decoder is not None:
        microbatch_fwd(base_m.onoff_decoder)

def load_named_model(key, dev):
    torch.backends.cudnn.benchmark = False
    cpu = torch.device("cpu")
    if key == "soundcompass":
        m = TSE(
            n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
            n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
            n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
            dropout=0.1, eps=1e-5, n_obj=1, use_noise_decoder=False
        )
        m.object_splitter = nn.Identity()
        ck = torch.load("../ckpts/tse_sphe_harm_sed/last.ckpt", map_location="cpu", weights_only=False)
        raw_sd = ck.get("state_dict", ck)
        msd = m.state_dict()
        clean_sd = {}
        for k, v in raw_sd.items():
            cands = [k, k.replace("model.", "", 1), k.replace("audionet.", "", 1), k.replace("module.", "", 1)]
            if "." in k: cands.append(k.split(".", 1)[1])
            for c in cands:
                if c in msd and msd[c].shape == v.shape:
                    clean_sd[c] = v; break
                mc = c.replace("onoff_decoder.sed_head", "onoff_decoder.fc_sed").replace("onoff_decoder.asp_attn", "onoff_decoder.attn")
                if mc in msd and msd[mc].shape == v.shape:
                    clean_sd[mc] = v; break
        m.load_state_dict(clean_sd, strict=False)
        for p in m.parameters(): p.requires_grad = False
        apply_eval_mem_guard(m, is_v3=False)
        return m.to(dev).eval()

    if key in ["exp1", "exp2", "exp3", "exp4"]:
        cfg = {
            "exp1": ("exp1_splitter", "../ckpts/tse_slide_exp1_splitter_equal_tr10000/best.ckpt"),
            "exp2": ("exp2_full_ft",  "../ckpts/tse_slide_exp2_full_ft_equal_tr10000/best.ckpt"),
            "exp3": ("exp3_lora_ft",  "../ckpts/tse_slide_exp3_lora_ft_equal_tr10000/best.ckpt"),
            "exp4": ("exp4_lora_f",   "../ckpts/tse_slide_exp4_lora_f_equal_tr10000/best.ckpt"),
        }[key]
        m = build_experiment_model(cfg[0], INIT_CKPT_UFA0, cpu, lora_r=8, lora_alpha=16.0)
        ck = torch.load(cfg[1], map_location="cpu", weights_only=False)
        sd = {k.replace("module.", "", 1): v for k, v in ck.get("state_dict", ck).items()}
        m.load_state_dict(sd, strict=True)
        merge_lora_for_eval(m)
        for p in m.parameters(): p.requires_grad = False
        apply_eval_mem_guard(m, is_v3=False)
        return m.to(dev).eval()

    if key == "exp5":
        m = TSE_V3(
            n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
            n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
            n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
            dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
        )
        m.load_checkpoint_and_upgrade(INIT_CKPT_UFA2, "cpu")
        ck = torch.load("../ckpts/tse_slide_exp5_v3_full_ft_equal_tr10000/best.ckpt", map_location="cpu", weights_only=False)
        sd = {k.replace("module.", "", 1): v for k, v in ck.get("state_dict", ck).items()}
        m.load_state_dict(sd, strict=True)
        for p in m.parameters(): p.requires_grad = False
        apply_eval_mem_guard(m.base, is_v3=True)
        return m.to(dev).eval()

def extract_dir_est(out, d_i):
    if "anechoic_obj" in out and out["anechoic_obj"] is not None:
        ea, er = out["anechoic_obj"][d_i], out["reverb_obj"][d_i]
    else:
        a_t, r_t = out["anechoic"], out["reverb"]
        if a_t.dim() == 4 and a_t.shape[0] == 1:
            ea, er = a_t[0, d_i], r_t[0, d_i]
        else:
            ea, er = a_t[d_i], r_t[d_i]
    if ea.dim() == 2:
        ea, er = ea.unsqueeze(0), er.unsqueeze(0)
    return ea, er

def compute_itd_cc_avg(est_tot, gt_tot, fs=16000):
    # GPU FFT exact linear cross-correlation across all 6 mic pairs simultaneously
    B, M, L = est_tot.shape
    nfft = 1 << (2 * L - 1).bit_length()
    max_lag = int(math.ceil(fs * 0.002))  # +/- 2ms physical array window (32 samples) & full-lag check
    p_i = [0, 0, 0, 1, 1, 2]
    p_j = [1, 2, 3, 2, 3, 3]
    def get_lags(sig):
        S = torch.fft.rfft(sig.double(), n=nfft, dim=-1)
        cc = torch.fft.irfft(S[:, p_i] * torch.conj(S[:, p_j]), n=nfft, dim=-1)
        cc_lin = torch.cat([cc[..., -(L - 1):], cc[..., :L]], dim=-1)
        return cc_lin.argmax(dim=-1) - (L - 1)
    diff_us = (get_lags(est_tot) - get_lags(gt_tot)).abs().double() * (1e6 / fs)
    return diff_us.mean(dim=-1)

def eval_pair_metrics(mix_b, e_ane, e_rev, g_ane, g_rev):
    B = g_ane.shape[0]
    res = final_metrics({"mixture": mix_b.expand(B, -1, -1)}, {"anechoic": e_ane, "reverb": e_rev}, {"anechoic": g_ane, "reverb": g_rev})
    cc = compute_itd_cc_avg(e_ane + e_rev, g_ane + g_rev, fs=16000)
    out = []
    for k in range(B):
        out.append([
            float(res["SNRi"][k].item()),
            float(res["SI-SNRi"][k].item()),
            float(res["ILD_avg"][k].item()),
            float(res["IPD_avg"][k].item()),
            float(res["ITD_gccphat_avg"][k].item()),
            float(cc[k].item()),
        ])
    return out

def sample_tf_grid(feat_4d, n_t=8, n_f=8):
    # feat_4d: [B_dir, C, T, F] -> returns [B_dir, n_t*n_f, C] on CPU float32
    _, C, T, F_dim = feat_4d.shape
    ti = torch.linspace(0, T - 1, n_t, device=feat_4d.device).long()
    fi = torch.linspace(0, F_dim - 1, n_f, device=feat_4d.device).long()
    sub = feat_4d.index_select(2, ti).index_select(3, fi)  # [B_dir, C, n_t, n_f]
    return sub.permute(0, 2, 3, 1).reshape(feat_4d.shape[0], n_t * n_f, C).detach().cpu().float().numpy()

def run_smoke():
    torch.cuda.set_per_process_memory_fraction(0.16, 0)
    dev = torch.device("cuda:0")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    for k in ["soundcompass", "exp1", "exp4", "exp5"]:
        m = load_named_model(k, dev)
        if k == "exp5":
            btypes = [type(b).__name__ for b in m.base.blocks]
            print(f"[ARCH INFO] EXP5 base.blocks ({len(btypes)}): {btypes}", flush=True)
        with torch.inference_mode():
            item = te_ds[0]
            b = {x: item[x].unsqueeze(0).to(dev) for x in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]}
            v_idx = get_valid_indices_safe(b, dev)
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=10)
            rep = [g[0] for g in grps]
            out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
            ea, er = extract_dir_est(out, 0)
            s0 = grps[0][0]
            ga, gr = b["anechoic_all"][:, s0], b["reverb_all"][:, s0]
            pm = eval_pair_metrics(b["mixture"], ea[0:1], er[0:1], ga, gr)
        pk = torch.cuda.max_memory_allocated(dev) / (1024**3)
        print(f"[SMOKE OK] {k:12s} | Peak VRAM: {pk:.2f} GiB | sample ITD_gcc={pm[0][4]:.2f}, ITD_cc={pm[0][5]:.4f}", flush=True)
        del m, out; gc.collect(); torch.cuda.empty_cache()

def run_itd_worker(rk, ws, n_clips=200):
    torch.cuda.set_per_process_memory_fraction(0.16, 0)
    dev = torch.device("cuda:0")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    indices = list(range(rk, n_clips, ws))

    all_records = {k: {"sg": [], "ov": []} for k in ["raw_mix", "oracle_sum", "soundcompass", "exp1", "exp2", "exp3", "exp4", "exp5"]}

    # 1. Model-free baselines (Raw Mixture & Oracle Same-DoA Unseparated Sum)
    with torch.inference_mode():
        for idx in (tqdm(indices, desc="Baselines (Mix/Oracle)") if rk == 0 else indices):
            item = te_ds[idx]
            b = {x: item[x].unsqueeze(0).to(dev) for x in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all", "time_cls_label"]}
            v_idx = get_valid_indices_safe(b, dev)
            if v_idx.numel() == 0: continue
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=10)
            mix_b = b["mixture"]
            for grp in grps:
                if len(grp) >= 2:
                    s0, s1 = grp[0], grp[1]
                    ga = torch.stack([b["anechoic_all"][0, s0], b["anechoic_all"][0, s1]], dim=0)
                    gr = torch.stack([b["reverb_all"][0, s0], b["reverb_all"][0, s1]], dim=0)
                    act0 = float((b["time_cls_label"][0, s0].sum(dim=-1 if b["time_cls_label"].shape[-1]==13 else 0) > 0).float().mean().item())
                    act1 = float((b["time_cls_label"][0, s1].sum(dim=-1 if b["time_cls_label"].shape[-1]==13 else 0) > 0).float().mean().item())
                    acts = [act0, act1]
                    # Raw mix
                    z2 = torch.zeros_like(ga)
                    rm = eval_pair_metrics(mix_b, mix_b.expand(2, -1, -1), z2, ga, gr)
                    # Oracle Same-DoA Sum (ane_0+ane_1, rev_0+rev_1)
                    osum_a = ga.sum(dim=0, keepdim=True).expand(2, -1, -1)
                    osum_r = gr.sum(dim=0, keepdim=True).expand(2, -1, -1)
                    om = eval_pair_metrics(mix_b, osum_a, osum_r, ga, gr)
                    for k_i in range(2):
                        if not any(math.isnan(x) or math.isinf(x) for x in rm[k_i]):
                            all_records["raw_mix"]["ov"].append(rm[k_i] + [acts[k_i]])
                        if not any(math.isnan(x) or math.isinf(x) for x in om[k_i]):
                            all_records["oracle_sum"]["ov"].append(om[k_i] + [acts[k_i]])

    # 2. Neural models sequentially
    for mkey in ["soundcompass", "exp1", "exp2", "exp3", "exp4", "exp5"]:
        m = load_named_model(mkey, dev)
        it = tqdm(indices, desc=f"ITD Eval [{mkey}]") if rk == 0 else indices
        with torch.inference_mode():
            for st, idx in enumerate(it):
                item = te_ds[idx]
                b = {x: item[x].unsqueeze(0).to(dev) for x in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all", "time_cls_label"]}
                v_idx = get_valid_indices_safe(b, dev)
                if v_idx.numel() == 0: continue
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
                        act0 = float((b["time_cls_label"][0, s0].sum(dim=-1 if b["time_cls_label"].shape[-1]==13 else 0) > 0).float().mean().item())
                        act1 = float((b["time_cls_label"][0, s1].sum(dim=-1 if b["time_cls_label"].shape[-1]==13 else 0) > 0).float().mean().item())
                        acts = [act0, act1]
                        if ea.shape[0] == 1:
                            chosen = eval_pair_metrics(mix_b, ea.expand(2, -1, -1), er.expand(2, -1, -1), ga, gr)
                        else:
                            p0 = eval_pair_metrics(mix_b, ea[[0, 1]], er[[0, 1]], ga, gr)
                            p1 = eval_pair_metrics(mix_b, ea[[1, 0]], er[[1, 0]], ga, gr)
                            chosen = p0 if (p0[0][1] + p0[1][1]) >= (p1[0][1] + p1[1][1]) else p1
                        for k_i in range(2):
                            if not any(math.isnan(x) or math.isinf(x) for x in chosen[k_i]):
                                all_records[mkey]["ov"].append(chosen[k_i] + [acts[k_i]])
                    else:
                        s0 = grp[0]
                        ga, gr = b["anechoic_all"][:, s0], b["reverb_all"][:, s0]
                        act0 = float((b["time_cls_label"][0, s0].sum(dim=-1 if b["time_cls_label"].shape[-1]==13 else 0) > 0).float().mean().item())
                        if ea.shape[0] == 1:
                            chosen = eval_pair_metrics(mix_b, ea[0:1], er[0:1], ga, gr)[0]
                        else:
                            p0 = eval_pair_metrics(mix_b, ea[0:1], er[0:1], ga, gr)[0]
                            p1 = eval_pair_metrics(mix_b, ea[1:2], er[1:2], ga, gr)[0]
                            chosen = p0 if p0[1] >= p1[1] else p1
                        if not any(math.isnan(x) or math.isinf(x) for x in chosen):
                            all_records[mkey]["sg"].append(chosen + [act0])
                if st % 25 == 0:
                    torch.cuda.empty_cache()
        del m; gc.collect(); torch.cuda.empty_cache()

    with open(f"mentor_itd_part{rk}.json", "w") as f:
        json.dump(all_records, f)

def run_cka_worker(rk, ws, n_clips=120):
    torch.cuda.set_per_process_memory_fraction(0.16, 0)
    dev = torch.device("cuda:0")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    indices = list(range(rk, n_clips, ws))

    # Pre-scan clips to identify valid overlapped & single groups deterministically
    clip_meta = []
    for idx in indices:
        item = te_ds[idx]
        cls_b = item["cls_label"]
        tot_b = item["anechoic_all"] + item["reverb_all"]
        valid = (cls_b.sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if v_idx.numel() == 0: continue
        grps = group_sources_by_doa(item["sh_label"][v_idx], v_idx, max_groups=10)
        ov_list = []
        sg_list = []
        for d_i, grp in enumerate(grps):
            if len(grp) >= 2:
                s_a, s_b = int(grp[0]), int(grp[1])
                e_a = float(tot_b[s_a].pow(2).sum().item())
                e_b = float(tot_b[s_b].pow(2).sum().item())
                # Order s0 = Dominant (higher energy), s1 = Secondary (lower energy)
                if e_b > e_a: s_a, s_b = s_b, s_a
                ov_list.append((d_i, s_a, s_b))
            else:
                sg_list.append((d_i, int(grp[0])))
        if ov_list or sg_list:
            clip_meta.append((idx, [int(g[0]) for g in grps], ov_list, sg_list))

    saved_feats = {}

    for mkey in ["exp1", "exp2", "exp3", "exp4", "exp5"]:
        m = load_named_model(mkey, dev)
        base_m = m.base if mkey == "exp5" else m
        cache = {}
        hooks = []

        # Hook input to blocks[0] as Layer 0 (Fusion out)
        def pre_b0(mod, inp):
            cache["L0"] = sample_tf_grid(inp[0])
        hooks.append(base_m.blocks[0].register_forward_pre_hook(pre_b0))

        active_b = []
        for b_i, blk in enumerate(base_m.blocks):
            if isinstance(blk, nn.Identity):
                continue
            bname = f"B{b_i+1}"
            active_b.append(bname)
            def make_hk(name):
                return lambda mod, inp, out: cache.__setitem__(name, sample_tf_grid(out))
            hooks.append(blk.register_forward_hook(make_hk(bname)))

        if mkey == "exp5":
            def post_hk(mod, inp, out):
                cache.setdefault("PostFA_list", []).append(sample_tf_grid(out))
            hooks.append(base_m.object_splitter.post_split_mamba.register_forward_hook(post_hk))

        layer_names = ["L0"] + active_b
        buf = {
            "mix_ov": {ln: [] for ln in layer_names},
            "mix_sg": {ln: [] for ln in layer_names},
        }
        need_clean = mkey in ["exp1", "exp2", "exp5"]
        if need_clean:
            buf["s0_ov"] = {ln: [] for ln in layer_names}
            buf["s1_ov"] = {ln: [] for ln in layer_names}
        if mkey == "exp5":
            buf["post_slot_dom"] = []
            buf["post_slot_sec"] = []

        it = tqdm(clip_meta, desc=f"CKA Hooks [{mkey}]") if rk == 0 else clip_meta
        with torch.inference_mode():
            for idx, rep, ov_list, sg_list in it:
                item = te_ds[idx]
                mix = item["mixture"].unsqueeze(0).to(dev)
                cls_l = item["cls_label"].unsqueeze(0).to(dev)
                sh_l = item["sh_label"].unsqueeze(0).to(dev)

                cache.clear()
                out_mix = m({"mixture": mix, "cls_label": cls_l[:, rep], "sh_label": sh_l[:, rep]})

                for d_i, s_dom, s_sec in ov_list:
                    for ln in layer_names:
                        buf["mix_ov"][ln].append(cache[ln][d_i])
                    if mkey == "exp5" and "PostFA_list" in cache:
                        ea, er = extract_dir_est(out_mix, d_i)
                        est_tot = (ea + er).cpu()
                        gt_dom = item["anechoic_all"][s_dom] + item["reverb_all"][s_dom]
                        c0 = float((est_tot[0] * gt_dom).sum().item())
                        c1 = float((est_tot[1] * gt_dom).sum().item())
                        pfa = np.concatenate(cache["PostFA_list"], axis=0).reshape(-1, 2, 64, 64)[d_i]
                        if c0 >= c1:
                            buf["post_slot_dom"].append(pfa[0])
                            buf["post_slot_sec"].append(pfa[1])
                        else:
                            buf["post_slot_dom"].append(pfa[1])
                            buf["post_slot_sec"].append(pfa[0])

                for d_i, _ in sg_list[:2]:
                    for ln in layer_names:
                        buf["mix_sg"][ln].append(cache[ln][d_i])

                if need_clean and ov_list:
                    for d_i, s_dom, s_sec in ov_list:
                        wav_dom = (item["anechoic_all"][s_dom] + item["reverb_all"][s_dom]).unsqueeze(0).to(dev)
                        wav_sec = (item["anechoic_all"][s_sec] + item["reverb_all"][s_sec]).unsqueeze(0).to(dev)
                        r_d = [rep[d_i]]
                        cache.clear()
                        _ = m({"mixture": wav_dom, "cls_label": cls_l[:, r_d], "sh_label": sh_l[:, r_d]})
                        for ln in layer_names:
                            buf["s0_ov"][ln].append(cache[ln][0])
                        cache.clear()
                        _ = m({"mixture": wav_sec, "cls_label": cls_l[:, r_d], "sh_label": sh_l[:, r_d]})
                        for ln in layer_names:
                            buf["s1_ov"][ln].append(cache[ln][0])

        for h in hooks: h.remove()
        # Stack arrays compactly
        packed = {}
        for grp_k, sub_d in buf.items():
            if isinstance(sub_d, dict):
                packed[grp_k] = {ln: np.concatenate(arrs, axis=0) for ln, arrs in sub_d.items() if len(arrs) > 0}
            elif len(sub_d) > 0:
                packed[grp_k] = np.concatenate(sub_d, axis=0)
        saved_feats[mkey] = packed
        del m; gc.collect(); torch.cuda.empty_cache()

    np.savez_compressed(f"mentor_cka_part{rk}.npz", **{
        f"{mk}__{gk}__{lk}": arr
        for mk, gd in saved_feats.items()
        for gk, ld in gd.items()
        for lk, arr in (ld.items() if isinstance(ld, dict) else [("flat", ld)])
    })

def sim_metrics_4(X, Y):
    # X (reference), Y: [N, D]
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    xty = Xc.T @ Yc
    xtx = Xc.T @ Xc
    yty = Yc.T @ Yc
    cka = float(np.sum(xty ** 2) / (np.linalg.norm(xtx, "fro") * np.linalg.norm(yty, "fro") + 1e-12))

    Ux, Sx, _ = np.linalg.svd(Xc, full_matrices=False)
    Uy, Sy, _ = np.linalg.svd(Yc, full_matrices=False)

    vx = np.cumsum(Sx ** 2) / (np.sum(Sx ** 2) + 1e-12)
    vy = np.cumsum(Sy ** 2) / (np.sum(Sy ** 2) + 1e-12)
    kx = min(Ux.shape[1], max(1, int(np.searchsorted(vx, 0.99)) + 1))
    ky = min(Uy.shape[1], max(1, int(np.searchsorted(vy, 0.99)) + 1))
    sv_c = np.clip(np.linalg.svd(Ux[:, :kx].T @ Uy[:, :ky], compute_uv=False), 0.0, 1.0)
    svcca = float(np.mean(sv_c))

    rx = Sx > (1e-6 * Sx[0] + 1e-12)
    ry = Sy > (1e-6 * Sy[0] + 1e-12)
    Ux_r, Uy_r = Ux[:, rx], Uy[:, ry]
    P, cca_c, _ = np.linalg.svd(Ux_r.T @ Uy_r, full_matrices=False)
    cca_c = np.clip(cca_c, 0.0, 1.0)
    cca = float(np.mean(cca_c))

    Hx = Ux_r @ P  # [N, r_min]
    alpha = np.sum(np.abs(Hx.T @ Xc), axis=1)
    pwcca = float(np.sum(alpha * cca_c) / (np.sum(alpha) + 1e-12))
    return {"CKA": cka, "CCA": cca, "SVCCA": svcca, "PwCCA": pwcca}

def generate_report():
    # --- PART 1: ITD & SPATIAL PARADOX REPORT ---
    p0 = json.load(open("mentor_itd_part0.json"))
    p1 = json.load(open("mentor_itd_part1.json"))
    order = [
        ("raw_mix",      "Raw Mixture (4ch Input)"),
        ("oracle_sum",   "Oracle Same-DoA Sum (s0+s1)"),
        ("soundcompass", "SoundCompass (Baseline)"),
        ("exp1",         "EXP 1 (Splitter Only)"),
        ("exp2",         "EXP 2 (Full FT 6+0)"),
        ("exp3",         "EXP 3 (LoRA F+T)"),
        ("exp4",         "EXP 4 (LoRA F-Only)"),
        ("exp5",         "EXP 5 (V3: 5+1 + CrossSlot)"),
    ]

    # Check if ITD_cc is in seconds and convert to us if needed
    sample_cc = np.array([r[5] for r in (p0["exp5"]["ov"] + p1["exp5"]["ov"])])
    cc_scale = 1.0

    print("\n" + "=" * 98)
    print(" [ANALYSIS 1] OVERLAPPED DoA — ITD OUTLIER & BASELINE SPATIAL PARADOX BREAKDOWN (N=200 clips)")
    print("=" * 98)
    print("| Model / Signal | SI-SNRi | ILD | IPD | ITD_gcc Mean | Median | P90 | P95 | P99 | >50us(%) | >200us(%) | ITD_cc Mean |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    itd_plot_data = {}
    for k, label in order:
        rows = np.array(p0[k]["ov"] + p1[k]["ov"], dtype=np.float64)
        sisnri = np.mean(rows[:, 1])
        ild_v = np.mean(rows[:, 2])
        ipd_v = np.mean(rows[:, 3])
        gcc = rows[:, 4]
        cc_v = rows[:, 5] * cc_scale
        acts = rows[:, 6]
        itd_plot_data[k] = (label, gcc, cc_v, acts, sisnri)
        print(
            f"| {label} | {sisnri:.3f} | {ild_v:.3f} | {ipd_v:.3f} | "
            f"{np.mean(gcc):.3f} | {np.median(gcc):.3f} | {np.percentile(gcc,90):.2f} | "
            f"{np.percentile(gcc,95):.2f} | {np.percentile(gcc,99):.1f} | "
            f"{100.0*np.mean(gcc>50.0):.2f}% | {100.0*np.mean(gcc>200.0):.2f}% | {np.mean(cc_v):.3f} |"
        )

    print("\n--- [EXP 4 vs EXP 3 vs EXP 5: Sparse-Activity (<40% active frames) vs Dense-Activity (>=40%) ITD_gcc Mean] ---")
    for k in ["soundcompass", "exp1", "exp2", "exp3", "exp4", "exp5"]:
        label, gcc, _, acts, _ = itd_plot_data[k]
        m_sparse = np.mean(gcc[acts < 0.40]) if np.any(acts < 0.40) else float("nan")
        m_dense = np.mean(gcc[acts >= 0.40]) if np.any(acts >= 0.40) else float("nan")
        trim95 = np.mean(gcc[gcc <= np.percentile(gcc, 95)])
        print(f"  * {label:28s}: Sparse(<40% act) Mean={m_sparse:7.2f} us | Dense(>=40% act) Mean={m_dense:6.2f} us | 95%-Trimmed Mean={trim95:5.2f} us")

    # --- PART 2: CKA / CCA / SVCCA / PwCCA REPORT ---
    z0 = np.load("mentor_cka_part0.npz")
    z1 = np.load("mentor_cka_part1.npz")
    feats = {}
    for key in z0.files:
        mk, gk, lk = key.split("__")
        feats.setdefault(mk, {}).setdefault(gk, {})[lk] = np.concatenate([z0[key], z1[key]], axis=0)

    layers = ["L0", "B1", "B2", "B3", "B4", "B5", "B6"]
    layers = [l for l in layers if l in feats["exp1"]["mix_ov"]]
    N_tok = feats["exp1"]["mix_ov"]["L0"].shape[0]

    print("\n" + "=" * 98)
    print(f" [ANALYSIS 2-A] PRETRAINED BACKBONE (EXP 1): CLEAN SOURCE SUBSPACE SURVIVAL IN MIXTURE (Tokens N={N_tok}, D=64)")
    print("=" * 98)
    print("| Layer | Dom(s0) CKA / PwCCA | Weak(s1) CKA / SVCCA / PwCCA | Superposition(s0+s1) CKA / SVCCA / PwCCA |")
    print("| :---: | :---: | :---: | :---: |")

    curve_dom_pw, curve_sec_pw, curve_sup_pw, curve_sec_cka = [], [], [], []
    for ln in layers:
        f_mix = feats["exp1"]["mix_ov"][ln]
        f_s0  = feats["exp1"]["s0_ov"][ln]
        f_s1  = feats["exp1"]["s1_ov"][ln]
        m_dom = sim_metrics_4(f_s0, f_mix)
        m_sec = sim_metrics_4(f_s1, f_mix)
        m_sup = sim_metrics_4(f_s0 + f_s1, f_mix)
        curve_dom_pw.append(m_dom["PwCCA"])
        curve_sec_pw.append(m_sec["PwCCA"])
        curve_sup_pw.append(m_sup["PwCCA"])
        curve_sec_cka.append(m_sec["CKA"])
        print(
            f"| {ln:4s} | {m_dom['CKA']:.4f} / {m_dom['PwCCA']:.4f} | "
            f"{m_sec['CKA']:.4f} / {m_sec['SVCCA']:.4f} / {m_sec['PwCCA']:.4f} | "
            f"{m_sup['CKA']:.4f} / {m_sup['SVCCA']:.4f} / {m_sup['PwCCA']:.4f} |"
        )

    # Post-Split Block 6 comparison on EXP 5 vs Shared B6 on EXP 1 & EXP 2
    if "post_slot_sec" in feats["exp5"]:
        p_dom = feats["exp5"]["post_slot_dom"]["flat"]
        p_sec = feats["exp5"]["post_slot_sec"]["flat"]
        last_b = [l for l in layers if l.startswith("B")][-1]
        exp5_s0_ref = feats["exp1"]["s0_ov"][last_b]
        exp5_s1_ref = feats["exp1"]["s1_ov"][last_b]
        m_exp2_sec = sim_metrics_4(feats["exp2"]["s1_ov"][last_b], feats["exp2"]["mix_ov"][last_b])
        m_exp5_post_dom = sim_metrics_4(exp5_s0_ref, p_dom)
        m_exp5_post_sec = sim_metrics_4(exp5_s1_ref, p_sec)
        print("\n--- [WHY POST-SPLIT BLOCK 6 WORKS: Secondary Source (s1) Alignment at Final Block] ---")
        print(f"  * EXP 1 Shared {last_b} (Mix vs Clean s1): CKA={curve_sec_cka[-1]:.4f} | PwCCA={curve_sec_pw[-1]:.4f}")
        print(f"  * EXP 2 Shared {last_b} (Mix vs Clean s1): CKA={m_exp2_sec['CKA']:.4f} | SVCCA={m_exp2_sec['SVCCA']:.4f} | PwCCA={m_exp2_sec['PwCCA']:.4f}")
        print(f"  * EXP 5 Post-Split FA (Slot_s1 vs s1): CKA={m_exp5_post_sec['CKA']:.4f} | SVCCA={m_exp5_post_sec['SVCCA']:.4f} | PwCCA={m_exp5_post_sec['PwCCA']:.4f}")
        print(f"  * EXP 5 Post-Split FA (Slot_s0 vs s0): CKA={m_exp5_post_dom['CKA']:.4f} | SVCCA={m_exp5_post_dom['SVCCA']:.4f} | PwCCA={m_exp5_post_dom['PwCCA']:.4f}")

    print("\n" + "=" * 98)
    print(" [ANALYSIS 2-B] BLOCK-WISE REPRESENTATION SIMILARITY vs PRETRAINED BACKBONE (Overlapped DoA)")
    print("   (Lower similarity = Larger adaptation/drift away from Pretrained single-source SoundCompass)")
    print("=" * 98)
    print("| Layer | EXP2 (Full FT) CKA / CCA / SVCCA / PwCCA | EXP3 (LoRA FT) CKA / PwCCA | EXP4 (LoRA F) CKA / PwCCA | EXP5 (V3) CKA / PwCCA |")
    print("| :---: | :---: | :---: | :---: | :---: |")

    drift_curves = {k: {"CKA": [], "PwCCA": [], "SVCCA": []} for k in ["exp2", "exp3", "exp4", "exp5"]}
    for ln in layers:
        ref = feats["exp1"]["mix_ov"][ln]
        r2 = sim_metrics_4(ref, feats["exp2"]["mix_ov"][ln])
        r3 = sim_metrics_4(ref, feats["exp3"]["mix_ov"][ln])
        r4 = sim_metrics_4(ref, feats["exp4"]["mix_ov"][ln])
        r5 = sim_metrics_4(ref, feats["exp5"]["mix_ov"][ln]) if ln in feats["exp5"]["mix_ov"] else {"CKA": np.nan, "PwCCA": np.nan, "SVCCA": np.nan}
        for mk, rm in [("exp2", r2), ("exp3", r3), ("exp4", r4), ("exp5", r5)]:
            for st_k in ["CKA", "PwCCA", "SVCCA"]:
                drift_curves[mk][st_k].append(rm[st_k])
        print(
            f"| {ln:4s} | {r2['CKA']:.4f} / {r2['CCA']:.4f} / {r2['SVCCA']:.4f} / {r2['PwCCA']:.4f} | "
            f"{r3['CKA']:.4f} / {r3['PwCCA']:.4f} | {r4['CKA']:.4f} / {r4['PwCCA']:.4f} | "
            f"{r5['CKA']:.4f} / {r5['PwCCA']:.4f} |"
        )

    # Save publication plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Figure 1: ITD Mean vs Median vs Outlier Rate
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
        plot_keys = ["oracle_sum", "soundcompass", "exp1", "exp2", "exp3", "exp4", "exp5"]
        short_lbls = ["Oracle\nSum", "Baseline\n(SC)", "EXP 1\n(Split)", "EXP 2\n(FullFT)", "EXP 3\n(LoRA FT)", "EXP 4\n(LoRA F)", "EXP 5\n(V3)"]
        means = [np.mean(itd_plot_data[k][1]) for k in plot_keys]
        meds  = [np.median(itd_plot_data[k][1]) for k in plot_keys]
        cc_ms = [np.mean(itd_plot_data[k][2]) for k in plot_keys]
        out_r = [100.0 * np.mean(itd_plot_data[k][1] > 100.0) for k in plot_keys]

        x = np.arange(len(plot_keys))
        w = 0.26
        axes[0].bar(x - w, means, width=w, label="GCC-PHAT Mean (us)", color="#e05a47")
        axes[0].bar(x,     meds,  width=w, label="GCC-PHAT Median (us)", color="#3b7ea1")
        axes[0].bar(x + w, cc_ms, width=w, label="Energy-Weighted CC Mean (us)", color="#59a14f")
        axes[0].set_xticks(x); axes[0].set_xticklabels(short_lbls, fontsize=9)
        axes[0].set_ylabel("ITD Error (us)")
        axes[0].set_title("(a) Overlapped DoA: Mean vs Median vs Energy-CC ITD")
        axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)

        for k, nm, col in [("soundcompass", "Baseline (SC)", "#7f7f7f"), ("exp2", "EXP 2 (Full FT)", "#ff7f0e"),
                           ("exp3", "EXP 3 (LoRA F+T)", "#2ca02c"), ("exp4", "EXP 4 (LoRA F-Only)", "#d62728"),
                           ("exp5", "EXP 5 (V3)", "#1f77b4")]:
            vals = np.sort(np.clip(itd_plot_data[k][1], 0.1, 1500.0))
            cdf = np.arange(1, len(vals) + 1) / len(vals)
            axes[1].plot(vals, cdf, lw=2.0, label=nm, color=col)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("ITD_gccphat Error (us, log scale)")
        axes[1].set_ylabel("Empirical CDF")
        axes[1].set_title("(b) Heavy-Tail GCC-PHAT Peak-Jump Distribution")
        axes[1].legend(fontsize=8); axes[1].grid(True, which="both", alpha=0.3)
        plt.tight_layout()
        plt.savefig("mentor_fig1_itd_paradox.png")
        plt.close(fig)

        # Figure 2: Block-wise CKA & PwCCA curves
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
        lx = np.arange(len(layers))
        axes[0].plot(lx, curve_dom_pw, "o-", lw=2.2, label="Dominant Source (s0) PwCCA", color="#1f77b4")
        axes[0].plot(lx, curve_sup_pw, "s--", lw=2.0, label="Linear Superposition (s0+s1) PwCCA", color="#2ca02c")
        axes[0].plot(lx, curve_sec_pw, "D-", lw=2.2, label="Secondary Source (s1) PwCCA", color="#d62728")
        axes[0].set_xticks(lx); axes[0].set_xticklabels(layers)
        axes[0].set_ylabel("PwCCA Similarity")
        axes[0].set_title("(a) Pretrained Backbone: Source Subspace Survival Across Blocks")
        axes[0].legend(fontsize=8.5); axes[0].grid(True, alpha=0.3)

        for mk, nm, col, ls in [
            ("exp2", "EXP 2 (Full FT) vs Pretrained", "#d62728", "o-"),
            ("exp3", "EXP 3 (LoRA F+T) vs Pretrained", "#2ca02c", "s-"),
            ("exp4", "EXP 4 (LoRA F-Only) vs Pretrained", "#ff7f0e", "^--"),
            ("exp5", "EXP 5 (V3) vs Pretrained", "#1f77b4", "D-"),
        ]:
            axes[1].plot(lx, drift_curves[mk]["PwCCA"], ls, lw=2.0, label=f"{nm} (PwCCA)", color=col)
        axes[1].set_xticks(lx); axes[1].set_xticklabels(layers)
        axes[1].set_ylabel("PwCCA with Pretrained Backbone")
        axes[1].set_title("(b) Representation Drift Across FA Blocks (Inflection Point)")
        axes[1].legend(fontsize=8.5); axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("mentor_fig2_block_similarity.png")
        plt.close(fig)
        print("\n[SAVED PLOTS] mentor_fig1_itd_paradox.png, mentor_fig2_block_similarity.png", flush=True)
    except Exception as e:
        print(f"[PLOT WARNING] {e}", flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        run_smoke()
    elif mode == "itd":
        run_itd_worker(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "cka":
        run_cka_worker(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "report":
        generate_report()
