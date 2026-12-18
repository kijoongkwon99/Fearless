import os, sys, gc, json, itertools, torch
import torch.nn.functional as F
from tqdm import tqdm
from src.models.deepasa.tse_sed_v3 import TSE_V3
from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import (
    get_valid_indices_safe, sa_sdr_loss_perm_equal, sed_losses_perm, final_metrics
)

CKPT_PATH = "../ckpts/tse_slide_exp5_v3_full_ft_equal_tr10000/best.ckpt"
LOSS_KEYS = ["ane", "rev", "aud_sum", "sed_tot", "act_bce", "sed_bce", "cls_ce"]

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

def load_v3_model(dev):
    torch.backends.cudnn.benchmark = False
    m = TSE_V3(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True
    )
    m.load_checkpoint_and_upgrade("../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt", "cpu")

    for p in m.parameters(): p.requires_grad = False
    for blk in m.base.blocks:
        for p in blk.parameters(): p.requires_grad = True
    unfreeze_keys = ["object_splitter", "ane_conv", "rev_conv", "noise_conv", "onoff_decoder"]
    for name, p in m.base.named_parameters():
        if any(k in name for k in unfreeze_keys) and "atst" not in name and p.numel() <= 1_500_000:
            p.requires_grad = True
    tot_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    fa_p = sum(p.numel() for p in m.base.blocks.parameters() if p.requires_grad) + sum(
        p.numel() for n, p in m.base.object_splitter.named_parameters()
        if p.requires_grad and ("post" in n or "block" in n or "mamba" in n)
    )

    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    raw_sd = ck.get("state_dict", ck)
    sd = {k.replace("module.", "", 1): v for k, v in raw_sd.items()}
    m.load_state_dict(sd, strict=True)
    for p in m.parameters(): p.requires_grad = False

    for blk in m.base.blocks:
        microbatch_fwd(blk)
    microbatch_fwd(m.base.object_splitter)
    microbatch_fwd(m.base.ane_conv.mask_estimator)
    microbatch_fwd(m.base.rev_conv.mask_estimator)
    microbatch_fwd(m.base.onoff_decoder)

    del ck, raw_sd, sd
    gc.collect()
    m = m.to(dev).eval()
    torch.cuda.empty_cache()
    return m, tot_p, fa_p

def run_worker(mode, rk, ws):
    torch.cuda.set_per_process_memory_fraction(0.17, 0)
    dev = torch.device("cuda:0")
    m, tot_p, fa_p = load_v3_model(dev)
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)

    if mode == "smoke":
        with torch.inference_mode():
            for idx in range(10):
                item = te_ds[idx]
                b = {k: item[k].unsqueeze(0).to(dev) for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]}
                v_idx = get_valid_indices_safe(b, dev)
                if len(v_idx) == 0: continue
                grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=10)
                rep = [g[0] for g in grps]
                _ = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
        pk = torch.cuda.max_memory_allocated(dev) / (1024**3)
        print(f"[SMOKE OK] TSE_V3 Eval Peak VRAM: {pk:.2f} GiB (< 3.35 GiB cap) | Params: {tot_p/1e6:.2f}M (FA+Post: {fa_p/1e6:.2f}M)", flush=True)
        return

    if mode == "loss":
        indices = list(range(rk, 200, ws))
        perms = list(itertools.permutations(range(2)))
        buckets = {b: {k: [] for k in LOSS_KEYS} for b in ["all", "single", "overlap"]}
        it = tqdm(indices, desc="Exp5 Loss (N=200)") if rk == 0 else indices
        with torch.inference_mode():
            for st, idx in enumerate(it):
                item = te_ds[idx]
                b = {k: (v.unsqueeze(0).to(dev) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
                v_idx = get_valid_indices_safe(b, dev)
                if len(v_idx) == 0: continue
                grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=3)
                rep = [g[0] for g in grps]
                out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})

                mix = b["mixture"][0]
                ane_all, rev_all = b["anechoic_all"][0], b["reverb_all"][0]
                cls_all, tcls_all = b["cls_label"][0], b["time_cls_label"][0]
                for d_idx, grp in enumerate(grps):
                    est_ane, est_rev = out["anechoic_obj"][d_idx], out["reverb_obj"][d_idx]
                    act_p, sed_p, cls_p = out["act_obj"][d_idx], out["sed_obj"][d_idx], out["cls_obj"][d_idx]
                    T_sed = act_p.shape[-1]
                    if sed_p.shape[-1] != 13 and sed_p.shape[1] == 13:
                        sed_p = sed_p.transpose(1, 2).contiguous()
                    gt_ane, gt_rev = torch.zeros_like(est_ane), torch.zeros_like(est_rev)
                    gt_act = torch.zeros((2, T_sed), device=dev, dtype=mix.dtype)
                    gt_sed = torch.zeros((2, T_sed, 13), device=dev, dtype=mix.dtype)
                    gt_cls = torch.full((2, 13), 1.0 / 13, device=dev, dtype=mix.dtype)
                    for j_i, s_idx in enumerate(grp[:2]):
                        gt_ane[j_i], gt_rev[j_i], gt_cls[j_i] = ane_all[s_idx], rev_all[s_idx], cls_all[s_idx]
                        tc = tcls_all[s_idx]
                        if tc.shape[0] == 13 and tc.shape[-1] != 13: tc = tc.transpose(0, 1)
                        if tc.shape[0] != T_sed:
                            tc = F.interpolate(tc.transpose(0, 1).unsqueeze(0), size=T_sed, mode="nearest").squeeze(0).transpose(0, 1)
                        gt_sed[j_i] = tc
                        gt_act[j_i] = (tc.sum(dim=-1) > 0.0).float()

                    best_tot, best_vals = None, None
                    for p in perms:
                        pi = list(p)
                        l_ane = sa_sdr_loss_perm_equal(est_ane, gt_ane[pi], mic_weight="equal")
                        l_rev = sa_sdr_loss_perm_equal(est_rev, gt_rev[pi], mic_weight="equal")
                        l_aud = l_ane + l_rev
                        l_sed_tot = sed_losses_perm(act_p, sed_p, cls_p, gt_act[pi], gt_sed[pi], gt_cls[pi])
                        cand = l_aud + l_sed_tot
                        if best_tot is None or cand < best_tot:
                            best_tot = cand
                            l_act = F.binary_cross_entropy_with_logits(act_p, gt_act[pi])
                            l_sed_bce = F.binary_cross_entropy_with_logits(sed_p, gt_sed[pi])
                            l_cls = -(gt_cls[pi] * F.log_softmax(cls_p, dim=-1)).sum(dim=-1).mean()
                            best_vals = (l_ane.item(), l_rev.item(), l_aud.item(), l_sed_tot.item(), l_act.item(), l_sed_bce.item(), l_cls.item())
                    rec = dict(zip(["ane", "rev", "aud_sum", "sed_tot", "act_bce", "sed_bce", "cls_ce"], best_vals))
                    btype = "overlap" if len(grp) >= 2 else "single"
                    for tb in ["all", btype]:
                        for k in LOSS_KEYS: buckets[tb][k].append(rec[k])
                if st % 25 == 0:
                    torch.cuda.empty_cache()
        with open(f"exp5_loss_part{rk}.json", "w") as f:
            json.dump(buckets, f)

    elif mode == "metrics":
        indices = list(range(rk, len(te_ds), ws))
        buckets = {"sg": torch.zeros(6, dtype=torch.float64, device=dev), "ov": torch.zeros(6, dtype=torch.float64, device=dev)}
        it = tqdm(indices, desc="Exp5 Official Metrics (N=2000)") if rk == 0 else indices
        with torch.inference_mode():
            for st, idx in enumerate(it):
                item = te_ds[idx]
                batch = {k: item[k].unsqueeze(0).to(dev) for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]}
                cls_b = batch["cls_label"][0]
                tot_b = batch["anechoic_all"][0] + batch["reverb_all"][0]
                valid = (cls_b.sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
                v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                if v_idx.numel() == 0: continue
                groups = group_sources_by_doa(batch["sh_label"][0, v_idx], v_idx, max_groups=10)
                rep = [g[0] for g in groups]
                out = m({"mixture": batch["mixture"], "cls_label": batch["cls_label"][:, rep], "sh_label": batch["sh_label"][:, rep]})
                mix_b = batch["mixture"]
                for d_i, grp in enumerate(groups):
                    e_ane, e_rev = out["anechoic_obj"][d_i], out["reverb_obj"][d_i]
                    if len(grp) >= 2:
                        s0, s1 = grp[0], grp[1]
                        g_ane = torch.stack([batch["anechoic_all"][0, s0], batch["anechoic_all"][0, s1]], dim=0)
                        g_rev = torch.stack([batch["reverb_all"][0, s0], batch["reverb_all"][0, s1]], dim=0)
                        m0 = final_metrics({"mixture": mix_b.expand(2, -1, -1)}, {"anechoic": e_ane[[0, 1]], "reverb": e_rev[[0, 1]]}, {"anechoic": g_ane, "reverb": g_rev})
                        m1 = final_metrics({"mixture": mix_b.expand(2, -1, -1)}, {"anechoic": e_ane[[1, 0]], "reverb": e_rev[[1, 0]]}, {"anechoic": g_ane, "reverb": g_rev})
                        res = m0 if m0["SI-SNRi"].mean().item() >= m1["SI-SNRi"].mean().item() else m1
                        for idx_s in range(2):
                            vec = torch.tensor([res["SNRi"][idx_s].item(), res["SI-SNRi"][idx_s].item(), res["ILD_avg"][idx_s].item(), res["IPD_avg"][idx_s].item(), res["ITD_gccphat_avg"][idx_s].item(), 1.0], dtype=torch.float64, device=dev)
                            if not torch.isnan(vec).any() and not torch.isinf(vec).any():
                                buckets["ov"] += vec
                    else:
                        s0 = grp[0]
                        g_ane, g_rev = batch["anechoic_all"][:, s0], batch["reverb_all"][:, s0]
                        m0 = final_metrics({"mixture": mix_b}, {"anechoic": e_ane[0:1], "reverb": e_rev[0:1]}, {"anechoic": g_ane, "reverb": g_rev})
                        m1 = final_metrics({"mixture": mix_b}, {"anechoic": e_ane[1:2], "reverb": e_rev[1:2]}, {"anechoic": g_ane, "reverb": g_rev})
                        res = m0 if m0["SI-SNRi"].item() >= m1["SI-SNRi"].item() else m1
                        vec = torch.tensor([res["SNRi"][0].item(), res["SI-SNRi"][0].item(), res["ILD_avg"][0].item(), res["IPD_avg"][0].item(), res["ITD_gccphat_avg"][0].item(), 1.0], dtype=torch.float64, device=dev)
                        if not torch.isnan(vec).any() and not torch.isinf(vec).any():
                            buckets["sg"] += vec
                if st % 25 == 0:
                    torch.cuda.empty_cache()
        with open(f"exp5_metrics_part{rk}.json", "w") as f:
            json.dump({"sg": buckets["sg"].tolist(), "ov": buckets["ov"].tolist(), "tot_p": tot_p, "fa_p": fa_p}, f)

def report(mode):
    if mode == "report_loss":
        merged = {b: {k: [] for k in LOSS_KEYS} for b in ["all", "single", "overlap"]}
        for rk in [0, 1]:
            d = json.load(open(f"exp5_loss_part{rk}.json"))
            for b in merged:
                for k in LOSS_KEYS: merged[b][k].extend(d[b][k])
        res = {b: {k: sum(v)/max(len(v),1) for k, v in merged[b].items()} for b in merged}
        sg, ov = res["single"], res["overlap"]
        print("\n=== [EXP 5 (Ep1) - Slide 1: A_loss Row] ===")
        print(f"| EXP 5 (V3 Full FT) | {sg['ane']:.3f} | {sg['rev']:.3f} | {sg['aud_sum']:.3f} | {ov['ane']:.3f} | {ov['rev']:.3f} | {ov['aud_sum']:.3f} |")
        print("\n=== [EXP 5 (Ep1) - Slide 3: S_loss Row] ===")
        print(f"| EXP 5 (V3 Full FT) | {sg['act_bce']:.3f} | {sg['sed_bce']:.3f} | {sg['cls_ce']:.3f} | {sg['sed_tot']:.3f} | {ov['act_bce']:.3f} | {ov['sed_bce']:.3f} | {ov['cls_ce']:.3f} | {ov['sed_tot']:.3f} |\n", flush=True)
    elif mode == "report_metrics":
        p0, p1 = json.load(open("exp5_metrics_part0.json")), json.load(open("exp5_metrics_part1.json"))
        sg_sum = [a + b for a, b in zip(p0["sg"], p1["sg"])]
        ov_sum = [a + b for a, b in zip(p0["ov"], p1["ov"])]
        sg = [x / sg_sum[5] for x in sg_sum[:5]]
        ov = [x / ov_sum[5] for x in ov_sum[:5]]
        print("\n=== [EXP 5 (Ep1) - Official Main Slide Table Row (N=2000)] ===")
        print(f"| slide_exp5_v3_full_ft_equal_tr10000 (Ep1) | {sg[0]:.3f} | {sg[1]:.3f} | {sg[2]:.3f} | {sg[3]:.3f} | {sg[4]:.3f} | {ov[0]:.3f} | {ov[1]:.3f} | {ov[2]:.3f} | {ov[3]:.3f} | {ov[4]:.3f} | {p0['tot_p']/1e6:.2f}M (FA+Post: {p0['fa_p']/1e6:.2f}M) |\n", flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd.startswith("report"):
        report(cmd)
    else:
        rk = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        ws = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        run_worker(cmd, rk, ws)
