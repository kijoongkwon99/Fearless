import os, sys, json, itertools, torch
import torch.nn.functional as F
from tqdm import tqdm
from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import (
    build_experiment_model, get_valid_indices_safe,
    sa_sdr_loss_perm_equal, sed_losses_perm, si_sdr_noise_loss
)

EXPS = [
    ("Exp 1 (Splitter)", "exp1_splitter", "../ckpts/tse_slide_exp1_splitter_equal_tr10000/best.ckpt"),
    ("Exp 2 (Full FT)",  "exp2_full_ft",  "../ckpts/tse_slide_exp2_full_ft_equal_tr10000/best.ckpt"),
    ("Exp 3 (LoRA F+T)", "exp3_lora_ft",  "../ckpts/tse_slide_exp3_lora_ft_equal_tr10000/best.ckpt"),
    ("Exp 4 (LoRA F)",   "exp4_lora_f",   "../ckpts/tse_slide_exp4_lora_f_equal_tr10000/best.ckpt"),
]
KEYS = ["ane", "rev", "aud_sum", "noise", "sed_tot", "act_bce", "sed_bce", "cls_ce"]

def merge_lora_for_eval(model):
    for mod in model.modules():
        if type(mod).__name__ == "LoRALinear" and hasattr(mod, "weight"):
            with torch.no_grad():
                mod.weight.data.add_(torch.matmul(mod.lora_B, mod.lora_A) * mod.scale)
            del mod.lora_A, mod.lora_B
            mod.forward = lambda x, _m=mod: F.linear(x, _m.weight, _m.bias)
    torch.cuda.empty_cache()

def eval_one(exp_idx, te_ds, n_eval, dev, init_ckpt):
    label, mode, ckpt_path = EXPS[exp_idx]
    cache_file = f"loss_cache_{mode}.json"
    m = build_experiment_model(mode, init_ckpt, dev, lora_r=8, lora_alpha=16.0)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck.get("state_dict", ck).items()}
    m.load_state_dict(sd, strict=True)
    m.to(dev).eval()
    merge_lora_for_eval(m)

    perms = list(itertools.permutations(range(2)))
    buckets = {b: {k: [] for k in KEYS} for b in ["all", "single", "overlap"]}
    with torch.inference_mode():
        for idx in tqdm(range(n_eval), desc=label):
            item = te_ds[idx]
            b = {k: (v.unsqueeze(0).to(dev) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
            v_idx = get_valid_indices_safe(b, dev)
            if len(v_idx) == 0:
                continue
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
                    if tc.shape[0] == 13 and tc.shape[-1] != 13:
                        tc = tc.transpose(0, 1)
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

                gt_nse = mix - (gt_ane.sum(dim=0) + gt_rev.sum(dim=0))
                l_nse = si_sdr_noise_loss(out["noise_wav"][d_idx], gt_nse).item() if out.get("noise_wav") is not None else 0.0
                rec = {
                    "ane": best_vals[0], "rev": best_vals[1], "aud_sum": best_vals[2], "noise": l_nse,
                    "sed_tot": best_vals[3], "act_bce": best_vals[4], "sed_bce": best_vals[5], "cls_ce": best_vals[6]
                }
                btype = "overlap" if len(grp) >= 2 else "single"
                for tb in ["all", btype]:
                    for k in KEYS:
                        buckets[tb][k].append(rec[k])

    res = {b: {k: sum(v) / max(len(v), 1) for k, v in buckets[b].items()} | {"n": len(buckets[b]["ane"])} for b in ["all", "single", "overlap"]}
    if n_eval >= 50:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(res, f)
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
    del m
    torch.cuda.empty_cache()
    return peak_gb

def print_final_report():
    summary = {}
    for label, mode, _ in EXPS:
        with open(f"loss_cache_{mode}.json", "r", encoding="utf-8") as f:
            summary[label] = json.load(f)
    lines = []
    for b_title, b_key in [("1. 전체 구간 (All Directions)", "all"), ("2. 단독 음원 (Single DoA)", "single"), ("3. 중첩 음원 (Overlapping DoA)", "overlap")]:
        n_dirs = summary[EXPS[0][0]][b_key]["n"]
        lines.append(f"\n### {b_title} (N_dirs = {n_dirs})")
        lines.append("| 실험 모델 | Anechoic (`ane_conv`) | Reverb (`rev_conv`) | Audio 합계 | Noise (`noise_conv`) | SED 합계 (`onoff`) | Act BCE | Frame SED BCE | Clip Cls CE |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label, _, _ in EXPS:
            d = summary[label][b_key]
            lines.append(f"| {label} | {d['ane']:.3f} | {d['rev']:.3f} | {d['aud_sum']:.3f} | {d['noise']:.3f} | {d['sed_tot']:.3f} | {d['act_bce']:.3f} | {d['sed_bce']:.3f} | {d['cls_ce']:.3f} |")
    report = "\n".join(lines)
    print(report)
    with open("decoder_loss_breakdown_exp1_4.md", "w", encoding="utf-8") as f:
        f.write(report + "\n")

if __name__ == "__main__":
    if "--report" in sys.argv:
        print_final_report()
        sys.exit(0)
    torch.cuda.set_per_process_memory_fraction(0.16, 0)
    dev = torch.device("cuda:0")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    init_ckpt = "../ckpts/tse_obj_splitter_audio_only_ufa0_tr10000/best.ckpt"
    if not os.path.exists(init_ckpt):
        init_ckpt = EXPS[0][2]
    if "--smoke" in sys.argv:
        pk = eval_one(2, te_ds, 3, dev, init_ckpt)
        print(f"[SMOKE OK] Exp 3 Merged-LoRA Peak VRAM: {pk:.2f} GiB (< 3.15 GiB cap)", flush=True)
        sys.exit(0)
    idxs = [int(x) for x in sys.argv[1].split(",")]
    for i in idxs:
        eval_one(i, te_ds, 200, dev, init_ckpt)
