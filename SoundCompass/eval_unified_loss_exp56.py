import os, sys, json, itertools, argparse, torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.models.deepasa.tse_sed import TSE
from src.models.deepasa.tse_sed_splitnet import TSE_SplitNet
from src.models.deepasa.tse_sed_splitnet_exp6 import TSE_SplitNet_Exp6
from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import get_valid_indices_safe
from eval_soundcompass_loss import build_original_soundcompass
from run_step1_splitnet_clean_ddp import (
    sa_sdr_single_4ch,
    mc_sisnr_shared_scale_4ch,
    ild_and_energy_loss_4ch,
    silence_penalty_4ch,
)

KEYS = [
    "ane", "rev", "ild_eng", "empty_sil_raw", "empty_sil_w", "aud_sum",
    "act_bce", "act_bce_e5", "sed_bce", "cls_ce", "sed_tot",
]


def load_ckpt_smart(model: nn.Module, ckpt_path: str, name: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    model_sd = model.state_dict()
    clean_sd = {}
    for k, v in raw_sd.items():
        cands = [
            k,
            k.replace("module.", "", 1),
            k.replace(".blk.", "."),
            k.replace("module.", "", 1).replace(".blk.", "."),
        ]
        for c in cands:
            if c in model_sd and model_sd[c].shape == v.shape:
                clean_sd[c] = v
                break
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    print(f"[LOAD {name}] matched={len(clean_sd)}/{len(model_sd)}, missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    if missing:
        print(f"  Missing sample: {missing[:5]}", flush=True)
    return model


def build_model_by_name(name: str, dev: torch.device):
    if name == "SoundCompass":
        m = build_original_soundcompass("../ckpts/tse_sphe_harm_sed/last.ckpt", dev)
        return m, True
    if name == "EXP 2 (Full FT)":
        m = TSE(
            n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
            n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
            n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
            dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
        )
        load_ckpt_smart(m, "../ckpts/tse_slide_exp2_full_ft_equal_tr10000/best.ckpt", name)
        return m.to(dev).eval(), False
    if name == "EXP 5 (SplitNet)":
        m = TSE_SplitNet(
            split_idx=3, n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
            n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
            n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
            dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
        )
        load_ckpt_smart(m, "../ckpts/tse_slide_exp5_splitnet_k3_clean_tr10000/best.ckpt", name)
        return m.to(dev).eval(), False
    if name == "EXP 6 (SplitNet Final)":
        m = TSE_SplitNet_Exp6(
            split_idx=3, n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
            n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
            n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
            dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
        )
        load_ckpt_smart(m, "../ckpts/tse_slide_exp6_splitnet_final_tr10000/best.ckpt", name)
        return m.to(dev).eval(), False
    raise ValueError(name)


def eval_one_model(name: str, te_ds, n_eval: int, dev: torch.device):
    m, is_j1 = build_model_by_name(name, dev)
    perms = list(itertools.permutations(range(2)))
    buckets = {b: {k: [] for k in KEYS} for b in ["single", "overlap"]}

    with torch.inference_mode():
        for idx in tqdm(range(n_eval), desc=name):
            item = te_ds[idx]
            b = {k: (v.unsqueeze(0).to(dev) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
            v_idx = get_valid_indices_safe(b, dev)
            if len(v_idx) == 0:
                continue
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=3)
            rep = [g[0] for g in grps]
            out = m({
                "mixture": b["mixture"],
                "cls_label": b["cls_label"][:, rep],
                "sh_label": b["sh_label"][:, rep],
            })

            mix = b["mixture"][0]
            ane_all, rev_all = b["anechoic_all"][0], b["reverb_all"][0]
            cls_all, tcls_all = b["cls_label"][0], b["time_cls_label"][0]

            for d_idx, grp in enumerate(grps):
                if is_j1:
                    ane1 = out["anechoic_obj"][d_idx]
                    rev1 = out["reverb_obj"][d_idx]
                    act1 = out["act_obj"][d_idx]
                    sed1 = out["sed_obj"][d_idx]
                    cls1 = out["cls_obj"][d_idx]
                    if sed1.shape[-1] != 13 and sed1.shape[1] == 13:
                        sed1 = sed1.transpose(1, 2).contiguous()
                    est_ane = torch.cat([ane1, torch.zeros_like(ane1)], dim=0)
                    est_rev = torch.cat([rev1, torch.zeros_like(rev1)], dim=0)
                    act_p = torch.cat([act1, torch.full_like(act1, -20.0)], dim=0)
                    sed_p = torch.cat([sed1, torch.full_like(sed1, -20.0)], dim=0)
                    cls_p = torch.cat([cls1, torch.zeros_like(cls1)], dim=0)
                else:
                    est_ane = out["anechoic_obj"][d_idx]
                    est_rev = out["reverb_obj"][d_idx]
                    act_p = out["act_obj"][d_idx]
                    sed_p = out["sed_obj"][d_idx]
                    cls_p = out["cls_obj"][d_idx]
                    if sed_p.shape[-1] != 13 and sed_p.shape[1] == 13:
                        sed_p = sed_p.transpose(1, 2).contiguous()

                T_sed = act_p.shape[-1]
                gt_ane = torch.zeros_like(est_ane)
                gt_rev = torch.zeros_like(est_rev)
                gt_act = torch.zeros((2, T_sed), device=dev, dtype=mix.dtype)
                gt_sed = torch.zeros((2, T_sed, 13), device=dev, dtype=mix.dtype)
                gt_cls = torch.zeros((2, 13), device=dev, dtype=mix.dtype)
                active_flags = [False, False]

                for j_i, s_idx in enumerate(grp[:2]):
                    active_flags[j_i] = True
                    gt_ane[j_i] = ane_all[s_idx]
                    gt_rev[j_i] = rev_all[s_idx]
                    gt_cls[j_i] = cls_all[s_idx]
                    tc = tcls_all[s_idx]
                    if tc.shape[0] == 13 and tc.shape[-1] != 13:
                        tc = tc.transpose(0, 1)
                    if tc.shape[0] != T_sed:
                        tc = F.interpolate(tc.transpose(0, 1).unsqueeze(0), size=T_sed, mode="nearest").squeeze(0).transpose(0, 1)
                    gt_sed[j_i] = tc
                    gt_act[j_i] = (tc.sum(dim=-1) > 0.0).float()

                best_tot, best_rec = None, None
                for p in perms:
                    pi = list(p)
                    ane_list, rev_list, ie_list, sil_list = [], [], [], []
                    active_slots, empty_slots = [], []
                    for j_slot in range(2):
                        src_j = pi[j_slot]
                        if active_flags[src_j]:
                            active_slots.append(j_slot)
                            la_ane = 0.75 * sa_sdr_single_4ch(est_ane[j_slot], gt_ane[src_j]) + 0.25 * mc_sisnr_shared_scale_4ch(est_ane[j_slot], gt_ane[src_j])
                            la_rev = 0.75 * sa_sdr_single_4ch(est_rev[j_slot], gt_rev[src_j]) + 0.25 * mc_sisnr_shared_scale_4ch(est_rev[j_slot], gt_rev[src_j])
                            l_ild, l_eng = ild_and_energy_loss_4ch(
                                est_ane[j_slot] + est_rev[j_slot],
                                gt_ane[src_j] + gt_rev[src_j],
                            )
                            ane_list.append(la_ane)
                            rev_list.append(la_rev)
                            ie_list.append(0.40 * l_ild + 0.15 * l_eng)
                        else:
                            empty_slots.append(j_slot)
                            if not is_j1:
                                lsil = silence_penalty_4ch(est_ane[j_slot], mix) + silence_penalty_4ch(est_rev[j_slot], mix)
                                sil_list.append(lsil)

                    v_ane = torch.stack(ane_list).mean()
                    v_rev = torch.stack(rev_list).mean()
                    v_ie = torch.stack(ie_list).mean()
                    if sil_list:
                        v_sil_raw = torch.stack(sil_list).mean()
                        v_sil_w = 0.08 * v_sil_raw
                    else:
                        v_sil_raw = torch.tensor(0.0, device=dev)
                        v_sil_w = torch.tensor(0.0, device=dev)
                    l_a = v_ane + v_rev + v_ie + v_sil_w

                    # Unified S_loss (EXP 6 balanced: empty_w=1.4, lam_max=0.15)
                    act_bce_slot = F.binary_cross_entropy_with_logits(act_p, gt_act[pi], reduction="none").mean(dim=-1)
                    w6 = torch.tensor([1.0 if active_flags[pi[j]] else 1.4 for j in range(2)], device=dev, dtype=mix.dtype)
                    l_act = (act_bce_slot * w6).sum() / w6.sum()
                    w5 = torch.tensor([1.0 if active_flags[pi[j]] else 2.0 for j in range(2)], device=dev, dtype=mix.dtype)
                    l_act_e5 = (act_bce_slot * w5).sum() / w5.sum()
                    if empty_slots:
                        max_emp = act_p[empty_slots].max(dim=-1).values
                        max_bce = F.binary_cross_entropy_with_logits(max_emp, torch.zeros_like(max_emp))
                        l_act = l_act + 0.15 * max_bce
                        l_act_e5 = l_act_e5 + 0.25 * max_bce

                    l_sed_bce = F.binary_cross_entropy_with_logits(sed_p, gt_sed[pi])
                    cls_tgt = gt_cls[pi][active_slots]
                    cls_tgt = cls_tgt / (cls_tgt.sum(dim=-1, keepdim=True) + 1e-8)
                    l_cls_ce = -(cls_tgt * F.log_softmax(cls_p[active_slots], dim=-1)).sum(dim=-1).mean()
                    l_s = l_act + 0.25 * l_sed_bce + l_cls_ce

                    cand = l_a + l_s
                    if best_tot is None or cand < best_tot:
                        best_tot = cand
                        best_rec = {
                            "ane": float(v_ane.item()),
                            "rev": float(v_rev.item()),
                            "ild_eng": float(v_ie.item()),
                            "empty_sil_raw": float(v_sil_raw.item()),
                            "empty_sil_w": float(v_sil_w.item()),
                            "aud_sum": float(l_a.item()),
                            "act_bce": float(l_act.item()),
                            "act_bce_e5": float(l_act_e5.item()),
                            "sed_bce": float(l_sed_bce.item()),
                            "cls_ce": float(l_cls_ce.item()),
                            "sed_tot": float(l_s.item()),
                        }

                btype = "overlap" if len(grp) >= 2 else "single"
                for k in KEYS:
                    buckets[btype][k].append(best_rec[k])

    del m
    torch.cuda.empty_cache()
    return {
        b: ({k: sum(v) / max(len(v), 1) for k, v in buckets[b].items()} | {"n": len(buckets[b]["ane"])})
        for b in ["single", "overlap"]
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    n_eval = 2 if args.smoke else args.n_eval

    dev = torch.device("cuda:0")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    models = ["SoundCompass", "EXP 2 (Full FT)", "EXP 5 (SplitNet)", "EXP 6 (SplitNet Final)"]

    all_res = {}
    for name in models:
        all_res[name] = eval_one_model(name, te_ds, n_eval, dev)

    with open("unified_loss_exp56_results.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)

    print("\n================ [SLIDE TABLE: PIT A_loss (2) — Unified EXP 5~6 Modified Loss] ================")
    print("| Model | Sg Ane | Sg Rev | Sg EmptySil (0.08x) | Sg ILD+Eng | Sg AudSum | Ov Ane | Ov Rev | Ov ILD+Eng | Ov AudSum |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name in models:
        sg, ov = all_res[name]["single"], all_res[name]["overlap"]
        sil_str = "—" if name == "SoundCompass" else f"{sg['empty_sil_w']:.3f} ({sg['empty_sil_raw']:.1f})"
        print(
            f"| {name} | {sg['ane']:.3f} | {sg['rev']:.3f} | {sil_str} | {sg['ild_eng']:.3f} | {sg['aud_sum']:.3f} | "
            f"{ov['ane']:.3f} | {ov['rev']:.3f} | {ov['ild_eng']:.3f} | {ov['aud_sum']:.3f} |"
        )

    print("\n================ [SLIDE TABLE: PIT S_loss (2) — Unified EXP 6 Balanced (1.4x / 0.15x)] ================")
    print("| Model | Sg Act BCE (E5:2.0x) | Sg Frame SED | Sg Masked Cls | Sg SED Sum | Ov Act BCE | Ov Frame SED | Ov Masked Cls | Ov SED Sum |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in models:
        sg, ov = all_res[name]["single"], all_res[name]["overlap"]
        print(
            f"| {name} | {sg['act_bce']:.3f} ({sg['act_bce_e5']:.3f}) | {sg['sed_bce']:.3f} | {sg['cls_ce']:.3f} | {sg['sed_tot']:.3f} | "
            f"{ov['act_bce']:.3f} | {ov['sed_bce']:.3f} | {ov['cls_ce']:.3f} | {ov['sed_tot']:.3f} |"
        )
    print(f"\nCounts: single={all_res[models[0]]['single']['n']}, overlap={all_res[models[0]]['overlap']['n']} (from n_eval={n_eval} clips)")


if __name__ == "__main__":
    main()
