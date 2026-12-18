import sys, json, itertools, torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from src.models.deepasa.tse_sed import TSE
from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import (
    get_valid_indices_safe, sa_sdr_loss_perm_equal, sed_losses_perm
)

KEYS = ["ane", "rev", "aud_sum", "sed_tot", "act_bce", "sed_bce", "cls_ce"]

def build_original_soundcompass(ckpt_path: str, device: torch.device):
    m = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=1, use_noise_decoder=False
    )
    m.object_splitter = nn.Identity()

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ck["state_dict"] if "state_dict" in ck else ck
    model_sd = m.state_dict()
    clean_sd = {}
    for k, v in raw_sd.items():
        cands = [k, k.replace("model.", "", 1), k.replace("audionet.", "", 1), k.replace("module.", "", 1)]
        if "." in k:
            cands.append(k.split(".", 1)[1])
        for c in cands:
            if c in model_sd and model_sd[c].shape == v.shape:
                clean_sd[c] = v
                break
            # 이름 매핑 보정
            mapped_c = c.replace("onoff_decoder.sed_head", "onoff_decoder.fc_sed").replace("onoff_decoder.asp_attn", "onoff_decoder.attn")
            if mapped_c in model_sd and model_sd[mapped_c].shape == v.shape:
                clean_sd[mapped_c] = v
                break

    missing, unexpected = m.load_state_dict(clean_sd, strict=False)
    print("Missing keys:", missing)
    return m.to(device).eval()

def main(n_eval=200):
    torch.cuda.set_per_process_memory_fraction(0.14, 0)
    dev = torch.device("cuda:0")
    ckpt_path = "../ckpts/tse_sphe_harm_sed/last.ckpt"
    m = build_original_soundcompass(ckpt_path, dev)

    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    if "--smoke" in sys.argv:
        n_eval = 2

    perms = list(itertools.permutations(range(2)))
    buckets = {b: {k: [] for k in KEYS} for b in ["all", "single", "overlap"]}

    with torch.inference_mode():
        for idx in tqdm(range(n_eval), desc="SoundCompass (J=1 -> J=2 PIT)"):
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
                ane1 = out["anechoic_obj"][d_idx]  # [1, M, L]
                rev1 = out["reverb_obj"][d_idx]    # [1, M, L]
                act1 = out["act_obj"][d_idx]       # [1, T']
                sed1 = out["sed_obj"][d_idx]       # [1, T', C] or [1, C, T']
                cls1 = out["cls_obj"][d_idx]       # [1, C]
                if sed1.shape[-1] != 13 and sed1.shape[1] == 13:
                    sed1 = sed1.transpose(1, 2).contiguous()
                T_sed = act1.shape[-1]

                est_ane = torch.cat([ane1, torch.zeros_like(ane1)], dim=0)
                est_rev = torch.cat([rev1, torch.zeros_like(rev1)], dim=0)
                act_p = torch.cat([act1, torch.full_like(act1, -20.0)], dim=0)
                sed_p = torch.cat([sed1, torch.full_like(sed1, -20.0)], dim=0)
                cls_p = torch.cat([cls1, torch.zeros_like(cls1)], dim=0)

                gt_ane = torch.zeros_like(est_ane)
                gt_rev = torch.zeros_like(est_rev)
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

                rec = {
                    "ane": best_vals[0], "rev": best_vals[1], "aud_sum": best_vals[2],
                    "sed_tot": best_vals[3], "act_bce": best_vals[4], "sed_bce": best_vals[5], "cls_ce": best_vals[6]
                }
                btype = "overlap" if len(grp) >= 2 else "single"
                for tb in ["all", btype]:
                    for k in KEYS:
                        buckets[tb][k].append(rec[k])

    if "--smoke" in sys.argv:
        pk = torch.cuda.max_memory_allocated(dev) / (1024**3)
        print(f"[SMOKE OK] SoundCompass Peak VRAM: {pk:.2f} GiB", flush=True)
        return

    res = {b: {k: sum(v) / max(len(v), 1) for k, v in buckets[b].items()} | {"n": len(buckets[b]["ane"])} for b in ["all", "single", "overlap"]}
    with open("loss_cache_soundcompass.json", "w", encoding="utf-8") as f:
        json.dump(res, f)

    sg, ov = res["single"], res["overlap"]
    print("\n=== [Slide 1: A_loss Row for SoundCompass] ===")
    print(f"| SoundCompass | {sg['ane']:.3f} | {sg['rev']:.3f} | {sg['aud_sum']:.3f} | {ov['ane']:.3f} | {ov['rev']:.3f} | {ov['aud_sum']:.3f} |")
    print("\n=== [Slide 3: S_loss Row for SoundCompass] ===")
    print(f"| SoundCompass | {sg['act_bce']:.3f} | {sg['sed_bce']:.3f} | {sg['cls_ce']:.3f} | {sg['sed_tot']:.3f} | {ov['act_bce']:.3f} | {ov['sed_bce']:.3f} | {ov['cls_ce']:.3f} | {ov['sed_tot']:.3f} |")

if __name__ == "__main__":
    main()
