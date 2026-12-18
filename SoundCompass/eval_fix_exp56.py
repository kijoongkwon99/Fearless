import sys, json, torch
import eval_unified_loss_exp56 as base_eval
from src.models.deepasa.tse_sed_splitnet import TSE_SplitNet
from src.models.deepasa.tse_sed_splitnet_exp6 import TSE_SplitNet_Exp6

INIT_CKPT_UFA0 = "../ckpts/tse_obj_splitter_full_ufa0_tr10000/best.ckpt"
EXP5_CLEAN_CKPT = "../ckpts/tse_slide_exp5_splitnet_k3_clean_tr10000/best.ckpt"
EXP6_FINAL_CKPT = "../ckpts/tse_slide_exp6_splitnet_final_tr10000/best.ckpt"


def build_exp56_strict(name: str, dev: torch.device):
    if name == "EXP 5 (SplitNet)":
        m = TSE_SplitNet(
            split_idx=3, n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
            n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
            n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
            dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
        )
        m.load_and_upgrade(INIT_CKPT_UFA0, "cpu")
        ck = torch.load(EXP5_CLEAN_CKPT, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["state_dict"], strict=True)
        print(f"[LOAD OK strict=True] {name} (ep={ck.get('epoch')})", flush=True)
        return m.to(dev).eval(), False

    if name == "EXP 6 (SplitNet Final)":
        m = TSE_SplitNet_Exp6(
            split_idx=3, n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
            n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
            n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
            dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
        )
        m.load_exp5_and_upgrade(INIT_CKPT_UFA0, EXP5_CLEAN_CKPT, map_location="cpu")
        ck = torch.load(EXP6_FINAL_CKPT, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["state_dict"], strict=True)
        print(f"[LOAD OK strict=True] {name} (ep={ck.get('epoch')})", flush=True)
        return m.to(dev).eval(), False

    raise ValueError(name)


base_eval.build_model_by_name = build_exp56_strict

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("exp5", "exp6"):
        name = "EXP 5 (SplitNet)" if mode == "exp5" else "EXP 6 (SplitNet Final)"
        dev = torch.device("cuda:0")
        te_ds, _ = base_eval.load_asa_split("overlap_fix_test", 2000)
        res = base_eval.eval_one_model(name, te_ds, 200, dev)
        with open(f"tmp_unified_{mode}.json", "w", encoding="utf-8") as f:
            json.dump({name: res}, f, indent=2)
        print(f"[DONE {name}] saved tmp_unified_{mode}.json", flush=True)
    elif mode == "merge":
        with open("unified_loss_exp56_results.json", "r", encoding="utf-8") as f:
            all_res = json.load(f)
        for m_tag in ("exp5", "exp6"):
            with open(f"tmp_unified_{m_tag}.json", "r", encoding="utf-8") as f:
                all_res.update(json.load(f))
        with open("unified_loss_exp56_results.json", "w", encoding="utf-8") as f:
            json.dump(all_res, f, indent=2)

        models = ["SoundCompass", "EXP 2 (Full FT)", "EXP 5 (SplitNet)", "EXP 6 (SplitNet Final)"]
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
