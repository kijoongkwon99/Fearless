import os, torch, soundfile as sf
from eval_paper_baseline import load_original_soundcompass, get_active_source_indices
from run_slide_exps_ddp import build_experiment_model
from train_obj_splitter import load_asa_split, group_sources_by_doa
dev, base = torch.device("cuda:0"), "../ckpts/tse_sphe_harm_sed/last.ckpt"
m0, _, _ = load_original_soundcompass(base, dev)
m1 = build_experiment_model("exp1_splitter", base, dev)
m2 = build_experiment_model("exp2_full_ft", base, dev)
m1.load_state_dict(torch.load("../ckpts/tse_slide_exp1_splitter_equal_tr10000/best.ckpt", map_location="cpu", weights_only=False)["state_dict"])
m2.load_state_dict(torch.load("../ckpts/tse_slide_exp2_full_ft_equal_tr10000/best.ckpt", map_location="cpu", weights_only=False)["state_dict"])
m1.eval(); m2.eval(); ds, col = load_asa_split("overlap_fix_test", 50)
os.makedirs("demo_wavs", exist_ok=True)
with torch.no_grad():
  for i in range(30):
    b = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in col([ds[i]]).items()}
    v = get_active_source_indices(b)
    grps = group_sources_by_doa(b["sh_label"][0, v], v, max_groups=10)
    ov = [(d, g) for d, g in enumerate(grps) if len(g) >= 2]
    if not ov: continue
    d, g = ov[0]; s0, s1 = int(g[0]), int(g[1])
    rep = [x[0] for x in grps]
    inp = {"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]}
    o1, o2 = m1(inp), m2(inp)
    p = f"demo_wavs/sample_{i:02d}"
    sf.write(f"{p}_0_mix.wav", b["mixture"][0,0].cpu().numpy(), 16000)
    sf.write(f"{p}_1_gtA.wav", (b["anechoic_all"][0,s0,0]+b["reverb_all"][0,s0,0]).cpu().numpy(), 16000)
    sf.write(f"{p}_2_gtB.wav", (b["anechoic_all"][0,s1,0]+b["reverb_all"][0,s1,0]).cpu().numpy(), 16000)
    sf.write(f"{p}_3_exp1A.wav", (o1["anechoic_obj"][d,0,0]+o1["reverb_obj"][d,0,0]).cpu().numpy(), 16000)
    sf.write(f"{p}_4_exp1B.wav", (o1["anechoic_obj"][d,1,0]+o1["reverb_obj"][d,1,0]).cpu().numpy(), 16000)
    sf.write(f"{p}_5_exp2A.wav", (o2["anechoic_obj"][d,0,0]+o2["reverb_obj"][d,0,0]).cpu().numpy(), 16000)
    sf.write(f"{p}_6_exp2B.wav", (o2["anechoic_obj"][d,1,0]+o2["reverb_obj"][d,1,0]).cpu().numpy(), 16000)
    print("Saved:", p)
