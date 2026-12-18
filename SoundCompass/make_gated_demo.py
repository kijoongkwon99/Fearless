import os, torch, torch.nn.functional as F, soundfile as sf
from eval_paper_baseline import get_active_source_indices
from run_slide_exps_ddp import build_experiment_model
from train_obj_splitter import load_asa_split, group_sources_by_doa
NAMES = ["Female","Male","Clap","Phone","Laugh","Dom","Walk","Door","Music","Inst","Water","Bell","Knock"]
dev, base = torch.device("cuda:0"), "../ckpts/tse_sphe_harm_sed/last.ckpt"
m2 = build_experiment_model("exp2_full_ft", base, dev)
ck = "../ckpts/tse_slide_exp2_full_ft_equal_tr10000/best.ckpt"
m2.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["state_dict"])
m2.eval(); ds, col = load_asa_split("overlap_fix_test", 80)
os.makedirs("demo_gated", exist_ok=True)
with torch.no_grad():
  for i in range(80):
    b = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in col([ds[i]]).items()}
    v = get_active_source_indices(b)
    if v.numel() == 0: continue
    grps = group_sources_by_doa(b["sh_label"][0, v], v, max_groups=10)
    ov = [(d, g) for d, g in enumerate(grps) if len(g) >= 2]
    if not ov: continue
    d, g = ov[0]; s0, s1 = int(g[0]), int(g[1])
    c0, c1 = b["cls_label"][0,s0].argmax().item(), b["cls_label"][0,s1].argmax().item()
    if c0 == c1: continue
    rep = [x[0] for x in grps]
    o2 = m2({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
    ane, rev = o2["anechoic_obj"][d, :, 0], o2["reverb_obj"][d, :, 0]
    prob = torch.sigmoid(o2["act_obj"][d]).unsqueeze(1)
    gate = F.interpolate(prob, size=ane.shape[-1], mode="linear", align_corners=False).squeeze(1)
    soft_g = torch.where(gate > 0.3, gate, gate * 0.05)
    p = f"demo_gated/s{i:02d}_{NAMES[c0]}_{NAMES[c1]}"
    sf.write(f"{p}_0_mix.wav", b["mixture"][0,0].cpu().numpy(), 16000)
    sf.write(f"{p}_1_gtA_ane_{NAMES[c0]}.wav", b["anechoic_all"][0,s0,0].cpu().numpy(), 16000)
    sf.write(f"{p}_2_gtB_ane_{NAMES[c1]}.wav", b["anechoic_all"][0,s1,0].cpu().numpy(), 16000)
    sf.write(f"{p}_3_raw_sum_slot0.wav", (ane[0]+rev[0]).cpu().numpy(), 16000)
    sf.write(f"{p}_4_ane_only_slot0.wav", ane[0].cpu().numpy(), 16000)
    sf.write(f"{p}_5_ane_GATED_slot0.wav", (ane[0]*soft_g[0]).cpu().numpy(), 16000)
    sf.write(f"{p}_6_ane_GATED_slot1.wav", (ane[1]*soft_g[1]).cpu().numpy(), 16000)
    print("Saved:", p)
