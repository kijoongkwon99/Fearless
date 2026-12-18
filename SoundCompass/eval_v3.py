import torch
from src.models.deepasa.tse_sed_v3 import TSE_V3
from train_obj_splitter import load_asa_split
from run_slide_exps_ddp import evaluate_slide_table_ddp
dev = torch.device("cuda:0")
m = TSE_V3(n_fft=640,n_hop=320,win_len=640,audio_mode="ane_rev",n_srcs=10,n_mics=4,n_cls=13,angle_dim=36,sh_order=5,n_layers=6,hidden_dim=256,n_head=4,emb_dim=64,emb_ks=4,emb_hs=1,dropout=0.1,eps=1e-5,n_obj=2,use_noise_decoder=True)
m.load_checkpoint_and_upgrade("../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt", dev)
ck = torch.load("../ckpts/tse_obj_splitter_v3_exclmask_ddp_tr15000/best.ckpt", map_location="cpu", weights_only=False)
sd = {k.replace("module.","",1): v for k, v in (ck.get("state_dict", ck)).items()}
res_load = m.load_state_dict(sd, strict=False)
print("Missing keys:", len(res_load.missing_keys), "| Unexpected:", len(res_load.unexpected_keys))
dev = torch.device("cuda:0")
m = TSE_V3(n_fft=640,n_hop=320,win_len=640,audio_mode="ane_rev",n_srcs=10,n_mics=4,n_cls=13,angle_dim=36,sh_order=5,n_layers=6,hidden_dim=256,n_head=4,emb_dim=64,emb_ks=4,emb_hs=1,dropout=0.1,eps=1e-5,n_obj=2,use_noise_decoder=True)
m.load_checkpoint_and_upgrade("../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt", dev)
ck = torch.load("../ckpts/tse_obj_splitter_v3_exclmask_ddp_tr15000/best.ckpt", map_location="cpu", weights_only=False)
sd = {k.replace("module.","",1): v for k, v in (ck.get("state_dict", ck)).items()}
res_load = m.load_state_dict(sd, strict=False)
print("Missing keys:", len(res_load.missing_keys), "| Unexpected:", len(res_load.unexpected_keys))
m.to(dev).eval()
ds, col = load_asa_split("overlap_fix_test", 200)
with torch.no_grad():
    r = evaluate_slide_table_ddp(m, ds, col, dev, 0, 1, "TSE_V3_ExclMask")
sg, ov = r["sg"], r["ov"]
row = f"| TSE_V3 (4-5 Split + ExclMask) | {sg[0]:.3f} | {sg[1]:.3f} | {sg[2]:.3f} | {sg[3]:.3f} | {sg[4]:.3f} | {ov[0]:.3f} | {ov[1]:.3f} | {ov[2]:.3f} | {ov[3]:.3f} | {ov[4]:.3f} |"
print("\n=== [TSE_V3 공식 10개 메트릭 결과] ===\n" + row)
with open("v3_slide_metric.md", "w") as f: f.write(row + "\n")
