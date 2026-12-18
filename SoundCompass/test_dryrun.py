import torch
from src.models.deepasa.tse import TSE
from src.datamodules.dataset.tse.tse import AuditorySceneAnalysisDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ds = AuditorySceneAnalysisDataset(
    asa_dir="../ASA_dataset/ASA", dataset="overlap_fix_dev",
    sample_rate=16000, num_speakers=10, audio_time_len=4.0,
    n_classes=13, d_model=36, alpha=18, sh_order=5, n_select=10
)
batch = ds.collate_fn([ds[0]])
for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]:
    batch[k] = batch[k].to(device)

print("1. 데이터 로드 성공! cls_label shape:", batch["cls_label"].shape)

model = TSE(
    n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
    n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
    n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1, dropout=0.1, eps=1e-5
).to(device)

ckpt = torch.load("../ckpts/tse_sphe_harm/last.ckpt", map_location=device, weights_only=False)
state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
model.load_state_dict(state_dict, strict=False)

# 실제 파인튜닝과 동일하게 학습 대상 파라미터만 requires_grad=True 설정
for name, param in model.named_parameters():
    if any(k in name for k in ["lora_", "block_cls_films", "dec_cls_proj", "dec_gate_conv", "ane_conv", "rev_conv"]):
        param.requires_grad = True
    else:
        param.requires_grad = False

out = model(batch)
mask = (batch["cls_label"].sum(dim=-1) > 0.0)
loss = (out["anechoic_all"][mask] - batch["anechoic_all"][mask]).abs().mean()
loss.backward()

max_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
print(f"2. Forward & Backward 성공! 추출된 유효 음원 텐서 shape: {out['anechoic_all'][mask].shape}")
print(f"3. 최대 GPU 메모리 사용량: {max_mem:.2f} GB / 19.68 GB")
