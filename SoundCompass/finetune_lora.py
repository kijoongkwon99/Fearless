import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from natsort import natsorted
from tqdm import tqdm

from src.models.deepasa.tse import TSE
from src.datamodules.dataset.tse.tse import AuditorySceneAnalysisDataset

def sisnr_loss(est, gt, eps=1e-8):
    est = est - est.mean(dim=-1, keepdim=True)
    gt = gt - gt.mean(dim=-1, keepdim=True)
    alpha = (est * gt).sum(dim=-1, keepdim=True) / (gt.pow(2).sum(dim=-1, keepdim=True) + eps)
    target = alpha * gt
    noise = est - target
    sisnr = 10 * torch.log10((target.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps))
    return -sisnr.mean()

@torch.no_grad()
def evaluate_val(model, val_loader, device):
    model.eval()
    ov_indiv_snrs, ov_sum_snrs, ov_diffs = [], [], []
    single_snrs = []

    for batch in tqdm(val_loader, desc="Validating", leave=False):
        for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all']:
            batch[k] = batch[k].to(device)
        out = model(batch)
        mask = (batch['cls_label'].sum(dim=-1) > 0.0)
        est_all = out['anechoic_all'][mask]
        gt_all = batch['anechoic_all'][mask]
        sh_all = batch['sh_label'][mask]

        N = est_all.shape[0]
        ov_visited = set()

        for i in range(N):
            for j in range(i + 1, N):
                if (sh_all[i] - sh_all[j]).abs().max().item() < 1e-4:
                    ov_visited.add(i)
                    ov_visited.add(j)
                    e0, e1 = est_all[i, 0], est_all[j, 0]
                    g0, g1 = gt_all[i, 0], gt_all[j, 0]

                    diff = (e0 - e1).abs().max().item()
                    s0 = -sisnr_loss(e0.unsqueeze(0), g0.unsqueeze(0)).item()
                    s1 = -sisnr_loss(e1.unsqueeze(0), g1.unsqueeze(0)).item()
                    s_sum = -sisnr_loss(e0.unsqueeze(0), (g0 + g1).unsqueeze(0)).item()

                    ov_diffs.append(diff)
                    ov_indiv_snrs.append((s0 + s1) / 2.0)
                    ov_sum_snrs.append(s_sum)

        for i in range(N):
            if i not in ov_visited:
                s_single = -sisnr_loss(est_all[i, 0].unsqueeze(0), gt_all[i, 0].unsqueeze(0)).item()
                single_snrs.append(s_single)

    avg = lambda lst: sum(lst)/len(lst) if len(lst) > 0 else 0.0
    model.train()
    return avg(ov_indiv_snrs), avg(ov_sum_snrs), avg(ov_diffs), avg(single_snrs)

def select_priority_sources(sh_label_1d, valid_indices, max_k=4):
    """유효 음원이 max_k보다 많을 때, 동일 DoA 중첩 쌍을 우선 선택하여 1회 Forward로 제한"""
    if len(valid_indices) <= max_k:
        return valid_indices
    sh_valid = sh_label_1d[valid_indices]
    N = len(valid_indices)
    ov_set = set()
    for i in range(N):
        for j in range(i + 1, N):
            if (sh_valid[i] - sh_valid[j]).abs().max().item() < 1e-4:
                ov_set.add(valid_indices[i].item())
                ov_set.add(valid_indices[j].item())
    ov_list = list(ov_set)
    rem_list = [idx.item() for idx in valid_indices if idx.item() not in ov_set]

    chosen = ov_list[:max_k]
    if len(chosen) < max_k and len(rem_list) > 0:
        perm = torch.randperm(len(rem_list)).tolist()
        for p in perm[:max_k - len(chosen)]:
            chosen.append(rem_list[p])
    return torch.tensor(chosen, device=valid_indices.device, dtype=torch.long)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_ds = AuditorySceneAnalysisDataset(
        asa_dir="../ASA_dataset/ASA",
        dataset="overlap_fix_dev",
        sample_rate=16000,
        num_speakers=10,
        audio_time_len=4.0,
        n_classes=13,
        d_model=36,
        alpha=18,
        sh_order=5,
        n_select=10
    )
    sorted_files = natsorted([f for f in full_ds.files if f.endswith(".wav")])
    full_ds.files = sorted_files
    full_ds.wav_files = sorted_files

    train_subset = Subset(full_ds, range(0, 1800))
    val_subset = Subset(full_ds, range(1800, 1900))
    print(f"Dataset split: {len(train_subset)} Train / {len(val_subset)} Val samples")

    train_loader = DataLoader(train_subset, batch_size=1, shuffle=True, num_workers=4, pin_memory=True, collate_fn=full_ds.collate_fn)
    val_loader = DataLoader(val_subset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, collate_fn=full_ds.collate_fn)

    model = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode='ane_rev',
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1, dropout=0.1, eps=1e-5
    ).to(device)

    resume_path = "../ckpts/tse_lora_cls/last.ckpt"
    if os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
        model.load_state_dict(state_dict, strict=False)
        print(f"Resumed from existing fine-tuned checkpoint: {resume_path}")
    else:
        ckpt = torch.load("../ckpts/tse_sphe_harm/last.ckpt", map_location=device, weights_only=False)
        state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
        model.load_state_dict(state_dict, strict=False)
        print("Loaded pretrained baseline weights (tse_sphe_harm/last.ckpt)!")

    trainable_params = []
    for name, param in model.named_parameters():
        if any(k in name for k in ["lora_", "block_cls_films", "dec_cls_proj", "dec_gate_conv", "ane_conv", "rev_conv"]):
            param.requires_grad = True
            trainable_params.append(param)
        else:
            param.requires_grad = False

    # 초기 Validation 없이 이미 측정된 Baseline 수치 바로 사용
    init_indiv, init_sum, init_diff, init_single = -5.92, 3.58, 0.0249, 4.31
    print(f"\n[Before Fine-tuning (Baseline Reference)]")
    print(f" - 단독 DoA 음원 SI-SNR:         {init_single:.2f} dB")
    print(f" - 중첩 DoA 개별(s_i) SI-SNR:    {init_indiv:.2f} dB")
    print(f" - 중첩 DoA 합산(s_i+s_j) SI-SNR: {init_sum:.2f} dB")
    print(f" - 중첩 쌍 파형 최대 차이:        {init_diff:.4f}\n")

    optimizer = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=1e-4)
    accum_steps = 4
    val_every = 300  # 300 스텝마다 중간 검증 및 체크포인트 자동 저장

    os.makedirs("../ckpts/tse_lora_cls", exist_ok=True)
    for epoch in range(1, 6):
        model.train()
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/5")
        for step, batch in enumerate(pbar, 1):
            for k in ['mixture', 'cls_label', 'sh_label', 'anechoic_all', 'reverb_all', 'time_cls_label']:
                batch[k] = batch[k].to(device, non_blocking=True)

            valid_mask = (batch['cls_label'][0].sum(dim=-1) > 0.0)
            valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            c_idx = select_priority_sources(batch['sh_label'][0], valid_indices, max_k=4)

            sub_batch = {
                'mixture': batch['mixture'],
                'cls_label': batch['cls_label'][:, c_idx],
                'sh_label': batch['sh_label'][:, c_idx],
                'time_cls_label': batch['time_cls_label'][:, c_idx],
            }
            if len(c_idx) == 1:
                for k in ['cls_label', 'sh_label', 'time_cls_label']:
                    sub_batch[k] = torch.cat([sub_batch[k], torch.zeros_like(sub_batch[k])], dim=1)

            out = model(sub_batch)
            sub_mask = (sub_batch['cls_label'].sum(dim=-1) > 0.0)

            gt_ane = batch['anechoic_all'][:, c_idx].reshape(-1, *batch['anechoic_all'].shape[2:])
            gt_rev = batch['reverb_all'][:, c_idx].reshape(-1, *batch['reverb_all'].shape[2:])

            loss_ane = sisnr_loss(out['anechoic_all'][sub_mask], gt_ane)
            loss_rev = sisnr_loss(out['reverb_all'][sub_mask], gt_rev)
            loss = (loss_ane + 0.2 * loss_rev) / accum_steps
            loss.backward()

            if step % accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
                optimizer.step()
                optimizer.zero_grad()

            pbar.set_postfix(ane_sisnr=f"{-loss_ane.item():.2f}dB")

            if step % val_every == 0 or step == len(train_loader):
                val_indiv, val_sum, val_diff, val_single = evaluate_val(model, val_loader, device)
                print(f"\n[Epoch {epoch} | Step {step}/1800 Validation Result]")
                print(f" - 단독 DoA 음원 SI-SNR:         {val_single:.2f} dB (초기 {init_single:.2f} dB)")
                print(f" - 중첩 DoA 개별(s_i) SI-SNR:    {val_indiv:.2f} dB (초기 {init_indiv:.2f} dB)")
                print(f" - 중첩 DoA 합산(s_i+s_j) SI-SNR: {val_sum:.2f} dB (초기 {init_sum:.2f} dB)")
                print(f" - 중첩 쌍 파형 최대 차이:        {val_diff:.4f} (초기 {init_diff:.4f})\n")
                torch.save({"state_dict": {"model." + k: v for k, v in model.state_dict().items()}}, resume_path)

if __name__ == "__main__":
    main()
