import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.models.deepasa.tse_sed import TSE
from src.training.metric.tse_metrics import final_metrics
from train_obj_splitter import load_asa_split, group_sources_by_doa


def get_active_source_indices(batch):
    cls_b = batch["cls_label"][0]
    tot_b = batch["anechoic_all"][0] + batch["reverb_all"][0]
    valid = (cls_b.sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
    return torch.nonzero(valid, as_tuple=False).squeeze(-1)


def load_original_soundcompass(ckpt_path, device):
    # 원본 SoundCompass 설정: n_obj=1, use_noise_decoder=False
    model = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=1, use_noise_decoder=False
    )
    # 핵심: 원본 모델에는 object_splitter가 없으므로 Identity()로 우회하여 원본 파이프라인 100% 복원!
    if hasattr(model, "object_splitter"):
        model.object_splitter = nn.Identity()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    model_sd = model.state_dict()
    matched_sd = {}
    for k, v in sd.items():
        # LightningModule prefix('audionet.', 'model.', 'net.' 등) 자동 제거 매칭
        clean_cands = [k]
        for pfx in ["model.", "audionet.", "net.", "tse.", "module."]:
            if k.startswith(pfx):
                clean_cands.append(k[len(pfx):])
        if "." in k:
            clean_cands.append(k.split(".", 1)[1])

        for cand in clean_cands:
            if cand in model_sd and model_sd[cand].shape == v.shape:
                matched_sd[cand] = v
                break

    model.load_state_dict(matched_sd, strict=False)
    model.to(device)
    model.eval()
    return model, len(matched_sd), len(sd)


@torch.no_grad()
def main():
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    ckpt_path = "../ckpts/tse_sphe_harm_sed/last.ckpt"
    model, n_matched, n_total = load_original_soundcompass(ckpt_path, device)
    if rank == 0:
        print(f"=== Loaded Original SoundCompass ({ckpt_path}) | Matched Tensors: {n_matched}/{n_total} ===", flush=True)

    ds, collate_fn = load_asa_split("overlap_fix_test", max_samples=2000)
    indices = list(range(rank, len(ds), world_size))
    loader = DataLoader(Subset(ds, indices), batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)

    # [SNRi, SI-SNRi, ILD, IPD, ITD, cls_ok, count]
    buckets = {
        "all": torch.zeros(7, dtype=torch.float64, device=device),
        "ov":  torch.zeros(7, dtype=torch.float64, device=device),
        "sg":  torch.zeros(7, dtype=torch.float64, device=device),
    }

    it = tqdm(loader, desc="Eval [Original SoundCompass]", leave=False) if rank == 0 else loader

    for batch in it:
        for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]:
            batch[k] = batch[k].to(device)

        valid_idx = get_active_source_indices(batch)
        if valid_idx.numel() == 0:
            continue

        # 동일 입사각 그룹핑으로 Non-Overlapping(len==1)과 Overlapping(len>=2) 구분
        groups = group_sources_by_doa(batch["sh_label"][0, valid_idx], valid_idx, max_groups=10)

        # 원본 SoundCompass는 각 음원의 방향 쿼리(valid_idx 전체)에 대해 1개씩 추출 수행
        out = model({
            "mixture": batch["mixture"],
            "cls_label": batch["cls_label"][:, valid_idx],
            "sh_label": batch["sh_label"][:, valid_idx],
        })

        # valid_idx 내 위치 매핑
        idx_map = {int(v.item()): pos for pos, v in enumerate(valid_idx)}
        mix_b = batch["mixture"]  # [1, 4, L]

        for grp in groups:
            is_overlap = (len(grp) >= 2)
            eval_targets = grp[:2] if is_overlap else grp[:1]

            for s_idx in eval_targets:
                pos = idx_map[int(s_idx)]
                if "anechoic_obj" in out:
                    est_ane = out["anechoic_obj"][pos, 0:1]  # [1, 4, L]
                    est_rev = out["reverb_obj"][pos, 0:1]    # [1, 4, L]
                    est_cls = out["cls_obj"][pos, 0] if "cls_obj" in out else None
                else:
                    est_ane = out["anechoic"][pos:pos+1]
                    est_rev = out["reverb"][pos:pos+1]
                    est_cls = out["cls"][pos] if "cls" in out else None

                g_ane = batch["anechoic_all"][:, s_idx]  # [1, 4, L]
                g_rev = batch["reverb_all"][:, s_idx]    # [1, 4, L]
                c_gt = batch["cls_label"][0, s_idx].argmax().item()

                res_m = final_metrics(
                    {"mixture": mix_b},
                    {"anechoic": est_ane, "reverb": est_rev},
                    {"anechoic": g_ane, "reverb": g_rev}
                )

                vec = torch.tensor([
                    res_m["SNRi"][0].item(),
                    res_m["SI-SNRi"][0].item(),
                    res_m["ILD_avg"][0].item(),
                    res_m["IPD_avg"][0].item(),
                    res_m["ITD_gccphat_avg"][0].item(),
                    float(est_cls.argmax().item() == c_gt) if est_cls is not None else 0.0,
                    1.0
                ], dtype=torch.float64, device=device)

                if not torch.isnan(vec).any() and not torch.isinf(vec).any():
                    buckets["all"] += vec
                    buckets["ov" if is_overlap else "sg"] += vec

    if world_size > 1:
        for k in buckets:
            dist.all_reduce(buckets[k], op=dist.ReduceOp.SUM)

    if rank == 0:
        def fmt(b):
            c = max(b[6].item(), 1.0)
            return f"SNRi: {b[0].item()/c:.3f} | SI-SNRi: {b[1].item()/c:.3f} | ILD: {b[2].item()/c:.3f} | IPD: {b[3].item()/c:.3f} | ITD: {b[4].item()/c:.3f} | SED Acc: {100*b[5].item()/c:.1f}% (N={int(c)})"

        sg, ov, al = buckets["sg"], buckets["ov"], buckets["all"]
        csg, cov = max(sg[6].item(), 1.0), max(ov[6].item(), 1.0)

        print("\n================ [Original SoundCompass (tse_sphe_harm_sed) 공식 메트릭 결과] ================")
        print(f" - Non-Overlapping DoA : {fmt(sg)}")
        print(f" - Overlapping DoA     : {fmt(ov)}")
        print(f" - Overall (통합)      : {fmt(al)}")
        print("\n[슬라이드 표 복사용 (SoundCompass 행)]")
        print(f"| SoundCompass | {sg[0].item()/csg:.3f} | {sg[1].item()/csg:.3f} | {sg[2].item()/csg:.3f} | {sg[3].item()/csg:.3f} | {sg[4].item()/csg:.3f} | {ov[0].item()/cov:.3f} | {ov[1].item()/cov:.3f} | {ov[2].item()/cov:.3f} | {ov[3].item()/cov:.3f} | {ov[4].item()/cov:.3f} | 4.09M |", flush=True)

    if world_size > 1:
        dist.destroy_process_group()
    os._exit(0)


if __name__ == "__main__":
    main()
