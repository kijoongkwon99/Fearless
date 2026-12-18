import os
import argparse
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from torchinfo import summary

from src.models.deepasa.tse_sed import TSE
from src.models.deepasa.tse_sed_v2 import TSE_V2
from src.training.metric.tse_metrics import final_metrics
from train_obj_splitter import load_asa_split, group_sources_by_doa


def get_active_source_indices(batch):
    # 원본 evaluate.py 기준과 동일하게 실제 활성 음원(cls_label 합 > 0 & 무음 아티팩트 제외) 추출
    cls_b = batch["cls_label"][0]
    ane_b = batch["anechoic_all"][0]
    rev_b = batch["reverb_all"][0]
    tot_b = ane_b + rev_b
    valid = (cls_b.sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
    return torch.nonzero(valid, as_tuple=False).squeeze(-1)


def strip_prefix_and_load(model, ckpt_path, device, is_v2=False):
    if is_v2:
        model.load_ufa2_and_upgrade(ckpt_path, device)
        return model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    model_keys = set(model.state_dict().keys())
    best_sd = {}
    for k, v in sd.items():
        candidates = [
            k,
            k.replace("model.", "", 1),
            k.replace("audionet.", "", 1),
            k.replace("net.", "", 1),
            k.replace("module.", "", 1),
        ]
        for cand in candidates:
            if cand in model_keys and model.state_dict()[cand].shape == v.shape:
                best_sd[cand] = v
                break
    missing, _ = model.load_state_dict(best_sd, strict=False)
    model.to(device)
    return model


def measure_complexity(model, sample_batch, device):
    """
    단일 방향 쿼리(B=1, D=1, 4초 오디오 64000 샘플) 추론 시 실제로 호출되는 활성 파라미터(Param. M)와 연산량(Mult-Adds G) 측정
    """
    model.eval()
    dummy_inp = {
        "mixture": sample_batch["mixture"][:1].to(device),
        "cls_label": sample_batch["cls_label"][:1, :1].to(device),
        "sh_label": sample_batch["sh_label"][:1, :1].to(device),
    }

    # 실제 forward에서 실행되는 모듈들의 파라미터만 정확히 집계 (미사용 legacy 레이어 제외)
    used_param_ids = set()
    hooks = []
    for mod in model.modules():
        def _hook(m, inp, out):
            for p in m.parameters(recurse=False):
                used_param_ids.add(id(p))
        hooks.append(mod.register_forward_hook(_hook))

    with torch.no_grad():
        _ = model(dummy_inp)
    for h in hooks:
        h.remove()

    active_params = sum(p.numel() for p in model.parameters() if id(p) in used_param_ids) / 1e6

    # torchinfo로 Mult-Adds (Giga MACs) 측정
    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, mix, cls_l, sh_l):
            return self.m({"mixture": mix, "cls_label": cls_l, "sh_label": sh_l})

    try:
        info = summary(
            Wrapper(model).to(device),
            input_data=(dummy_inp["mixture"], dummy_inp["cls_label"], dummy_inp["sh_label"]),
            verbose=0
        )
        mult_adds_g = info.total_mult_adds / 1e9
    except Exception:
        mult_adds_g = float("nan")

    return active_params, mult_adds_g


@torch.no_grad()
def eval_single_model_ddp(name, model, ds, collate_fn, device, rank, world_size, n_obj):
    model.eval()
    indices = list(range(rank, len(ds), world_size))
    loader = DataLoader(Subset(ds, indices), batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)

    # 3개 버킷: all(전체 음원), ov(Overlap DoA 음원), sg(Single DoA 음원)
    # 누적 순서: [SNRi, SI-SNRi, ILD, IPD, ITD, cls_ok, count]
    buckets = {
        "all": torch.zeros(7, dtype=torch.float64, device=device),
        "ov":  torch.zeros(7, dtype=torch.float64, device=device),
        "sg":  torch.zeros(7, dtype=torch.float64, device=device),
    }

    it = tqdm(loader, desc=f"[{name}]", leave=False) if rank == 0 else loader

    for batch in it:
        for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]:
            batch[k] = batch[k].to(device)

        valid_idx = get_active_source_indices(batch)
        if valid_idx.numel() == 0:
            continue

        groups = group_sources_by_doa(batch["sh_label"][0, valid_idx], valid_idx, max_groups=10)
        rep_indices = [g[0] for g in groups]

        out = model({
            "mixture": batch["mixture"],
            "cls_label": batch["cls_label"][:, rep_indices],
            "sh_label": batch["sh_label"][:, rep_indices],
        })

        mix_b = batch["mixture"]  # [1, 4, L]

        for d_idx, grp in enumerate(groups):
            # n_obj=1 모델은 [B*D, M, L] 또는 [D, 1, M, L] 형태 처리
            if "anechoic_obj" in out:
                est_ane_d = out["anechoic_obj"][d_idx]  # [J, 4, L]
                est_rev_d = out["reverb_obj"][d_idx]    # [J, 4, L]
                est_cls_d = out["cls_obj"][d_idx] if "cls_obj" in out else None
            else:
                est_ane_d = out["anechoic"][d_idx].unsqueeze(0)  # [1, 4, L]
                est_rev_d = out["reverb"][d_idx].unsqueeze(0)    # [1, 4, L]
                est_cls_d = out["cls"][d_idx].unsqueeze(0) if "cls" in out else None

            if len(grp) >= 2:
                # Overlap DoA (최대 2개 음원 평가)
                s0, s1 = grp[0], grp[1]
                g_ane = torch.stack([batch["anechoic_all"][0, s0], batch["anechoic_all"][0, s1]], dim=0)  # [2, 4, L]
                g_rev = torch.stack([batch["reverb_all"][0, s0], batch["reverb_all"][0, s1]], dim=0)      # [2, 4, L]
                c_gt = [batch["cls_label"][0, s0].argmax().item(), batch["cls_label"][0, s1].argmax().item()]

                if n_obj == 1 or est_ane_d.shape[0] == 1:
                    # 단일 슬롯 베이스라인은 동일한 방향 쿼리에 대해 1개 출력만 생성하므로 양쪽 GT에 대해 각각 평가 (기존 모델의 한계 그대로 측정)
                    e_ane_pair = est_ane_d.expand(2, -1, -1)
                    e_rev_pair = est_rev_d.expand(2, -1, -1)
                    pred_order = [0, 0]
                else:
                    # 2슬롯 모델: PIT 최적 매칭 선택 (공식 SI-SNRi 기준)
                    m_p0 = final_metrics(
                        {"mixture": mix_b.expand(2, -1, -1)},
                        {"anechoic": est_ane_d[[0, 1]], "reverb": est_rev_d[[0, 1]]},
                        {"anechoic": g_ane, "reverb": g_rev}
                    )
                    m_p1 = final_metrics(
                        {"mixture": mix_b.expand(2, -1, -1)},
                        {"anechoic": est_ane_d[[1, 0]], "reverb": est_rev_d[[1, 0]]},
                        {"anechoic": g_ane, "reverb": g_rev}
                    )
                    if m_p0["SI-SNRi"].mean().item() >= m_p1["SI-SNRi"].mean().item():
                        res_m = m_p0
                        pred_order = [0, 1]
                    else:
                        res_m = m_p1
                        pred_order = [1, 0]
                    e_ane_pair = None

                if e_ane_pair is not None:
                    res_m = final_metrics(
                        {"mixture": mix_b.expand(2, -1, -1)},
                        {"anechoic": e_ane_pair, "reverb": e_rev_pair},
                        {"anechoic": g_ane, "reverb": g_rev}
                    )

                for i_src in range(2):
                    snri_v = res_m["SNRi"][i_src].item()
                    sisnri_v = res_m["SI-SNRi"][i_src].item()
                    ild_v = res_m["ILD_avg"][i_src].item()
                    ipd_v = res_m["IPD_avg"][i_src].item()
                    itd_v = res_m["ITD_gccphat_avg"][i_src].item()
                    c_ok = float(est_cls_d[pred_order[i_src]].argmax().item() == c_gt[i_src]) if est_cls_d is not None else 0.0

                    vec = torch.tensor([snri_v, sisnri_v, ild_v, ipd_v, itd_v, c_ok, 1.0], dtype=torch.float64, device=device)
                    if not torch.isnan(vec).any() and not torch.isinf(vec).any():
                        buckets["ov"] += vec
                        buckets["all"] += vec

            else:
                # Single DoA (단독 음원 평가)
                s0 = grp[0]
                g_ane = batch["anechoic_all"][:, s0]  # [1, 4, L]
                g_rev = batch["reverb_all"][:, s0]    # [1, 4, L]
                c_gt0 = batch["cls_label"][0, s0].argmax().item()

                if n_obj == 1 or est_ane_d.shape[0] == 1:
                    res_m = final_metrics(
                        {"mixture": mix_b},
                        {"anechoic": est_ane_d[:1], "reverb": est_rev_d[:1]},
                        {"anechoic": g_ane, "reverb": g_rev}
                    )
                    best_slot = 0
                else:
                    m_s0 = final_metrics(
                        {"mixture": mix_b},
                        {"anechoic": est_ane_d[0:1], "reverb": est_rev_d[0:1]},
                        {"anechoic": g_ane, "reverb": g_rev}
                    )
                    m_s1 = final_metrics(
                        {"mixture": mix_b},
                        {"anechoic": est_ane_d[1:2], "reverb": est_rev_d[1:2]},
                        {"anechoic": g_ane, "reverb": g_rev}
                    )
                    if m_s0["SI-SNRi"].item() >= m_s1["SI-SNRi"].item():
                        res_m = m_s0
                        best_slot = 0
                    else:
                        res_m = m_s1
                        best_slot = 1

                snri_v = res_m["SNRi"][0].item()
                sisnri_v = res_m["SI-SNRi"][0].item()
                ild_v = res_m["ILD_avg"][0].item()
                ipd_v = res_m["IPD_avg"][0].item()
                itd_v = res_m["ITD_gccphat_avg"][0].item()
                c_ok = float(est_cls_d[best_slot].argmax().item() == c_gt0) if est_cls_d is not None else 0.0

                vec = torch.tensor([snri_v, sisnri_v, ild_v, ipd_v, itd_v, c_ok, 1.0], dtype=torch.float64, device=device)
                if not torch.isnan(vec).any() and not torch.isinf(vec).any():
                    buckets["sg"] += vec
                    buckets["all"] += vec

    if world_size > 1:
        for k in buckets:
            dist.all_reduce(buckets[k], op=dist.ReduceOp.SUM)

    out_stats = {}
    for k, v in buckets.items():
        cnt = max(v[6].item(), 1.0)
        out_stats[k] = {
            "SNRi": v[0].item() / cnt,
            "SI-SNRi": v[1].item() / cnt,
            "ILD": v[2].item() / cnt,
            "IPD": v[3].item() / cnt,
            "ITD": v[4].item() / cnt,
            "SED_Acc": 100.0 * v[5].item() / cnt,
            "Count": int(v[6].item()),
        }
    return out_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="overlap_fix_test")
    parser.add_argument("--max_samples", type=int, default=2000)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    ds, collate_fn = load_asa_split(args.split, max_samples=args.max_samples)

    base_kw = dict(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5
    )

    model_specs = [
        ("0. Paper Baseline (J=1)", "../ckpts/tse_sphe_harm_sed/last.ckpt", 1, False, False),
        ("1. Linear Splitter (ufa0, J=2)", "../ckpts/tse_obj_splitter_full_ufa0_tr10000/best.ckpt", 2, True, False),
        ("2. V1: Pre-Split FA2 (full_ufa2)", "../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt", 2, True, False),
        ("3. V2: Post-Split Mamba (TSE_V2)", "../ckpts/tse_obj_splitter_v2_postsplit_tr10000/best.ckpt", 2, True, True),
    ]

    all_results = []
    for title, ckpt_p, n_obj, use_noise, is_v2 in model_specs:
        if not os.path.exists(ckpt_p):
            if rank == 0:
                print(f"[Skip] {ckpt_p} not found.")
            continue

        kw = dict(**base_kw, n_obj=n_obj, use_noise_decoder=use_noise)
        m = TSE_V2(**kw) if is_v2 else TSE(**kw)
        m = strip_prefix_and_load(m, ckpt_p, device, is_v2=is_v2)

        params_m, macs_g = (0.0, 0.0)
        if rank == 0:
            params_m, macs_g = measure_complexity(m, collate_fn([ds[0]]), device)

        stats = eval_single_model_ddp(title, m, ds, collate_fn, device, rank, world_size, n_obj=n_obj)
        all_results.append((title, params_m, macs_g, stats))
        del m
        torch.cuda.empty_cache()

    if rank == 0:
        lines = []
        lines.append(f"# SoundCompass Object Separation Benchmark ({args.split}, N={len(ds)})")
        lines.append("*(공식 `src/training/metric/tse_metrics.py`: `anechoic + reverb` 4채널 다채널 공간 메트릭 기준)*\n")

        for bucket_key, bucket_title in [
            ("all", "Table 1-A. Overall Performance (전체 음원 통합 — 논문 Table 1 직접 대응)"),
            ("ov",  "Table 1-B. Overlap DoA Performance (동일 입사각 중첩 음원 전용 — 핵심 타겟)"),
            ("sg",  "Table 1-C. Single DoA Performance (단독 입사각 음원 — 기존 성능 보존 확인)"),
        ]:
            lines.append(f"### {bucket_title}")
            lines.append("| Model | SNRi (dB) ↑ | SI-SNRi (dB) ↑ | ΔILD (dB) ↓ | ΔIPD (rad) ↓ | ΔITD (μs) ↓ | SED Acc (%) ↑ | Param. (M) ↓ | Mult-Adds (G) ↓ |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for title, pm, mg, st in all_results:
                s = st[bucket_key]
                lines.append(
                    f"| **{title}** | {s['SNRi']:.3f} | **{s['SI-SNRi']:.3f}** | {s['ILD']:.3f} | {s['IPD']:.3f} | {s['ITD']:.3f} | {s['SED_Acc']:.1f}% | {pm:.2f} M | {mg:.2f} G |"
                )
            lines.append("")

        report_md = "\n".join(lines)
        print("\n" + report_md, flush=True)
        with open("table1_summary_report.md", "w", encoding="utf-8") as f:
            f.write(report_md)
        print("\n>>> [저장 완료] table1_summary_report.md 파일로도 저장되었습니다!")

    if world_size > 1:
        dist.destroy_process_group()
    os._exit(0)


if __name__ == "__main__":
    main()
