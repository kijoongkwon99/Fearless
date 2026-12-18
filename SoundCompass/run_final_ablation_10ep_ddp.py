import os, sys, time, math, argparse, contextlib, torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.models.deepasa.tse_sed_splitnet import TSE_SplitNet
from src.models.deepasa.tse_sed_splitnet_exp6 import (
    TSE_SplitNet_Exp6,
    CheckpointedExclusiveComplexMaskHead,
)
from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import (
    build_experiment_model,
    get_valid_indices_safe,
    evaluate_fast_val_ddp,
    evaluate_slide_table_ddp,
)
from run_step1_splitnet_clean_ddp import (
    INIT_CKPT_UFA0,
    compute_clean_pit_loss,
    eval_counting_and_ssr,
)


def build_ablation_model(exp_name: str, dev: torch.device, no_pipe_ckpt: bool = False):
    tse_kwargs = dict(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
    )

    if exp_name == "exp2_fullft_10ep":
        m = build_experiment_model("exp2_full_ft", INIT_CKPT_UFA0, torch.device("cpu"))
        m.to(dev)
        fa_p = sum(p.numel() for p in m.blocks.parameters() if p.requires_grad)
        return m, fa_p, 0

    if exp_name in ("exp5_nocsi_10ep", "exp5_full_10ep"):
        m = TSE_SplitNet(split_idx=3, **tse_kwargs)
        m.load_and_upgrade(INIT_CKPT_UFA0, "cpu")
        pipe = m.base.object_splitter
        if exp_name == "exp5_nocsi_10ep":
            pipe.mid_splitter.pre_interactor = nn.Identity()
            pipe.interactors = nn.ModuleList([nn.Identity() for _ in range(len(pipe.interactors))])
            pipe.term_interactor = nn.Identity()
        if no_pipe_ckpt:
            # Selective checkpointing: only checkpoint heavy dual-stream B4-B6 blocks
            heavy_blocks = set(id(pipe.blocks[i]) for i in range(pipe.split_idx, len(pipe.blocks)))
            orig_run_ckpt = pipe._run_ckpt
            pipe._run_ckpt = lambda mod, x, _hb=heavy_blocks, _fn=orig_run_ckpt: _fn(mod, x) if id(mod) in _hb else mod(x)
        m.configure_trainable_params()
        m.to(dev)
        fa_p = sum(p.numel() for p in pipe.blocks.parameters() if p.requires_grad)
        add_p = (
            sum(p.numel() for p in pipe.mid_splitter.parameters())
            + sum(p.numel() for p in pipe.interactors.parameters())
            + sum(p.numel() for p in pipe.term_interactor.parameters())
        )
        return m, fa_p, add_p

    if exp_name == "exp5_sedgate_10ep":
        m = TSE_SplitNet_Exp6(split_idx=3, **tse_kwargs)
        m.load_and_upgrade(INIT_CKPT_UFA0, "cpu")
        pipe = m.base.object_splitter
        if no_pipe_ckpt:
            # Selective checkpointing: only checkpoint heavy dual-stream B4-B6 blocks
            heavy_blocks = set(id(pipe.blocks[i]) for i in range(pipe.split_idx, len(pipe.blocks)))
            orig_run_ckpt = pipe._run_ckpt
            pipe._run_ckpt = lambda mod, x, _hb=heavy_blocks, _fn=orig_run_ckpt: _fn(mod, x) if id(mod) in _hb else mod(x)
        m.base.ane_conv = CheckpointedExclusiveComplexMaskHead(
            orig_conv=m.base.ane_conv, sed_ref_fn=m._get_sed_probs,
            emb_dim=64, n_mics=4, n_cls=13, f_dim=321,
        )
        m.base.rev_conv = CheckpointedExclusiveComplexMaskHead(
            orig_conv=m.base.rev_conv, sed_ref_fn=m._get_sed_probs,
            emb_dim=64, n_mics=4, n_cls=13, f_dim=321,
        )
        m._exp6_upgraded = True
        m.configure_trainable_params(enable_phase2_enc=False)
        m.to(dev)
        fa_p = sum(p.numel() for p in pipe.blocks.parameters() if p.requires_grad)
        add_p = (
            sum(p.numel() for p in pipe.mid_splitter.parameters())
            + sum(p.numel() for p in pipe.interactors.parameters())
            + sum(p.numel() for p in pipe.term_interactor.parameters())
            + sum(p.numel() for n, p in m.base.ane_conv.named_parameters() if not n.startswith("orig_conv."))
            + sum(p.numel() for n, p in m.base.rev_conv.named_parameters() if not n.startswith("orig_conv."))
        )
        return m, fa_p, add_p

    raise ValueError(f"Unknown exp_name: {exp_name}")


def build_param_groups(raw_m, exp_name: str, lr_main: float, pre_lr_ratio: float):
    if exp_name == "exp2_fullft_10ep":
        return [{"params": [p for p in raw_m.parameters() if p.requires_grad], "lr": lr_main, "weight_decay": 1e-4}]
    return raw_m.get_param_groups(lr_main=lr_main, lr_pre_ratio=pre_lr_ratio, weight_decay=1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=str, required=True,
                    choices=["exp2_fullft_10ep", "exp5_nocsi_10ep", "exp5_full_10ep", "exp5_sedgate_10ep"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--accum", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--pre_lr_ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no_bf16", dest="bf16", action="store_false")
    ap.add_argument("--no_pipe_ckpt", action="store_true", default=False)
    ap.add_argument("--bench_steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    # Enable TF32 for Ada Lovelace tensor cores
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    ws = int(os.environ.get("WORLD_SIZE", 1))
    rk = int(os.environ.get("RANK", 0))
    lrk = int(os.environ.get("LOCAL_RANK", 0))
    if ws > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(lrk)
    dev = torch.device(f"cuda:{lrk}")

    m, fa_p, add_p = build_ablation_model(args.exp, dev, no_pipe_ckpt=args.no_pipe_ckpt)
    tot_p = sum(p.numel() for p in m.parameters() if p.requires_grad)

    if args.smoke:
        args.epochs, args.accum = 1, 2
    tag = f"final_{args.exp}_tr10000"
    sdir = f"/tmp/smoke_{tag}" if (args.smoke or args.bench_steps > 0) else f"../ckpts/tse_{tag}"
    if rk == 0:
        os.makedirs(sdir, exist_ok=True)
        print(
            f"\n=== [{tag}{' (BENCH)' if args.bench_steps else (' (SMOKE)' if args.smoke else '')}] "
            f"GPUs={ws} | Ep={args.epochs}, accum={args.accum} | BF16={args.bf16}, NoPipeCkpt={args.no_pipe_ckpt} "
            f"| Trainable={tot_p/1e6:.2f}M (FA x6={fa_p/1e6:.2f}M, Added={add_p/1e6:.3f}M) ===",
            flush=True,
        )

    if ws > 1:
        m = DDP(m, device_ids=[lrk], find_unused_parameters=False)

    tr_ds, col = load_asa_split("overlap_fix_train", 10000)
    va_ds, _ = load_asa_split("overlap_fix_dev", 2000)
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    if args.bench_steps > 0:
        tr_ds = Subset(tr_ds, list(range(args.bench_steps * ws)))
    elif args.smoke:
        tr_ds = Subset(tr_ds, list(range(6)))
        va_ds = Subset(va_ds, list(range(4)))
        te_ds = Subset(te_ds, list(range(4)))

    smp = DistributedSampler(tr_ds, num_replicas=ws, rank=rk, shuffle=True, seed=args.seed) if ws > 1 else None
    ldr = DataLoader(
        tr_ds, batch_size=1, shuffle=(smp is None), sampler=smp,
        num_workers=4, pin_memory=True, persistent_workers=(args.bench_steps == 0 and not args.smoke),
        collate_fn=col,
    )

    raw_m = m.module if isinstance(m, DDP) else m
    start_ep, best_ov = 1, -999.0
    if args.resume:
        rck = torch.load(args.resume, map_location=dev, weights_only=False)
        raw_m.load_state_dict(rck["state_dict"], strict=True)
        start_ep = int(rck.get("epoch", 0)) + 1
        best_ov = float(rck.get("val_ov", -999.0))
        if rk == 0:
            print(f"[RESUME] {args.resume} -> start_ep={start_ep}, best_ov={best_ov:.3f}", flush=True)

    param_groups = build_param_groups(raw_m, args.exp, args.lr, args.pre_lr_ratio)
    opt = torch.optim.AdamW(param_groups)
    steps_per_ep = math.ceil(len(ldr) / args.accum)
    for pg in opt.param_groups:
        pg.setdefault("initial_lr", pg["lr"])
    init_step = (start_ep - 1) * steps_per_ep - 1 if start_ep > 1 else -1
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs * steps_per_ep), eta_min=2e-5, last_epoch=init_step
    )

    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if args.bf16 else contextlib.nullcontext

    for ep in range(start_ep, args.epochs + 1):
        m.train()
        if smp is not None:
            smp.set_epoch(ep)
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(dev)
        t_bench_start = None
        nan_cnt = 0
        pbar = tqdm(ldr, desc=f"Ep {ep}/{args.epochs} [{args.exp}]") if rk == 0 else ldr
        for st, b in enumerate(pbar, 1):
            if args.bench_steps > 0 and st == 6:
                torch.cuda.synchronize(dev)
                t_bench_start = time.time()
            for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all", "time_cls_label"]:
                b[k] = b[k].to(dev, non_blocking=True)
            v_idx = get_valid_indices_safe(b, dev)
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=3)
            rep = [g[0] for g in grps]

            should_sync = (st % args.accum == 0) or (st == len(ldr))
            sync_ctx = m.no_sync() if (ws > 1 and not should_sync) else contextlib.nullcontext()

            with sync_ctx:
                with amp_ctx():
                    out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
                # Exact FP32 loss calculation for numerical stability
                out_fp32 = {k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
                loss, a_l, s_l = compute_clean_pit_loss(out_fp32, b, grps)
                if not torch.isfinite(loss):
                    nan_cnt += 1
                    opt.zero_grad(set_to_none=True)
                    continue
                (loss / args.accum).backward()

            if should_sync:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
            if rk == 0 and (st % 25 == 0 or args.smoke or args.bench_steps > 0):
                pbar.set_postfix(a_loss=f"{a_l:.2f}", s_loss=f"{s_l:.2f}")

        if args.bench_steps > 0:
            torch.cuda.synchronize(dev)
            elapsed = time.time() - t_bench_start
            n_meas = max(1, len(ldr) - 5)
            sec_per_it = elapsed / n_meas
            pk = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
            if rk == 0:
                est_ep_hr = (sec_per_it * (10000.0 / ws)) / 3600.0
                print(
                    f"[BENCH OK | {args.exp} | BF16={args.bf16} | NoPipeCkpt={args.no_pipe_ckpt}] "
                    f"Steady={sec_per_it:.3f} s/it (~{est_ep_hr:.2f} hr/ep, ~{est_ep_hr*10:.1f} hr/10ep) "
                    f"| PeakVRAM={pk:.2f} GiB | NaNs={nan_cnt}",
                    flush=True,
                )
            break

        torch.cuda.empty_cache()
        ov_snr, ov_snri, sg_snri = evaluate_fast_val_ddp(m, va_ds, col, dev, rk, ws, tag)
        if rk == 0:
            pk = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
            print(
                f"[VAL Ep {ep}/{args.epochs} | {tag}] Ov SI-SNRi: {ov_snri:.3f} dB (Abs: {ov_snr:.3f} dB) "
                f"| Sg SI-SNRi: {sg_snri:.3f} dB | PeakVRAM: {pk:.2f} GiB | NaNs={nan_cnt}",
                flush=True,
            )
            sd_save = raw_m.state_dict()
            torch.save({"epoch": ep, "state_dict": sd_save, "val_ov": ov_snri, "val_sg": sg_snri}, os.path.join(sdir, "last.ckpt"))
            if ov_snri > best_ov:
                best_ov = ov_snri
                torch.save({"epoch": ep, "state_dict": sd_save, "val_ov": ov_snri, "val_sg": sg_snri}, os.path.join(sdir, "best.ckpt"))
        if ws > 1:
            dist.barrier()

    if args.bench_steps == 0:
        torch.cuda.empty_cache()
        best_ck = torch.load(os.path.join(sdir, "best.ckpt"), map_location=dev, weights_only=False)
        raw_m.load_state_dict(best_ck["state_dict"], strict=True)
        res = evaluate_slide_table_ddp(m, te_ds, col, dev, rk, ws, tag)

        if rk == 0:
            sg, ov = res["sg"], res["ov"]
            sg_m, ov_m, sg_f3, ov_f3, ssr_db = eval_counting_and_ssr(raw_m, te_ds, dev, n_clips=4 if args.smoke else 200)
            row = (
                f"| {tag} (best ep={best_ck.get('epoch')}) | "
                f"{sg[0]:.3f} | {sg[1]:.3f} | {sg[2]:.3f} | {sg[3]:.3f} | {sg[4]:.3f} | "
                f"{ov[0]:.3f} | {ov[1]:.3f} | {ov[2]:.3f} | {ov[3]:.3f} | {ov[4]:.3f} | "
                f"{sg_m:.1f}/{ov_m:.1f}% | {sg_f3:.1f}/{ov_f3:.1f}% | {ssr_db:.2f} dB | {tot_p/1e6:.2f}M |"
            )
            print(f"\n================ [FINAL 10EP REPORT ROW: {tag}] ================\n" + row, flush=True)
            if not args.smoke:
                with open("final_ablation_10ep_report.md", "a", encoding="utf-8") as f:
                    f.write(row + "\n")

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()
    os._exit(0)


if __name__ == "__main__":
    main()
