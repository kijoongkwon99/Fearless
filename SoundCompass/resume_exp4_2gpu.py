import os, math, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import (
    build_experiment_model, get_valid_indices_safe,
    compute_pit_loss_custom, evaluate_fast_val_ddp, evaluate_slide_table_ddp
)

def main():
    ws, rk, lrk = int(os.environ.get("WORLD_SIZE",1)), int(os.environ.get("RANK",0)), int(os.environ.get("LOCAL_RANK",0))
    if ws > 1: dist.init_process_group(backend="nccl"); torch.cuda.set_device(lrk)
    dev = torch.device(f"cuda:{lrk}")
    accum = 3

    init_ckpt = "../ckpts/tse_obj_splitter_audio_only_ufa0_tr10000/best.ckpt"
    if not os.path.exists(init_ckpt):
        init_ckpt = "../ckpts/tse_slide_exp1_splitter_equal_tr10000/best.ckpt"
    m = build_experiment_model("exp4_lora_f", init_ckpt, dev, lora_r=8, lora_alpha=16.0)

    tag, sdir = "slide_exp4_lora_f_equal_tr10000", "../ckpts/tse_slide_exp4_lora_f_equal_tr10000"
    ck = torch.load(f"{sdir}/last.ckpt", map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.to(dev)

    tot_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    fa_p = sum(p.numel() for n, p in m.named_parameters() if p.requires_grad and "blocks." in n)
    if rk == 0:
        print(f"=== [RESUME Ep 2..5 | {tag}] GPUs: {ws} (6,7 ONLY) | accum={accum} | Total: {tot_p/1e6:.2f}M | FA: {fa_p/1e6:.2f}M ===", flush=True)

    if ws > 1: m = DDP(m, device_ids=[lrk], find_unused_parameters=True)
    tr_ds, col = load_asa_split("overlap_fix_train", 10000)
    va_ds, _ = load_asa_split("overlap_fix_dev", 2000)
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    smp = DistributedSampler(tr_ds, num_replicas=ws, rank=rk, shuffle=True) if ws > 1 else None
    ldr = DataLoader(tr_ds, batch_size=1, shuffle=(smp is None), sampler=smp, num_workers=2, collate_fn=col)

    steps_per_ep = math.ceil(len(ldr) / accum)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5*steps_per_ep, eta_min=2e-5)
    for _ in range(1 * steps_per_ep):
        sch.step()

    best_ov = 7.75
    for ep in range(2, 6):
        m.train()
        if smp is not None: smp.set_epoch(ep)
        pbar = tqdm(ldr, desc=f"Epoch {ep}/5 [{tag}]") if rk == 0 else ldr
        for st, b in enumerate(pbar, 1):
            for k in ["mixture","cls_label","sh_label","anechoic_all","reverb_all","time_cls_label"]:
                b[k] = b[k].to(dev, non_blocking=True)
            v_idx = get_valid_indices_safe(b, dev)
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=3)
            rep = [g[0] for g in grps]
            if (st - 1) % accum == 0:
                opt.zero_grad(set_to_none=True)
            out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
            loss, al, sl = compute_pit_loss_custom(out, b, grps, loss_mode="sa_sdr", mic_weight="equal", n_obj=2, n_cls=13)
            (loss / accum).backward()
            if st % accum == 0 or st == len(ldr):
                torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); sch.step()
            if rk == 0 and st % 15 == 0: pbar.set_postfix(a_loss=f"{al:.2f}", s_loss=f"{sl:.2f}")

        ov_snr, ov_snri, sg_snri = evaluate_fast_val_ddp(m, va_ds, col, dev, rk, ws, tag)
        if rk == 0:
            print(f"[VAL Ep {ep}/5 | {tag}] 4ch Overlap SI-SNRi: {ov_snri:.2f} dB (SI-SNR: {ov_snr:.2f} dB) | Single SI-SNRi: {sg_snri:.2f} dB", flush=True)
            sd = (m.module if isinstance(m, DDP) else m).state_dict()
            torch.save({"state_dict": sd, "total_trainable": tot_p, "fa_trainable": fa_p}, f"{sdir}/last.ckpt")
            if ov_snri > best_ov:
                best_ov = ov_snri
                torch.save({"state_dict": sd, "total_trainable": tot_p, "fa_trainable": fa_p}, f"{sdir}/best.ckpt")
        if ws > 1: dist.barrier()

    best_sd = torch.load(f"{sdir}/best.ckpt", map_location=dev, weights_only=False)["state_dict"]
    (m.module if isinstance(m, DDP) else m).load_state_dict(best_sd)
    res = evaluate_slide_table_ddp(m, te_ds, col, dev, rk, ws, tag)
    if rk == 0:
        sg, ov = res["sg"], res["ov"]
        row = f"| {tag} | {sg[0]:.3f} | {sg[1]:.3f} | {sg[2]:.3f} | {sg[3]:.3f} | {sg[4]:.3f} | {ov[0]:.3f} | {ov[1]:.3f} | {ov[2]:.3f} | {ov[3]:.3f} | {ov[4]:.3f} | {tot_p/1e6:.2f}M (FA: {fa_p/1e6:.2f}M) |"
        print(f"\n================ [SLIDE TABLE ROW: {tag}] ================\n" + row, flush=True)
        with open("slide_experiments_equal_mic_report.md", "a", encoding="utf-8") as f: f.write(row + "\n")
    if ws > 1: dist.destroy_process_group()
    os._exit(0)

if __name__ == "__main__": main()
