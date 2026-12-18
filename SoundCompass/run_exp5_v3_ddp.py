import os, math, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from src.models.deepasa.tse_sed_v3 import TSE_V3
from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import get_valid_indices_safe, compute_pit_loss_custom, evaluate_fast_val_ddp, evaluate_slide_table_ddp

def main():
    ws, rk, lrk = int(os.environ.get("WORLD_SIZE",1)), int(os.environ.get("RANK",0)), int(os.environ.get("LOCAL_RANK",0))
    if ws > 1: dist.init_process_group(backend="nccl"); torch.cuda.set_device(lrk)
    dev = torch.device(f"cuda:{lrk}")

    m = TSE_V3(n_fft=640,n_hop=320,win_len=640,audio_mode="ane_rev",n_srcs=10,n_mics=4,n_cls=13,angle_dim=36,sh_order=5,n_layers=6,hidden_dim=256,n_head=4,emb_dim=64,emb_ks=4,emb_hs=1,dropout=0.1,eps=1e-5,n_obj=2,use_noise_decoder=True)
    m.load_checkpoint_and_upgrade("../ckpts/tse_obj_splitter_full_ufa2_tr10000/best.ckpt", dev)
    ck = torch.load("../ckpts/tse_obj_splitter_v3_exclmask_ddp_tr15000/best.ckpt", map_location="cpu", weights_only=False)
    m.load_state_dict({k.replace("module.","",1): v for k, v in ck.get("state_dict", ck).items()}, strict=False)

    for p in m.parameters():
        p.requires_grad = False
    for blk in m.base.blocks:
        for p in blk.parameters():
            p.requires_grad = True
    unfreeze_keys = ["object_splitter", "ane_conv", "rev_conv", "noise_conv", "onoff_decoder"]
    for name, p in m.base.named_parameters():
        if any(k in name for k in unfreeze_keys) and "atst" not in name and p.numel() <= 1_500_000:
            p.requires_grad = True
    m.to(dev)

    tot_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    fa_p = sum(p.numel() for p in m.base.blocks.parameters() if p.requires_grad) + sum(p.numel() for n, p in m.base.object_splitter.named_parameters() if p.requires_grad and ("post" in n or "block" in n or "mamba" in n))
    tag, sdir = "slide_exp5_v3_full_ft_equal_tr10000", "../ckpts/tse_slide_exp5_v3_full_ft_equal_tr10000"
    if rk == 0:
        os.makedirs(sdir, exist_ok=True)
        print(f"=== [{tag}] GPUs: {ws} | MicWeight: equal | Total Trainable: {tot_p:,} ({tot_p/1e6:.2f}M) | FA+Post Trainable: {fa_p:,} ({fa_p/1e6:.2f}M) ===", flush=True)

    if ws > 1: m = DDP(m, device_ids=[lrk], find_unused_parameters=True)
    tr_ds, col = load_asa_split("overlap_fix_train", 10000)
    va_ds, _ = load_asa_split("overlap_fix_dev", 2000)
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    smp = DistributedSampler(tr_ds, num_replicas=ws, rank=rk, shuffle=True) if ws > 1 else None
    ldr = DataLoader(tr_ds, batch_size=1, shuffle=(smp is None), sampler=smp, num_workers=2, collate_fn=col)

    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5*len(ldr), eta_min=2e-5)
    best_ov = -999.0

    for ep in range(1, 6):
        m.train()
        if smp is not None: smp.set_epoch(ep)
        pbar = tqdm(ldr, desc=f"Epoch {ep}/5 [{tag}]") if rk == 0 else ldr
        for st, b in enumerate(pbar, 1):
            for k in ["mixture","cls_label","sh_label","anechoic_all","reverb_all","time_cls_label"]:
                b[k] = b[k].to(dev, non_blocking=True)
            v_idx = get_valid_indices_safe(b, dev)
            grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=3)
            rep = [g[0] for g in grps]
            opt.zero_grad(set_to_none=True)
            out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
            loss, al, sl = compute_pit_loss_custom(out, b, grps, loss_mode="sa_sdr", mic_weight="equal", n_obj=2, n_cls=13)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); sch.step()
            if rk == 0 and st % 10 == 0: pbar.set_postfix(a_loss=f"{al:.2f}", s_loss=f"{sl:.2f}")

        ov_snr, ov_snri, sg_snri = evaluate_fast_val_ddp(m, va_ds, col, dev, rk, ws, tag)
        if rk == 0:
            print(f"[VAL Ep {ep}/5 | {tag}] 4ch Overlap SI-SNRi: {ov_snri:.2f} dB (SI-SNR: {ov_snr:.2f} dB) | Single SI-SNRi: {sg_snri:.2f} dB", flush=True)
            sd = (m.module if isinstance(m, DDP) else m).state_dict()
            torch.save({"state_dict": sd}, f"{sdir}/last.ckpt")
            if ov_snri > best_ov:
                best_ov = ov_snri
                torch.save({"state_dict": sd}, f"{sdir}/best.ckpt")
        if ws > 1: dist.barrier()

    (m.module if isinstance(m, DDP) else m).load_state_dict(torch.load(f"{sdir}/best.ckpt", map_location=dev, weights_only=False)["state_dict"])
    res = evaluate_slide_table_ddp(m, te_ds, col, dev, rk, ws, tag)
    if rk == 0:
        sg, ov = res["sg"], res["ov"]
        row = f"| {tag} | {sg[0]:.3f} | {sg[1]:.3f} | {sg[2]:.3f} | {sg[3]:.3f} | {sg[4]:.3f} | {ov[0]:.3f} | {ov[1]:.3f} | {ov[2]:.3f} | {ov[3]:.3f} | {ov[4]:.3f} | {tot_p/1e6:.2f}M (FA: {fa_p/1e6:.2f}M) |"
        print(f"\n================ [SLIDE TABLE ROW: {tag}] ================\n" + row, flush=True)
        with open("slide_experiments_equal_mic_report.md", "a", encoding="utf-8") as f: f.write(row + "\n")
    if ws > 1: dist.destroy_process_group()
    os._exit(0)

if __name__ == "__main__": main()
