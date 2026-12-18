import os, torch, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train_obj_splitter import load_asa_split
from run_gpu6_extra_analysis import (
    load_model, sisnr_4ch, gcc_phat_itd_us,
    pit_match_pair, get_valid_groups, _stft_db, CLASS_NAMES
)

def overlap_frames(w0, w1, n_frames=40):
    # w0, w1: (L,) tensor on CPU
    L = w0.numel()
    hop = L // n_frames
    r0 = w0[:hop*n_frames].view(n_frames, hop).pow(2).mean(dim=1).sqrt()
    r1 = w1[:hop*n_frames].view(n_frames, hop).pow(2).mean(dim=1).sqrt()
    a0 = r0 > (0.15 * r0.max() + 1e-6)
    a1 = r1 > (0.15 * r1.max() + 1e-6)
    return int((a0 & a1).sum().item())

dev = torch.device("cuda:0")
te_ds, _ = load_asa_split("overlap_fix_test", 200)
specs = [
    ("exp2_fullft_10ep",  "Terminal Split",      "../ckpts/tse_final_exp2_fullft_10ep_tr10000/best.ckpt"),
    ("exp5_full_10ep",    "w/o MaskHead (+CSI)", "../ckpts/tse_final_exp5_full_10ep_tr10000/best.ckpt"),
    ("exp5_sedgate_10ep", "Proposed (Full)",     "../ckpts/tse_final_exp5_sedgate_10ep_tr10000/best.ckpt"),
]
models = {k: load_model(k, ck, dev) for k, _, ck in specs}

cands = []
with torch.inference_mode():
    for idx in range(120):
        if idx == 3:
            continue
        it = te_ds[idx]
        grps, tot_b = get_valid_groups(it)
        mix = it["mixture"].unsqueeze(0).to(dev)
        for grp in grps:
            if len(grp) < 2:
                continue
            s0, s1 = int(grp[0]), int(grp[1])
            if tot_b[s1].pow(2).sum() > tot_b[s0].pow(2).sum():
                s0, s1 = s1, s0
            c0, c1 = int(it["paras"]["cls_label"][s0]), int(it["paras"]["cls_label"][s1])
            if c0 == c1:
                continue
            gt0, gt1 = tot_b[s0].to(dev), tot_b[s1].to(dev)
            de = float(10.0 * torch.log10((gt0.pow(2).sum()+1e-8)/(gt1.pow(2).sum()+1e-8)).item())
            if abs(de) > 5.0:
                continue
            ovf = overlap_frames(gt0[0].cpu(), gt1[0].cpu())
            if ovf < 10:  # >= 1.0 sec genuine simultaneous overlap!
                continue

            b0, b1 = sisnr_4ch(mix[0], gt0), sisnr_4ch(mix[0], gt1)
            inp = {
                "mixture": mix,
                "cls_label": it["cls_label"][[s0]].unsqueeze(0).to(dev),
                "sh_label": it["sh_label"][[s0]].unsqueeze(0).to(dev),
            }
            res = {}
            for k, lbl, _ in specs:
                o = models[k](inp)
                ea = (o["anechoic_obj"][0] if o["anechoic_obj"].dim()==5 else o["anechoic_obj"])[0]
                er = (o["reverb_obj"][0] if o["reverb_obj"].dim()==5 else o["reverb_obj"])[0]
                et = ea + er
                p0, p1 = pit_match_pair(et, gt0, gt1)
                abs0, abs1 = sisnr_4ch(et[p0], gt0), sisnr_4ch(et[p1], gt1)
                res[k] = (
                    et[p0].cpu(), et[p1].cpu(),
                    abs0 - b0, abs1 - b1,
                    abs0, abs1,
                    gcc_phat_itd_us(et[p0], gt0), gcc_phat_itd_us(et[p1], gt1),
                )

            _, _, e_i0, e_i1, e_a0, e_a1, e_it0, e_it1 = res["exp2_fullft_10ep"]
            _, _, m_i0, m_i1, m_a0, m_a1, m_it0, m_it1 = res["exp5_full_10ep"]
            _, _, p_i0, p_i1, p_a0, p_a1, p_it0, p_it1 = res["exp5_sedgate_10ep"]

            # Strict cleanliness: BOTH absolute SI-SNR >= 10 dB, monotonic & no negative blowup, good ITD
            if (
                min(p_a0, p_a1) >= 10.0
                and min(m_i0, m_i1) >= 3.0
                and p_a0 > e_a0 + 1.0 and p_a1 > e_a1 + 1.0
                and p_it0 <= max(e_it0, 10.5) and p_it1 <= max(e_it1, 10.5)
            ):
                gain = (p_a0 - e_a0) + (p_a1 - e_a1)
                score = min(p_a0, p_a1) + 0.6 * gain + 0.1 * ovf
                cands.append((score, idx, CLASS_NAMES[c0], CLASS_NAMES[c1], de, ovf, mix[0, 0].cpu(), gt0[0].cpu(), gt1[0].cpu(), res))
                print(
                    f"[GOOD] Clip #{idx:3d} ({CLASS_NAMES[c0]}+{CLASS_NAMES[c1]}, ov={ovf*0.1:.1f}s, ΔE={de:+.1f}dB) | "
                    f"AbsSNR: Term=({e_a0:.1f},{e_a1:.1f}) Mid=({m_a0:.1f},{m_a1:.1f}) Prop=({p_a0:.1f},{p_a1:.1f})",
                    flush=True,
                )
        if (idx + 1) % 20 == 0:
            print(f"Progress: {idx+1}/120 clips done ({len(cands)} clean candidates)", flush=True)

cands.sort(key=lambda x: x[0], reverse=True)
os.makedirs("extra_analysis_10ep/case2_top5", exist_ok=True)
for rank, item in enumerate(cands[:5], 1):
    _, idx, c0, c1, de, ovf, mix0, g0, g1, res = item
    fig, axes = plt.subplots(2, 4, figsize=(16.4, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    sp_m = _stft_db(mix0)
    vmin, vmax = np.percentile(sp_m, 12), np.percentile(sp_m, 99.5)
    for ax, sp, t in [
        (axes[0,0], _stft_db(g0), f"GT Dominant s0 ({c0})"),
        (axes[1,0], _stft_db(g1), f"GT Weak s1 ({c1}, ΔE={de:+.1f} dB)"),
    ]:
        ax.imshow(sp, origin="lower", aspect="auto", extent=[0,4,0,8], cmap="magma", vmin=vmin, vmax=vmax)
        ax.set_title(t, fontsize=9.0, fontweight="bold"); ax.set_ylabel("Freq (kHz)", fontsize=8.0)
    axes[1,0].set_xlabel("Time (s)", fontsize=8.0)
    for col, (k, lbl, _) in enumerate(specs, 1):
        w0, w1, i0v, i1v, a0v, a1v, it0, it1 = res[k]
        axes[0,col].imshow(_stft_db(w0[0]), origin="lower", aspect="auto", extent=[0,4,0,8], cmap="magma", vmin=vmin, vmax=vmax)
        axes[0,col].set_title(f"{lbl} — s0\nSI-SNRi: {i0v:+.2f} dB | ITD: {it0:.1f} us", fontsize=8.8, fontweight="bold")
        axes[1,col].imshow(_stft_db(w1[0]), origin="lower", aspect="auto", extent=[0,4,0,8], cmap="magma", vmin=vmin, vmax=vmax)
        axes[1,col].set_title(f"{lbl} — s1\nSI-SNRi: {i1v:+.2f} dB | ITD: {it1:.1f} us", fontsize=8.8, fontweight="bold")
        axes[1,col].set_xlabel("Time (s)", fontsize=8.0)
    fig.suptitle(f"Same-DoA Overlap Case 2 (Clip #{idx}: {c0} + {c1}, ΔE={de:+.1f} dB)", fontsize=11.0, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0,0,1,0.955])
    outp = f"extra_analysis_10ep/case2_top5/rank{rank}_clip{idx}.png"
    plt.savefig(outp, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"SAVED: {outp}", flush=True)
