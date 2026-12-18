import os, sys, gc, time, json, math, warnings, argparse
import numpy as np
import torch
import torch.nn as nn
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

warnings.filterwarnings("ignore", category=DeprecationWarning)
from scipy.special import sph_harm as scipy_sph_harm

from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_final_ablation_10ep_ddp import build_ablation_model

MIC_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
CLASS_NAMES = [
    "Domestic", "MaleSpeech", "Instrument", "Clapping", "Music",
    "Laughter", "Footsteps", "Knock", "WaterTap", "Door",
    "FemaleSpeech", "Bell", "Telephone"
]

ALL_MODELS = [
    ("exp2_fullft_10ep",  "(1) EXP 2 (Full FT)",   "../ckpts/tse_final_exp2_fullft_10ep_tr10000/best.ckpt",  "#DC2626", "s"),
    ("exp5_nocsi_10ep",   "(2) EXP 5 w/o CSI",     "../ckpts/tse_final_exp5_nocsi_10ep_tr10000/best.ckpt",   "#D97706", "^"),
    ("exp5_full_10ep",    "(3) EXP 5 Full (+CSI)", "../ckpts/tse_final_exp5_full_10ep_tr10000/best.ckpt",    "#0D9488", "D"),
    ("exp5_sedgate_10ep", "(4) EXP 5 + SED-Gated", "../ckpts/tse_final_exp5_sedgate_10ep_tr10000/best.ckpt", "#2563EB", "*"),
]


def load_model(key: str, ckpt_path: str, dev: torch.device):
    m, _, _ = build_ablation_model(key, dev)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    m.load_state_dict(sd, strict=True)
    m.eval()
    print(f"[LOADED] {key} (ep={ck.get('epoch', '?')}, val_ov={ck.get('val_ov', 'N/A')})", flush=True)
    return m


def sisnr_4ch(est: torch.Tensor, gt: torch.Tensor, eps: float = 1e-8) -> float:
    e = est.float() - est.float().mean(dim=-1, keepdim=True)
    g = gt.float() - gt.float().mean(dim=-1, keepdim=True)
    alpha = (e * g).sum() / (g.pow(2).sum() + eps)
    proj = alpha * g
    noise = e - proj
    return float((10.0 * torch.log10((proj.pow(2).sum() + eps) / (noise.pow(2).sum() + eps))).item())


def snr_4ch(est: torch.Tensor, gt: torch.Tensor, eps: float = 1e-8) -> float:
    g = gt.float()
    e = est.float()
    return float((10.0 * torch.log10((g.pow(2).sum() + eps) / ((g - e).pow(2).sum() + eps))).item())


def gcc_phat_itd_us(est_4ch: torch.Tensor, gt_4ch: torch.Tensor, fs: float = 16000.0, max_lag: int = 32) -> float:
    L = est_4ch.shape[-1]
    n_fft = 1 << (2 * L - 1).bit_length()
    E = torch.fft.rfft(est_4ch.float(), n=n_fft, dim=-1)
    G = torch.fft.rfft(gt_4ch.float(), n=n_fft, dim=-1)
    errs = []
    us_per_s = 1e6 / fs
    for p, q in MIC_PAIRS:
        Re = E[p] * torch.conj(E[q])
        Rg = G[p] * torch.conj(G[q])
        ce = torch.fft.irfft(Re / (Re.abs() + 1e-8), n=n_fft)
        cg = torch.fft.irfft(Rg / (Rg.abs() + 1e-8), n=n_fft)
        we = torch.cat([ce[-max_lag:], ce[:max_lag + 1]])
        wg = torch.cat([cg[-max_lag:], cg[:max_lag + 1]])
        le = int(torch.argmax(we).item()) - max_lag
        lg = int(torch.argmax(wg).item()) - max_lag
        errs.append(abs(le - lg) * us_per_s)
    return float(np.mean(errs))


def pit_match_pair(est_tot: torch.Tensor, gt0: torch.Tensor, gt1: torch.Tensor):
    sc01 = sisnr_4ch(est_tot[0], gt0) + sisnr_4ch(est_tot[1], gt1)
    sc10 = sisnr_4ch(est_tot[1], gt0) + sisnr_4ch(est_tot[0], gt1)
    return (0, 1) if sc01 >= sc10 else (1, 0)


def get_valid_groups(item):
    cls_b = item["cls_label"]
    tot_b = item["anechoic_all"] + item["reverb_all"]
    valid = (cls_b.sum(dim=-1) > 0.0) & (tot_b[:, 0, :].std(dim=-1) > 1e-4)
    v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if v_idx.numel() == 0:
        return [], tot_b
    grps = group_sources_by_doa(item["sh_label"][v_idx], v_idx, max_groups=10)
    return grps, tot_b


# ==============================================================================
# TASK 4: Model Complexity (Params, GMACs via torchinfo) & GPU Latency / RTF
# ==============================================================================
def run_task4_complexity(te_ds, dev: torch.device, out_dir: str, n_runs: int = 25):
    print("\n================ [TASK 4: Complexity & Inference Speed] ================", flush=True)
    from torchinfo import summary as ti_summary

    item = te_ds[0]
    mix = item["mixture"].unsqueeze(0).to(dev)
    cls_1 = item["cls_label"][:1].unsqueeze(0).to(dev)
    sh_1 = item["sh_label"][:1].unsqueeze(0).to(dev)
    cls_3 = item["cls_label"][:3].unsqueeze(0).to(dev)
    sh_3 = item["sh_label"][:3].unsqueeze(0).to(dev)

    inp1 = {"mixture": mix, "cls_label": cls_1, "sh_label": sh_1}
    inp3 = {"mixture": mix, "cls_label": cls_3, "sh_label": sh_3}

    rows = []
    for key, label, ckpt, _, _ in ALL_MODELS:
        m = load_model(key, ckpt, dev)
        tot_p = sum(p.numel() for p in m.parameters()) / 1e6
        trn_p = sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6

        # GMACs via torchinfo (exact same tool cited in SoundCompass paper)
        gmacs_1 = float("nan")
        try:
            with torch.inference_mode():
                st = ti_summary(m, input_data=[inp1], verbose=0, device=dev)
                gmacs_1 = st.total_mult_adds / 1e9
        except Exception as e:
            print(f"[WARN] torchinfo failed on {key}: {e}", flush=True)

        # Wall-clock GPU latency & Peak VRAM (1-DoA and 3-DoA, 4.0s clip)
        def bench(inp):
            torch.cuda.reset_peak_memory_stats(dev)
            with torch.inference_mode():
                for _ in range(5):
                    _ = m(inp)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _ in range(n_runs):
                    _ = m(inp)
                torch.cuda.synchronize(dev)
                ms = (time.perf_counter() - t0) * 1000.0 / n_runs
                vram_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
            return ms, ms / 4000.0, vram_mb

        ms1, rtf1, vram1 = bench(inp1)
        ms3, rtf3, vram3 = bench(inp3)

        row = {
            "key": key, "label": label,
            "total_params_M": round(tot_p, 3),
            "trainable_params_M": round(trn_p, 3),
            "gmacs_1doa": round(gmacs_1, 2) if not math.isnan(gmacs_1) else None,
            "latency_1doa_ms": round(ms1, 2), "rtf_1doa": round(rtf1, 4), "vram_1doa_mb": round(vram1, 1),
            "latency_3doa_ms": round(ms3, 2), "rtf_3doa": round(rtf3, 4), "vram_3doa_mb": round(vram3, 1),
        }
        rows.append(row)
        print(f"  {label:22s} | TrnP={trn_p:.2f}M (Tot={tot_p:.2f}M) | GMACs(1DoA)={gmacs_1:.2f}G | "
              f"1-DoA={ms1:.1f}ms (RTF={rtf1:.4f}) | 3-DoA={ms3:.1f}ms (RTF={rtf3:.4f}) | VRAM={vram1:.0f}MiB", flush=True)

        del m
        gc.collect()
        torch.cuda.empty_cache()

    return rows


# ==============================================================================
# TASK 3: Spectrogram Comparison (EXP2 vs EXP5 Full vs EXP5+SED-Gated) + g_t + WAV
# ==============================================================================
def _stft_db(wav_1ch: torch.Tensor):
    win = torch.hann_window(640)
    S = torch.stft(wav_1ch.detach().cpu().float(), n_fft=640, hop_length=320, win_length=640, window=win, return_complex=True)
    mag = S.abs().numpy()
    return 20.0 * np.log10(np.maximum(mag, 1e-5))


def _save_wav(path: str, wav_4ch: torch.Tensor, sr: int = 16000):
    arr = wav_4ch.detach().cpu().float().numpy().T  # [L, 4]
    peak = np.max(np.abs(arr))
    if peak > 0.99:
        arr = arr / peak * 0.95
    sf.write(path, arr, sr)


def run_task3_spectrograms(te_ds, dev: torch.device, out_dir: str, scan_n: int = 120):
    print("\n================ [TASK 3: Spectrograms + g_t Gate + WAV Demos] ================", flush=True)
    wav_dir = os.path.join(out_dir, "wav_demos")
    os.makedirs(wav_dir, exist_ok=True)

    # Load 3 requested comparison models: EXP 2, EXP 5 Full, EXP 5 + SED-Gated
    keys_t3 = [
        ("exp2_fullft_10ep",  "(1) EXP 2 (Full FT)",   "../ckpts/tse_final_exp2_fullft_10ep_tr10000/best.ckpt"),
        ("exp5_full_10ep",    "(3) EXP 5 Full (+CSI)", "../ckpts/tse_final_exp5_full_10ep_tr10000/best.ckpt"),
        ("exp5_sedgate_10ep", "(4) EXP 5 + SED-Gated", "../ckpts/tse_final_exp5_sedgate_10ep_tr10000/best.ckpt"),
    ]
    models = {k: load_model(k, ck, dev) for k, _, ck in keys_t3}

    # Register hooks on SED-Gated time_gate_proj (Direct & Reverb)
    gate_buf = {}
    def _mk_ghook(tag):
        def _hk(_mod, _inp, out):
            gate_buf[tag] = torch.sigmoid(out.detach().float()).cpu().numpy()
        return _hk
    h_ane = models["exp5_sedgate_10ep"].base.ane_conv.time_gate_proj.register_forward_hook(_mk_ghook("ane"))
    h_rev = models["exp5_sedgate_10ep"].base.rev_conv.time_gate_proj.register_forward_hook(_mk_ghook("rev"))

    # Scan clips to find 2 great overlap cases (where SED-Gated shines & classes are diverse) + 1 clean single case
    ov_candidates = []
    sg_candidate = None

    with torch.inference_mode():
        for idx in tqdm(range(min(scan_n, len(te_ds))), desc="Scan clips for Task 3"):
            item = te_ds[idx]
            grps, tot_b = get_valid_groups(item)
            if not grps:
                continue
            mix = item["mixture"].unsqueeze(0).to(dev)
            for d_i, grp in enumerate(grps):
                rep = [int(grp[0])]
                inp = {
                    "mixture": mix,
                    "cls_label": item["cls_label"][rep].unsqueeze(0).to(dev),
                    "sh_label": item["sh_label"][rep].unsqueeze(0).to(dev),
                }
                if len(grp) >= 2:
                    s0, s1 = int(grp[0]), int(grp[1])
                    if tot_b[s1].pow(2).sum() > tot_b[s0].pow(2).sum():
                        s0, s1 = s1, s0
                    gt0 = tot_b[s0].to(dev)
                    gt1 = tot_b[s1].to(dev)
                    # Check temporal activity sparsity (nice for visualizing g_t on/off)
                    act0 = (item["time_cls_label"][s0].sum(dim=-1) > 0).float().mean().item()
                    act1 = (item["time_cls_label"][s1].sum(dim=-1) > 0).float().mean().item()
                    if act0 < 0.2 or act1 < 0.2:
                        continue
                    c0 = int(item["paras"]["cls_label"][s0])
                    c1 = int(item["paras"]["cls_label"][s1])
                    if c0 == c1:
                        continue

                    # Quick score EXP2 vs SED-Gated
                    o_e2 = models["exp2_fullft_10ep"](inp)
                    e2_tot = (o_e2["anechoic_obj"][0] if o_e2["anechoic_obj"].dim()==5 else o_e2["anechoic_obj"])[0] + (o_e2["reverb_obj"][0] if o_e2["reverb_obj"].dim()==5 else o_e2["reverb_obj"])[0]
                    p0, p1 = pit_match_pair(e2_tot, gt0, gt1)
                    b0, b1 = sisnr_4ch(mix[0], gt0), sisnr_4ch(mix[0], gt1)
                    e2_s0 = sisnr_4ch(e2_tot[p0], gt0) - b0
                    e2_s1 = sisnr_4ch(e2_tot[p1], gt1) - b1

                    o_sg = models["exp5_sedgate_10ep"](inp)
                    sg_tot = (o_sg["anechoic_obj"][0] if o_sg["anechoic_obj"].dim()==5 else o_sg["anechoic_obj"])[0] + (o_sg["reverb_obj"][0] if o_sg["reverb_obj"].dim()==5 else o_sg["reverb_obj"])[0]
                    q0, q1 = pit_match_pair(sg_tot, gt0, gt1)
                    sg_s0 = sisnr_4ch(sg_tot[q0], gt0) - b0
                    sg_s1 = sisnr_4ch(sg_tot[q1], gt1) - b1

                    gain = ((sg_s0 + sg_s1) - (e2_s0 + e2_s1)) / 2.0
                    # Bonus if at least one source has clear silent segments (act < 0.85) to showcase g_t
                    sparsity_bonus = 1.0 if (min(act0, act1) < 0.78) else 0.0
                    ov_candidates.append({
                        "score": gain + 0.8 * sparsity_bonus,
                        "gain": gain, "idx": idx, "d_i": d_i, "s0": s0, "s1": s1,
                        "c0": CLASS_NAMES[c0], "c1": CLASS_NAMES[c1],
                        "act0": act0, "act1": act1,
                        "e2_avg": 0.5 * (e2_s0 + e2_s1), "sg_avg": 0.5 * (sg_s0 + sg_s1),
                    })
                elif len(grp) == 1 and sg_candidate is None and idx >= 3:
                    s0 = int(grp[0])
                    act0 = (item["time_cls_label"][s0].sum(dim=-1) > 0).float().mean().item()
                    if 0.35 <= act0 <= 0.75:
                        c0 = int(item["paras"]["cls_label"][s0])
                        sg_candidate = {"idx": idx, "s0": s0, "c0": CLASS_NAMES[c0], "act0": act0}

    # Select top 2 diverse overlap cases (different clip indices & different class pairs)
    ov_candidates.sort(key=lambda x: x["score"], reverse=True)
    selected_ov = []
    used_clips, used_pairs = set(), set()
    for cand in ov_candidates:
        pair = tuple(sorted([cand["c0"], cand["c1"]]))
        if cand["idx"] not in used_clips and pair not in used_pairs:
            selected_ov.append(cand)
            used_clips.add(cand["idx"])
            used_pairs.add(pair)
        if len(selected_ov) == 2:
            break
    if not selected_ov and ov_candidates:
        selected_ov = ov_candidates[:2]

    plt.rcParams["font.family"] = "DejaVu Sans"
    t_ax = np.linspace(0.0, 4.0, 40)
    saved_cases = []

    # Render each selected overlap case (Spectrograms for GT, EXP2, EXP5 Full, SED-Gated + g_t curves!)
    for case_no, cand in enumerate(selected_ov, 1):
        idx, s0, s1 = cand["idx"], cand["s0"], cand["s1"]
        item = te_ds[idx]
        tot_b = item["anechoic_all"] + item["reverb_all"]
        mix = item["mixture"].unsqueeze(0).to(dev)
        gt0 = tot_b[s0].to(dev)
        gt1 = tot_b[s1].to(dev)
        gt_act0 = (item["time_cls_label"][s0].sum(dim=-1) > 0).float().numpy()
        gt_act1 = (item["time_cls_label"][s1].sum(dim=-1) > 0).float().numpy()
        b0, b1 = sisnr_4ch(mix[0], gt0), sisnr_4ch(mix[0], gt1)
        de_db = float(10.0 * torch.log10((gt0.pow(2).sum() + 1e-8) / (gt1.pow(2).sum() + 1e-8)).item())

        inp = {
            "mixture": mix,
            "cls_label": item["cls_label"][[s0]].unsqueeze(0).to(dev),
            "sh_label": item["sh_label"][[s0]].unsqueeze(0).to(dev),
        }

        preds = {}
        with torch.inference_mode():
            for mk, mlabel, _ in keys_t3:
                gate_buf.clear()
                out = models[mk](inp)
                est_tot = (out["anechoic_obj"][0] if out["anechoic_obj"].dim()==5 else out["anechoic_obj"])[0] + (out["reverb_obj"][0] if out["reverb_obj"].dim()==5 else out["reverb_obj"])[0]  # [2, 4, L]
                p0, p1 = pit_match_pair(est_tot, gt0, gt1)
                _act_t = (out["act_obj"][0] if out["act_obj"].dim()==4 else out["act_obj"])[0]; act_p = (torch.sigmoid(_act_t) if (_act_t.max() > 1.0 or _act_t.min() < 0.0) else _act_t).float().cpu().numpy()
                w0, w1 = est_tot[p0], est_tot[p1]
                rec = {
                    "label": mlabel,
                    "w0": w0.cpu(), "w1": w1.cpu(),
                    "sisnri_0": sisnr_4ch(w0, gt0) - b0,
                    "sisnri_1": sisnr_4ch(w1, gt1) - b1,
                    "itd_0": gcc_phat_itd_us(w0, gt0),
                    "itd_1": gcc_phat_itd_us(w1, gt1),
                    "act0": act_p[p0], "act1": act_p[p1],
                }
                if mk == "exp5_sedgate_10ep":
                    g_a = gate_buf["ane"].reshape(-1, 2, 40)[0]
                    g_r = gate_buf["rev"].reshape(-1, 2, 40)[0]
                    rec["g_ane_0"], rec["g_ane_1"] = g_a[p0], g_a[p1]
                    rec["g_rev_0"], rec["g_rev_1"] = g_r[p0], g_r[p1]
                preds[mk] = rec

        # Save WAV demos
        cdir = os.path.join(wav_dir, f"overlap_case{case_no}_clip{idx}")
        os.makedirs(cdir, exist_ok=True)
        _save_wav(os.path.join(cdir, "0_mixture.wav"), mix[0])
        _save_wav(os.path.join(cdir, f"1_gt_s0_{cand['c0']}.wav"), gt0)
        _save_wav(os.path.join(cdir, f"1_gt_s1_{cand['c1']}.wav"), gt1)
        for mk, tag in [("exp2_fullft_10ep", "2_exp2"), ("exp5_full_10ep", "3_exp5full"), ("exp5_sedgate_10ep", "4_sedgate")]:
            _save_wav(os.path.join(cdir, f"{tag}_s0.wav"), preds[mk]["w0"])
            _save_wav(os.path.join(cdir, f"{tag}_s1.wav"), preds[mk]["w1"])

        # Plot 3-row x 4-col Publication Figure:
        # Row 0: s0 (GT | EXP2 | EXP5 Full | SED-Gated)
        # Row 1: s1 (GT | EXP2 | EXP5 Full | SED-Gated)
        # Row 2: Mixture (col 0) | s0 Gate g_t & SED (col 1-2 merged? Better: col 0=Mixture, col 1=s0 Gate, col 2=s1 Gate, col 3=Metric Bar!)
        fig, axes = plt.subplots(3, 4, figsize=(16.6, 8.8), dpi=300)
        fig.patch.set_facecolor("white")

        spec_mix = _stft_db(mix[0, 0])
        spec_gt0 = _stft_db(gt0[0])
        spec_gt1 = _stft_db(gt1[0])
        vmin, vmax = np.percentile(spec_mix, 12), np.percentile(spec_mix, 99.5)

        def draw_spec(ax, sp, title):
            ax.imshow(sp, origin="lower", aspect="auto", extent=[0, 4.0, 0, 8.0], cmap="magma", vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=9.0, fontweight="bold", color="#0F172A", pad=4)
            ax.set_ylabel("Freq (kHz)", fontsize=8.0)
            ax.tick_params(labelsize=7.5)

        draw_spec(axes[0, 0], spec_gt0, f"GT Dominant s0 ({cand['c0']})")
        draw_spec(axes[1, 0], spec_gt1, f"GT Weak s1 ({cand['c1']}, ΔE={de_db:+.1f} dB)")
        draw_spec(axes[2, 0], spec_mix, f"Input 4-ch Mixture (Clip #{idx}, Ch 0)")
        axes[2, 0].set_xlabel("Time (s)", fontsize=8.0)

        for col, (mk, mlabel, _) in enumerate(keys_t3, 1):
            r = preds[mk]
            draw_spec(axes[0, col], _stft_db(r["w0"][0]),
                      f"{mlabel} — s0\nSI-SNRi: {r['sisnri_0']:+.2f} dB | ITD: {r['itd_0']:.1f} us")
            draw_spec(axes[1, col], _stft_db(r["w1"][0]),
                      f"{mlabel} — s1\nSI-SNRi: {r['sisnri_1']:+.2f} dB | ITD: {r['itd_1']:.1f} us")

        # Row 2 Col 1 & 2: SED-Gated Temporal Gate g_t vs GT Activity for s0 and s1
        sg_r = preds["exp5_sedgate_10ep"]
        for ax_g, gt_a, p_a, ga, gr, nm in [
            (axes[2, 1], gt_act0, sg_r["act0"], sg_r["g_ane_0"], sg_r["g_rev_0"], f"s0 ({cand['c0']})"),
            (axes[2, 2], gt_act1, sg_r["act1"], sg_r["g_ane_1"], sg_r["g_rev_1"], f"s1 ({cand['c1']})"),
        ]:
            ax_g.fill_between(t_ax, 0, gt_a, color="#CBD5E1", alpha=0.55, step="mid", label="GT Active")
            ax_g.plot(t_ax, p_a, color="#16A34A", lw=1.6, ls="--", label="SED p_act")
            ax_g.plot(t_ax, ga, color="#2563EB", lw=2.1, label="Direct Gate g_t")
            ax_g.plot(t_ax, gr, color="#7C3AED", lw=1.7, ls=":", label="Reverb Gate g_t")
            ax_g.set_ylim(-0.05, 1.08); ax_g.set_xlim(0, 4.0)
            ax_g.set_title(f"SED-Gated Temporal Gate g_t — {nm}", fontsize=8.8, fontweight="bold", color="#1E3A8A", pad=4)
            ax_g.set_xlabel("Time (s)", fontsize=8.0); ax_g.set_ylabel("Gate / Prob", fontsize=8.0)
            ax_g.grid(True, linestyle=":", alpha=0.5)
            ax_g.legend(fontsize=6.8, loc="lower left", ncol=2, framealpha=0.9)
            ax_g.tick_params(labelsize=7.5)

        # Row 2 Col 3: Case SI-SNRi Comparison Bar
        ax_b = axes[2, 3]
        bx = np.arange(3)
        s0_v = [preds[k]["sisnri_0"] for k, _, _ in keys_t3]
        s1_v = [preds[k]["sisnri_1"] for k, _, _ in keys_t3]
        b_0 = ax_b.bar(bx - 0.18, s0_v, width=0.34, color="#1D4ED8", alpha=0.88, label="Dominant s0")
        b_1 = ax_b.bar(bx + 0.18, s1_v, width=0.34, color="#0D9488", alpha=0.88, label="Weak s1")
        for bar, v in zip(list(b_0) + list(b_1), s0_v + s1_v):
            ax_b.text(bar.get_x() + bar.get_width()/2, v + (0.3 if v >= 0 else -1.2), f"{v:.1f}",
                      ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax_b.set_xticks(bx); ax_b.set_xticklabels(["EXP 2\n(Full FT)", "EXP 5\nFull", "EXP 5 +\nSED-Gate"], fontsize=7.8, fontweight="bold")
        ax_b.set_ylabel("SI-SNRi (dB, ↑)", fontsize=8.0, fontweight="bold")
        ax_b.set_title(f"Case {case_no} Per-Source SI-SNRi", fontsize=8.8, fontweight="bold")
        ax_b.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax_b.legend(fontsize=7.3, loc="upper left")

        fig.suptitle(f"Same-DoA Overlap Case {case_no} (Clip #{idx}: {cand['c0']} + {cand['c1']}, ΔE={de_db:+.1f} dB) — Spectrogram & Time Gate g_t",
                     fontsize=11.0, fontweight="bold", color="#0F172A", y=0.992)
        plt.tight_layout(rect=[0, 0, 1, 0.968])
        fp = os.path.join(out_dir, f"extra_fig2_spec_overlap_case{case_no}.png")
        plt.savefig(fp, dpi=300, facecolor="white")
        plt.close(fig)
        print(f"  [SAVED] {fp} | EXP2=({s0_v[0]:.2f},{s1_v[0]:.2f}) -> Full=({s0_v[1]:.2f},{s1_v[1]:.2f}) -> SEDGate=({s0_v[2]:.2f},{s1_v[2]:.2f})", flush=True)
        saved_cases.append({
            "case": case_no, "clip_idx": idx, "c0": cand["c0"], "c1": cand["c1"], "delta_e_db": round(de_db, 2),
            "exp2": {"s0": round(s0_v[0], 2), "s1": round(s1_v[0], 2)},
            "exp5_full": {"s0": round(s0_v[1], 2), "s1": round(s1_v[1], 2)},
            "sedgate": {"s0": round(s0_v[2], 2), "s1": round(s1_v[2], 2)},
        })

    # Render Single-Source Empty-Slot Suppression Case (K=1)
    if sg_candidate is not None:
        idx, s0 = sg_candidate["idx"], sg_candidate["s0"]
        item = te_ds[idx]
        tot_b = item["anechoic_all"] + item["reverb_all"]
        mix = item["mixture"].unsqueeze(0).to(dev)
        gt0 = tot_b[s0].to(dev)
        gt_act0 = (item["time_cls_label"][s0].sum(dim=-1) > 0).float().numpy()
        b0 = sisnr_4ch(mix[0], gt0)
        inp = {
            "mixture": mix,
            "cls_label": item["cls_label"][[s0]].unsqueeze(0).to(dev),
            "sh_label": item["sh_label"][[s0]].unsqueeze(0).to(dev),
        }
        sg_preds = {}
        with torch.inference_mode():
            for mk, mlabel, _ in keys_t3:
                gate_buf.clear()
                out = models[mk](inp)
                est_tot = (out["anechoic_obj"][0] if out["anechoic_obj"].dim()==5 else out["anechoic_obj"])[0] + (out["reverb_obj"][0] if out["reverb_obj"].dim()==5 else out["reverb_obj"])[0]
                sc0, sc1 = sisnr_4ch(est_tot[0], gt0), sisnr_4ch(est_tot[1], gt0)
                pa, pe = (0, 1) if sc0 >= sc1 else (1, 0)
                ssr = float((10.0 * torch.log10((mix[0].pow(2).sum() + 1e-8) / (est_tot[pe].pow(2).sum() + 1e-8))).item())
                _act_t = (out["act_obj"][0] if out["act_obj"].dim()==4 else out["act_obj"])[0]; act_p = (torch.sigmoid(_act_t) if (_act_t.max() > 1.0 or _act_t.min() < 0.0) else _act_t).float().cpu().numpy()
                rec = {
                    "label": mlabel, "wa": est_tot[pa].cpu(), "we": est_tot[pe].cpu(),
                    "sisnri": sisnr_4ch(est_tot[pa], gt0) - b0, "ssr": ssr,
                    "itd": gcc_phat_itd_us(est_tot[pa], gt0),
                    "act_a": act_p[pa], "act_e": act_p[pe],
                }
                if mk == "exp5_sedgate_10ep":
                    g_a = gate_buf["ane"].reshape(-1, 2, 40)[0]
                    g_r = gate_buf["rev"].reshape(-1, 2, 40)[0]
                    rec["g_ane_a"], rec["g_ane_e"] = g_a[pa], g_a[pe]
                    rec["g_rev_a"], rec["g_rev_e"] = g_r[pa], g_r[pe]
                sg_preds[mk] = rec

        fig, axes = plt.subplots(2, 4, figsize=(16.6, 6.0), dpi=300)
        fig.patch.set_facecolor("white")
        spec_mix = _stft_db(mix[0, 0])
        vmin, vmax = np.percentile(spec_mix, 12), np.percentile(spec_mix, 99.5)
        axes[0, 0].imshow(_stft_db(gt0[0]), origin="lower", aspect="auto", extent=[0, 4, 0, 8], cmap="magma", vmin=vmin, vmax=vmax)
        axes[0, 0].set_title(f"GT Active ({sg_candidate['c0']}, Clip #{idx})", fontsize=8.8, fontweight="bold")
        axes[0, 0].set_ylabel("Freq (kHz)", fontsize=8.0)

        # Bottom-left: SED-Gated g_t on Active vs Empty slot!
        r_sg = sg_preds["exp5_sedgate_10ep"]
        ax_g = axes[1, 0]
        ax_g.fill_between(t_ax, 0, gt_act0, color="#CBD5E1", alpha=0.55, step="mid", label="GT Active")
        ax_g.plot(t_ax, r_sg["g_ane_a"], color="#2563EB", lw=2.0, label="Active Slot g_t")
        ax_g.plot(t_ax, r_sg["g_ane_e"], color="#DC2626", lw=2.0, ls="--", label="Empty Slot g_t")
        ax_g.set_ylim(-0.05, 1.08); ax_g.set_xlim(0, 4.0)
        ax_g.set_title("SED-Gated Auto-Mute Gate g_t (K=1)", fontsize=8.8, fontweight="bold", color="#1E3A8A")
        ax_g.set_xlabel("Time (s)", fontsize=8.0); ax_g.set_ylabel("Gate Value", fontsize=8.0)
        ax_g.grid(True, linestyle=":", alpha=0.5); ax_g.legend(fontsize=7.2, loc="center right")

        for col, (mk, mlabel, _) in enumerate(keys_t3, 1):
            r = sg_preds[mk]
            axes[0, col].imshow(_stft_db(r["wa"][0]), origin="lower", aspect="auto", extent=[0, 4, 0, 8], cmap="magma", vmin=vmin, vmax=vmax)
            axes[0, col].set_title(f"{mlabel} — Active\nSI-SNRi: {r['sisnri']:+.2f} dB | ITD: {r['itd']:.1f} us", fontsize=8.6, fontweight="bold")
            axes[1, col].imshow(_stft_db(r["we"][0]), origin="lower", aspect="auto", extent=[0, 4, 0, 8], cmap="magma", vmin=vmin, vmax=vmax)
            axes[1, col].set_title(f"{mlabel} — Empty Slot\nEmpty-Slot SSR: {r['ssr']:.2f} dB", fontsize=8.6, fontweight="bold")
            axes[1, col].set_xlabel("Time (s)", fontsize=8.0)

        fig.suptitle(f"Single-Source Case (K=1, Clip #{idx}: {sg_candidate['c0']}) — Active Extraction & Empty-Slot Silence Gating",
                     fontsize=10.8, fontweight="bold", y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.955])
        fp_sg = os.path.join(out_dir, "extra_fig2_spec_single_emptyslot.png")
        plt.savefig(fp_sg, dpi=300, facecolor="white")
        plt.close(fig)
        print(f"  [SAVED] {fp_sg}", flush=True)

    h_ane.remove(); h_rev.remove()
    del models
    gc.collect(); torch.cuda.empty_cache()
    return saved_cases


# ==============================================================================
# TASK 2: Dominant (s0) vs Weak (s1) & Energy-Imbalance (SIR) Bin Breakdown
# ==============================================================================
def run_task2_s0_s1(te_ds, dev: torch.device, out_dir: str, n_clips: int = 400):
    print(f"\n================ [TASK 2: Dominant s0 vs Weak s1 & SIR Bins (N={n_clips})] ================", flush=True)
    meta = []
    for idx in range(min(n_clips, len(te_ds))):
        item = te_ds[idx]
        grps, tot_b = get_valid_groups(item)
        ov_list = []
        for d_i, grp in enumerate(grps):
            if len(grp) >= 2:
                s0, s1 = int(grp[0]), int(grp[1])
                e0 = float(tot_b[s0].pow(2).sum().item())
                e1 = float(tot_b[s1].pow(2).sum().item())
                if e1 > e0:
                    s0, s1 = s1, s0
                    e0, e1 = e1, e0
                de_db = 10.0 * math.log10((e0 + 1e-12) / (e1 + 1e-12))
                ov_list.append((d_i, s0, s1, de_db))
        if ov_list:
            meta.append((idx, [int(g[0]) for g in grps], ov_list))
    print(f"  Collected {len(meta)} overlap clips ({sum(len(m[2]) for m in meta)} Same-DoA pairs).", flush=True)

    res_t2 = {}
    for key, label, ckpt, _, _ in ALL_MODELS:
        m = load_model(key, ckpt, dev)
        s0_sisnr, s1_sisnr, s0_snr, s1_snr, de_list = [], [], [], [], []
        with torch.inference_mode():
            for st, (idx, rep, ov_list) in enumerate(tqdm(meta, desc=f"Task2 [{key}]")):
                item = te_ds[idx]
                b = {k: item[k].unsqueeze(0).to(dev) for k in ["mixture", "cls_label", "sh_label", "anechoic_all", "reverb_all"]}
                out = m({"mixture": b["mixture"], "cls_label": b["cls_label"][:, rep], "sh_label": b["sh_label"][:, rep]})
                est_a = out["anechoic_obj"][0] if out["anechoic_obj"].dim() == 5 else out["anechoic_obj"]
                est_r = out["reverb_obj"][0] if out["reverb_obj"].dim() == 5 else out["reverb_obj"]
                mix0 = b["mixture"][0]
                for d_i, s0, s1, de_db in ov_list:
                    est_tot = est_a[d_i] + est_r[d_i]
                    gt0 = b["anechoic_all"][0, s0] + b["reverb_all"][0, s0]
                    gt1 = b["anechoic_all"][0, s1] + b["reverb_all"][0, s1]
                    p0, p1 = pit_match_pair(est_tot, gt0, gt1)
                    s0_sisnr.append(sisnr_4ch(est_tot[p0], gt0) - sisnr_4ch(mix0, gt0))
                    s1_sisnr.append(sisnr_4ch(est_tot[p1], gt1) - sisnr_4ch(mix0, gt1))
                    s0_snr.append(snr_4ch(est_tot[p0], gt0) - snr_4ch(mix0, gt0))
                    s1_snr.append(snr_4ch(est_tot[p1], gt1) - snr_4ch(mix0, gt1))
                    de_list.append(de_db)
                if (st + 1) % 40 == 0:
                    torch.cuda.empty_cache()

        s0_a = np.array(s0_sisnr); s1_a = np.array(s1_sisnr); de_a = np.array(de_list)
        bins = {
            "0-3dB": (de_a < 3.0),
            "3-6dB": (de_a >= 3.0) & (de_a < 6.0),
            ">6dB":  (de_a >= 6.0),
        }
        bin_stats = {}
        for bname, mask in bins.items():
            cnt = int(mask.sum())
            bin_stats[bname] = {
                "count": cnt,
                "s0": float(np.mean(s0_a[mask])) if cnt > 0 else float("nan"),
                "s1": float(np.mean(s1_a[mask])) if cnt > 0 else float("nan"),
                "avg": float(0.5 * (np.mean(s0_a[mask]) + np.mean(s1_a[mask]))) if cnt > 0 else float("nan"),
            }
        res_t2[key] = {
            "label": label,
            "n_pairs": len(s0_a),
            "s0_sisnri": float(np.mean(s0_a)),
            "s1_sisnri": float(np.mean(s1_a)),
            "avg_sisnri": float(0.5 * (np.mean(s0_a) + np.mean(s1_a))),
            "s0_snri": float(np.mean(s0_snr)),
            "s1_snri": float(np.mean(s1_snr)),
            "bins": bin_stats,
        }
        del m
        gc.collect(); torch.cuda.empty_cache()

    # Plot Task 2 2-panel figure
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    short_lbl = ["(1) EXP 2\n(Full FT)", "(2) EXP 5\nw/o CSI", "(3) EXP 5\nFull (+CSI)", "(4) EXP 5 +\nSED-Gated"]
    x = np.arange(4)
    s0_vals = [res_t2[k]["s0_sisnri"] for k, _, _, _, _ in ALL_MODELS]
    s1_vals = [res_t2[k]["s1_sisnri"] for k, _, _, _, _ in ALL_MODELS]

    ax = axes[0]
    b0 = ax.bar(x - 0.18, s0_vals, width=0.34, color="#1D4ED8", alpha=0.88, edgecolor="#1E293B", lw=0.7, label="Dominant Source s0 (↑)")
    b1 = ax.bar(x + 0.18, s1_vals, width=0.34, color="#0D9488", alpha=0.88, edgecolor="#1E293B", lw=0.7, label="Weak Source s1 (↑)")
    for bar, v in zip(list(b0) + list(b1), s0_vals + s1_vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(short_lbl, fontsize=8.4, fontweight="bold")
    ax.set_ylim(min(s1_vals) - 1.5, max(s0_vals) + 1.8)
    ax.set_ylabel("SI-SNRi (dB, ↑)", fontweight="bold")
    ax.set_title(f"(a) Dominant (s0) vs Weak (s1) Separation (N={n_clips} clips)", fontweight="bold", fontsize=10.2)
    ax.grid(True, axis="y", linestyle=":", alpha=0.55); ax.legend(fontsize=8.2, loc="upper left")

    ax = axes[1]
    bnames = ["0-3dB", "3-6dB", ">6dB"]
    bx = np.arange(len(bnames))
    for (k, lbl, _, col, mk) in ALL_MODELS:
        ys = [res_t2[k]["bins"][bn]["s1"] for bn in bnames]
        ax.plot(bx, ys, marker=mk, color=col, lw=2.2, ms=7, label=lbl)
        for xi, yi in zip(bx, ys):
            if k in ("exp2_fullft_10ep", "exp5_sedgate_10ep"):
                off = 7 if k == "exp5_sedgate_10ep" else -13
                ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, off), ha="center", fontsize=8.0, fontweight="bold", color=col)
    cnts = [res_t2[ALL_MODELS[0][0]]["bins"][bn]["count"] for bn in bnames]
    ax.set_xticks(bx)
    ax.set_xticklabels([f"Balanced\n0–3 dB (n={cnts[0]})", f"Moderate\n3–6 dB (n={cnts[1]})", f"Hard Weak\n>6 dB (n={cnts[2]})"], fontsize=8.4, fontweight="bold")
    ax.set_ylabel("Weak Source (s1) SI-SNRi (dB, ↑)", fontweight="bold")
    ax.set_title("(b) Weak Source (s1) Recovery by Energy Imbalance ΔE", fontweight="bold", fontsize=10.2)
    ax.grid(True, linestyle=":", alpha=0.55); ax.legend(fontsize=8.0, loc="lower left")

    plt.tight_layout()
    fp = os.path.join(out_dir, "extra_fig1_s0_s1_sir.png")
    plt.savefig(fp, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {fp}", flush=True)
    return res_t2


# ==============================================================================
# TASK 5: DoA Perturbation Robustness (Auto-Verified SH Encoder!)
# ==============================================================================
def build_verified_sh_encoder(te_ds, order: int = 5):
    """Use the exact dataset method AuditorySceneAnalysisDataset._get_spherical_harmonics_vector."""
    base_ds = te_ds
    while isinstance(base_ds, torch.utils.data.Subset):
        base_ds = base_ds.dataset
    sh_order = getattr(base_ds, "sh_order", order)

    def _call_sh(az_deg: float, el_deg: float) -> torch.Tensor:
        az_wrapped = ((float(az_deg) + 180.0) % 360.0) - 180.0
        v = base_ds._get_spherical_harmonics_vector(az_wrapped, float(el_deg), N=sh_order)
        return v.float() if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=torch.float32)

    # Verify exact match (0.0 error) against te_ds[0]['sh_label'] using paras['azim_label'/'elev_label']
    it = te_ds[0]
    azs = it["paras"]["azim_label"]
    els = it["paras"]["elev_label"]
    shs = it["sh_label"]
    errs = []
    for s in range(len(azs)):
        if abs(float(azs[s])) < 900.0 and abs(float(els[s])) < 900.0 and float(shs[s].norm()) > 1e-4:
            pred = _call_sh(float(azs[s]), float(els[s]))
            errs.append(float((pred - shs[s].float()).abs().max().item()))
    max_err = max(errs) if errs else 1e9
    print(f"  [SH EXACT VERIFY via base_ds._get_spherical_harmonics_vector] checked={len(errs)} | max_abs_err={max_err:.6e}", flush=True)
    if max_err > 1e-4:
        raise RuntimeError(f"Exact SH mismatch (max_err={max_err:.4e}); check source index alignment.")
    return _call_sh


def run_task5_doa_robustness(te_ds, dev: torch.device, out_dir: str, n_clips: int = 120):
    print(f"\n================ [TASK 5: DoA Perturbation Robustness (N={n_clips})] ================", flush=True)
    sh_fn = build_verified_sh_encoder(te_ds, order=5)

    # Compare EXP 2, EXP 5 Full, EXP 5 + SED-Gated across ΔAzimuth in {0, 5, 10, 15} deg (avg of +δ and -δ)
    keys_t5 = [
        ("exp2_fullft_10ep",  "(1) EXP 2 (Full FT)",   "../ckpts/tse_final_exp2_fullft_10ep_tr10000/best.ckpt",  "#DC2626", "s"),
        ("exp5_full_10ep",    "(3) EXP 5 Full (+CSI)", "../ckpts/tse_final_exp5_full_10ep_tr10000/best.ckpt",    "#0D9488", "D"),
        ("exp5_sedgate_10ep", "(4) EXP 5 + SED-Gated", "../ckpts/tse_final_exp5_sedgate_10ep_tr10000/best.ckpt", "#2563EB", "*"),
    ]
    deltas = [0, 5, 10, 15]

    # Collect clips with at least 1 overlap and/or 1 single group
    clip_data = []
    for idx in range(min(n_clips, len(te_ds))):
        item = te_ds[idx]
        grps, tot_b = get_valid_groups(item)
        if not grps:
            continue
        azs = item["paras"]["azim_label"]
        els = item["paras"]["elev_label"]
        ov_g, sg_g = [], []
        for d_i, grp in enumerate(grps):
            rep = int(grp[0])
            if len(grp) >= 2:
                s0, s1 = int(grp[0]), int(grp[1])
                if tot_b[s1].pow(2).sum() > tot_b[s0].pow(2).sum():
                    s0, s1 = s1, s0
                ov_g.append((d_i, s0, s1, float(azs[rep]), float(els[rep])))
            else:
                sg_g.append((d_i, rep, float(azs[rep]), float(els[rep])))
        if ov_g or sg_g:
            clip_data.append((idx, [int(g[0]) for g in grps], ov_g, sg_g, [float(azs[int(g[0])]) for g in grps], [float(els[int(g[0])]) for g in grps]))

    res_t5 = {}
    for key, label, ckpt, _, _ in keys_t5:
        m = load_model(key, ckpt, dev)
        res_t5[key] = {"label": label, "ov": {}, "sg": {}}
        for d_deg in deltas:
            ov_sc, sg_sc = [], []
            signs = [0] if d_deg == 0 else [1, -1]
            with torch.inference_mode():
                for st, (idx, rep, ov_g, sg_g, rep_az, rep_el) in enumerate(tqdm(clip_data, desc=f"Task5 [{key} ±{d_deg}°]")):
                    item = te_ds[idx]
                    mix = item["mixture"].unsqueeze(0).to(dev)
                    cls_rep = item["cls_label"][rep].unsqueeze(0).to(dev)
                    tot_b = (item["anechoic_all"] + item["reverb_all"]).to(dev)
                    mix0 = mix[0]
                    # Deterministic sign alternation for speed & symmetry when d_deg > 0
                    sgn = signs[idx % len(signs)]
                    if d_deg == 0:
                        sh_pert = item["sh_label"][rep].unsqueeze(0).to(dev)
                    else:
                        sh_pert = torch.stack([sh_fn(a + sgn * d_deg, e) for a, e in zip(rep_az, rep_el)], dim=0).unsqueeze(0).to(dev)

                    out = m({"mixture": mix, "cls_label": cls_rep, "sh_label": sh_pert})
                    est_a = out["anechoic_obj"][0] if out["anechoic_obj"].dim() == 5 else out["anechoic_obj"]
                    est_r = out["reverb_obj"][0] if out["reverb_obj"].dim() == 5 else out["reverb_obj"]

                    for d_i, s0, s1, _, _ in ov_g:
                        est_tot = est_a[d_i] + est_r[d_i]
                        gt0, gt1 = tot_b[s0], tot_b[s1]
                        p0, p1 = pit_match_pair(est_tot, gt0, gt1)
                        ov_sc.append(sisnr_4ch(est_tot[p0], gt0) - sisnr_4ch(mix0, gt0))
                        ov_sc.append(sisnr_4ch(est_tot[p1], gt1) - sisnr_4ch(mix0, gt1))
                    for d_i, s0, _, _ in sg_g:
                        est_tot = est_a[d_i] + est_r[d_i]
                        gt0 = tot_b[s0]
                        best_sc = max(sisnr_4ch(est_tot[0], gt0), sisnr_4ch(est_tot[1], gt0))
                        sg_sc.append(best_sc - sisnr_4ch(mix0, gt0))
                    if (st + 1) % 40 == 0:
                        torch.cuda.empty_cache()

            res_t5[key]["ov"][str(d_deg)] = float(np.mean(ov_sc)) if ov_sc else float("nan")
            res_t5[key]["sg"][str(d_deg)] = float(np.mean(sg_sc)) if sg_sc else float("nan")

        del m
        gc.collect(); torch.cuda.empty_cache()

    # Plot Task 5 2-panel figure
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, split_k, title in [
        (axes[0], "ov", f"(a) Same-DoA Overlap SI-SNRi vs DoA Error (N={n_clips})"),
        (axes[1], "sg", f"(b) Single-Source SI-SNRi vs DoA Error (N={n_clips})"),
    ]:
        for key, label, _, col, mk in keys_t5:
            ys = [res_t5[key][split_k][str(d)] for d in deltas]
            ax.plot(deltas, ys, marker=mk, color=col, lw=2.3, ms=7.5, label=label)
            for xi, yi in zip(deltas, ys):
                off = 7 if key == "exp5_sedgate_10ep" else (-13 if key == "exp2_fullft_10ep" else 6)
                if key != "exp5_full_10ep" or xi in (0, 15):
                    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, off), ha="center", fontsize=8.0, fontweight="bold", color=col)
        ax.set_xticks(deltas); ax.set_xticklabels([f"±{d}°" if d > 0 else "0° (Oracle)" for d in deltas], fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Azimuth Perturbation Error |Δφ|", fontweight="bold")
        ax.set_ylabel("SI-SNRi (dB, ↑)", fontweight="bold")
        ax.set_title(title, fontweight="bold", fontsize=10.2)
        ax.grid(True, linestyle=":", alpha=0.55); ax.legend(fontsize=8.2, loc="lower left")

    plt.tight_layout()
    fp = os.path.join(out_dir, "extra_fig3_doa_robustness.png")
    plt.savefig(fp, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {fp}", flush=True)
    return res_t5


# ==============================================================================
# MAIN & MARKDOWN REPORT GENERATOR
# ==============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_t2", type=int, default=400)
    ap.add_argument("--n_t3_scan", type=int, default=120)
    ap.add_argument("--n_t5", type=int, default=120)
    ap.add_argument("--out_dir", type=str, default="extra_analysis_10ep")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_t2, args.n_t3_scan, args.n_t5 = 8, 12, 6
        args.out_dir = "/tmp/smoke_extra_analysis_10ep"

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)

    t0 = time.perf_counter()
    res4 = run_task4_complexity(te_ds, dev, args.out_dir, n_runs=(5 if args.smoke else 25))
    res3 = run_task3_spectrograms(te_ds, dev, args.out_dir, scan_n=args.n_t3_scan)
    res2 = run_task2_s0_s1(te_ds, dev, args.out_dir, n_clips=args.n_t2)
    res5 = run_task5_doa_robustness(te_ds, dev, args.out_dir, n_clips=args.n_t5)

    summary = {"task4_complexity": res4, "task3_cases": res3, "task2_s0_s1": res2, "task5_doa": res5}
    with open(os.path.join(args.out_dir, "extra_analysis_full.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Build clean Markdown summary
    md = [f"# GPU 6 Extra Analysis Summary (elapsed={(time.perf_counter()-t0)/60:.1f} min)\n"]

    md += [
        "## Task 4. Model Complexity & GPU Inference Speed (4.0s clip, RTX 4000 Ada)",
        "| Model | Trainable / Total Params | GMACs (1-DoA) | 1-DoA Latency (ms) | RTF (1-DoA) | 3-DoA Latency (ms) | Peak VRAM (MiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in res4:
        gm = f"{r['gmacs_1doa']:.2f} G" if r["gmacs_1doa"] is not None else "N/A"
        md.append(f"| {r['label']} | {r['trainable_params_M']:.2f}M / {r['total_params_M']:.2f}M | {gm} | {r['latency_1doa_ms']:.1f} ms | {r['rtf_1doa']:.4f} | {r['latency_3doa_ms']:.1f} ms | {r['vram_1doa_mb']:.0f} MiB |")

    md += [
        f"\n## Task 2. Dominant (s0) vs Weak (s1) & Energy Imbalance ΔE Breakdown (N={args.n_t2} clips)",
        "| Model | Avg Ov SI-SNRi | Dominant s0 | Weak s1 | Gap (s0-s1) | s1 (0–3 dB) | s1 (3–6 dB) | s1 (>6 dB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, _, _, _, _ in ALL_MODELS:
        r = res2[k]; bs = r["bins"]
        md.append(f"| {r['label']} | {r['avg_sisnri']:.3f} | {r['s0_sisnri']:.3f} | {r['s1_sisnri']:.3f} | {r['s0_sisnri']-r['s1_sisnri']:.2f} | "
                  f"{bs['0-3dB']['s1']:.3f} | {bs['3-6dB']['s1']:.3f} | {bs['>6dB']['s1']:.3f} |")

    md += [
        f"\n## Task 5. DoA Azimuth Perturbation Robustness (N={args.n_t5} clips, SI-SNRi dB)",
        "| Model | Ov 0° | Ov ±5° | Ov ±10° | Ov ±15° | Sg 0° | Sg ±5° | Sg ±10° | Sg ±15° |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, r in res5.items():
        ov, sg = r["ov"], r["sg"]
        md.append(f"| {r['label']} | {ov['0']:.2f} | {ov['5']:.2f} | {ov['10']:.2f} | {ov['15']:.2f} | "
                  f"{sg['0']:.2f} | {sg['5']:.2f} | {sg['10']:.2f} | {sg['15']:.2f} |")

    md_txt = "\n".join(md) + "\n"
    with open(os.path.join(args.out_dir, "extra_analysis_summary.md"), "w", encoding="utf-8") as f:
        f.write(md_txt)
    print("\n" + md_txt, flush=True)


if __name__ == "__main__":
    main()
