import os, json, wave, zipfile, itertools, torch
import numpy as np
from tqdm import tqdm

from src.models.deepasa.tse_sed import TSE
from train_obj_splitter import load_asa_split, group_sources_by_doa
from run_slide_exps_ddp import get_valid_indices_safe
from eval_soundcompass_loss import build_original_soundcompass
from eval_unified_loss_exp56 import load_ckpt_smart
from eval_fix_exp56 import build_exp56_strict

TARGET_MEAN_DB = 12.482
SCAN_CLIPS = 80
N_SAMPLES = 5
OUT_DIR = "listening_samples_5avg"


def sisnr_4ch(est: torch.Tensor, gt: torch.Tensor, eps: float = 1e-8) -> float:
    # est, gt: [M=4, L]
    e = est - est.mean(dim=-1, keepdim=True)
    g = gt - gt.mean(dim=-1, keepdim=True)
    alpha = (e * g).sum(dim=-1, keepdim=True) / (g.pow(2).sum(dim=-1, keepdim=True) + eps)
    proj = alpha * g
    noise = e - proj
    snr = 10.0 * torch.log10((proj.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps))
    return float(snr.mean().item())


def pit_align_2src(est_2: torch.Tensor, gt0: torch.Tensor, gt1: torch.Tensor, mix: torch.Tensor):
    # est_2: [2, M, L] -> align slots to (gt0, gt1) by maximizing average SI-SNRi
    in0 = sisnr_4ch(mix, gt0)
    in1 = sisnr_4ch(mix, gt1)
    s00 = sisnr_4ch(est_2[0], gt0) - in0
    s11 = sisnr_4ch(est_2[1], gt1) - in1
    s10 = sisnr_4ch(est_2[1], gt0) - in0
    s01 = sisnr_4ch(est_2[0], gt1) - in1
    if (s00 + s11) >= (s10 + s01):
        return (0, 1), est_2[0], est_2[1], s00, s11, 0.5 * (s00 + s11)
    return (1, 0), est_2[1], est_2[0], s10, s01, 0.5 * (s10 + s01)


def save_wav_mono(path: str, wav_1d: np.ndarray, sr: int = 16000, scale: float = 1.0):
    x = np.clip(wav_1d * scale, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def build_exp2(dev: torch.device):
    m = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1,
        dropout=0.1, eps=1e-5, n_obj=2, use_noise_decoder=True,
    )
    load_ckpt_smart(m, "../ckpts/tse_slide_exp2_full_ft_equal_tr10000/best.ckpt", "EXP 2 (Full FT)")
    return m.to(dev).eval()


def run_forward(model, item, dev):
    b = {k: (v.unsqueeze(0).to(dev) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
    v_idx = get_valid_indices_safe(b, dev)
    if len(v_idx) == 0:
        return None, None, None
    grps = group_sources_by_doa(b["sh_label"][0, v_idx], v_idx, max_groups=3)
    rep = [g[0] for g in grps]
    with torch.inference_mode():
        out = model({
            "mixture": b["mixture"],
            "cls_label": b["cls_label"][:, rep],
            "sh_label": b["sh_label"][:, rep],
        })
    return b, grps, out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = torch.device("cuda:0")
    te_ds, _ = load_asa_split("overlap_fix_test", 2000)
    sr = int(getattr(te_ds, "sr", getattr(te_ds, "sample_rate", getattr(te_ds, "fs", 16000))))

    # 1) Scan overlap groups using EXP 6 to find 5 representative average samples
    print(f"[Step 1] Scanning first {SCAN_CLIPS} test clips with EXP 6 (target mean ~ {TARGET_MEAN_DB:.2f} dB)...", flush=True)
    m_exp6, _ = build_exp56_strict("EXP 6 (SplitNet Final)", dev)

    candidates = []
    for clip_idx in tqdm(range(SCAN_CLIPS), desc="Scanning EXP 6"):
        item = te_ds[clip_idx]
        b, grps, out = run_forward(m_exp6, item, dev)
        if b is None:
            continue
        mix = b["mixture"][0]
        ane_all, rev_all = b["anechoic_all"][0], b["reverb_all"][0]
        cls_all = b["cls_label"][0]

        for d_idx, grp in enumerate(grps):
            if len(grp) < 2:
                continue
            s0, s1 = grp[0], grp[1]
            gt0 = ane_all[s0] + rev_all[s0]
            gt1 = ane_all[s1] + rev_all[s1]
            # Check both sources have reasonable energy (not near-silent)
            e0 = float(gt0.pow(2).mean().item())
            e1 = float(gt1.pow(2).mean().item())
            if min(e0, e1) < 1e-6:
                continue
            sir_db = 10.0 * np.log10((e0 + 1e-12) / (e1 + 1e-12))
            est6 = out["anechoic_obj"][d_idx] + out["reverb_obj"][d_idx]
            _, _, _, snri0, snri1, avg6 = pit_align_2src(est6, gt0, gt1, mix)
            c0 = int(cls_all[s0].argmax().item())
            c1 = int(cls_all[s1].argmax().item())
            candidates.append({
                "clip_idx": clip_idx,
                "d_idx": d_idx,
                "s0": int(s0), "s1": int(s1),
                "c0": c0, "c1": c1,
                "sir_db": float(sir_db),
                "exp6_avg": float(avg6),
                "exp6_s0": float(snri0), "exp6_s1": float(snri1),
                "dist": abs(avg6 - TARGET_MEAN_DB),
            })

    # Prefer well-balanced SIR (|SIR| <= 8 dB) & distinct clips/class pairs closest to 12.482 dB
    candidates.sort(key=lambda x: (0 if abs(x["sir_db"]) <= 8.0 else 1, x["dist"]))
    selected = []
    used_clips = set()
    used_pairs = set()
    for cand in candidates:
        pair = tuple(sorted((cand["c0"], cand["c1"])))
        if cand["clip_idx"] in used_clips:
            continue
        if pair in used_pairs and len(candidates) > 20:
            continue
        selected.append(cand)
        used_clips.add(cand["clip_idx"])
        used_pairs.add(pair)
        if len(selected) == N_SAMPLES:
            break

    selected.sort(key=lambda x: x["exp6_avg"])
    print("\n[Selected 5 Average Samples]")
    for i, c in enumerate(selected, 1):
        print(f"  Sample {i}: clip={c['clip_idx']}, grp={c['d_idx']}, cls=({c['c0']},{c['c1']}), SIR={c['sir_db']:+.1f} dB, EXP6 Ov SI-SNRi={c['exp6_avg']:.2f} dB")

    # 2) Extract EXP 6 first (already loaded), then Base, EXP 2, EXP 5
    cache = {i: {"meta": c, "wavs": {}, "metrics": {}} for i, c in enumerate(selected, 1)}

    def collect_for_model(model_key, model, is_j1=False):
        for sid, info in cache.items():
            c = info["meta"]
            item = te_ds[c["clip_idx"]]
            b, grps, out = run_forward(model, item, dev)
            d_idx = c["d_idx"]
            mix = b["mixture"][0]
            ane_all, rev_all = b["anechoic_all"][0], b["reverb_all"][0]
            gt0 = ane_all[c["s0"]] + rev_all[c["s0"]]
            gt1 = ane_all[c["s1"]] + rev_all[c["s1"]]

            if "mixture" not in info["wavs"]:
                info["wavs"]["mixture"] = mix[0].cpu().numpy()
                info["wavs"]["gt_s0"] = gt0[0].cpu().numpy()
                info["wavs"]["gt_s1"] = gt1[0].cpu().numpy()
                oracle_sum = gt0 + gt1
                info["wavs"]["oracle_sum"] = oracle_sum[0].cpu().numpy()
                in0, in1 = sisnr_4ch(mix, gt0), sisnr_4ch(mix, gt1)
                o0 = sisnr_4ch(oracle_sum, gt0) - in0
                o1 = sisnr_4ch(oracle_sum, gt1) - in1
                info["metrics"]["oracle_sum"] = {"s0": o0, "s1": o1, "avg": 0.5 * (o0 + o1)}
                info["L"] = int(mix.shape[-1])

            est = out["anechoic_obj"][d_idx] + out["reverb_obj"][d_idx]
            act_max = torch.sigmoid(out["act_obj"][d_idx]).max(dim=-1).values.cpu().tolist()
            if is_j1:
                est1 = est[0]
                in0, in1 = sisnr_4ch(mix, gt0), sisnr_4ch(mix, gt1)
                sc0 = sisnr_4ch(est1, gt0) - in0
                sc1 = sisnr_4ch(est1, gt1) - in1
                info["wavs"][f"{model_key}_s0"] = est1[0].cpu().numpy()
                info["metrics"][model_key] = {"s0": sc0, "s1": sc1, "avg": 0.5 * (sc0 + sc1), "act": act_max}
            else:
                perm, w0, w1, snri0, snri1, avg = pit_align_2src(est, gt0, gt1, mix)
                info["wavs"][f"{model_key}_s0"] = w0[0].cpu().numpy()
                info["wavs"][f"{model_key}_s1"] = w1[0].cpu().numpy()
                info["metrics"][model_key] = {
                    "s0": snri0, "s1": snri1, "avg": avg,
                    "act": [act_max[perm[0]], act_max[perm[1]]]
                }

    print("\n[Step 2] Running inference on the 5 selected samples across all 4 models...", flush=True)
    collect_for_model("exp6", m_exp6, is_j1=False)
    del m_exp6; torch.cuda.empty_cache()

    m_base = build_original_soundcompass("../ckpts/tse_sphe_harm_sed/last.ckpt", dev)
    collect_for_model("base", m_base, is_j1=True)
    del m_base; torch.cuda.empty_cache()

    m_exp2 = build_exp2(dev)
    collect_for_model("exp2", m_exp2, is_j1=False)
    del m_exp2; torch.cuda.empty_cache()

    m_exp5, _ = build_exp56_strict("EXP 5 (SplitNet)", dev)
    collect_for_model("exp5", m_exp5, is_j1=False)
    del m_exp5; torch.cuda.empty_cache()

    # 3) Save WAVs & generate interactive index.html comparison board
    html_cards = []
    summary_rows = []
    for sid, info in cache.items():
        sdir = os.path.join(OUT_DIR, f"sample_{sid:02d}")
        os.makedirs(sdir, exist_ok=True)
        mix_peak = float(np.max(np.abs(info["wavs"]["mixture"])))
        scale = 0.88 / max(mix_peak, 1e-6)

        files = [
            ("00_mixture.wav",           "mixture"),
            ("01_gt_s0.wav",             "gt_s0"),
            ("02_gt_s1.wav",             "gt_s1"),
            ("03_oracle_sum.wav",        "oracle_sum"),
            ("04_soundcompass_base.wav", "base_s0"),
            ("05_exp2_s0.wav",           "exp2_s0"),
            ("06_exp2_s1.wav",           "exp2_s1"),
            ("07_exp5_s0.wav",           "exp5_s0"),
            ("08_exp5_s1.wav",           "exp5_s1"),
            ("09_exp6_s0.wav",           "exp6_s0"),
            ("10_exp6_s1.wav",           "exp6_s1"),
        ]
        for fname, key in files:
            save_wav_mono(os.path.join(sdir, fname), info["wavs"][key], sr=sr, scale=scale)

        m = info["metrics"]
        meta = info["meta"]
        summary_rows.append((sid, meta, m))

        def player(rel_path, label, badge=""):
            return f'<div class="track"><div class="tlabel">{label} <span class="badge">{badge}</span></div><audio controls preload="none" src="sample_{sid:02d}/{rel_path}"></audio></div>'

        card = f"""
        <div class="card">
          <h2>Sample {sid:02d} — Test Clip #{meta['clip_idx']} (DoA Group {meta['d_idx']}, Classes: {meta['c0']} &amp; {meta['c1']}, SIR: {meta['sir_db']:+.1f} dB, {info['L']/sr:.1f}s @ {sr}Hz)</h2>
          <div class="grid">
            <div class="col ref">
              <h3>Reference (Input &amp; GT)</h3>
              {player("00_mixture.wav", "Input Mixture (Mic 0)", "4ch Mix")}
              {player("01_gt_s0.wav", f"GT Source 0 (cls {meta['c0']})", "Target 0")}
              {player("02_gt_s1.wav", f"GT Source 1 (cls {meta['c1']})", "Target 1")}
              {player("03_oracle_sum.wav", "Oracle Sum (gt0+gt1)", f"Avg {m['oracle_sum']['avg']:.2f} dB")}
            </div>
            <div class="col base">
              <h3>SoundCompass Base (J=1)</h3>
              {player("04_soundcompass_base.wav", "Single Output (Unseparated)", f"Avg {m['base']['avg']:.2f} dB")}
              <div class="note">vs s0: {m['base']['s0']:.2f} dB<br>vs s1: {m['base']['s1']:.2f} dB<br>(No 2nd slot)</div>
            </div>
            <div class="col e2">
              <h3>EXP 2 (Full FT)</h3>
              {player("05_exp2_s0.wav", "Slot → s0", f"{m['exp2']['s0']:.2f} dB")}
              {player("06_exp2_s1.wav", "Slot → s1", f"{m['exp2']['s1']:.2f} dB")}
              <div class="note"><b>Avg: {m['exp2']['avg']:.2f} dB</b><br>max act: {m['exp2']['act'][0]:.2f} / {m['exp2']['act'][1]:.2f}</div>
            </div>
            <div class="col e5">
              <h3>EXP 5 (SplitNet)</h3>
              {player("07_exp5_s0.wav", "Slot → s0", f"{m['exp5']['s0']:.2f} dB")}
              {player("08_exp5_s1.wav", "Slot → s1", f"{m['exp5']['s1']:.2f} dB")}
              <div class="note"><b>Avg: {m['exp5']['avg']:.2f} dB</b><br>max act: {m['exp5']['act'][0]:.2f} / {m['exp5']['act'][1]:.2f}</div>
            </div>
            <div class="col e6">
              <h3>EXP 6 (SplitNet Final)</h3>
              {player("09_exp6_s0.wav", "Slot → s0", f"{m['exp6']['s0']:.2f} dB")}
              {player("10_exp6_s1.wav", "Slot → s1", f"{m['exp6']['s1']:.2f} dB")}
              <div class="note"><b>Avg: {m['exp6']['avg']:.2f} dB</b><br>max act: {m['exp6']['act'][0]:.2f} / {m['exp6']['act'][1]:.2f}</div>
            </div>
          </div>
        </div>"""
        html_cards.append(card)

    html = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>SoundCompass Same-DoA Separation — 5 Average Samples Listening Test</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f8fafc; color: #0f172a; margin: 24px; }}
  h1 {{ color: #1e3a5f; margin-bottom: 6px; }}
  .sub {{ color: #475569; margin-bottom: 22px; font-size: 14px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 12px; padding: 18px; margin-bottom: 22px; box-shadow: 0 2px 6px rgba(15,23,42,0.05); }}
  .card h2 {{ margin: 0 0 14px 0; font-size: 17px; color: #1e3a5f; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }}
  .col {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; }}
  .col.e5 {{ background: #f0fdfa; border-color: #99f6e4; }}
  .col.e6 {{ background: #eff6ff; border-color: #93c5fd; }}
  .col h3 {{ margin: 0 0 10px 0; font-size: 14px; color: #0f172a; }}
  .track {{ margin-bottom: 10px; }}
  .tlabel {{ font-size: 12px; font-weight: 600; margin-bottom: 4px; display: flex; justify-content: space-between; }}
  .badge {{ background: #e2e8f0; color: #1e293b; border-radius: 6px; padding: 1px 6px; font-size: 11px; }}
  .col.e6 .badge {{ background: #dbeafe; color: #1d4ed8; }}
  audio {{ width: 100%; height: 32px; }}
  .note {{ font-size: 12px; color: #334155; margin-top: 6px; line-height: 1.45; }}
</style></head><body>
<h1>SoundCompass Same-DoA Separation — 5개 평균 샘플 청취 비교</h1>
<div class="sub">Official Test Set (overlap_fix_test) 중 EXP 6 평균 성능(~12.48 dB) 근방의 대표 중첩 샘플 5개 | 모든 모델 출력은 PIT 기준 GT s0 / s1에 동일 정렬 (Mic 0, {sr} Hz)</div>
{''.join(html_cards)}
<script>
  // Auto-pause other players when a new track starts
  document.addEventListener('play', e => {{
    document.querySelectorAll('audio').forEach(a => {{ if (a !== e.target) a.pause(); }});
  }}, true);
</script>
</body></html>"""

    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    zip_path = f"{OUT_DIR}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, fns in os.walk(OUT_DIR):
            for fn in sorted(fns):
                full = os.path.join(root, fn)
                zf.write(full, os.path.relpath(full, "."))

    print("\n================ [5 AVERAGE SAMPLES SUMMARY (Ov 4ch SI-SNRi, dB)] ================")
    print("| Sample | Clip | Cls (s0,s1) | SIR | Oracle Sum | Base | EXP 2 | EXP 5 | EXP 6 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sid, meta, m in summary_rows:
        print(f"| {sid:02d} | #{meta['clip_idx']} | ({meta['c0']},{meta['c1']}) | {meta['sir_db']:+.1f} | "
              f"{m['oracle_sum']['avg']:.2f} | {m['base']['avg']:.2f} | {m['exp2']['avg']:.2f} | "
              f"{m['exp5']['avg']:.2f} | {m['exp6']['avg']:.2f} |")
    print(f"\n[DONE] Saved listening board: {OUT_DIR}/index.html and {zip_path} ({os.path.getsize(zip_path)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
