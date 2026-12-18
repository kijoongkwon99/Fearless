import os
import torch
import soundfile as sf
from natsort import natsorted
from tqdm import tqdm

from src.models.deepasa.tse import TSE
from src.datamodules.dataset.tse.tse import AuditorySceneAnalysisDataset

def calc_sisnr(est, gt, eps=1e-8):
    est = est - est.mean(dim=-1, keepdim=True)
    gt = gt - gt.mean(dim=-1, keepdim=True)
    alpha = (est * gt).sum(dim=-1, keepdim=True) / (gt.pow(2).sum(dim=-1, keepdim=True) + eps)
    target = alpha * gt
    noise = est - target
    sisnr = 10 * torch.log10((target.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps))
    return sisnr.mean().item()

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = AuditorySceneAnalysisDataset(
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
    # 생성 중인 마지막 파일과의 충돌 방지를 위해 정렬 후 앞쪽 100개 샘플 사용
    sorted_files = natsorted([f for f in ds.files if f.endswith(".wav")])[:100]
    ds.files = sorted_files
    ds.wav_files = sorted_files

    model = TSE(
        n_fft=640, n_hop=320, win_len=640, audio_mode="ane_rev",
        n_srcs=10, n_mics=4, n_cls=13, angle_dim=36, sh_order=5,
        n_layers=6, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1, dropout=0.1, eps=1e-5
    ).to(device)

    ckpt = torch.load("../ckpts/tse_sphe_harm/last.ckpt", map_location=device, weights_only=False)
    state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    ov_indiv_list, ov_sum_list, ov_diff_list, single_list = [], [], [], []
    save_dir = "./baseline_verify_sample0"
    os.makedirs(save_dir, exist_ok=True)

    print("================ [Sample 0 (0.wav) 상세 분석] ================")
    for idx in tqdm(range(len(ds)), desc="Evaluating 100 samples"):
        batch = ds.collate_fn([ds[idx]])
        for k in ["mixture", "cls_label", "sh_label", "anechoic_all"]:
            batch[k] = batch[k].to(device)

        out = model(batch)
        mask = (batch["cls_label"].sum(dim=-1) > 0.0)
        est_all = out["anechoic_all"][mask]     # [N_valid, M, L]
        gt_all = batch["anechoic_all"][mask]    # [N_valid, M, L]
        sh_all = batch["sh_label"][mask]        # [N_valid, 72]
        cls_all = batch["cls_label"][mask].argmax(dim=-1)

        N = est_all.shape[0]
        ov_visited = set()

        if idx == 0:
            sf.write(f"{save_dir}/mixture.wav", batch["mixture"][0, 0].cpu().numpy(), 16000)

        # 1. 동일 DoA 중첩 음원 쌍(i, j) 확인
        for i in range(N):
            for j in range(i + 1, N):
                if (sh_all[i] - sh_all[j]).abs().max().item() < 1e-4:
                    ov_visited.add(i)
                    ov_visited.add(j)
                    e_i, e_j = est_all[i, 0], est_all[j, 0]
                    g_i, g_j = gt_all[i, 0], gt_all[j, 0]

                    diff = (e_i - e_j).abs().max().item()
                    snr_i = calc_sisnr(e_i, g_i)
                    snr_j = calc_sisnr(e_j, g_j)
                    snr_sum = calc_sisnr(e_i, g_i + g_j)

                    ov_diff_list.append(diff)
                    ov_indiv_list.append((snr_i + snr_j) / 2.0)
                    ov_sum_list.append(snr_sum)

                    if idx == 0:
                        c_i, c_j = cls_all[i].item(), cls_all[j].item()
                        print(f"\n[중첩 DoA 쌍] src_{i}(Class {c_i}) & src_{j}(Class {c_j}):")
                        print(f"  - 두 추출 파형 차이 (max |est_{i} - est_{j}|): {diff:.6f}")
                        print(f"  - 개별 정답 대비 SI-SNR: src_{i}={snr_i:.2f} dB, src_{j}={snr_j:.2f} dB (평균 {(snr_i+snr_j)/2:.2f} dB)")
                        print(f"  - 합산 정답(gt_{i}+gt_{j}) 대비 SI-SNR: {snr_sum:.2f} dB  <-- 두 소리가 합쳐진 채 추출됨!")

                        sf.write(f"{save_dir}/pair_{i}_{j}_src{i}_cls{c_i}_gt.wav", g_i.cpu().numpy(), 16000)
                        sf.write(f"{save_dir}/pair_{i}_{j}_src{j}_cls{c_j}_gt.wav", g_j.cpu().numpy(), 16000)
                        sf.write(f"{save_dir}/pair_{i}_{j}_src{i}_cls{c_i}_est.wav", e_i.cpu().numpy(), 16000)
                        sf.write(f"{save_dir}/pair_{i}_{j}_src{j}_cls{c_j}_est.wav", e_j.cpu().numpy(), 16000)

        # 2. 단독 DoA 음원 확인
        for i in range(N):
            if i not in ov_visited:
                e_i, g_i = est_all[i, 0], gt_all[i, 0]
                snr_single = calc_sisnr(e_i, g_i)
                single_list.append(snr_single)
                if idx == 0:
                    c_i = cls_all[i].item()
                    print(f"\n[단독 DoA 음원] src_{i}(Class {c_i}):")
                    print(f"  - 개별 정답 대비 SI-SNR: {snr_single:.2f} dB")
                    sf.write(f"{save_dir}/single_src{i}_cls{c_i}_gt.wav", g_i.cpu().numpy(), 16000)
                    sf.write(f"{save_dir}/single_src{i}_cls{c_i}_est.wav", e_i.cpu().numpy(), 16000)

    avg = lambda x: sum(x) / len(x) if x else 0.0
    print("\n================ [100개 샘플 전체 평균 결과] ================")
    print(f"1. 단독 DoA 음원 평균 SI-SNR (총 {len(single_list)}개):          {avg(single_list):+.2f} dB")
    print(f"2. 중첩 DoA 쌍 개별 정답(s_i) 평균 SI-SNR (총 {len(ov_indiv_list)}쌍): {avg(ov_indiv_list):+.2f} dB")
    print(f"3. 중첩 DoA 쌍 합산 정답(s_i+s_j) 평균 SI-SNR:             {avg(ov_sum_list):+.2f} dB")
    print(f"4. 중첩 DoA 쌍 간 추출 파형 평균 최대 차이:                {avg(ov_diff_list):.6f}")
    print(f"-> Sample 0의 실제 추출 오디오(.wav)가 '{save_dir}/' 폴더에 저장되었습니다.")

if __name__ == "__main__":
    main()
