import torch
import torch.nn.functional as F
from itertools import combinations
from src.training.metric.utils import (signal_noise_ratio as snr, 
                   scale_invariant_signal_noise_ratio as si_snr,
                   delta_ILD as ild, delta_IPD as ipd, delta_ITD_cc as itd_cc, delta_ITD_gccphat as itd_gccphat
                   )



def separation_metrics_all(mixed, output, target):
    """
    Calculate Separation metrics
    Parameters:
    - mix: Tensor of shape [B, M, N] with mixed audio
    - ane_out: Tensor of shape [B, S, M, N] with anechoic source extraction output
    - ane_gt: Tensor of shape [B, S, M, N] with anechoic source extraction ground truth
    - rev_out: Tensor of shape [B, S, M, N] with reverberant source extraction output
    - rev_gt: Tensor of shape [B, S, M, N] with reverberant source extraction ground truth
    - cls_label: Tensor of shape [B, S, C] with sound event classification ground truth
    Returns:
    - SNR: signal-to-noise ratio
    - SNRi: improvement in signal-to-noise ratio
    - SI-SNR: scale-invariant signal-to-noise ratio
    - SI-SNRi: improvement in scale-invariant signal-to-noise ratio
    """
    mix = mixed['mixture']
    ane_out = output['anechoic_all'] # <- need to S-dimension
    ane_gt = target['anechoic_all']  # <- need to S-dimension
    rev_out = output['reverb_all']   # <- need to S-dimension
    rev_gt = target['reverb_all']    # <- need to S-dimension
    cls_label = target['cls_label']
    audio_out = ane_out + rev_out
    audio_gt = ane_gt + rev_gt
    
    B, S = audio_out.shape[0], audio_out.shape[1]
    snr_list, si_snr_list = [], []
    snr_i_list, si_snr_i_list = [], []
    
    for b in range(B):
        snr_per_source, si_snr_per_source = [], []
        snr_i_per_source, si_snr_i_per_source = [], []
        
        for s in range(S):
            if cls_label[b, s].sum(dim=-1) < 1.0:
                continue  # skip invalid source (not one-hot vector, but zero vector)
            
            out = audio_out[b, s].unsqueeze(0)  # [1, M, N]
            gt  = audio_gt[b, s].unsqueeze(0)   # [1, M, N]
            mix_b = mix[b].unsqueeze(0)         # [1, M, N]

            # Calculate SNR and SI-SNR
            snr_per_source.append(snr(out, gt)[0])
            si_snr_per_source.append(si_snr(out, gt)[0])
            # Calculate SNR and SI-SNR improvement
            snr_i_per_source.append(snr(out, gt)[0] - snr(mix_b, gt)[0])
            si_snr_i_per_source.append(si_snr(out, gt)[0] - si_snr(mix_b, gt)[0])
            
        snr_list.append(torch.stack(snr_per_source).mean())
        si_snr_list.append(torch.stack(si_snr_per_source).mean())
        snr_i_list.append(torch.stack(snr_i_per_source).mean())
        si_snr_i_list.append(torch.stack(si_snr_i_per_source).mean())

    out = {
        'SNR': torch.stack(snr_list, dim=-1).mean(-1),
        'SI-SNR': torch.stack(si_snr_list, dim=-1).mean(-1),
        'SNRi': torch.stack(snr_i_list, dim=-1).mean(-1),
        'SI-SNRi': torch.stack(si_snr_i_list, dim=-1).mean(-1)
    }

    return out



def spatial_metrics_all(output, target, win=640, hop=320, fs=16000):
    """
    Calculate Separation metrics
    Parameters:
    - ane_out: Tensor of shape [B, S, M, N] with anechoic source extraction output
    - ane_gt: Tensor of shape [B, S, M, N] with anechoic source extraction ground truth
    - rev_out: Tensor of shape [B, S, M, N] with reverberant source extraction output
    - rev_gt: Tensor of shape [B, S, M, N] with reverberant source extraction ground truth
    - cls_label: Tensor of shape [B, S, C] with sound event classification ground truth
    Returns:
    - ILD_avg: Average of Interchannel Level Difference for each pair of channels
    - IPD_avg: Average of Interchannel Phase Difference for each pair of channels
    - ITD_cc_avg: Average of Interchannel Time Difference (Cross-correlation) for each pair of channels
    - ITD_gccphat_avg: Average of Interchannel Time Difference (GCC-PHAT) for each pair of channels
    """
    ane_out = output['anechoic_all'] # <- need to S-dimension
    ane_gt = target['anechoic_all']  # <- need to S-dimension
    rev_out = output['reverb_all']   # <- need to S-dimension
    rev_gt = target['reverb_all']    # <- need to S-dimension
    cls_label = target['cls_label']
    audio_out = ane_out + rev_out
    audio_gt = ane_gt + rev_gt

    # pair_list = ['_12', '_13', '_14', '_23', '_24', '_34'] for M=4
    def make_pair_list(M):
        return [f"_{i+1}{j+1}" for i, j in combinations(range(M), 2)]
    pair_list = make_pair_list(audio_out.shape[2])
    
    B, S = audio_out.shape[0], audio_out.shape[1]
    ild_list, ipd_list = [], []
    itd_cc_list, itd_gcc_list = [], []
    
    for b in range(B):
        ild_per_source, ipd_per_source = [], []
        itd_cc_per_source, itd_gcc_per_source = [], []
        
        for s in range(S):
            if cls_label[b, s].sum(dim=-1) < 1.0:
                continue  # skip invalid source (not one-hot vector, but zero vector)
            
            out = audio_out[b, s].unsqueeze(0)  # [1, M, N]
            gt  = audio_gt[b, s].unsqueeze(0)   # [1, M, N]
            
            metrics = {}
            for pair in pair_list:
                idx1, idx2 = int(pair[1]) - 1, int(pair[2]) - 1
                metrics['ILD'+pair] = ild(out, gt, idx1, idx2)
                metrics['IPD'+pair] = ipd(out, gt, win, hop, idx1, idx2)
                # metrics['ITD_cc'+pair] = itd_cc(out, gt, fs, idx1, idx2)
                metrics['ITD_gccphat'+pair] = itd_gccphat(out, gt, fs, idx1, idx2)

            ild_per_source.append(torch.stack([metrics['ILD'+pair] for pair in pair_list], dim=-1).mean(dim=-1))
            ipd_per_source.append(torch.stack([metrics['IPD'+pair] for pair in pair_list], dim=-1).mean(dim=-1))
            # itd_cc_per_source.append(torch.stack([metrics['ITD_cc'+pair] for pair in pair_list], dim=-1).mean(dim=-1))
            itd_gcc_per_source.append(torch.stack([metrics['ITD_gccphat'+pair] for pair in pair_list], dim=-1).mean(dim=-1))
            
        ild_list.append(torch.stack(ild_per_source).mean())
        ipd_list.append(torch.stack(ipd_per_source).mean())
        # itd_cc_list.append(torch.stack(itd_cc_per_source).mean())
        itd_gcc_list.append(torch.stack(itd_gcc_per_source).mean())

    out = {
        'ILD_avg': torch.stack(ild_list, dim=-1).mean(-1),
        'IPD_avg': torch.stack(ipd_list, dim=-1).mean(-1),
        # 'ITD_cc_avg': torch.stack(itd_cc_list, dim=-1).mean(-1),
        'ITD_gccphat_avg': torch.stack(itd_gcc_list, dim=-1).mean(-1)
    }

    return out


def final_metrics(mixed, output, target, win=640, hop=320, fs=16000):
    # Target Sound Extraction (TSE) metrics
    sep_dict_all = separation_metrics_all(mixed, output, target)
    spa_dict_all = spatial_metrics_all(output, target, win=win, hop=hop, fs=fs)

    final_dict = {
        **sep_dict_all,
        **spa_dict_all
    }

    return final_dict

def validate():
    return final_metrics