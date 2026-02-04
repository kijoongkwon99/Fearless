import torch
import torch.nn.functional as F
from itertools import combinations
from src.training.metric.utils import (signal_noise_ratio as snr, 
                   scale_invariant_signal_noise_ratio as si_snr,
                   delta_ILD as ild, delta_IPD as ipd, delta_ITD_cc as itd_cc, delta_ITD_gccphat as itd_gccphat
                   )



def separation_metrics(mixed, output, target):
    """
    Calculate Separation metrics
    Parameters:
    - mix: Tensor of shape [B, M, N] with mixed audio
    - ane_out: Tensor of shape [B, M, N] with anechoic source extraction output
    - ane_gt: Tensor of shape [B, M, N] with anechoic source extraction ground truth
    - rev_out: Tensor of shape [B, M, N] with reverberant source extraction output
    - rev_gt: Tensor of shape [B, M, N] with reverberant source extraction ground truth
    Returns:
    - SNR: signal-to-noise ratio
    - SNRi: improvement in signal-to-noise ratio
    - SI-SNR: scale-invariant signal-to-noise ratio
    - SI-SNRi: improvement in scale-invariant signal-to-noise ratio
    """
    mix = mixed['mixture']
    ane_out = output['anechoic']
    ane_gt = target['anechoic']
    rev_out = output['reverb']
    rev_gt = target['reverb']
    audio_out = ane_out + rev_out
    audio_gt = ane_gt + rev_gt

    # Calculate SNR and SI-SNR
    snr_list = snr(audio_out, audio_gt)
    si_snr_list = si_snr(audio_out, audio_gt)
    # Calculate SNR and SI-SNR improvement
    snr_i_list = snr(audio_out, audio_gt) - snr(mix, audio_gt)
    si_snr_i_list = si_snr(audio_out, audio_gt) - si_snr(mix, audio_gt)

    out = {
        'SNR': snr_list,
        'SI-SNR': si_snr_list,
        'SNRi': snr_i_list,
        'SI-SNRi': si_snr_i_list
    }

    return out



def spatial_metrics(output, target, win=640, hop=320, fs=16000):
    """
    Calculate Separation metrics
    Parameters:
    - ane_out: Tensor of shape [B, M, N] with anechoic source extraction output
    - ane_gt: Tensor of shape [B, M, N] with anechoic source extraction ground truth
    - rev_out: Tensor of shape [B, M, N] with reverberant source extraction output
    - rev_gt: Tensor of shape [B, M, N] with reverberant source extraction ground truth
    Returns:
    - ILD_avg: Average of Interchannel Level Difference for each pair of channels
    - IPD_avg: Average of Interchannel Phase Difference for each pair of channels
    - ITD_cc_avg: Average of Interchannel Time Difference (Cross-correlation) for each pair of channels
    - ITD_gccphat_avg: Average of Interchannel Time Difference (GCC-PHAT) for each pair of channels
    """
    ane_out = output['anechoic']
    ane_gt = target['anechoic']
    rev_out = output['reverb']
    rev_gt = target['reverb']
    audio_out = ane_out + rev_out
    audio_gt = ane_gt + rev_gt

    # pair_list = ['_12', '_13', '_14', '_23', '_24', '_34'] for M=4
    def make_pair_list(M):
        return [f"_{i+1}{j+1}" for i, j in combinations(range(M), 2)]
    pair_list = make_pair_list(audio_out.shape[1])

    metrics = {}
    for pair in pair_list:
        idx1, idx2 = int(pair[1]) - 1, int(pair[2]) - 1
        metrics['ILD'+pair] = ild(audio_out, audio_gt, idx1, idx2)
        metrics['IPD'+pair] = ipd(audio_out, audio_gt, win, hop, idx1, idx2)
        # metrics['ITD_cc'+pair] = itd_cc(audio_out, audio_gt, fs, idx1, idx2)
        metrics['ITD_gccphat'+pair] = itd_gccphat(audio_out, audio_gt, fs, idx1, idx2)

    out = {
        'ILD_avg': torch.stack([metrics['ILD'+pair] for pair in pair_list], dim=-1).mean(dim=-1),
        'IPD_avg': torch.stack([metrics['IPD'+pair] for pair in pair_list], dim=-1).mean(dim=-1),
        # 'ITD_cc_avg': torch.stack([metrics['ITD_cc'+pair] for pair in pair_list], dim=-1).mean(dim=-1),
        'ITD_gccphat_avg': torch.stack([metrics['ITD_gccphat'+pair] for pair in pair_list], dim=-1).mean(dim=-1)
    }
    # out = {**metrics, **out} # if you want to keep all individual metrics

    return out



def final_metrics(mixed, output, target, win=640, hop=320, fs=16000):
    # Target Sound Extraction (TSE) metrics
    sep_dict = separation_metrics(mixed, output, target)
    spa_dict = spatial_metrics(output, target, win=win, hop=hop, fs=fs)

    final_dict = {
        **sep_dict,
        **spa_dict,
    }

    return final_dict

def validate():
    return final_metrics