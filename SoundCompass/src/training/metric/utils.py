"""A collection of useful helper functions"""

import os
import logging
import json

import torch
import torch.nn.functional as F
from torch.profiler import profile, record_function, ProfilerActivity
import pandas as pd
from torchmetrics.functional import mean_squared_error as mse
import matplotlib.pyplot as plt

from torch import Tensor
import torch.fft as fft



def signal_noise_ratio(preds: Tensor, target: Tensor, zero_mean: bool = False) -> Tensor:
    """
    Calculates `Signal-to-noise ratio`_ (SNR_) metric 
    for evaluating quality of audio. It is defined as:

    .. math::
        \text{SNR} = \frac{P_{signal}}{P_{noise}}

    where  :math:`P` denotes the power of each signal. The SNR metric 
    compares the level of the desired signal to the level of background noise. 
    Therefore, a high value of SNR means that the audio is clear.

    The number of microphones is also considered for multi-channel inputs.

    Args:
        preds: float tensor with shape ``(batch, num_mic, time)``
        target: float tensor with shape ``(batch, num_mic, time)``
        zero_mean: if to zero mean target and preds or not

    Returns:
        Float tensor with shape ``(batch,)`` of SNR values per sample
    """
    if preds.ndim == 2: preds = preds.unsqueeze(0)
    if target.ndim == 2: target = target.unsqueeze(0)

    eps = torch.finfo(preds.dtype).eps

    if (preds.shape[-2] > 1) and (target.shape[-2] == 1):
        preds = preds[:, 0].unsqueeze(-2) # reference channel = 1st channel

    if zero_mean:
        target = target - torch.mean(target, dim=(-1, -2), keepdim=True)
        preds = preds - torch.mean(preds, dim=(-1, -2), keepdim=True)

    noise = target - preds

    numer = torch.sum(torch.sum(target**2, dim=-1), dim=-1) + eps
    denom = torch.sum(torch.sum(noise**2, dim=-1), dim=-1) + eps

    snr_value = 10 * torch.log10(numer / denom)

    return snr_value #.mean() # averaged by batch_size


def scale_invariant_signal_noise_ratio(preds: Tensor, target: Tensor, zero_mean: bool = False) -> Tensor:
    """
    `Scale-invariant signal-to-distortion ratio`_ (SI-SDR_ = SI-SNR_) 
    The SI-SDR value is in general considered an overall
    measure of how good a source sound.

    The number of microphones is also considered for multi-channel inputs.

    Args:
        preds: float tensor with shape ``(batch, num_mic, time)``
        target: float tensor with shape ``(batch, num_mic, time)``
        zero_mean: If to zero mean target and preds or not

    Returns:
        Float tensor with shape ``(batch,)`` of SDR values per sample
    """
    if preds.ndim == 2: preds = preds.unsqueeze(0)
    if target.ndim == 2: target = target.unsqueeze(0)

    M = preds.shape[1]

    eps = torch.finfo(preds.dtype).eps

    if (preds.shape[-2] > 1) and (target.shape[-2] == 1):
        preds = preds[:, 0].unsqueeze(-2) # reference channel = 1st channel

    if zero_mean:
        target = target - torch.mean(target, dim=(-1, -2), keepdim=True)
        preds = preds - torch.mean(preds, dim=(-1, -2), keepdim=True)
    
    preds_list =  [preds[:, i] for i in range(M)];  preds_list = torch.cat(preds_list, dim=-1)
    target_list = [target[:, i] for i in range(M)]; target_list = torch.cat(target_list, dim=-1)

    # alpha = (torch.sum(preds * target, dim=-1, keepdim=True) + eps) / (
    #     torch.sum(target**2, dim=-1, keepdim=True) + eps)
    alpha = (torch.sum(preds_list * target_list, dim=-1, keepdim=True) + eps) / (
          torch.sum(target_list**2, dim=-1, keepdim=True) + eps)
    target_scaled = alpha.unsqueeze(-1) * target

    noise = target_scaled - preds

    numer = torch.sum(torch.sum(target_scaled**2, dim=-1), dim=-1) + eps
    denom = torch.sum(torch.sum(noise**2, dim=-1), dim=-1) + eps

    si_snr_value = 10 * torch.log10(numer / denom)

    return si_snr_value #.mean() # averaged by batch_size


def compute_ild(sig1, sig2):
    """
    Compute the Interaural Level Difference (ILD) between two signals.

    Args:
        sig1: float tensor with shape ``(batch, time)``
        sig2: float tensor with shape ``(batch, time)``

    Returns:
        Float tensor with shape ``(batch,)`` of ILD values per sample
    """
    eps = torch.finfo(sig1.dtype).eps

    sig1_energy = sig1.pow(2).sum(dim=-1)
    sig2_energy = sig2.pow(2).sum(dim=-1)


    # Avoid division by zero: if either energy is too small, return 0
    condition = (sig1_energy < eps) | (sig2_energy < eps)
    ild = torch.where(
        condition,
        torch.zeros_like(sig1_energy).to(sig1_energy.device),
        10 * torch.log10(sig1_energy / (sig2_energy + eps))
    )
    return ild

def compute_ipd(sig1, sig2, win, hop):
    """
    Compute the Interaural Phase Difference (IPD) between two signals.

    Args:
        sig1: float tensor with shape ``(batch, time)``
        sig2: float tensor with shape ``(batch, time)``
        win, hop: window size and hop size for STFT

    Returns:
        Float tensor with shape ``(batch, FREQ, TIME)`` of IPD values per sample
    """
    stft1 = torch.stft(sig1, n_fft=win, hop_length=hop, return_complex=True)
    stft2 = torch.stft(sig2, n_fft=win, hop_length=hop, return_complex=True)
    # cross_spectrum = stft1 * torch.conj(stft2)
    # ipd = torch.atan2(torch.imag(cross_spectrum), torch.real(cross_spectrum))
    ipd = stft1 * torch.conj(stft2)
    # ipd = torch.angle(stft1 * torch.conj(stft2))
    return ipd

def compute_itd_cc(sig1, sig2, fs, max_delay_ms=1.0):
    """
    Compute the Interaural Time Difference (ITD) between two signals using cross-correlation directly.
    Limiting the delay to a maximum of max_delay_ms milliseconds.

    Args:
        sig1: float tensor with shape ``(batch, time)``
        sig2: float tensor with shape ``(batch, time)``
        fs: sampling frequency
        max_delay_ms: a scalar limiting the predicted delay to be in a given range

    Returns:
        Float tensor with shape ``(batch,)`` of ITD values per sample
    """
    n = sig1.shape[-1]
    
    tau_list = []
    
    for b in range(sig1.shape[0]):
        cc = F.conv1d(sig1[b].unsqueeze(0).unsqueeze(1), sig2[b].unsqueeze(0).unsqueeze(1), padding=n).squeeze(0).squeeze(1)
        
        max_shift = int(fs * max_delay_ms / 1e3)
        
        mid_point = cc.shape[-1] // 2
        cc = cc[:, mid_point - max_shift: mid_point + max_shift + 1]
        
        shift = torch.argmax(cc, dim=-1) - max_shift
        tau = shift / float(fs)

        tau_list.append(tau * 1e6)
    
    return torch.stack(tau_list, dim=0).squeeze(1)

def compute_itd_gccphat(sig1, sig2, fs, max_delay_ms=1.0):
    """
    Compute the Interaural Time Difference (ITD) between two signals using GCC-PHAT.
    Limiting the delay to a maximum of max_delay_ms milliseconds.

    Args:
        sig1: float tensor with shape ``(batch, time)``
        sig2: float tensor with shape ``(batch, time)``
        fs: sampling frequency
        max_delay_ms: a scalar limiting the predicted delay to be in a given range

    Returns:
        Float tensor with shape ``(batch,)`` of ITD values per sample
    """
    def next_power_of_two(x):
        return 1 if x == 0 else 2**(x - 1).bit_length()
    
    eps = torch.finfo(sig1.dtype).eps

    n = sig1.shape[-1] + sig2.shape[-1]
    n_padded = next_power_of_two(n)
    
    SIG1 = torch.fft.fft(sig1, n=n_padded, dim=-1)
    SIG2 = torch.fft.fft(sig2, n=n_padded, dim=-1)
    
    R = SIG1 * torch.conj(SIG2)
    R = R / (torch.abs(R) + eps)
    
    cc = torch.fft.irfft(R, n=n_padded, dim=-1)
    
    max_shift = int(fs * max_delay_ms / 1e3)
    
    cc = torch.cat((cc[:, -max_shift:], cc[:, :max_shift+1]), dim=-1)
    
    shift = torch.argmax(cc, dim=-1) - max_shift
    tau = shift / float(fs)
    
    return tau * 1e6


def delta_ILD(preds, target, idx1, idx2):
    """
    Compute ILD for all pairs of 4-channel signals and compute the changes
    between reference (target) and extracted (preds) signals.

    Args:
        preds: float tensor with shape ``(batch, channel, time)``
        target: float tensor with shape ``(batch, channel, time)``
        idx1, idx2: channel indexes of a pair

    Returns:
        Float tensor with shape ``(batch,)`` of ILD values per sample
    """
    if preds.ndim == 2: preds = preds.unsqueeze(0)
    if target.ndim == 2: target = target.unsqueeze(0)

    def delta_ild(preds1, preds2, target1, target2):
        ild_pred = compute_ild(preds1, preds2)
        ild_tgt = compute_ild(target1, target2)
        return torch.abs(ild_pred - ild_tgt)

    delta_ild_list = [delta_ild(preds[:, idx1], preds[:, idx2], target[:, idx1], target[:, idx2]),
                      delta_ild(preds[:, idx2], preds[:, idx1], target[:, idx2], target[:, idx1])]
    
    return torch.mean(torch.stack(delta_ild_list, dim=-1), dim=-1)

def delta_IPD(preds, target, win, hop, idx1, idx2):
    """
    Compute IPD for all pairs of 4-channel signals and compute the changes
    between reference (target) and extracted (preds) signals.

    Args:
        preds: float tensor with shape ``(batch, channel, time)``
        target: float tensor with shape ``(batch, channel, time)``

    Returns:
        Float tensor with shape ``(batch,)`` of IPD values per sample
    """
    if preds.ndim == 2: preds = preds.unsqueeze(0)
    if target.ndim == 2: target = target.unsqueeze(0)

    def delta_ipd(preds1, preds2, target1, target2):
        ipd_pred = compute_ipd(preds1, preds2, win, hop)
        ipd_tgt = compute_ipd(target1, target2, win, hop)
        return torch.mean(torch.abs(torch.angle(ipd_pred * torch.conj(ipd_tgt))), dim=(-1, -2))
        # return torch.mean(torch.abs(ipd_pred - ipd_tgt), dim=(-1, -2))

    # delta_ipd_list = [delta_ipd(preds[:, idx1], preds[:, idx2], target[:, idx1], target[:, idx2]),
    #                   delta_ipd(preds[:, idx2], preds[:, idx1], target[:, idx2], target[:, idx1])]
    
    # return torch.mean(torch.stack(delta_ipd_list, dim=1), dim=1)

    return delta_ipd(preds[:, idx1], preds[:, idx2], target[:, idx1], target[:, idx2])

def delta_ITD_cc(preds, target, fs, idx1, idx2):
    """
    Compute ITD for all pairs of 4-channel signals and compute the changes
    between reference (target) and extracted (preds) signals using simple cross-correlation.

    Args:
        preds: float tensor with shape ``(batch, channel, time)``
        target: float tensor with shape ``(batch, channel, time)``
        idx1, idx2: channel indexes of a pair

    Returns:
        Float tensor with shape ``(batch,)`` of ITD values per sample
    """
    if preds.ndim == 2: preds = preds.unsqueeze(0)
    if target.ndim == 2: target = target.unsqueeze(0)

    def delta_itd_cc(preds1, preds2, target1, target2):
        itd_pred = compute_itd_cc(preds1, preds2, fs)
        itd_tgt = compute_itd_cc(target1, target2, fs)
        return torch.abs(itd_pred - itd_tgt)

    # delta_itd_list = [delta_itd_cc(preds[:, idx1], preds[:, idx2], target[:, idx1], target[:, idx2]),
    #                   delta_itd_cc(preds[:, idx2], preds[:, idx1], target[:, idx2], target[:, idx1])]
    
    # return torch.mean(torch.stack(delta_itd_list, dim=1), dim=1)

    return delta_itd_cc(preds[:, idx1], preds[:, idx2], target[:, idx1], target[:, idx2])

def delta_ITD_gccphat(preds, target, fs, idx1, idx2):
    """
    Compute ITD for all pairs of 4-channel signals and compute the changes
    between reference (target) and extracted (preds) signals using GCC-PHAT.

    Args:
        preds: float tensor with shape ``(batch, channel, time)``
        target: float tensor with shape ``(batch, channel, time)``
        idx1, idx2: channel indexes of a pair

    Returns:
        Float tensor with shape ``(batch,)`` of ITD values per sample
    """
    if preds.ndim == 2: preds = preds.unsqueeze(0)
    if target.ndim == 2: target = target.unsqueeze(0)

    def delta_itd_gccphat(preds1, preds2, target1, target2):
        itd_pred = compute_itd_gccphat(preds1, preds2, fs)
        itd_tgt = compute_itd_gccphat(target1, target2, fs)
        return torch.abs(itd_pred - itd_tgt)

    # delta_itd_list = [delta_itd_gccphat(preds[:, idx1], preds[:, idx2], target[:, idx1], target[:, idx2]),
    #                   delta_itd_gccphat(preds[:, idx2], preds[:, idx1], target[:, idx2], target[:, idx1])]
    
    # return torch.mean(torch.stack(delta_itd_list, dim=1), dim=1)

    return delta_itd_gccphat(preds[:, idx1], preds[:, idx2], target[:, idx1], target[:, idx2])
