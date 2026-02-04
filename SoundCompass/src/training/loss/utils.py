import torch
from torch import Tensor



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
