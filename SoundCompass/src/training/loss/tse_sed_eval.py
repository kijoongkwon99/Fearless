import torch
from torch import nn
from torch import Tensor

from typing import *

from src.training.loss.utils import (signal_noise_ratio as snr, 
                   scale_invariant_signal_noise_ratio as si_snr,
                   )



def get_loss_func():
    def loss_func(mixed, output, target, win=640, hop=320):
        mix = mixed['mixture']
        ane_out = output['anechoic']
        ane_gt = target['anechoic']
        rev_out = output['reverb']
        rev_gt = target['reverb']
        audio_out = ane_out + rev_out
        audio_gt = ane_gt + rev_gt
        B, M, L = output['anechoic'].shape

        # Separation loss
        sep_loss_val = -0.9 * snr(audio_out, audio_gt).mean() - 0.1 * si_snr(audio_out, audio_gt).mean()
        # Anechoic loss
        ane_loss_val = -0.9 * snr(ane_out, ane_gt).mean() - 0.1 * si_snr(ane_out, ane_gt).mean()
        # Reverb loss
        rev_loss_val = -0.9 * snr(rev_out, rev_gt).mean() - 0.1 * si_snr(rev_out, rev_gt).mean()
        
        onoff_loss_val = nn.BCEWithLogitsLoss()(output['onoff_all'], target['onoff'].squeeze(1)).mean()

        # Total loss
        loss = sep_loss_val + ane_loss_val + rev_loss_val + onoff_loss_val

        loss_dict = {
            'loss': loss,
            'sep_loss': sep_loss_val,
            'ane_loss': ane_loss_val,
            'rev_loss': rev_loss_val,
            'onoff_loss': onoff_loss_val
        }
        perm_out = {
            'sep_out': audio_out.detach(),
            'anechoic': ane_out.detach(),
            'reverb': rev_out.detach(),
            'anechoic_all': output['anechoic_all'].detach(),
            'reverb_all': output['reverb_all'].detach(),
            'onoff_all': output['onoff_all'].detach()
        }

        return loss_dict, perm_out
        
    return loss_func
