import math
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from packaging.version import parse as V
from torch.nn import init
from torch.nn.parameter import Parameter
import numpy as np

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from functools import partial
from mamba_ssm.modules.mamba_simple import Mamba
# from models.arch.mamba_ssm.modules.block import Block
from mamba_ssm.modules.block import Block
from mamba_ssm.modules.mamba2_simple import Mamba2Simple as _Mamba2Simple
class Mamba2Simple(_Mamba2Simple):
    def forward(self, u, seq_idx=None, inference_params=None, **kwargs):
        return super().forward(u, seq_idx=seq_idx)
from mamba_ssm.models.mixer_seq_simple import _init_weights
from mamba_ssm.ops.triton.layer_norm import RMSNorm
from flash_attn import flash_attn_func

from src.models.utils import STFT, GaborSTFT, Norm, get_band_specs, BandSplitEnc, ClassNet


class TSE(nn.Module):
    def __init__(
        self, 
        n_fft,
        n_hop,
        win_len,
        audio_mode, 
        n_srcs=5, 
        n_mics=4, 
        n_cls=13, 
        angle_dim=40,
        sh_order=5,
        n_layers=6, 
        hidden_dim=256, 
        n_head=4, 
        emb_dim=64, 
        emb_ks=4, 
        emb_hs=1, 
        dropout=0.1, 
        eps=1.0e-5,
        n_obj=2,
        use_noise_decoder=True
    ):
        super().__init__()

        self.audio_mode = audio_mode

        self.n_srcs = n_srcs
        self.n_layers = n_layers
        self.n_mics = n_mics
        self.n_cls = n_cls
        self.emb_dim = emb_dim
        self.eps = eps

        # self.stft = STFT(n_fft=n_fft, n_hop=n_hop, win_len=win_len)
        self.stft = GaborSTFT(n_fft=n_fft, n_hop=n_hop, win_len=win_len)
        self.norm = Norm(mode='frequency')

        t_ksize = 3
        ks, padding = (t_ksize, 3), (t_ksize // 2, 1)
        # encoder
        self.up_conv = nn.Sequential(
            nn.Conv2d(2*n_mics, emb_dim, ks, padding=padding),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        
        # inserting clues
        # bandsplits, freq_weights, overlapping_band = get_band_specs(band_specs="vocal", n_fft=win_len, fs=16000, n_bands=None) # 31 bands
        bandsplits, _, _ = get_band_specs(band_specs="vocal", n_fft=win_len, fs=16000, n_bands=None)
        bandsplits, freq_weights, overlapping_band = get_band_specs(band_specs="musical", n_fft=win_len, fs=16000, n_bands=len(bandsplits)) # 31 bands
        self.doa_bandsplit_embedding = BandSplitEnc(bandsplits, freq_weights, overlapping_band, feature_dim=(2*n_mics)**2, clue_dim=2*(sh_order+1)**2, emb_dim=emb_dim, target_dim=emb_dim)
        
        # feature extraction
        self.blocks = nn.ModuleList([])
        for idx in range(n_layers):
            self.blocks.append(DeFTANblock(idx, emb_dim, emb_ks, emb_hs, hidden_dim, n_head, dropout, eps))

        # [1. Adding Object Splitter] D -> (J+1)D (DeepASA Sec 2.3)
        self.n_obj = n_obj
        self.use_noise_decoder = use_noise_decoder
        n_splits = (self.n_obj + 1) if self.use_noise_decoder else self.n_obj
        self.object_splitter = nn.Sequential(
            nn.Conv2d(emb_dim, n_splits * emb_dim, ks, padding=padding),
            nn.GroupNorm(n_splits, n_splits * emb_dim, eps=eps),
            nn.Mish(inplace=True)
        )

        # separation (Direct, Reverb, and Background Noise Decoders)
        if audio_mode == 'sum':
            self.down_conv = nn.Conv2d(emb_dim, 2*n_mics, ks, padding=padding)
        elif audio_mode == 'ane_rev':
            self.ane_conv = nn.Conv2d(emb_dim, 2*n_mics, ks, padding=padding)
            self.rev_conv = nn.Conv2d(emb_dim, 2*n_mics, ks, padding=padding)
        if self.use_noise_decoder:
            self.noise_conv = nn.Conv2d(emb_dim, 2*n_mics, ks, padding=padding)
        
        # [2. Modify SED Decoder]
        self.onoff_decoder = ClassNet(input_channels=emb_dim, n_cnn_filters=emb_dim,
                                      pool_size_t=[[2,5],[2,1],[2,1],[2,1],[2,1],[2,1],[1,1]], pool_time=True,
                                      rnn_size=128, n_rnn=2, fc_size=128, dropout_perc=dropout, n_cls=n_cls)

    def forward(self, input):

        wav = input['mixture']
        spec, stft_paras = self.stft.stft(wav) # [B, Mic, F, T] (complex) F: 321, T: 201
        spec, norm_paras = self.norm.norm(spec, ref_channel=0)
        spec = spec.permute(0, 2, 3, 1); _spec = spec # [B, F, T, Mic] (complex)
        spec = torch.view_as_real(spec).reshape(*spec.shape[:-1], -1) # [B, F, T, 2*Mic] (real)

        # Encoding & Processing
        B, F, T, _ = spec.shape
        spec = spec.permute(0, 3, 2, 1).contiguous() # [B, 2*M, T, F]
        feature = self.up_conv(spec) # [B, C, T, F]

        _spec = rearrange(_spec, 'b f t m -> b m t f')                                       # [B, M, T, F] (complex)
        _spec_cos, _spec_sin = torch.cos(torch.angle(_spec)), torch.sin(torch.angle(_spec))  # [B, M, T, F]
        _spec = torch.cat([_spec_cos, _spec_sin], dim=1)                                     # [B, 2M, T, F]
        _spec = torch.einsum('bmij,bnij->bmnij', _spec, _spec).reshape(B, -1, T, F)          # [B, (2M)^2, T, F]
        
        # Inserting clues
        S = input['cls_label'].shape[1]  # Number of target sources
        if S == 1: # consider only single-target now
            feature = feature * self.doa_bandsplit_embedding(_spec, input['sh_label'].squeeze(1)) # [B, C, T, F]
        # elif S > 1:
        #     raise NotImplementedError("Multi-target with clues is not implemented yet.")
        elif S > 1: # for check the metrics for all sources in each mixture
            B, C, T, F = feature.shape
            _C = _spec.shape[1]
            mask = (input['cls_label'].sum(dim=-1) > 0.0)  # [B, S]  (True = valid source)
            
            feature = feature.unsqueeze(1).expand(B, S, C, T, F)[mask]
            feature = feature.reshape(-1, C, T, F)
            
            _spec = _spec.unsqueeze(1).expand(B, S, _C, T, F)[mask]
            _spec = _spec.reshape(-1, _C, T, F)
            
            clue_vec = input['sh_label'][mask] # [B, S, 2*(N+1)^2]
            clue_vec = clue_vec.reshape(-1, clue_vec.shape[-1]) # [BS, 2D] or [BS, 2*(N+1)^2]
            
            feature = feature * self.doa_bandsplit_embedding(_spec, clue_vec) # [BS, C, T, F] # All dimensions of the below part begins with BS instead of B
            
            B_org = B
            B = feature.shape[0]
        
        # [0. Former Module: Feature Extraction]
        for ii in range(self.n_layers):
            if feature.requires_grad:
                feature = torch.utils.checkpoint.checkpoint(self.blocks[ii], feature, use_reentrant=False)
            else:
                feature = self.blocks[ii](feature)

        # [1. Object Splitter]: [B_dir, D, T, F] -> [B_dir, J+1, D, T, F]
        B_dir, C_dim, T_dim, F_dim = feature.shape
        n_splits = (self.n_obj + 1) if self.use_noise_decoder else self.n_obj
        split_feat = self.object_splitter(feature).view(B_dir, n_splits, C_dim, T_dim, F_dim)

        obj_feat = split_feat[:, :self.n_obj]  # [B_dir, J, D, T, F]
        BJ = B_dir * self.n_obj
        obj_feat_flat = obj_feat.reshape(BJ, C_dim, T_dim, F_dim)

        # norm_paras를 J개 객체 수만큼 확장하는 헬퍼
        def _decode_wav(conv_out_5d, n_queries, n_sub):
            # conv_out_5d: [n_queries * n_sub, Mic, F, T] (complex)
            conv_out_5d = conv_out_5d.view(n_queries, n_sub, self.n_mics, F_dim, T_dim)
            wav_out = torch.zeros(n_queries, n_sub, self.n_mics, wav.shape[-1], device=wav.device, dtype=wav.dtype)
            for j_idx in range(n_sub):
                for m_idx in range(self.n_mics):
                    inorm_spec = self.norm.inorm(conv_out_5d[:, j_idx, m_idx].unsqueeze(1), norm_paras)
                    wav_out[:, j_idx, m_idx] = self.stft.istft(inorm_spec, stft_paras).squeeze(1).to(wav.dtype)
            return wav_out

        # [2. Multi-decoders: Direct & Reverb Audio Decoder]
        ane_out_ = self.ane_conv(obj_feat_flat).reshape(BJ, 2, self.n_mics, T_dim, F_dim).permute(0, 2, 4, 3, 1).contiguous()
        ane_out_ = torch.view_as_complex(ane_out_.to(torch.float32))
        ane_obj = _decode_wav(ane_out_, B_dir, self.n_obj) # [B_dir, J, Mic, L]

        rev_out_ = self.rev_conv(obj_feat_flat).reshape(BJ, 2, self.n_mics, T_dim, F_dim).permute(0, 2, 4, 3, 1).contiguous()
        rev_out_ = torch.view_as_complex(rev_out_.to(torch.float32))
        rev_obj = _decode_wav(rev_out_, B_dir, self.n_obj) # [B_dir, J, Mic, L]

        # Background Noise Decoder (J+1번째 슬롯)
        if self.use_noise_decoder:
            noise_feat = split_feat[:, self.n_obj] # [B_dir, D, T, F]
            noise_out_ = self.noise_conv(noise_feat).reshape(B_dir, 2, self.n_mics, T_dim, F_dim).permute(0, 2, 4, 3, 1).contiguous()
            noise_out_ = torch.view_as_complex(noise_out_.to(torch.float32))
            noise_wav = _decode_wav(noise_out_, B_dir, 1).squeeze(1) # [B_dir, Mic, L]
        else:
            noise_wav = None

        # [2. Modified SED Decoder]
        sed_dict = self.onoff_decoder(obj_feat_flat.transpose(2, 3), return_dict=True)
        act_obj = sed_dict["act_logits"].view(B_dir, self.n_obj, -1)               # [B_dir, J, 40]
        sed_obj = sed_dict["sed_logits"].view(B_dir, self.n_obj, -1, self.n_cls)   # [B_dir, J, 40, 13]
        cls_obj = sed_dict["cls_logits"].view(B_dir, self.n_obj, self.n_cls)       # [B_dir, J, 13]

        # Inference SED map (DeepASA Sec 2.4: Activation * Class probability)
        inf_sed_obj = torch.sigmoid(act_obj).unsqueeze(-1) * torch.softmax(cls_obj, dim=-1).unsqueeze(2)

        out = {
            'anechoic_obj': ane_obj,   # [B_dir, J, Mic, L]
            'reverb_obj': rev_obj,     # [B_dir, J, Mic, L]
            'noise_wav': noise_wav,    # [B_dir, Mic, L]
            'act_obj': act_obj,        # [B_dir, J, 40]
            'sed_obj': sed_obj,        # [B_dir, J, 40, 13]
            'cls_obj': cls_obj,        # [B_dir, J, 13]
            'inf_sed_obj': inf_sed_obj # [B_dir, J, 40, 13]
        }
        return out


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        dim_head = dim
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_q = nn.Linear(dim, inner_dim, bias = False)
        self.to_k = nn.Linear(dim, inner_dim, bias = False)
        self.to_v = nn.Linear(dim, inner_dim, bias = False)

        self.dropout = dropout

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        q = rearrange(self.to_q(x), 'b n (h d) -> b n h d', h=self.heads)
        k = rearrange(self.to_k(x), 'b n (h d) -> b n h d', h=self.heads)
        v = rearrange(self.to_v(x), 'b n (h d) -> b n h d', h=self.heads)
        # FlashAttention
        q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
        out = flash_attn_func(q, k, v, dropout_p=self.dropout).to(torch.float32)
        out = rearrange(out, 'b n h d -> b n (h d)')
        
        return self.to_out(out)


class BiMamba(nn.Module):
    def __init__(self, in_channels, n_layer=1, bidirectional=True):
        super(BiMamba, self).__init__()
        self.forward_blocks = nn.ModuleList([])
        for i in range(n_layer):
            self.forward_blocks.append(
                Block(
                    in_channels,
                    mixer_cls=partial(Mamba2Simple, layer_idx=i, d_state=16, d_conv=4, expand=4, headdim=16),
                    norm_cls=partial(RMSNorm, eps=1e-5),
                    mlp_cls=nn.Identity,
                    fused_add_norm=False,
                )
            )
        if bidirectional:
            self.backward_blocks = nn.ModuleList([])
            for i in range(n_layer):
                self.backward_blocks.append(
                        Block(
                        in_channels,
                        mixer_cls=partial(Mamba2Simple, layer_idx=i, d_state=16, d_conv=4, expand=4, headdim=16),
                        norm_cls=partial(RMSNorm, eps=1e-5),
                        mlp_cls=nn.Identity,
                        fused_add_norm=False,
                    )
                )
        self.apply(partial(_init_weights, n_layer=n_layer))
        self.FC = nn.Linear(2*in_channels, 2*in_channels)

    def forward(self, input):
        for_residual = None
        forward_f = input.clone()
        for block in self.forward_blocks:
            forward_f, for_residual = block(forward_f, for_residual)
        residual = (forward_f + for_residual) if for_residual is not None else forward_f

        if self.backward_blocks is not None:
            back_residual = None
            backward_f = torch.flip(input, [1])
            for block in self.backward_blocks:
                backward_f, back_residual = block(backward_f, back_residual)
            back_residual = (backward_f + back_residual) if back_residual is not None else backward_f

            back_residual = torch.flip(back_residual, [1])
            residual = torch.cat([residual, back_residual], -1)
        output = self.FC(residual)
        return output


class MambaFFN(nn.Module):
    def __init__(self, dim, hidden_dim, idx, dropout):
        super().__init__()
        self.net = nn.Sequential(
            BiMamba(dim, 1),
            nn.Mish(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim//2, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, idx, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Mish(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)    
    

class GatedConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.Conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.Conv2 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.Mish = nn.Mish()

    def forward(self, x):
        return self.Conv1(x) * self.Mish(self.Conv2(x))


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)
    

class LinearGroup(nn.Module):
    def __init__(self, in_features: int, out_features: int, num_groups: int, bias: bool = True) -> None:
        super(LinearGroup, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.weight = Parameter(torch.empty((num_groups, out_features, in_features)))
        if bias:
            self.bias = Parameter(torch.empty(num_groups, out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # same as linear
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        """shape [..., group, feature]"""
        x = torch.einsum("...gh,gkh->...gk", x, self.weight)
        if self.bias is not None:
            x = x + self.bias
        return x

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}, num_groups={self.num_groups}, bias={True if self.bias is not None else False}"


class DeFTANblock(nn.Module):
    def __getitem__(self, key):
        return getattr(self, key)

    def __init__(self, idx, emb_dim, emb_ks, emb_hs, hidden_dim, n_head, dropout, eps):
        super().__init__()
        in_channels = emb_dim
        # Frequency Module
        self.intra_norm = LayerNormalization4D(emb_dim, eps)
        self.intra_inv = GatedConv(in_channels, emb_dim)
        self.intra_att = PreNorm(emb_dim, Attention(emb_dim, n_head, dropout))
        self.intra_ffw = PreNorm(emb_dim, FeedForward(emb_dim, hidden_dim, idx, dropout))      
        # Time Module
        self.inter_norm = LayerNormalization4D(emb_dim, eps)
        self.inter_inv = GatedConv(in_channels, emb_dim)
        self.inter_att = PreNorm(emb_dim, Attention(emb_dim, n_head, dropout))
        self.inter_ffw = PreNorm(emb_dim, MambaFFN(emb_dim, hidden_dim, idx, dropout))

        self.emb_dim = emb_dim
        self.emb_ks = emb_ks
        self.emb_hs = emb_hs
        self.n_head = n_head

    def _fconv(self, ml, x):
        B, F, T, H = x.shape
        x = x.permute(0, 2, 3, 1)  # [B,T,H,F]
        x = x.reshape(B * T, H, F)
        for m in ml:
            x = m(x)
        x = x.reshape(B, T, H, F)
        x = x.permute(0, 3, 1, 2)  # [B,F,T,H]
        return x

    def _full(self, x):
        B, F, T, H = x.shape
        x = self.norm_full(x)
        x = x.permute(0, 2, 3, 1)  # [B,T,H,F]
        x = x.reshape(B * T, H, F)
        x = self.squeeze(x)  # [B*T,H',F]
        if self.dropout_full:
            x = x.reshape(B, T, -1, F)
            x = x.transpose(1, 3)  # [B,F,H',T]
            x = self.dropout_full(x)  # dropout some frequencies in one utterance
            x = x.transpose(1, 3)  # [B,T,H',F]
            x = x.reshape(B * T, -1, F)

        x = self.full(x)  # [B*T,H',F]
        x = self.unsqueeze(x)  # [B*T,H,F]
        x = x.reshape(B, T, H, F)
        x = x.permute(0, 3, 1, 2)  # [B,F,T,H]
        return x

    def forward(self, x):
        B, C, old_T, old_Q = x.shape
        T = math.ceil((old_T - self.emb_ks) / self.emb_hs) * self.emb_hs + self.emb_ks
        Q = math.ceil((old_Q - self.emb_ks) / self.emb_hs) * self.emb_hs + self.emb_ks
        x = F.pad(x, (0, Q - old_Q, 0, T - old_T))

        # F-transformer
        input_ = x
        intra_rnn = self.intra_norm(input_)  # [B, C, T, Q]
        intra_rnn = intra_rnn.transpose(1, 2).contiguous().view(B * T, C, Q)  # [BT, C, Q]
        intra_rnn = self.intra_inv(intra_rnn) + intra_rnn   # [BT, C, -1]

        intra_rnn = intra_rnn.transpose(1, 2)  # [BT, -1, C]
        intra_rnn = self.intra_att(intra_rnn) + intra_rnn
        intra_rnn = self.intra_ffw(intra_rnn) + intra_rnn
        intra_rnn = intra_rnn.transpose(1, 2)  # [BT, H, -1]

        intra_rnn = intra_rnn.view([B, T, C, Q])
        intra_rnn = intra_rnn.transpose(1, 2).contiguous()  # [B, C, T, Q]
        intra_rnn = intra_rnn + input_  # [B, C, T, Q]

        # T-transformer
        inter_rnn = intra_rnn
        inter_rnn = self.inter_norm(inter_rnn)  # [B, C, T, F]
        inter_rnn = inter_rnn.permute(0, 3, 1, 2).contiguous().view(B * Q, C, T)  # [BF, C, T]
        inter_rnn = self.inter_inv(inter_rnn) + inter_rnn   # [BF, C, -1]

        inter_rnn = inter_rnn.transpose(1, 2)  # [BF, -1, C]
        inter_rnn = self.inter_att(inter_rnn) + inter_rnn
        inter_rnn = self.inter_ffw(inter_rnn) + inter_rnn
        inter_rnn = inter_rnn.transpose(1, 2)  # [BF, H, -1]

        inter_rnn = inter_rnn.view([B, Q, C, T])
        inter_rnn = inter_rnn.permute(0, 2, 3, 1).contiguous()  # [B, C, T, Q]
        inter_rnn = inter_rnn + intra_rnn  # [B, C, T, Q]

        return inter_rnn


class LayerNormalization4D(nn.Module):
    def __init__(self, input_dimension, eps=1e-5):
        super().__init__()
        param_size = [1, input_dimension, 1, 1]
        self.gamma = Parameter(torch.Tensor(*param_size).to(torch.float32))
        self.beta = Parameter(torch.Tensor(*param_size).to(torch.float32))
        init.ones_(self.gamma)
        init.zeros_(self.beta)
        self.eps = eps

    def forward(self, x):
        if x.ndim == 4:
            _, C, _, _ = x.shape
            stat_dim = (1,)
        else:
            raise ValueError("Expect x to have 4 dimensions, but got {}".format(x.ndim))
        mu_ = x.mean(dim=stat_dim, keepdim=True)  # [B,1,T,F]
        std_ = torch.sqrt(
            x.var(dim=stat_dim, unbiased=False, keepdim=True) + self.eps
        )  # [B,1,T,F]
        x_hat = ((x - mu_) / std_) * self.gamma + self.beta
        return x_hat


class LayerNormalization4DCF(nn.Module):
    def __init__(self, input_dimension, eps=1e-5):
        super().__init__()
        assert len(input_dimension) == 2
        param_size = [1, input_dimension[0], 1, input_dimension[1]]
        self.gamma = Parameter(torch.Tensor(*param_size).to(torch.float32))
        self.beta = Parameter(torch.Tensor(*param_size).to(torch.float32))
        init.ones_(self.gamma)
        init.zeros_(self.beta)
        self.eps = eps

    def forward(self, x):
        if x.ndim == 4:
            stat_dim = (1, 3)
        else:
            raise ValueError("Expect x to have 4 dimensions, but got {}".format(x.ndim))
        mu_ = x.mean(dim=stat_dim, keepdim=True)  # [B,1,T,1]
        std_ = torch.sqrt(
            x.var(dim=stat_dim, unbiased=False, keepdim=True) + self.eps
        )  # [B,1,T,F]
        x_hat = ((x - mu_) / std_) * self.gamma + self.beta
        return x_hat
    