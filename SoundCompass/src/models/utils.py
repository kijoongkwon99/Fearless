import os
from typing import Dict, List, NoReturn, Optional, Tuple, Any, Literal, Union, Iterator, Callable
import numpy as np
import numbers
import torch
from torch import Tensor, Size
import torch.nn as nn
from einops import rearrange, repeat
from librosa import hz_to_midi, midi_to_hz



# %% STFT & Dynamic STFT & nomalization
class STFT(nn.Module):
    def __init__(self, n_fft: int, n_hop: int, win_len: Optional[int] = None, win: str = 'hann_window') -> None:
        super().__init__()
        self.n_fft, self.n_hop, self.win_len = n_fft, n_hop, win_len if win_len is not None else n_fft
        self.repr = str((n_fft, n_hop, win, win_len))

        assert win == 'hann_window', win
        window = torch.hann_window(self.n_fft)
        self.register_buffer('window', window)

    def stft(self, x: Tensor) -> Tuple[Tensor, int]:
        """stft
        Args:
            x: [..., time]

        Returns:
            the complex STFT domain representation of shape [..., freq, time] and the original length of the time domain waveform
        """
        shape = list(x.shape)
        x = x.reshape(-1, shape[-1])
        if x.is_cuda:
            with torch.autocast(device_type=x.device.type, dtype=torch.float32):  # use float32 for stft & istft
                X = torch.stft(x, n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window, return_complex=True)
        else:
            X = torch.stft(x, n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window, return_complex=True)
        F, T = X.shape[-2:]
        X = X.reshape(shape=shape[:-1] + [F, T])
        return X, shape[-1]

    def istft(self, X: Tensor, original_len: Optional[int] = None) -> Tensor:
        """istft
        Args:
            X: complex [..., F, T]
            original_len: returned by stft

        Returns:
            the complex STFT domain representation of shape [..., freq, time] and the original length of the time domain waveform
        """
        shape = list(X.shape)
        X = X.reshape(-1, *shape[-2:])
        if X.is_cuda:
            with torch.autocast(device_type=X.device.type, dtype=torch.float32):  # use float32 for stft & istft
                x = torch.istft(X, n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window, length=original_len)
        else:
            x = torch.istft(X, n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window, length=original_len)
        x = x.reshape(shape=shape[:-2] + [original_len])
        return x

    def extra_repr(self) -> str:
        return self.repr

class GaborSTFT(nn.Module):
    # def __init__(self, n_fft: int, n_hop: int, num_frames: int, win_len: Optional[int] = None) -> None:
    def __init__(self, n_fft: int, n_hop: int, win_len: Optional[int] = None) -> None:
        """
        Gabor transform-based short-time Fourier transform (STFT)

        Args:
            n_fft (int): FFT size
            n_hop (int): Hop size (time resolution of STFT)
            # num_frames (int): Total number of time frames
            win_len (int, optional): Window length (Default: n_fft)
        """
        super().__init__()
        self.n_fft = n_fft
        self.n_hop = n_hop
        self.win_len = win_len if win_len is not None else n_fft
        # self.num_frames = num_frames

        # Learnable standard deviation (mu and sigma) for each time frame
        self.window_conv = nn.Conv1d(in_channels=1, out_channels=64, 
                                     kernel_size=n_fft, stride=n_hop, padding=n_fft // 2, bias=True)
        self.mu_linear = nn.Linear(64, 1, bias=True)
        self.sigma_linear = nn.Linear(64, 1, bias=True)
        self.window = torch.hann_window(self.n_fft) # for iSTFT
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.constant_(self.window_conv.weight, 1e-4)
        torch.nn.init.constant_(self.window_conv.bias, 1e-4)
        torch.nn.init.constant_(self.mu_linear.bias, 1e-4)
        torch.nn.init.constant_(self.mu_linear.weight, 1e-4)
        torch.nn.init.constant_(self.sigma_linear.bias, self.win_len / 6)
        torch.nn.init.constant_(self.sigma_linear.weight, 1e-4)

    def gabor_window(self, mu: torch.Tensor, sigma: torch.Tensor, n_fft: int) -> torch.Tensor:
        """
        Generate Fourier Gabor window using the given mu and sigma
        Args:
            mu (torch.Tensor): Mean (center) of Gaussian window (learnable for each time frame)
            sigma (torch.Tensor): Standard deviation of Gaussian window (learnable for each time frame)
            n_fft (int): FFT size
        
        Returns:
            torch.Tensor: Gabor window
        """
        t = torch.arange(-n_fft // 2, n_fft // 2, dtype=torch.float32, device=sigma.device)
        gabor_windows = torch.exp(-((t[None, None, :] - mu[:, :, None])**2) / (2 * sigma[:, :, None]**2))
        gabor_windows = gabor_windows / gabor_windows.norm(dim=-1, keepdim=True) # Normalize
        
        return gabor_windows

    def forward(self, X: torch.Tensor, original_len: int = None, inverse=False) -> Any:
        """
        Compute STFT or inverse STFT (iSTFT)

        Args:
            X (torch.Tensor): Input signal (time domain for STFT, frequency domain for iSTFT)
            original_len (int, optional): Original length of the time domain signal for iSTFT
            inverse (bool, optional): False if STFT and True if ISTFT (Default: False)
        
        Returns:
            torch.Tensor: Transformed signal (frequency domain for STFT, time domain for iSTFT)
        """
        if not inverse:
            return self.stft(X)
        else:
            return self.istft(X, original_len=original_len)

    def stft(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        shape = list(x.shape)         # [B, M, N]
        x = x.reshape(-1, shape[-1])  # [B*M, N]

        # mu and sigma are learnable parameters
        win_feat = self.window_conv(x.unsqueeze(1)).permute(0, 2, 1).contiguous()     # [B*M, T, C]
        mu = torch.sigmoid(self.mu_linear(win_feat)) * self.n_fft - self.n_fft // 2   # [B*M, T, 1]
        sigma = torch.nn.functional.softplus(self.sigma_linear(win_feat))             # [B*M, T, 1]
        
        # Calculate Gabor window
        gabor_win = self.gabor_window(mu.squeeze(-1), sigma.squeeze(-1), self.n_fft)                        # B, T, win_len
        
        # Apply Gabor window to each frame
        x = torch.nn.functional.pad(x, (self.n_fft // 2, self.n_fft // 2), mode='constant', value=0) # padding same as self.window_conv
        frames = x.unfold(dimension=1, size=self.n_fft, step=self.n_hop)  # reshape x same as self.window_conv [B*M, T, n_fft]
        frames = frames * gabor_win                                       # [B*M, T, n_fft]

        X = torch.fft.fft(frames, dim=-1)                                 # [B*M, T, n_fft]
        X = X[:, :, :self.n_fft // 2 + 1].permute(0, 2, 1)                # [B*M, T, F] -> [B*M, F, T]

        F, T = X.shape[-2:]
        X = X.reshape(shape[:-1] + [F, T])  # [B, M, F, T]

        return X, shape[-1]

    def istft(self, X: Tensor, original_len: int = None) -> Tensor:
        shape = list(X.shape)           # [B, M, F, T]
        X = X.reshape(-1, *shape[-2:])  # [B*M, F, T]

        if X.is_cuda:
            with torch.autocast(device_type=X.device.type, dtype=torch.float32):  # use float32 for stft & istft
                x = torch.istft(X, n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window.to(X.device), length=original_len)
        else:
            x = torch.istft(X, n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window.to(X.device), length=original_len)

        x = x.reshape(shape=shape[:-2] + [original_len])  # [B, M, N]

        return x

    def extra_repr(self) -> str:
        return f'GaborSTFT(n_fft={self.n_fft}, n_hop={self.n_hop}, win_len={self.win_len})'

class Norm(nn.Module):

    def __init__(self, mode: Literal['utterance', 'frequency', 'none']) -> None:
        super().__init__()
        self.mode = mode

    def forward(self, X: Tensor, norm_paras: Any = None, inverse: bool = False) -> Any:
        if not inverse:
            return self.norm(X, norm_paras=norm_paras)
        else:
            return self.inorm(X, norm_paras=norm_paras)

    def norm(self, X: Tensor, norm_paras: Any = None, ref_channel: Optional[int] = None) -> Tuple[Tensor, Any]:
        """ normalization
        Args:
            X: [B, Chn, F, T], complex
            norm_paras: the paramters for inverse normalization or for the normalization of other X's

        Returns:
            the normalized tensor and the paramters for inverse normalization
        """
        if self.mode == 'none':
            return X, None

        B, C, F, T = X.shape
        if norm_paras is None:
            Xr = X[:, [ref_channel], :, :].clone()  # [B,1,F,T], complex

            if self.mode == 'frequency':
                XrMM = torch.abs(Xr).mean(dim=2, keepdim=True) + 1e-8  # Xr_magnitude_mean, [B,1,F,1]
            else:
                assert self.mode == 'utterance', self.mode
                XrMM = torch.abs(Xr).mean(dim=(2, 3), keepdim=True) + 1e-8  # Xr_magnitude_mean, [B,1,1,1]
        else:
            Xr, XrMM = norm_paras
        X[:, :, :, :] /= XrMM
        return X, (Xr, XrMM)

    def inorm(self, X: Tensor, norm_paras: Any) -> Tensor:
        """ inverse normalization
        Args:
            x: [B, Chn, F, T], complex
            norm_paras: the paramters for inverse normalization 

        Returns:
            the normalized tensor and the paramters for inverse normalization
        """

        Xr, XrMM = norm_paras
        return X * XrMM

    def extra_repr(self) -> str:
        return f"{self.mode}"



# %% feature encoding
class AdaNorm(nn.Module): # https://github.com/hazdzz/adanorm
    def __init__(self, normalized_shape: Union[int, List[int], Size], k: float = 0.1, eps: float = 1e-5, bias: bool = True) -> None:
        super(AdaNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.k = k
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(self.normalized_shape))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.normalized_shape))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.ones_(self.weight)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def forward(self, input: Tensor) -> Tensor:
        mean = torch.mean(input, dim=-1, keepdim=True)
        var = (input - mean).pow(2).mean(dim=-1, keepdim=True) + self.eps
    
        input_norm = (input - mean) * torch.rsqrt(var) # y = (x - mu)/sigma
        adanorm = self.weight * (1 - self.k * input_norm) * input_norm # z = phi(y)*y = C*(1 - k*y)*y

        if self.bias is not None:
            adanorm = adanorm + self.bias
    
        return adanorm

class RefinedFiLM(nn.Module):
    def __init__(self, feature_dim: int, condition_dim: int, mode: str = 'refine'):
        """
        Args:
            feature_dim: the number of channels in the input feature (modulation target)
            condition_dim: the dimension of the condition vector (e.g., class embedding, speaker embedding, etc.)
        """
        super(RefinedFiLM, self).__init__()
        if mode == 'plain':
            self.gamma = nn.Linear(condition_dim, feature_dim)
            self.beta = nn.Linear(condition_dim, feature_dim)
        elif mode == 'refine':
            self.gamma = nn.Sequential(
                nn.Linear(condition_dim, feature_dim),
                AdaNorm(feature_dim),
                nn.PReLU()
            )
            self.beta = nn.Sequential(
                nn.Linear(condition_dim, feature_dim),
                AdaNorm(feature_dim),
                nn.PReLU()
            )

    def forward(self, x, condition):
        """
        Args:
            x: (B, C, T, F) shaped tensor (feature map)
            condition: (B, condition_dim) shaped tensor or (B, T, condition_dim) shaped tensor
        Returns:
            modulated tensor same shape as x
        """
        gamma, beta = self.gamma(condition), self.beta(condition)

        # Reshape for broadcasting
        if condition.ndim == 2:
            while len(gamma.shape) < len(x.shape):
                gamma = gamma.unsqueeze(-1)
                beta = beta.unsqueeze(-1)
        elif condition.ndim == 3:
            gamma = gamma.permute(0, 2, 1).unsqueeze(-1)  # (B, C, T, 1)
            beta = beta.permute(0, 2, 1).unsqueeze(-1)    # (B, C, T, 1)

        return gamma * x + beta



# %% band-split processing
class BandsplitSpecification:
    def __init__(self, nfft: int, fs: int) -> None:
        self.fs = fs
        self.nfft = nfft
        self.nyquist = fs / 2
        self.max_index = nfft // 2 + 1

        self.split1k = self.hertz_to_index(1000)
        self.split4k = self.hertz_to_index(4000)
        self.split8k = self.hertz_to_index(8000)
        self.split16k = self.hertz_to_index(16000)
        self.split20k = self.hertz_to_index(20000)

    def index_to_hertz(self, index: int):
        return index * self.fs / self.nfft

    def hertz_to_index(self, hz: float):
        index = hz * self.nfft / self.fs
        return int(np.round(index))

    def get_band_specs_with_bandwidth(self, start_index, end_index, bandwidth_hz):
        band_specs = []
        lower = start_index

        while lower < end_index:
            upper = int(np.floor(lower + self.hertz_to_index(bandwidth_hz)))
            upper = min(upper, end_index)
            band_specs.append((lower, upper))
            lower = upper

        return band_specs

class VocalBandsplitSpecification(BandsplitSpecification):
    def __init__(self, nfft: int, fs: int, version: str = "_custom") -> None:
        super().__init__(nfft=nfft, fs=fs)
        self.version = version

    def get_band_specs(self):
        return getattr(self, f"version{self.version}")()

    @property
    def version7(self):
        assert self.fs == 44100, "fs must be 44100 for version7"
        below1k = self.get_band_specs_with_bandwidth(
            start_index=0, end_index=self.split1k, bandwidth_hz=100
        )
        below4k = self.get_band_specs_with_bandwidth(
            start_index=self.split1k, end_index=self.split4k, bandwidth_hz=250
        )
        below8k = self.get_band_specs_with_bandwidth(
            start_index=self.split4k, end_index=self.split8k, bandwidth_hz=500
        )
        below16k = self.get_band_specs_with_bandwidth(
            start_index=self.split8k, end_index=self.split16k, bandwidth_hz=1000
        )
        below20k = self.get_band_specs_with_bandwidth(
            start_index=self.split16k, end_index=self.split20k, bandwidth_hz=2000
        )
        return below1k + below4k + below8k + below16k + below20k + [(self.split20k, self.max_index)]

    def version_custom(self):
        assert self.fs == 16000, "fs must be 16000 for version_custom"
        below1k = self.get_band_specs_with_bandwidth(
            start_index=0, end_index=self.split1k, bandwidth_hz=100
        )
        below4k = self.get_band_specs_with_bandwidth(
            start_index=self.split1k, end_index=self.split4k, bandwidth_hz=250
        )
        below8k = self.get_band_specs_with_bandwidth(
            start_index=self.split4k, end_index=self.split8k, bandwidth_hz=500
        )
        return below1k + below4k + below8k + [(self.split8k, self.max_index)]


class PerceptualBandsplitSpecification(BandsplitSpecification):
    def __init__(self, nfft: int, fs: int, fbank_fn: Callable[[int, int, float, float, int], torch.Tensor], 
                 n_bands: int, f_min: float = 0.0, f_max: float = 8000.0) -> None:
        super().__init__(nfft=nfft, fs=fs)
        self.n_bands = n_bands
        if f_max is None:
            f_max = fs / 2

        self.filterbank = fbank_fn(n_bands, fs, f_min, f_max, self.max_index)

        weight_per_bin = torch.sum(self.filterbank, dim=0, keepdim=True)  # (1, n_freqs)
        normalized_mel_fb = self.filterbank / weight_per_bin  # (n_mels, n_freqs)

        freq_weights = []
        band_specs = []
        for i in range(self.n_bands):
            active_bins = torch.nonzero(self.filterbank[i, :]).squeeze().tolist()
            if isinstance(active_bins, int):
                active_bins = (active_bins, active_bins)
            if len(active_bins) == 0:
                continue
            start_index = active_bins[0]
            end_index = active_bins[-1] + 1
            band_specs.append((start_index, end_index))
            freq_weights.append(normalized_mel_fb[i, start_index:end_index])

        self.freq_weights = freq_weights
        self.band_specs = band_specs

    def get_band_specs(self):
        return self.band_specs

    def get_freq_weights(self):
        return self.freq_weights

def musical_filterbank(n_bands, fs, f_min, f_max, n_freqs, scale="constant"):
    nfft = 2 * (n_freqs - 1)
    df = fs / nfft
    # init freqs
    f_max = f_max or fs / 2
    f_min = f_min or 0
    f_min = fs / nfft

    n_octaves = np.log2(f_max / f_min)
    n_octaves_per_band = n_octaves / n_bands
    bandwidth_mult = np.power(2.0, n_octaves_per_band)

    low_midi = max(0, hz_to_midi(f_min))
    high_midi = hz_to_midi(f_max)
    midi_points = np.linspace(low_midi, high_midi, n_bands)
    hz_pts = midi_to_hz(midi_points)

    low_pts = hz_pts / bandwidth_mult
    high_pts = hz_pts * bandwidth_mult

    low_bins = np.floor(low_pts / df).astype(int)
    high_bins = np.ceil(high_pts / df).astype(int)

    fb = np.zeros((n_bands, n_freqs))

    for i in range(n_bands):
        fb[i, low_bins[i]:high_bins[i]+1] = 1.0

    fb[0, :low_bins[0]] = 1.0
    fb[-1, high_bins[-1]+1:] = 1.0

    return torch.as_tensor(fb)

class MusicalBandsplitSpecification(PerceptualBandsplitSpecification):
    def __init__(self, nfft: int, fs: int, n_bands: int, f_min: float = 0.0, f_max: float = None) -> None:
        super().__init__(fbank_fn=musical_filterbank, nfft=nfft, fs=fs, n_bands=n_bands, f_min=f_min, f_max=f_max)
        

def get_band_specs(band_specs, n_fft, fs, n_bands=None):
    if "vocal" in band_specs:
        specs = VocalBandsplitSpecification(nfft=n_fft, fs=fs)
        bsm = specs.get_band_specs()
        freq_weights = None
        overlapping_band = False
    elif "musical" in band_specs:
        assert n_bands is not None
        specs = MusicalBandsplitSpecification(nfft=n_fft, fs=fs, n_bands=n_bands)
        bsm = specs.get_band_specs()
        freq_weights = specs.get_freq_weights()
        overlapping_band = True
    else:
        raise NameError

    return bsm, freq_weights, overlapping_band



# %% clue encoding
class BandSplitEnc(nn.Module):
    def __init__(self, bandsplits: List[Tuple[int, int]], freq_weights, overlapping_band: bool,
                feature_dim: int = 64, clue_dim: int = 72, emb_dim: int = 64, target_dim: int = 64):
        super(BandSplitEnc, self).__init__()

        self.bandsplits = bandsplits
        self.freq_weights = freq_weights
        self.overlapping_band = overlapping_band
        self.target_dim = target_dim

        self.feature_encoder = nn.ModuleList([])
        self.clue_encoder = nn.ModuleList([])
        self.target_decoder = nn.ModuleList([])
        for start_index, end_index in bandsplits:
            # subband_dim = end_index - start_index
            self.feature_encoder.append(nn.Sequential(
                nn.Linear(feature_dim, emb_dim),
                AdaNorm(emb_dim),
                nn.PReLU(),
                ))
            self.clue_encoder.append(RefinedFiLM(emb_dim, clue_dim, mode='refine'))
            self.target_decoder.append(nn.Sequential(
                nn.Linear(emb_dim, target_dim),
                AdaNorm(target_dim),
                nn.PReLU(),
                ))

    def generate_subband(self, x: torch.Tensor) -> Iterator[torch.Tensor]:
        for start_index, end_index in self.bandsplits:
            yield x[:, :, :, start_index:end_index]

    def forward(self, x: torch.Tensor, clue_vec: torch.Tensor):
        """
        Input:  [batch_size(B), n_channels(C), time(T), freq(F)]
        Clue:   [batch_size(B), angle_dim(72) or sh_dim(2*(N+1)^2)]
        Output: [batch_size(B), n_channels(C), time(T), freq(F)]
        """
        B, _, T, F = x.shape # [B, C, T, F]
        C = self.target_dim

        if self.overlapping_band: # musical bandsplit (overlapping)
            outs = torch.zeros((B, C, T, F), device=x.device, dtype=x.dtype)
            for ii, out in enumerate(self.generate_subband(x)):
                
                out = rearrange(out, 'b c t f -> b t f c')
                out = rearrange(self.feature_encoder[ii](out), 'b t f c -> b c t f')  # [B, C, T, f]

                out = out + self.clue_encoder[ii](out, clue_vec)                      # ResFiLM, [B, C, T, f]

                out = rearrange(out, 'b c t f -> b t f c')
                out = rearrange(self.target_decoder[ii](out), 'b t f c -> b c t f')   # [B, C, T, f]       

                fstart, fend = self.bandsplits[ii]
                assert (fend - fstart) == self.freq_weights[ii].shape[0] # bw (=f)

                weight = rearrange(self.freq_weights[ii], 'f -> 1 1 1 f').type(out.type())   # [1, 1, 1, f]
                outs[:, :, :, fstart:fend] += (out * weight)
        
        else: # vocal bandsplit (non-overlapping)
            outs = []
            for ii, out in enumerate(self.generate_subband(x)):

                out = rearrange(out, 'b c t f -> b t f c')
                out = rearrange(self.feature_encoder[ii](out), 'b t f c -> b c t f')  # [B, C, T, f]

                out = out + self.clue_encoder[ii](out, clue_vec)                      # ResFiLM, [B, C, T, f]

                out = rearrange(out, 'b c t f -> b t f c')
                out = rearrange(self.target_decoder[ii](out), 'b t f c -> b c t f')   # [B, C, T, f]   

                outs.append(out)

            outs = torch.cat(outs, dim=-1)

        return outs

class NoBandSplitEnc(nn.Module):
    def __init__(self, feature_dim: int = 64, clue_dim: int = 72, emb_dim: int = 64, target_dim: int = 64):
        super(NoBandSplitEnc, self).__init__()

        self.feature_encoder = nn.Sequential(
            nn.Linear(feature_dim, emb_dim),
            AdaNorm(emb_dim),
            nn.PReLU(),
            )
        self.clue_encoder = RefinedFiLM(emb_dim, clue_dim, mode='refine')
        self.target_decoder = nn.Sequential(
            nn.Linear(emb_dim, target_dim),
            AdaNorm(target_dim),
            nn.PReLU(),
            )

    def forward(self, x: torch.Tensor, clue_vec: torch.Tensor):
        """
        Input:  [batch_size(B), n_channels(C), time(T), freq(F)]
        Clue:   [batch_size(B), angle_dim(72) or sh_dim(2*(N+1)^2)]
        Output: [batch_size(B), n_channels(C), time(T), freq(F)]
        """
        
        out = x

        out = rearrange(out, 'b c t f -> b t f c')
        out = rearrange(self.feature_encoder(out), 'b t f c -> b c t f')  # [B, C, T, f]

        out = out + self.clue_encoder(out, clue_vec)                      # ResFiLM, [B, C, T, f]

        out = rearrange(out, 'b c t f -> b t f c')
        out = rearrange(self.target_decoder(out), 'b t f c -> b c t f')   # [B, C, T, f]
        
        outs = out
            
        return outs



# %% SED decoder
from src.models.atst.atst import ATST   
class ClassNet(nn.Module):
    def __init__(self, input_channels=64, n_cnn_filters=64,
                 pool_size_t=[[2,5],[2,1],[2,1],[2,1],[2,1],[2,1],[1,1]], pool_time=True, 
                 rnn_size=128, n_rnn=2, fc_size=128, dropout_perc=0., n_cls=13, freeze_atst=True):
        super(ClassNet, self).__init__()
        self.n_cls = n_cls

        # [Branch 1] T-CRNN feature extractor (Pretrained keys preserved)
        conv_layers_t = []
        in_chans = input_channels
        for p in pool_size_t:
            curr_chans = n_cnn_filters
            conv_layers_t.append(
                nn.Sequential(
                    nn.Conv2d(in_chans, out_channels=curr_chans, kernel_size=3, stride=1, padding=1),
                    nn.GroupNorm(1, n_cnn_filters, 1e-5),
                    nn.Mish(inplace=True),
                    nn.MaxPool2d((p[0], p[1] if pool_time else 1)),
                    nn.Dropout(dropout_perc)))
            in_chans = curr_chans
        self.cnn_t = nn.Sequential(*conv_layers_t)
        
        # [Branch 2] Pre-trained ATST feature extractor (Pretrained keys preserved)
        self.atst = ATST()
        if freeze_atst:
            for p in self.atst.parameters():
                p.requires_grad = False
        self.adaptivepooling1d = nn.AdaptiveAvgPool1d(40)
        self.downsize = nn.Linear(768, 320)

        # T-GRU fusion (Pretrained keys preserved)
        self.Linear_t = nn.Linear(640, 320)
        self.rnn_t = nn.GRU(320, rnn_size, num_layers=n_rnn, batch_first=True, bidirectional=True, dropout=dropout_perc)

        # Head 1: Binary Object Activation (T' x 1) (Pretrained keys preserved)
        self.onoff = nn.Sequential(
            nn.Linear(rnn_size * 2, fc_size),
            nn.Dropout(dropout_perc),
            nn.Linear(fc_size, 1)
        )

        # Head 2: Multi-class SED Map (T' x C) (DeepASA Table 5)
        self.sed_head = nn.Sequential(
            nn.Linear(rnn_size * 2, fc_size),
            nn.Mish(inplace=True),
            nn.Dropout(dropout_perc),
            nn.Linear(fc_size, n_cls)
        )

        # Attentive Statistics Pooling (ASP) for Class prediction (DeepASA Fig 4b & Table 5)
        self.asp_attn = nn.Sequential(
            nn.Linear(rnn_size * 2, 64),
            nn.Tanh(),
            nn.Linear(64, n_cls)
        )
        self.asp_fc = nn.Linear(rnn_size * 2, n_cls)

        # [Branch 3] F-CRNN branch for Spectral Class prediction (DeepASA Fig 4b & Table 5)
        self.cnn_f = nn.Sequential(
            nn.Conv2d(input_channels, n_cnn_filters, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(1, n_cnn_filters, 1e-5),
            nn.Mish(inplace=True),
            nn.MaxPool2d((4, 5)),
            nn.Dropout(dropout_perc),
            nn.Conv2d(n_cnn_filters, n_cnn_filters, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(1, n_cnn_filters, 1e-5),
            nn.Mish(inplace=True),
            nn.MaxPool2d((4, 4)),
            nn.Dropout(dropout_perc),
        )
        self.Linear_f = nn.Linear(n_cnn_filters * 10, 320)
        self.rnn_f = nn.GRU(320, rnn_size, num_layers=1, batch_first=True, bidirectional=True)
        self.cls_f_head = nn.Sequential(
            nn.Linear(rnn_size * 2, fc_size),
            nn.Mish(inplace=True),
            nn.Dropout(dropout_perc),
            nn.Linear(fc_size, n_cls)
        )

    def forward(self, x, return_dict=False):
        # x: [B*J, C(64), F(321), T(201)]
        input_feat = x
        
        # 1. T-CNN path
        x1 = self.cnn_t(input_feat)                    # [BJ, 64, 5, 40]
        x1 = x1.permute(0, 3, 1, 2)                    # [BJ, 40, 64, 5]
        x1 = x1.reshape(x1.shape[0], x1.shape[1], -1)  # [BJ, 40, 320]
        
        # 2. ATST path
        x2 = self.atst(input_feat)
        x2 = self.downsize(self.adaptivepooling1d(x2).permute(0, 2, 1).contiguous()) # [BJ, 40, 320]
        
        # T-GRU
        t_feat, _ = self.rnn_t(self.Linear_t(torch.cat([x1, x2], dim=-1))) # [BJ, 40, 256]

        # Output 1: Activation curve [BJ, 40]
        act_logits = self.onoff(t_feat).squeeze(-1)

        if not return_dict:
            return act_logits

        # Output 2: Frame-wise SED logits [BJ, 40, 13]
        sed_logits = self.sed_head(t_feat)

        # Output 3: Object Class logits [BJ, 13] via ASP + F-CRNN
        attn_w = torch.softmax(self.asp_attn(t_feat), dim=1) # [BJ, 40, 13]
        asp_Context = (t_feat.mean(dim=1))                   # [BJ, 256]
        asp_Weighted = torch.einsum("btd,btc->bcd", t_feat, attn_w).mean(dim=1) # [BJ, 256]
        cls_asp = self.asp_fc(asp_Context + asp_Weighted)    # [BJ, 13]

        xf = self.cnn_f(input_feat)                          # [BJ, 64, 20, 10]
        xf = xf.permute(0, 2, 1, 3).contiguous()             # [BJ, 20, 64, 10]
        xf = xf.reshape(xf.shape[0], xf.shape[1], -1)        # [BJ, 20, 640]
        xf, _ = self.rnn_f(self.Linear_f(xf))                # [BJ, 20, 256]
        cls_f = self.cls_f_head(xf.mean(dim=1))              # [BJ, 13]

        cls_logits = cls_asp + cls_f                         # [BJ, 13]

        return {
            "act_logits": act_logits,   # [BJ, 40]
            "sed_logits": sed_logits,   # [BJ, 40, 13]
            "cls_logits": cls_logits,   # [BJ, 13]
        }
