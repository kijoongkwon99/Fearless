
import os
import random
from os.path import *
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import csv
from natsort import natsorted

import math
import librosa
from scipy.special import sph_harm


def collate_fn(list_data_dict):
    data = {k: [] for k in list_data_dict[0].keys()}
    for ddict in list_data_dict:
        for k in data:
            data[k].append(ddict[k])
    for k in data.keys():
        if type(data[k][0]) is torch.Tensor:
            data[k] = torch.stack(data[k], 0)
    return data

def sph2cart(spherical_coords):
    radius = spherical_coords[2]
    elevation_deg = spherical_coords[1]
    azimuth_deg = spherical_coords[0]

    # Convert degrees to radians
    elevation = np.radians(elevation_deg)
    azimuth = np.radians(azimuth_deg)

    # Calculate Cartesian coordinates
    x = radius * np.cos(elevation) * np.cos(azimuth)
    y = radius * np.cos(elevation) * np.sin(azimuth)
    z = radius * np.sin(elevation)

    return np.column_stack((x, y, z))

MIC_POS = np.array([sph2cart([45, 35, 0.042]), sph2cart([-45, -35, 0.042]), sph2cart([135, -35, 0.042]), sph2cart([-135, 35, 0.042])])
MIC_POS = torch.as_tensor(torch.from_numpy(MIC_POS).float().squeeze(), dtype=torch.float32) # torch.Size([4, 3])

class AuditorySceneAnalysisDataset(Dataset):
    """The Auditory Scene Analysis dataset"""
    def __init__(
        self, 
        asa_dir: str,
        dataset: str,
        sample_rate: int = 16000,
        num_speakers: int = 5,
        audio_time_len: Optional[float] = None,
        n_classes: int = 13,
        d_model: int = 36,
        alpha: int = 18,
        sh_order: int = 5,
        n_select: int = 1
    ) -> None:
        """The Auditory Scene Analysis dataset

        Args:
            asa_dir: directory of the dataset
            sample_rate: sample rate of the audio
            num_speakers: number of speakers
            audio_time_len: cut the audio to `audio_time_len` seconds if given audio_time_len
            n_classes: number of classes
            d_model: dimension of cyclic positional embedding
            alpha: scaling factor for cyclic positional encoding
            sh_order: order of spherical harmonics
            n_select: number of target sources to select from the mixture
        """
        super().__init__()

        self.asa_dir = str(Path(asa_dir).expanduser())
        self.wav_dir = Path(self.asa_dir) / dataset
        self.files = os.listdir(Path(self.wav_dir) / 'mixed')
        self.wav_files = [file for file in self.files if file.endswith(".wav")]
        assert len(self.wav_files) > 0, f"dir is empty or not exists: {self.asa_dir}"

        self.dataset = dataset
        self.sr = sample_rate
        self.audio_time_len = audio_time_len
        self.n_classes = n_classes
        self.d_model = d_model
        self.alpha = alpha
        self.sh_order = sh_order
        self.n_select = n_select

        self.collate_fn = collate_fn

    def __getitem__(self, index_seed: Union[int, Tuple[int, int]]):
        if type(index_seed) == int:
            index = index_seed
            if self.dataset == 'train':
                seed = random.randint(a=0, b=99999999)
            else:
                seed = index
        else:
            index, seed = index_seed
        g = torch.Generator()
        g.manual_seed(seed)
        front = self.wav_files[index].split('.')[0]

        # load audio signals
        mix, sr = sf.read(self.wav_dir / f'mixed/{front}.wav')
        reverb_dir = os.listdir(self.wav_dir / f'reverb/{front}')
        wav_files = [file for file in reverb_dir if file.endswith(".wav")]
        wav_files = natsorted(wav_files)

        # load files
        reverb_wavs = []
        anechoic_wavs = []
        for i in range(min(len(wav_files), 5)):  # load maximum 5 files
            reverb_wavs.append(sf.read(self.wav_dir / f'reverb/{front}' / wav_files[i])[0].T)
            anechoic_wavs.append(sf.read(self.wav_dir / f'anechoic/{front}' / wav_files[i])[0].T)

        # zero padding
        zeros_wav = np.zeros_like(reverb_wavs[0]) if reverb_wavs else None
        while len(reverb_wavs) < 5:
            reverb_wavs.append(zeros_wav)
            anechoic_wavs.append(zeros_wav)
        reverb = np.stack(reverb_wavs, axis=0)
        anechoic = np.stack(anechoic_wavs, axis=0)
        mix = mix.T
        # noise = mix - (anechoic + reverb).sum(axis=0)

        # info
        info_file = f'info/{front}.csv'
        _output_dict = {}
        _fid = open(os.path.join(self.wav_dir, info_file), 'r')
        with open(os.path.join(self.wav_dir, info_file), 'r') as file:
            csv_reader = csv.reader(file)
            headers = next(csv_reader)
            for row in csv_reader:
                _frame_ind = int(float(row[0]))
                if _frame_ind not in _output_dict: _output_dict[_frame_ind] = []
                if len(row) == 5 or len(row) == 6:
                    _output_dict[_frame_ind].append([int(float(row[1])), int(float(row[2])), float(row[3]), float(row[4])]) # src_idx, class, azi, ele
        _desc_file = self.convert_output_format_polar_to_cartesian(_output_dict) # src_idx, class, x, y, z (<- without considering radius)

        # Audio tagging
        self.label_len = int(self.audio_time_len * 10)
        cls_label = np.zeros(len(wav_files))  # (S, )
        for frame_ind, active_event_list in _desc_file.items():
            if frame_ind < self.label_len:
                for active_event in active_event_list:
                    cls_label[active_event[0]] = active_event[1] # 0: src_idx, 1: class
        # Zero-padding for cls_label (Ensure length is 5)
        zero_cls = -1 * np.ones(1)
        cls_label = np.concatenate([cls_label] + [zero_cls] * (5 - len(wav_files)), axis=0) # <- Mark -1 for silence
        proxy_cls_label = cls_label.copy()
        
        # Audio direction-of-arrival (DoA) labels
        azim_label = np.ones(len(wav_files)) * 1e3  # (S, )
        elev_label = np.ones(len(wav_files)) * 1e3  # (S, )
        for frame_ind, active_event_list in _output_dict.items():
            if frame_ind < self.label_len:
                for active_event in active_event_list:
                    src_idx = active_event[0]
                    azim, elev = active_event[2], active_event[3]
                    # If the source has not yet been recorded (1e3) -> Only the frame of the first appearance is recorded (for fixed sources !!)
                    if azim_label[src_idx] == 1e3:
                        azim_label[src_idx] = azim
                        elev_label[src_idx] = elev
                        # print("first seen:", frame_ind, src_idx, azim, elev)
        # Zero-padding for azim_label and elev_label (Ensure length is 5)
        zero_azim, zero_elev = np.ones(1) * 1e3, np.ones(1) * 1e3
        azim_label = np.concatenate([azim_label] + [zero_azim] * (5 - len(wav_files)), axis=0) # <- Mark 1e3 for silence (To avoid confusion with zero-degree directions)
        elev_label = np.concatenate([elev_label] + [zero_elev] * (5 - len(wav_files)), axis=0) # <- Mark 1e3 for silence (To avoid confusion with zero-degree directions)
        proxy_azim_label = azim_label.copy()
        proxy_elev_label = elev_label.copy()
        
        # Sound event detection (+ localization (XYZ))
        sed_label = np.zeros((len(wav_files), self.label_len, self.n_classes))  # (S, T, C)
        x_label = np.zeros((len(wav_files), self.label_len))  # (S, T)
        y_label = np.zeros((len(wav_files), self.label_len))  # (S, T)
        z_label = np.zeros((len(wav_files), self.label_len))  # (S, T)
        for frame_ind, active_event_list in _desc_file.items():
            if frame_ind < self.label_len:
                for active_event in active_event_list:
                    sed_label[active_event[0], frame_ind, active_event[1]] = 1 # 0: src_idx, 1: class
                    x_label[active_event[0], frame_ind] = active_event[2]      # 0: src_idx, 2: x
                    y_label[active_event[0], frame_ind] = active_event[3]      # 0: src_idx, 3: y
                    z_label[active_event[0], frame_ind] = active_event[4]      # 0: src_idx, 4: z
        # Zero-padding for sed_label (Ensure length is 5)
        zeros_sed = np.zeros((1, self.label_len, self.n_classes))
        sed_label = np.concatenate([sed_label] + [zeros_sed] * (5 - len(wav_files)), axis=0) # <- Mark 0 for silence
        # Sound event direction-of-arrival (DoA, XYZ) labels
        doa_label = np.stack([x_label, y_label, z_label], axis=2)  # (S, T, XYZ)
        zeros_doa = np.zeros((1, self.label_len, 3))
        doa_label = np.concatenate([doa_label] + [zeros_doa] * (5 - len(wav_files)), axis=0) # <- Mark 0 for silence
        # Add silence class (-1 -> 14)
        # cls_label[cls_label == -1] = 13

        # Sound event localization (AE)
        time_azim_label = np.ones((len(wav_files), self.label_len)) * 1e3  # (S, T)
        time_elev_label = np.ones((len(wav_files), self.label_len)) * 1e3  # (S, T)
        for frame_ind, active_event_list in _output_dict.items():
            if frame_ind < self.label_len:
                for active_event in active_event_list:
                    time_azim_label[active_event[0], frame_ind] = active_event[2] # 0: src_idx, 2: azi
                    time_elev_label[active_event[0], frame_ind] = active_event[3] # 0: src_idx, 3: ele
        # Sound event direction-of-arrival (DoA, AE) labels
        doa_label_2 = np.stack([time_azim_label, time_elev_label], axis=2)  # (S, T, 2(Azim, Elev))
        zeros_doa_2 = np.ones((1, self.label_len, 2)) * 1e3
        doa_label_2 = np.concatenate([doa_label_2] + [zeros_doa_2] * (5 - len(wav_files)), axis=0) # <- Mark 1e3 for silence (To avoid confusion with zero-degree directions)

        paras = {
            'index': index,
            'seed': seed,
            'wavname': self.files[index],
            'wavdir': str(self.wav_dir),
            'sample_rate': self.sr,
            'dataset': self.dataset,
            'audio_time_len': self.audio_time_len,
            'n_classes': self.n_classes,
            'd_model': self.d_model,
            'alpha': self.alpha,
            'sh_order': self.sh_order,
            'n_select': self.n_select,
            'mic_pos': MIC_POS, # torch.Size([4, 3])
            'cls_label': proxy_cls_label,
            'azim_label': proxy_azim_label,
            'elev_label': proxy_elev_label,
        }

        if 'train' in self.dataset:
            mode = 'train'
        elif 'dev' in self.dataset or 'test' in self.dataset:
            mode = 'test'
        anechoic, reverb, anechoic_all, reverb_all, cls_label, xyz_label, direction_label, azim_label, elev_label, sh_label, \
            sed_label, doa_label, doa_label_2, doa_label_3, env, detailed_env = self.select_and_encode_sources(anechoic, reverb, \
            cls_label, azim_label, elev_label, sed_label, doa_label, doa_label_2, mode)

        item = {
            'mixture': torch.as_tensor(mix, dtype=torch.float32),                            # [M, N]
            'anechoic': anechoic,                                                            # [M, N]
            'reverb': reverb,                                                                # [M, N]
            'anechoic_all': anechoic_all,                                                    # [S, M, N]
            'reverb_all': reverb_all,                                                        # [S, M, N]
            'interference': torch.as_tensor(mix, dtype=torch.float32) - (anechoic + reverb), # [M, N]

            'len': torch.as_tensor(len(wav_files), dtype=torch.int64),

            'cls_label': cls_label,             # [S, C]
            'xyz_label': xyz_label,             # [S, 3(XYZ)]
            'direction_label': direction_label, # [S, 2(AE)]
            'azim_label': azim_label,           # [S, D]
            'elev_label': elev_label,           # [S, D]
            'sh_label': sh_label,               # [S, 2*(sh_order+1)^2]

            'time_cls_label': sed_label,        # [S, T, C]
            'time_coord_label': doa_label,      # [S, T, 3(XYZ)]
            'time_doa_label': doa_label_2,      # [S, T, 2(AE), D]
            'time_sh_label': doa_label_3,       # [S, T, 2*(sh_order+1)^2]

            'env_label': env,                   # [S, T(40)]
            'detailed_env_label': detailed_env, # [S, 5T+1(201)]

            'paras': paras,
        }

        return item

    def __len__(self):
        return len(self.files)

    def convert_output_format_polar_to_cartesian(self, in_dict):
        out_dict = {}
        for frame_cnt in in_dict.keys():
            if frame_cnt not in out_dict:
                out_dict[frame_cnt] = []
                for tmp_val in in_dict[frame_cnt]:
                    ele_rad = (tmp_val[3] - 90) * np.pi / 180.
                    # ele_rad = tmp_val[3] * np.pi / 180.
                    azi_rad = tmp_val[2]*np.pi/180
                    tmp_label = np.cos(ele_rad)
                    x = np.cos(azi_rad) * tmp_label
                    y = np.sin(azi_rad) * tmp_label
                    z = np.sin(ele_rad)
                    out_dict[frame_cnt].append([tmp_val[0], tmp_val[1], x, y, z])
        return out_dict
    
    def select_and_encode_sources(self, anechoic, reverb, cls_label, azim_label, elev_label, sed_label, doa_label, doa_label_2, mode='train'):
        """
        Args:
            anechoic, reverb: [S, M, N]
            *_label: original labels from dataset (including S-dimension)
            mode: 'train' | 'dev' | 'test'
        Returns:
            selected_anechoic: [M, N]
            selected_reverb: [M, N]
            selected_anechoic_all: [n_select, M, N]
            selected_reverb_all: [n_select, M, N]

            selected_cls_label: [n_select, C]
            selected_xyz_label: [n_select, 3]
            selected_direction_label: [n_select, 2]
            selected_azim_label: [n_select, d_model]
            selected_elev_label: [n_select, d_model]
            selected_sh_label: [n_select, 2 * (sh_order+1)^2]

            selected_sed_label: [n_select, T, C]
            selected_doa_label: [n_select, T, 3]
            selected_doa_label_2: [n_select, T, 2] -> [n_select, T, 2, d_model]
            selected_doa_label_3: [n_select, T, 2 * (sh_order+1)^2]

            selected_env_label: [n_select, T(40)]
            selected_detailed_env_label: [n_select, 5T+1(201)]
        """
        S = cls_label.shape[0]
        T = sed_label.shape[1]
        C = sed_label.shape[2] # == self.n_classes

        # valid_indices: tensor([0, 1, 2]), num_spk: 3 if cls_label: torch.tensor([0, 5, 7, -1, -1])
        # valid_indices: tensor([0, 1, 2, 3, 4]), num_spk: 5 if cls_label: torch.tensor([0, 6, 9, 2, 3])
        valid_indices = torch.arange(S)[cls_label != -1]
        num_spk = len(valid_indices)

        # chosen: tensor([1, 2, 0]) if n_select: 4 and mode == 'train' for cls_label: torch.tensor([0, 5, 7, -1, -1])
        # chosen: tensor([4, 1, 0, 3]) if n_select: 4 and mode == 'train' for cls_label: torch.tensor([0, 6, 9, 2, 3])
        if num_spk >= self.n_select:
            if mode == 'train':
                chosen = valid_indices[torch.randperm(num_spk)[:self.n_select]]
            else:
                chosen = valid_indices[:self.n_select]
        else:
            if mode == 'train':
                chosen = valid_indices[torch.randperm(num_spk)]
            else:
                chosen = valid_indices
        # print(f"\n\nValid indiced: {valid_indices}, num_spk: {num_spk}, n_select: {self.n_select}, mode: {mode}, selected indices: {chosen}")

        selected_anechoic = torch.zeros((self.n_select, *anechoic.shape[1:]), dtype=torch.float32)
        selected_reverb = torch.zeros((self.n_select, *reverb.shape[1:]), dtype=torch.float32)
        selected_cls = torch.zeros((self.n_select, C), dtype=torch.float32)
        selected_xyz = torch.zeros((self.n_select, 3), dtype=torch.float32)
        selected_direction = torch.zeros((self.n_select, 2), dtype=torch.float32)
        selected_azim = torch.zeros((self.n_select, self.d_model), dtype=torch.float32)
        selected_elev = torch.zeros((self.n_select, self.d_model), dtype=torch.float32)
        # selected_azim = torch.zeros((self.n_select, 360), dtype=torch.float32)
        # selected_elev = torch.zeros((self.n_select, 180), dtype=torch.float32)
        selected_sh = torch.zeros((self.n_select, 2 * (self.sh_order + 1) ** 2), dtype=torch.float32)
        selected_sed = torch.zeros((self.n_select, T, C), dtype=torch.float32)
        selected_doa = torch.zeros((self.n_select, T, 3), dtype=torch.float32)
        # selected_doa2 = torch.zeros((self.n_select, T, 2), dtype=torch.float32)
        selected_doa2_encoded = torch.zeros((self.n_select, T, 2, self.d_model), dtype=torch.float32)
        selected_doa3 = torch.zeros((self.n_select, T, 2 * (self.sh_order + 1) ** 2), dtype=torch.float32)
        selected_env = torch.zeros((self.n_select, T), dtype=torch.float32)
        selected_detailed_env = torch.zeros((self.n_select, 5 * T + 1), dtype=torch.float32)

        for i, s_idx in enumerate(chosen):
            selected_anechoic[i] = torch.as_tensor(anechoic[s_idx], dtype=torch.float32)
            selected_reverb[i] = torch.as_tensor(reverb[s_idx], dtype=torch.float32)

            angle_azim = azim_label[s_idx].item()
            angle_elev = elev_label[s_idx].item()
            cls_idx = cls_label[s_idx].item()

            if cls_idx != -1:
                selected_cls[i] = self._get_label_vector(cls_idx) # one-hot

            if angle_azim < 1e3:
                selected_azim[i] = self._get_azim_angle_vector(angle_azim) # cyc-pos
                # selected_azim[i] = self._get_one_hot_angle_vector(angle_azim, 360) # one-hot
            if angle_elev < 1e3:
                selected_elev[i] = self._get_elev_angle_vector(angle_elev) # cyc-pos
                # selected_elev[i] = self._get_one_hot_angle_vector(angle_elev, 180) # one-hot
            if angle_azim < 1e3 and angle_elev < 1e3:
                selected_sh[i] = self._get_spherical_harmonics_vector(angle_azim, angle_elev, N=self.sh_order)

            selected_sed[i] = torch.as_tensor(sed_label[s_idx], dtype=torch.float32)
            selected_doa[i] = torch.as_tensor(doa_label[s_idx], dtype=torch.float32)
            
            active_mask = selected_doa[i].abs().sum(dim=-1) > 0
            active_coords = selected_doa[i][active_mask]
            selected_xyz[i] = torch.as_tensor(torch.unique(active_coords, dim=0)[0], dtype=torch.float32)

            for t in range(T):
                az = doa_label_2[s_idx, t, 0].item()
                el = doa_label_2[s_idx, t, 1].item()

                if az < 1e3:
                    az_vec = self._get_azim_angle_vector(az)
                else:
                    az_vec = torch.zeros(self.d_model)

                if el < 1e3:
                    el_vec = self._get_elev_angle_vector(el)
                else:
                    el_vec = torch.zeros(self.d_model)

                if az < 1e3 and el < 1e3:
                    sh_vec = self._get_spherical_harmonics_vector(az, el, N=self.sh_order)
                else:
                    sh_vec = torch.zeros(2 * (self.sh_order + 1) ** 2)

                selected_doa2_encoded[i, t, 0] = az_vec
                selected_doa2_encoded[i, t, 1] = el_vec
                selected_doa3[i, t] = sh_vec
            
            audio = torch.as_tensor(anechoic[s_idx] + reverb[s_idx], dtype=torch.float32) # [M, N]
            ref_channel = 0
            window_size, hop_size = 640 * 5, 320 * 5
            for frame in range(0, T):
                start = frame * hop_size
                end = start + window_size
                selected_env[i, frame] = torch.max(torch.abs(audio[ref_channel, start:end]))
            selected_env[i] = selected_env[i] / (torch.max(selected_env[i]) + 1e-12)
            window_size, hop_size = 640, 320
            audio = F.pad(audio, (window_size // 2, window_size // 2), "constant", 0)
            num_frames = (audio.shape[-1] - window_size) // hop_size + 1
            for frame in range(0, num_frames):
                start = frame * hop_size
                end = start + window_size
                selected_detailed_env[i, frame] = torch.max(torch.abs(audio[ref_channel, start:end]))
            selected_detailed_env[i] = selected_detailed_env[i] / (torch.max(selected_detailed_env[i]) + 1e-12)

        return selected_anechoic.sum(dim=0), selected_reverb.sum(dim=0), \
                selected_anechoic, selected_reverb, \
                selected_cls, selected_xyz, selected_direction, selected_azim, selected_elev, selected_sh, \
                selected_sed, selected_doa, selected_doa2_encoded, selected_doa3, \
                selected_env, selected_detailed_env

    def _get_label_vector(self, label):
        """
        Generates a one-hot vector corresponding to label.
        label: 0 ~ n_classes-1
        """
        vector = torch.zeros(self.n_classes)

        idx = int(label)
        assert vector[idx] == 0, "Repeated labels"
        vector[idx] = 1 

        return torch.as_tensor(vector, dtype=torch.float32)
    
    def _get_one_hot_angle_vector(self, angle, dim=360):
        """
        Generates a one-hot vector corresponding to azimuth/elevation angle.
        angle: [-180, 180) degrees -> [0, 360) degrees (integer) / [0, 180) degrees (integer)
        """
        vector = torch.zeros(dim)
        
        if dim == 360:
            angle = round(angle + 180)
            if angle == 360:
                angle = 0
        elif dim == 180:
            angle = round(angle)
            if angle == 180:
                angle = 179

        idx = int(angle)
        assert vector[idx] == 0, "Repeated labels"
        vector[idx] = 1 

        return torch.as_tensor(vector, dtype=torch.float32)
    
    def _get_azim_angle_vector(self, angle):    
        """
        Generates a cyclic positional encoding vector corresponding to azimuth angle.
        angle: [-180, 180) degrees -> [0, 360) degrees (integer)
        """
        angle = round(angle + 180) # Convert to [0, 360) degrees (integer)
        if angle == 360:
            angle = 0 # 360 degrees is equivalent to 0 degrees

        vector = torch.zeros(self.d_model)

        max_len = 360 # total 360 degree
        d_model = self.d_model
        alpha = self.alpha

        # Compute the positional encodings in log space
        pe = torch.zeros(max_len, d_model)
        phi = torch.arange(0, max_len).unsqueeze(1) * (math.pi / 180)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(torch.log(torch.Tensor([10000.0])) / d_model))
        pe[:, 0::2] = torch.sin(torch.sin(phi) * alpha * div_term)
        pe[:, 1::2] = torch.sin(torch.cos(phi) * alpha * div_term)

        # Equalize L2-norm for all angles
        for a in range(max_len):
            pe[a] = pe[a] / torch.norm(pe[a])

        vector = pe[angle]

        return torch.as_tensor(vector, dtype=torch.float32)

    def _get_elev_angle_vector(self, angle):
        """
        Generates a cyclic positional encoding vector corresponding to elevation angle.
        angle: [0, 180) degrees (integer)
        """
        angle = round(angle) # Convert to integer
        if round(angle) == 180:
            angle = 179 # 180 degrees is "not" equivalent to 0 degrees

        vector = torch.zeros(self.d_model)

        max_len = 360 # total 180 degree (-90 ~ 90), but no continuity between -90 and 90 in contrast to azimuth
        d_model = self.d_model
        alpha = self.alpha

        # Compute the positional encodings in log space
        pe = torch.zeros(max_len, d_model)
        phi = torch.arange(0, max_len).unsqueeze(1) * (math.pi / 180)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(torch.log(torch.Tensor([10000.0])) / d_model))
        pe[:, 0::2] = torch.sin(torch.sin(phi) * alpha * div_term)
        pe[:, 1::2] = torch.sin(torch.cos(phi) * alpha * div_term)

        # Equalize L2-norm for all angles
        for a in range(max_len):
            pe[a] = pe[a] / torch.norm(pe[a])
        
        vector = pe[round(angle)]

        return torch.as_tensor(vector, dtype=torch.float32)
    
    def _get_spherical_harmonics_vector(self, azimuth_deg, elevation_deg, N):
        """
        Get real-valued embedding from complex spherical harmonics coefficients for a given direction.
        - azimuth_deg: Azimuthal (longitudinal) coordinate in degrees; must be in [0, 360) --> [0, 2*pi)
        - elevation_deg: Polar (colatitudinal) coordinate in degrees; must be in [0, 180) --> [0, pi)
        - N: Order of spherical harmonics (non-negative integer)
        Returns: normalized real-valued embedding vector for all n, m in range of shape (2 * (N+1)^2,)
        """

        azimuth_deg = azimuth_deg + 180
        azim_rad = np.deg2rad(azimuth_deg) # deg * np.pi / 180
        elev_rad = np.deg2rad(elevation_deg) # deg * np.pi / 180

        Y = []
        for n in range(N + 1): # Order of the harmonic
            for m in range(-n, n + 1): # Degree of the harmonic
                Ynm = sph_harm(m, n, azim_rad, elev_rad)
                Y.append(Ynm)

        sh_coeff = np.array(Y)
        real_embed = np.concatenate([np.real(sh_coeff), np.imag(sh_coeff)], axis=0)

        return torch.as_tensor(real_embed / np.linalg.norm(real_embed), dtype=torch.float32)



if __name__ == '__main__':
    import matplotlib.pyplot as plt

    def plot_asa_sample(mix, anechoic, reverb,
                        cls_label, azim_label, elev_label, sh_label,
                        sed_label, doa_label, doa_label_2, doa_label_3,
                        env_label, detailed_env_label,
                        sr=16000, save_dir='./figures', index=0):
        """
        Draws and saves two figures:
        - wave/spectrogram/label summary
        - sed/doa/doa2 detailed views
        """

        os.makedirs(save_dir, exist_ok=True)
        n_select = cls_label.shape[0]
        T = sed_label.shape[1]

        # ------------------ Figure 1 ------------------ #
        fig1, axs1 = plt.subplots(4, 3, figsize=(15, 12))
        titles = ['Mix', 'Anechoic', 'Anechoic + Reverb']

        # Row 1: waveform
        for i, sig in enumerate([mix[0], anechoic[0], anechoic[0] + reverb[0]]):  # 1st channel
            librosa.display.waveshow(sig, sr=sr, ax=axs1[0, i])
            axs1[0, i].set_title(f'{titles[i]} waveform')
            axs1[0, i].set_xlabel('Time (s)')
            axs1[0, i].set_xlim(0, len(sig) / sr)
            axs1[0, i].set_ylim(-1.1, 1.1)
            axs1[0, i].set_ylabel('Amplitude')

        # Row 2: spectrogram
        for i, sig in enumerate([mix[0], anechoic[0], anechoic[0] + reverb[0]]):  # 1st channel
            spec = librosa.stft(sig, n_fft=1024, hop_length=512, win_length=1024)
            db = librosa.amplitude_to_db(abs(spec))
            img = librosa.display.specshow(db, sr=sr, x_axis='time', y_axis='linear', ax=axs1[1, i])
            axs1[1, i].set_title(f'{titles[i]} spectrogram')
            axs1[1, i].set_xlabel('Time (s)')
            axs1[1, i].set_ylabel('Frequency (Hz)')
            axs1[1, i].set_ylim(0, sr // 2)
            # fig1.colorbar(img, ax=axs1[1, i], format='%+2.0f dB')

        # Row 3: cls_label & azim_label & elev_label
        axs1[2, 0].imshow(cls_label.T, aspect='auto', origin='lower')
        axs1[2, 0].set_title('Class Label (one-hot)')
        axs1[2, 0].set_xlabel('Number of Sources')
        axs1[2, 0].set_xticks(np.arange(n_select))
        axs1[2, 0].set_ylabel('Class Index')
        axs1[2, 0].set_yticks(np.arange(cls_label.shape[1]))

        axs1[2, 1].imshow(azim_label.T, aspect='auto', origin='lower')
        axs1[2, 1].set_title('Azimuth PosEnc')
        axs1[2, 1].set_xlabel('Number of Sources')
        axs1[2, 1].set_xticks(np.arange(n_select))
        axs1[2, 1].set_ylabel('Dimension')
        axs1[2, 1].set_yticks(np.arange(0, azim_label.shape[1], 5))

        axs1[2, 2].imshow(elev_label.T, aspect='auto', origin='lower')
        axs1[2, 2].set_title('Elevation PosEnc')
        axs1[2, 2].set_xlabel('Number of Sources')
        axs1[2, 2].set_xticks(np.arange(n_select))
        axs1[2, 2].set_ylabel('Dimension')
        axs1[2, 2].set_yticks(np.arange(0, elev_label.shape[1], 5))

        # Row 4: sh_label
        axs1[3, 0].imshow(sh_label.T, aspect='auto', origin='lower')
        axs1[3, 0].set_title('SH Label')
        axs1[3, 0].set_xlabel('Number of Sources')
        axs1[3, 0].set_xticks(np.arange(n_select))
        axs1[3, 0].set_ylabel('Dimension')
        axs1[3, 0].set_yticks(np.arange(0, sh_label.shape[1], 10))

        for j in [1, 2]:
            axs1[3, j].axis('off')

        plt.tight_layout()
        fig1.savefig(os.path.join(save_dir, f'sample_{index}_overview.png'))
        plt.close(fig1)

        # ------------------ Figure 2 ------------------ #
        fig2, axs2 = plt.subplots(7, n_select, figsize=(4 * n_select, 3 * 7))
        doa_min = np.min(doa_label)
        doa_max = np.max(doa_label)
        doa_2_azim_min = np.min(doa_label_2[:, :, 0, :])
        doa_2_azim_max = np.max(doa_label_2[:, :, 0, :])
        doa_2_elev_min = np.min(doa_label_2[:, :, 1, :])
        doa_2_elev_max = np.max(doa_label_2[:, :, 1, :])
        doa_3_min = np.min(doa_label_3)
        doa_3_max = np.max(doa_label_3)

        for i in range(n_select):
            # SED: shape [T', C]
            axs2[0, i].imshow(sed_label[i].T, aspect='auto', origin='lower')
            axs2[0, i].set_title(f'SED #{i}')
            axs2[0, i].set_xlabel('Time frame')
            axs2[0, i].set_xticks(np.arange(0, T, 5))
            axs2[0, i].set_ylabel('Class Index')
            axs2[0, i].set_yticks(np.arange(sed_label.shape[2]))

            # DOA: shape [T', 3]
            axs2[1, i].imshow(doa_label[i].T, aspect='auto', origin='lower', vmin=doa_min, vmax=doa_max)
            axs2[1, i].set_title(f'DOA XYZ #{i}')
            axs2[1, i].set_xlabel('Time frame')
            axs2[1, i].set_xticks(np.arange(0, T, 5))
            axs2[1, i].set_ylabel('DOA (0:X, 1:Y, 2:Z)')
            axs2[1, i].set_yticks(np.arange(3))

            # DOA_2: shape [T', 2, d_model]
            doa_azim = doa_label_2[i, :, 0, :].T
            doa_elev = doa_label_2[i, :, 1, :].T

            axs2[2, i].imshow(doa_azim, aspect='auto', origin='lower', vmin=doa_2_azim_min, vmax=doa_2_azim_max)
            axs2[2, i].set_title(f'DOA Azim Enc #{i}')
            axs2[2, i].set_xlabel('Time frame')
            axs2[2, i].set_xticks(np.arange(0, T, 5))
            axs2[2, i].set_ylabel('Dimension')
            axs2[2, i].set_yticks(np.arange(0, doa_label_2.shape[-1], 5))

            axs2[3, i].imshow(doa_elev, aspect='auto', origin='lower', vmin=doa_2_elev_min, vmax=doa_2_elev_max)
            axs2[3, i].set_title(f'DOA Elev Enc #{i}')
            axs2[3, i].set_xlabel('Time frame')
            axs2[3, i].set_xticks(np.arange(0, T, 5))
            axs2[3, i].set_ylabel('Dimension')
            axs2[3, i].set_yticks(np.arange(0, doa_label_2.shape[-1], 5))

            # DOA_3: shape [T', 2 * (sh_order+1)^2]
            axs2[4, i].imshow(doa_label_3[i].T, aspect='auto', origin='lower', vmin=doa_3_min, vmax=doa_3_max)
            axs2[4, i].set_title(f'DOA SH Enc #{i}')
            axs2[4, i].set_xlabel('Time frame')
            axs2[4, i].set_xticks(np.arange(0, T, 5))
            axs2[4, i].set_ylabel('Dimension')
            axs2[4, i].set_yticks(np.arange(0, doa_label_3.shape[-1], 10))

            # Env: shape [T', 1]
            axs2[5, i].plot(env[i])
            axs2[5, i].set_title(f'Env Label #{i}')
            axs2[5, i].set_xlabel('Time frame')
            axs2[5, i].set_xticks(np.arange(0, T, 5))
            axs2[5, i].set_ylabel('Envelope')
            axs2[5, i].set_ylim(-0.1, 1.1)

            # Detailed Env: shape [T, 1]
            axs2[6, i].plot(detailed_env[i])
            axs2[6, i].set_title(f'Detailed Env Label #{i}')
            axs2[6, i].set_xlabel('Time frame')
            axs2[6, i].set_xticks(np.arange(0, T * 5 + 1, 5 * 5))
            axs2[6, i].set_ylabel('Envelope')
            axs2[6, i].set_ylim(-0.1, 1.1)

        plt.tight_layout()
        fig2.savefig(os.path.join(save_dir, f'sample_{index}_detailed.png'))
        plt.close(fig2)

    dataset = AuditorySceneAnalysisDataset(
        asa_dir='../ASA_dataset/ASA_50k_4s_overlap4s_nspk2-5/ASA', 
        dataset='new_fix_train',
        sample_rate=16000,
        audio_time_len=4.0,
        n_classes=13,
        d_model=36,
        alpha=18,
        sh_order=5,
        n_select=5, # set the value larger than 1 to plot
    )

    for i in range(3):
        data = dataset[i]

        mix, anechoic, reverb = data['mixture'], data['anechoic'], data['reverb'] # (M, N), (M, N), (M, N)
        num_spk = data['len']
        cls_label = data['cls_label']              # (n_select, C)
        xyz_label = data['xyz_label']              # (n_select, 3)
        direction_label = data['direction_label']  # (n_select, 2)
        azim_label = data['azim_label']            # (n_select, d_model)
        elev_label = data['elev_label']            # (n_select, d_model)
        sh_label = data['sh_label']                # (n_select, 2 * (sh_order+1)^2)
        sed_label = data['time_cls_label']         # (n_select, T', C)
        doa_label = data['time_coord_label']       # (n_select, T', 3)
        doa_label_2 = data['time_doa_label']       # (n_select, T', 2, d_model)
        doa_label_3 = data['time_sh_label']        # (n_select, T', 2 * (sh_order+1)^2)
        env = data['env_label']                    # (n_select, T', 1)
        detailed_env = data['detailed_env_label']  # (n_select, T, 1)
        paras = data['paras']

        print(f"\n== Sample {i} ==\nMixture: {mix.shape}, Anechoic: {anechoic.shape}, Reverb: {reverb.shape}")
        print(f"Num Speakers: {num_spk}")
        print(f"Class Label Shape: {cls_label.shape}")
        print(f"XYZ Label Shape: {xyz_label.shape}"); print(xyz_label)
        print(f"Direction Label Shape: {direction_label.shape}"); print(direction_label)
        print(f"Azimuth Cyclic Encoded Shape: {azim_label.shape}")
        print(f"Elevation Cyclic Encoded Shape: {elev_label.shape}")
        print(f"SH Label Shape: {sh_label.shape}")
        print(f"SED Label Shape: {sed_label.shape}")
        print(f"DOA (XYZ) Shape: {doa_label.shape}")
        print(f"DOA2 (AE encoded) Shape: {doa_label_2.shape}")
        print(f"DOA3 (SH encoded) Shape: {doa_label_3.shape}")
        print(f"Env Label Shape: {env.shape}")
        print(f"Detailed Env Label Shape: {detailed_env.shape}")

        plot_asa_sample(mix.detach().cpu().numpy(), anechoic.detach().cpu().numpy(), reverb.detach().cpu().numpy(),
                        cls_label.detach().cpu().numpy(), azim_label.detach().cpu().numpy(), 
                        elev_label.detach().cpu().numpy(), sh_label.detach().cpu().numpy(),
                        sed_label.detach().cpu().numpy(), doa_label.detach().cpu().numpy(), 
                        doa_label_2.detach().cpu().numpy(), doa_label_3.detach().cpu().numpy(),
                        env.detach().cpu().numpy(), detailed_env.detach().cpu().numpy(),
                        sr=dataset.sr, save_dir='./figures', index=i)
