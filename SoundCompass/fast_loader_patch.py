with open("src/datamodules/dataset/tse/tse.py", "r") as f:
    code = f.read()

old_loop = """            if angle_azim < 1e3:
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
            selected_detailed_env[i] = selected_detailed_env[i] / (torch.max(selected_detailed_env[i]) + 1e-12)"""

new_loop = """            if angle_azim < 1e3 and angle_elev < 1e3:
                selected_sh[i] = self._get_spherical_harmonics_vector(angle_azim, angle_elev, N=self.sh_order)

            selected_sed[i] = torch.as_tensor(sed_label[s_idx], dtype=torch.float32)
            selected_doa[i] = torch.as_tensor(doa_label[s_idx], dtype=torch.float32)"""

if old_loop in code:
    code = code.replace(old_loop, new_loop)
    with open("src/datamodules/dataset/tse/tse.py", "w") as f:
        f.write(code)
    print("Successfully optimized dataset loader!")
else:
    print("Dataset loader is already optimized!")
