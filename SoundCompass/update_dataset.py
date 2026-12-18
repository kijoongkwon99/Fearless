# 1. AudioDataset2_with_overlap.py 업데이트 (2~5개 Base + 0~base_num개 Overlap -> 총 2~10개)
target_path = "../ASA_dataset/AudioDataset2_with_overlap.py"
with open(target_path, "r") as f:
    code = f.read()

start_marker = "    def __getitem__(self, idx):"
end_marker = "        # Room prameters"

assert start_marker in code and end_marker in code, "Markers not found!"

prefix = code.split(start_marker)[0]
suffix = end_marker + code.split(end_marker)[1]

new_getitem_body = """    def __getitem__(self, idx):
        # 1. Base 음원 개수 샘플링 (2 ~ 5개)
        values = [2, 3, 4, 5]
        weights = [2/14, 3/14, 4/14, 5/14]
        base_num = random.choices(values, weights)[0]

        # 2. DoA가 겹치는 추가 음원 개수 및 대상 Base 인덱스 랜덤 선택 (0 ~ base_num개 -> 총 2 ~ 10개)
        overlap_num = random.randint(0, base_num)
        overlap_parents = random.sample(range(base_num), overlap_num)
        source_num = base_num + overlap_num

        raw_signals = np.zeros((self.params['sec']*self.params['fs'], source_num))
        raw_class = np.zeros(source_num)
        parent_map = [None] * source_num

        # Base 음원 로드
        for i in range(base_num):
            raw_signals[:, i], raw_class[i] = load_audio(self.params)

        # Overlapping 음원 로드 (부모 음원과 다른 클래스 + 활성 구간 AAD 5프레임 이상 중첩)
        for idx_ov, p_idx in enumerate(overlap_parents):
            cur_idx = base_num + idx_ov
            parent_map[cur_idx] = p_idx
            act_parent = AAD(raw_signals[:, p_idx])
            for _ in range(50):
                sig, cls_num = load_audio(self.params, exclude_classes=[int(raw_class[p_idx])])
                if np.sum(act_parent * AAD(sig)) >= 5:
                    break
            raw_signals[:, cur_idx], raw_class[cur_idx] = sig, cls_num

        # Set RT60
        rt60 = self.params['room_rt60_min'] + np.random.rand() * (self.params['room_rt60_max'] - self.params['room_rt60_min'])
        # Set SNR
        SNR = self.params['SNR_min'] + np.random.rand() * (self.params['SNR_max'] - self.params['SNR_min'])
        # Set room geometry
        width = self.params['room_width_min'] + np.random.rand() * (self.params['room_width_max'] - self.params['room_width_min'])
        length = self.params['room_length_min'] + np.random.rand() * (self.params['room_length_max'] - self.params['room_length_min'])
        height = self.params['room_height_min'] + np.random.rand() * (self.params['room_height_max'] - self.params['room_height_min'])
        room_sz = np.array([width, length, height])

        # Set microphone array location
        axx = width / 2
        ayy = length / 2
        azz = height / 2
        array_center_location = np.array([axx, ayy, azz])
        mic_pos = array_center_location + np.array([sph2cart([45, 35, 0.042]), sph2cart([-45, -35, 0.042]), sph2cart([135, -35, 0.042]), sph2cart([-135, 35, 0.042])])
        orV_rcv = np.array([sph2cart([45, 35, 1]), sph2cart([-45, -35, 1]), sph2cart([135, -35, 1]), sph2cart([-135, 35, 1])])

        # noise signal
        noise_signal = self.noiseDataset.get_random_noise(mic_pos)

        # Trajectory points
        src_pos_min = np.array([0, 0, 0]) + np.array([self.params['room_offset_inside'], self.params['room_offset_inside'], self.params['room_offset_inside']])
        src_pos_max = room_sz - np.array([self.params['room_offset_inside'], self.params['room_offset_inside'], self.params['room_offset_inside']])
        timestamps = np.arange(self.nb_points) * self.params['sec'] / self.nb_points

        raw_traj_pts = np.zeros((self.nb_points, 3, source_num))
        SEL_pts = np.zeros((self.nb_points, 3, source_num))
        SED_pts = np.zeros((self.nb_points, source_num))

        for source_idx in range(source_num):
            p_idx = parent_map[source_idx]
            if p_idx is not None:
                raw_traj_pts[:, :, source_idx] = raw_traj_pts[:, :, p_idx].copy()
            else:
                src_pos_ini = src_pos_min + np.random.random(3) * (src_pos_max - src_pos_min)
                if self.params['source_fix_or_move'] == 'move':
                    src_pos_end = src_pos_min + np.random.random(3) * (src_pos_max - src_pos_min)
                    Amax = np.min(np.stack((src_pos_ini - src_pos_min, src_pos_max - src_pos_ini, src_pos_end - src_pos_min, src_pos_max - src_pos_end)), axis=0)
                    A = np.random.random(3) * np.minimum(Amax, 1)
                    w = 2 * np.pi / self.nb_points * np.random.random(3) * 2
                    raw_traj_pts[:, :, source_idx] = np.array([np.linspace(i, j, self.nb_points) for i, j in zip(src_pos_ini, src_pos_end)]).transpose()
                    raw_traj_pts[:, :, source_idx] += A * np.sin(w * np.arange(self.nb_points)[:, np.newaxis])
                    if np.random.random(1) < 0.25:
                        raw_traj_pts[:, :, source_idx] = np.ones((self.nb_points, 1)) * src_pos_ini
                else:
                    raw_traj_pts[:, :, source_idx] = np.ones((self.nb_points, 1)) * src_pos_ini

        # 3. 음원 순서 랜덤 셔플
        perm = np.random.permutation(source_num)
        source_signals = raw_signals[:, perm]
        source_class = raw_class[perm]
        traj_pts = raw_traj_pts[:, :, perm]

        for source_idx in range(source_num):
            SEL_pts[:, :, source_idx] = np.rad2deg(cart2sph(traj_pts[:, :, source_idx] - array_center_location)[:, 0:3])

"""

with open(target_path, "w") as f:
    f.write(prefix + new_getitem_body + suffix)
print("1. Successfully updated AudioDataset2_with_overlap.py!")

# 2. src/datamodules/dataset/tse/tse.py 업데이트 (최대 음원 10개 지원)
loader_path = "src/datamodules/dataset/tse/tse.py"
with open(loader_path, "r") as f:
    l_code = f.read()

l_code = l_code.replace("num_speakers: int = 5,", "num_speakers: int = 10,")
if "self.num_speakers = num_speakers" not in l_code:
    l_code = l_code.replace("self.sr = sample_rate", "self.sr = sample_rate\n        self.num_speakers = num_speakers")
l_code = l_code.replace("min(len(wav_files), 5)", "min(len(wav_files), self.num_speakers)")
l_code = l_code.replace("while len(reverb_wavs) < 5:", "while len(reverb_wavs) < self.num_speakers:")
l_code = l_code.replace("(5 - len(wav_files))", "(self.num_speakers - len(wav_files))")

with open(loader_path, "w") as f:
    f.write(l_code)
print("2. Successfully updated src/datamodules/dataset/tse/tse.py for up to 10 sources!")
