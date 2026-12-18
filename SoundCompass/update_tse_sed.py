with open("src/models/deepasa/tse_sed.py.bak", "r") as f:
    code = f.read()

# 1. Mamba2Simple 호환성 래퍼 적용
old_mamba_import = "from mamba_ssm.modules.mamba2_simple import Mamba2Simple"
new_mamba_import = """from mamba_ssm.modules.mamba2_simple import Mamba2Simple as _Mamba2Simple
class Mamba2Simple(_Mamba2Simple):
    def forward(self, u, seq_idx=None, inference_params=None, **kwargs):
        return super().forward(u, seq_idx=seq_idx)"""
code = code.replace(old_mamba_import, new_mamba_import)

# 2. __init__ 인자에 n_obj=2, use_noise_decoder=True 추가 및 Object Splitter 장착
old_init_sig = """        dropout=0.1,
        eps=1.0e-5
    ):"""
new_init_sig = """        dropout=0.1,
        eps=1.0e-5,
        n_obj=2,
        use_noise_decoder=True
    ):"""
code = code.replace(old_init_sig, new_init_sig)

old_sep_init = """        # separation
        if audio_mode == 'sum':
            self.down_conv = nn.Conv2d(emb_dim, 2*n_mics, ks, padding=padding)
        elif audio_mode == 'ane_rev':
            self.ane_conv = nn.Conv2d(emb_dim, 2*n_mics, ks, padding=padding)
            self.rev_conv = nn.Conv2d(emb_dim, 2*n_mics, ks, padding=padding)

        # sound event detection
        self.onoff_decoder = ClassNet(input_channels=emb_dim, n_cnn_filters=emb_dim,
                                      pool_size_t=[[2,5],[2,1],[2,1],[2,1],[2,1],[2,1],[1,1]], pool_time=True,
                                      rnn_size=128, n_rnn=2, fc_size=128, dropout_perc=dropout)"""

new_sep_init = """        # [1. Adding Object Splitter] D -> (J+1)D (DeepASA Sec 2.3)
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
                                      rnn_size=128, n_rnn=2, fc_size=128, dropout_perc=dropout, n_cls=n_cls)"""

assert old_sep_init in code, "old_sep_init not found"
code = code.replace(old_sep_init, new_sep_init)

# 3. forward 함수를 Object Splitter 기반 다중 객체(J+1) 처리 구조로 교체
old_forward_tail = """        # Feature Extraction
        for ii in range(self.n_layers):
            feature = self.blocks[ii](feature)

        # Decoding"""

idx_tail = code.find(old_forward_tail)
idx_end_forward = code.find("class Attention(nn.Module):")
assert idx_tail != -1 and idx_end_forward != -1, "forward tail markers not found"

new_forward_tail = """        # [0. Former Module: Feature Extraction]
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


"""

code = code[:idx_tail] + new_forward_tail + code[idx_end_forward:]
with open("src/models/deepasa/tse_sed.py", "w") as f:
    f.write(code)
print("[2/2] Successfully updated TSE with Object Splitter in src/models/deepasa/tse_sed.py!")
