with open("src/models/deepasa/tse.py.bak", "r") as f:
    code = f.read()

lora_def = """
class LoRALinear(nn.Module):
    def __init__(self, orig_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.weight = orig_linear.weight
        self.bias = orig_linear.bias
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.randn(r, self.in_features) * (1.0 / r**0.5))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))

    def forward(self, x):
        base_out = F.linear(x, self.weight, self.bias)
        lora_out = (x @ self.lora_A.T @ self.lora_B.T) * self.scale
        return base_out + lora_out
"""

code = code.replace("class TSE(nn.Module):", lora_def + "\nclass TSE(nn.Module):")

init_target = """        elif audio_mode == 'ane_rev':
            self.ane_conv = nn.Conv2d(emb_dim, 2*n_mics, ks, padding=padding)
            self.rev_conv = nn.Conv2d(emb_dim, 2*n_mics, ks, padding=padding)"""

init_replacement = init_target + """

        # (1) 각 FA 블록(DeFTANblock) 진입 전 클래스 조건(13차원)을 주입하는 Class-FiLM
        self.block_cls_films = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_cls, emb_dim),
                nn.SiLU(),
                nn.Linear(emb_dim, emb_dim * 2)
            ) for _ in range(n_layers)
        ])
        for film in self.block_cls_films:
            nn.init.zeros_(film[-1].weight)
            nn.init.zeros_(film[-1].bias)

        # (3) Decoder 직전 클래스 조건부 비선형 T-F 마스킹 게이트
        self.dec_cls_proj = nn.Linear(n_cls, emb_dim)
        self.dec_gate_conv = nn.Sequential(
            nn.Conv2d(emb_dim, emb_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(emb_dim, emb_dim, kernel_size=1)
        )
        nn.init.zeros_(self.dec_gate_conv[-1].weight)
        nn.init.zeros_(self.dec_gate_conv[-1].bias)

        # (2) FA 블록 내부 F-블록(intra_att) 및 T-블록(inter_att)에 LoRA 장착
        for blk in self.blocks:
            for att_wrapper in [blk.intra_att, blk.inter_att]:
                att = att_wrapper.fn
                att.to_q = LoRALinear(att.to_q, r=8, alpha=16.0)
                att.to_k = LoRALinear(att.to_k, r=8, alpha=16.0)
                att.to_v = LoRALinear(att.to_v, r=8, alpha=16.0)
                if isinstance(att.to_out, nn.Sequential):
                    att.to_out[0] = LoRALinear(att.to_out[0], r=8, alpha=16.0)
"""

assert init_target in code, "init_target not found"
code = code.replace(init_target, init_replacement)

forward_target = """        if S == 1: # consider only single-target now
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

        # Feature Extraction
        for ii in range(self.n_layers):
            feature = self.blocks[ii](feature)"""

forward_replacement = """        if S == 1: # consider only single-target now
            cls_vec = input['cls_label'].squeeze(1) # [B, 13]
            feature = feature * self.doa_bandsplit_embedding(_spec, input['sh_label'].squeeze(1)) # [B, C, T, F]
        elif S > 1: # for check the metrics for all sources in each mixture
            B, C, T, F = feature.shape
            _C = _spec.shape[1]
            mask = (input['cls_label'].sum(dim=-1) > 0.0)  # [B, S]  (True = valid source)

            feature = feature.unsqueeze(1).expand(B, S, C, T, F)[mask]
            feature = feature.reshape(-1, C, T, F)

            _spec = _spec.unsqueeze(1).expand(B, S, _C, T, F)[mask]
            _spec = _spec.reshape(-1, _C, T, F)

            clue_vec = input['sh_label'][mask] # [B, S, 2*(N+1)^2]
            clue_vec = clue_vec.reshape(-1, clue_vec.shape[-1]) # [BS, 2*(N+1)^2]
            cls_vec = input['cls_label'][mask].reshape(-1, self.n_cls) # [BS, 13]

            feature = feature * self.doa_bandsplit_embedding(_spec, clue_vec) # [BS, C, T, F]

            B_org = B
            B = feature.shape[0]

        # Feature Extraction: (1) Class-FiLM 주입 + (2) F/T-블록 LoRA 분리
        for ii in range(self.n_layers):
            gamma, beta = self.block_cls_films[ii](cls_vec).chunk(2, dim=-1)
            feature = feature * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
            feature = self.blocks[ii](feature)

        # (3) Decoder 직전 비선형 T-F 마스킹
        cls_emb = self.dec_cls_proj(cls_vec)[:, :, None, None]
        dec_mask = torch.tanh(self.dec_gate_conv(feature + cls_emb))
        feature = feature * (1.0 + dec_mask)"""

assert forward_target in code, "forward_target not found"
code = code.replace(forward_target, forward_replacement)

with open("src/models/deepasa/tse.py", "w") as f:
    f.write(code)
print("Successfully patched src/models/deepasa/tse.py!")
