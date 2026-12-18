import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.deepasa.tse_sed import TSE


class SlotSoftmaxAndPostMamba(nn.Module):
    def __init__(self, orig_splitter: nn.Module, post_mamba_block: nn.Module, n_obj: int = 2, use_noise: bool = True, emb_dim: int = 64):
        super().__init__()
        self.orig_splitter = orig_splitter
        self.n_obj = n_obj
        self.n_slots = n_obj + (1 if use_noise else 0)
        self.emb_dim = emb_dim

        in_ch = self.n_slots * emb_dim
        self.slot_mask_net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=emb_dim),
            nn.GroupNorm(emb_dim, in_ch),
            nn.PReLU(),
            nn.Conv2d(in_ch, in_ch, kernel_size=1)
        )
        # Symmetry breaking 미세 초기화 (Step 0 성능 100% 보존 + 첫 스텝부터 그래디언트 확보)
        nn.init.normal_(self.slot_mask_net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.slot_mask_net[-1].bias)
        self.mask_strength = nn.Parameter(torch.tensor(0.0))  # sigmoid(0.0) = 0.5

        self.post_split_mamba = copy.deepcopy(post_mamba_block)
        self.post_mamba_gate = nn.Parameter(torch.tensor(0.01))  # Step 0에서 1%만 반영하여 위상 충격 원천 차단

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B_dir, C, T, F_dim = feat.shape
        raw_split = self.orig_splitter(feat)

        mask_logits = self.slot_mask_net(raw_split).view(B_dir, self.n_slots, C, T, F_dim)
        slot_masks = F.softmax(mask_logits, dim=1)
        alpha = torch.sigmoid(self.mask_strength)
        comp_gain = (1.0 - alpha) + alpha * (self.n_slots * slot_masks)
        slots_3d = raw_split.view(B_dir, self.n_slots, C, T, F_dim) * comp_gain

        fg_slots = slots_3d[:, :self.n_obj].reshape(B_dir * self.n_obj, C, T, F_dim)
        refined_fg = self.post_split_mamba(fg_slots)

        # RMS 에너지 정렬: refined_fg의 스케일이 fg_slots를 압도하지 않도록 정규화
        fg_rms = fg_slots.detach().pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
        ref_rms = refined_fg.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-6
        refined_norm = refined_fg * (fg_rms / ref_rms)

        g = torch.tanh(self.post_mamba_gate)
        fg_slots = fg_slots + g * refined_norm
        fg_slots = fg_slots.view(B_dir, self.n_obj, C, T, F_dim)

        if self.n_slots > self.n_obj:
            out_slots = torch.cat([fg_slots, slots_3d[:, self.n_obj:]], dim=1)
        else:
            out_slots = fg_slots

        return out_slots.reshape(B_dir, self.n_slots * C, T, F_dim)


class SED2DTFConditioner(nn.Module):
    def __init__(self, n_cls: int = 13, emb_dim: int = 64, f_dim: int = 321):
        super().__init__()
        self.n_cls = n_cls
        in_dim = n_cls * 2 + 1

        self.tf_proj = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, f_dim)
        )
        nn.init.normal_(self.tf_proj[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.tf_proj[-1].bias)

        self.ch_proj = nn.Sequential(
            nn.Linear(n_cls, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim)
        )
        nn.init.normal_(self.ch_proj[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.ch_proj[-1].bias)

        self.time_gate_weight = nn.Parameter(torch.tensor(-4.0))  # sigmoid(-4.0) ≈ 0.018에서 부드럽게 출발

    def extract_sed_tensors(self, raw_sed_out, BJ: int, device: torch.device):
        if isinstance(raw_sed_out, torch.Tensor):
            tensors = [raw_sed_out]
        elif isinstance(raw_sed_out, dict):
            tensors = [v for v in raw_sed_out.values() if isinstance(v, torch.Tensor)]
        else:
            tensors = [v for v in raw_sed_out if isinstance(v, torch.Tensor)]

        act_l, sed_l, cls_l = None, None, None
        for t in tensors:
            t_d = t.detach()
            if t_d.shape[0] != BJ:
                continue
            if t_d.dim() == 3 and (t_d.shape[-1] == self.n_cls or t_d.shape[1] == self.n_cls):
                if t_d.shape[1] == self.n_cls and t_d.shape[-1] != self.n_cls:
                    t_d = t_d.permute(0, 2, 1).contiguous()
                sed_l = t_d
            elif (t_d.dim() == 2 and t_d.shape[-1] == self.n_cls) or (t_d.dim() == 3 and t_d.shape[1] == 1 and t_d.shape[-1] == self.n_cls):
                cls_l = t_d.reshape(BJ, 1, self.n_cls)
            elif (t_d.dim() == 2 and t_d.shape[-1] != self.n_cls) or (t_d.dim() == 3 and (t_d.shape[-1] == 1 or t_d.shape[1] == 1)):
                act_l = t_d.reshape(BJ, -1, 1)

        T_sub = sed_l.shape[1] if sed_l is not None else (act_l.shape[1] if act_l is not None else 40)
        if sed_l is None:
            sed_l = torch.zeros(BJ, T_sub, self.n_cls, device=device)
        if act_l is None:
            act_l = sed_l.max(dim=-1, keepdim=True)[0]
        if cls_l is None:
            cls_l = sed_l.mean(dim=1, keepdim=True)

        return act_l, sed_l, cls_l

    def forward(self, obj_feat: torch.Tensor, raw_sed_out) -> torch.Tensor:
        BJ, C, T_dim, F_dim = obj_feat.shape
        act_l, sed_l, cls_l = self.extract_sed_tensors(raw_sed_out, BJ, obj_feat.device)

        act_prob = torch.sigmoid(act_l)
        sed_prob = torch.sigmoid(sed_l)
        cls_prob = F.softmax(cls_l, dim=-1)
        cls_exp = cls_prob.expand(-1, sed_prob.shape[1], -1)

        cond_in = torch.cat([sed_prob, cls_exp, act_prob], dim=-1)
        tf_sub = self.tf_proj(cond_in).unsqueeze(1)
        tf_mask = F.interpolate(tf_sub, size=(T_dim, F_dim), mode="bilinear", align_corners=False)

        t_gate_sub = act_prob.permute(0, 2, 1)
        t_gate = F.interpolate(t_gate_sub, size=T_dim, mode="linear", align_corners=False).unsqueeze(-1)
        w_t = torch.sigmoid(self.time_gate_weight)
        soft_time_mask = (1.0 - w_t) + w_t * t_gate

        ch_mask = self.ch_proj(cls_prob.squeeze(1)).unsqueeze(-1).unsqueeze(-1)
        return obj_feat * soft_time_mask * (1.0 + torch.tanh(tf_mask)) * (1.0 + 0.5 * torch.tanh(ch_mask))


class TSE_V2(nn.Module):
    def __init__(self, **tse_kwargs):
        super().__init__()
        self.base = TSE(**tse_kwargs)
        self.n_obj = tse_kwargs.get("n_obj", 2)
        self.use_noise = tse_kwargs.get("use_noise_decoder", True)
        self.emb_dim = tse_kwargs.get("emb_dim", 64)
        self.n_cls = tse_kwargs.get("n_cls", 13)

        self.sed_conditioner = SED2DTFConditioner(n_cls=self.n_cls, emb_dim=self.emb_dim, f_dim=321)
        self._cached_sed = None
        self._is_upgraded = False

    def load_ufa2_and_upgrade(self, ckpt_path: str, device: torch.device):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        clean_sd = {}
        for k, v in sd.items():
            k_clean = k
            if k_clean.startswith("model."):
                k_clean = k_clean[len("model."):]
            if k_clean.startswith("base."):
                k_clean = k_clean[len("base."):]
            clean_sd[k_clean] = v

        if any("slot_mask_net" in k for k in clean_sd.keys()):
            self._apply_structural_upgrade()
            self.load_state_dict({k.replace("model.", ""): v for k, v in sd.items()}, strict=False)
        else:
            self.base.load_state_dict(clean_sd, strict=False)
            self._apply_structural_upgrade()
        self.to(device)

    def _apply_structural_upgrade(self):
        if self._is_upgraded:
            return
        self.base.object_splitter = SlotSoftmaxAndPostMamba(
            orig_splitter=self.base.object_splitter,
            post_mamba_block=self.base.blocks[5],
            n_obj=self.n_obj,
            use_noise=self.use_noise,
            emb_dim=self.emb_dim
        )

        def _audio_decoder_pre_hook(module, args):
            feat_in = args[0]
            if self._cached_sed is None:
                with torch.no_grad():
                    sed_in = feat_in.permute(0, 1, 3, 2).contiguous() if feat_in.shape[-1] == 321 else feat_in
                    self._cached_sed = self.base.onoff_decoder(sed_in)
            gated_in = self.sed_conditioner(feat_in, self._cached_sed)
            return (gated_in,)

        self.base.ane_conv.register_forward_pre_hook(_audio_decoder_pre_hook)
        self.base.rev_conv.register_forward_pre_hook(_audio_decoder_pre_hook)
        self._is_upgraded = True

    def configure_trainable_params(self, unfreeze_pre_fa: int = 1):
        for p in self.parameters():
            p.requires_grad = False

        if unfreeze_pre_fa > 0:
            for blk in self.base.blocks[-unfreeze_pre_fa:]:
                for p in blk.parameters():
                    p.requires_grad = True

        for mod in [
            self.base.object_splitter,
            self.base.onoff_decoder,
            self.base.ane_conv,
            self.base.rev_conv,
            self.sed_conditioner
        ]:
            for p in mod.parameters():
                p.requires_grad = True

        if hasattr(self.base, "noise_conv") and self.base.noise_conv is not None:
            for p in self.base.noise_conv.parameters():
                p.requires_grad = True

        for name, p in self.named_parameters():
            if p.numel() > 2_000_000:
                p.requires_grad = False

    def forward(self, batch):
        self._cached_sed = None
        out = self.base(batch)
        self._cached_sed = None
        return out
