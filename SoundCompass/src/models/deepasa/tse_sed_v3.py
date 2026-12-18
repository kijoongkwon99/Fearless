import torch.utils.checkpoint as cp
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.deepasa.tse_sed import TSE


class CrossSlotDiffBlock(nn.Module):
    def __init__(self, emb_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(emb_dim * 3, emb_dim * 2, kernel_size=1),
            nn.GroupNorm(8, emb_dim * 2),
            nn.GELU(),
            nn.Conv2d(emb_dim * 2, emb_dim * 2, kernel_size=3, padding=1, groups=emb_dim * 2),
            nn.GELU(),
            nn.Conv2d(emb_dim * 2, emb_dim, kernel_size=1)
        )
        self.slot_emb = nn.Parameter(torch.randn(1, 2, emb_dim, 1, 1) * 0.02)
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, fg_slots: torch.Tensor) -> torch.Tensor:
        x = fg_slots + self.slot_emb
        h0, h1 = x[:, 0], x[:, 1]
        in0 = torch.cat([h0, h0 - h1, h0 * h1], dim=1)
        in1 = torch.cat([h1, h1 - h0, h1 * h0], dim=1)
        B_dir = h0.shape[0]
        stacked_in = torch.cat([in0, in1], dim=0)
        delta = self.net(stacked_in)
        d0, d1 = delta[:B_dir], delta[B_dir:]
        return fg_slots + torch.stack([d0, d1], dim=1)


class PostSplitMambaRefiner(nn.Module):
    def __init__(self, orig_splitter: nn.Module, post_mamba_block: nn.Module, n_obj: int = 2, use_noise: bool = True, emb_dim: int = 64):
        super().__init__()
        self.orig_splitter = orig_splitter
        self.n_obj = n_obj
        self.n_slots = n_obj + (1 if use_noise else 0)
        self.emb_dim = emb_dim

        self.cross_slot_pre = CrossSlotDiffBlock(emb_dim=emb_dim)
        self.post_split_mamba = copy.deepcopy(post_mamba_block)
        self.mamba_norm = nn.GroupNorm(8, emb_dim)
        self.mamba_out_proj = nn.Conv2d(emb_dim, emb_dim, kernel_size=1)
        nn.init.normal_(self.mamba_out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.mamba_out_proj.bias)
        self.cross_slot_post = CrossSlotDiffBlock(emb_dim=emb_dim)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B_dir, C, T, F_dim = feat.shape
        raw_split = self.orig_splitter(feat).view(B_dir, self.n_slots, C, T, F_dim)

        fg = self.cross_slot_pre(raw_split[:, :self.n_obj])
        fg_flat = fg.reshape(B_dir * self.n_obj, C, T, F_dim)
        mamba_feat = cp.checkpoint(self.post_split_mamba, fg_flat, use_reentrant=False) if self.training else self.post_split_mamba(fg_flat)
        mamba_delta = self.mamba_out_proj(self.mamba_norm(mamba_feat)).view(B_dir, self.n_obj, C, T, F_dim)
        fg = self.cross_slot_post(fg + mamba_delta)

        if self.n_slots > self.n_obj:
            out = torch.cat([fg, raw_split[:, self.n_obj:]], dim=1)
        else:
            out = fg
        return out.reshape(B_dir, self.n_slots * C, T, F_dim)


class ExclusiveComplexMaskHead(nn.Module):
    def __init__(self, orig_conv: nn.Module, sed_ref_fn, emb_dim: int = 64, n_mics: int = 4, n_cls: int = 13, f_dim: int = 321):
        super().__init__()
        self.orig_conv = orig_conv
        self.sed_ref_fn = sed_ref_fn
        self.n_mics = n_mics
        self.n_cls = n_cls

        self.sed_tf_net = nn.Sequential(
            nn.Linear(n_cls * 2 + 1, 128),
            nn.GELU(),
            nn.Linear(128, f_dim * 2)
        )
        nn.init.normal_(self.sed_tf_net[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.sed_tf_net[-1].bias)

        in_ch = emb_dim * 3 + 4
        self.mask_estimator = nn.Sequential(
            nn.Conv2d(in_ch, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=2, dilation=2),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 2 + 2 * 2 * n_mics, kernel_size=1)
        )
        nn.init.normal_(self.mask_estimator[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.mask_estimator[-1].bias)

        self.time_gate_proj = nn.Sequential(
            nn.Linear(n_cls + 1, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )
        nn.init.zeros_(self.time_gate_proj[-1].weight)
        nn.init.constant_(self.time_gate_proj[-1].bias, 3.0)

    def forward(self, obj_feat_flat: torch.Tensor) -> torch.Tensor:
        BJ, C, T_dim, F_dim = obj_feat_flat.shape
        B_dir = BJ // 2

        base_spec = self.orig_conv(obj_feat_flat).view(B_dir, 2, 2, self.n_mics, T_dim, F_dim)
        sum_spec = base_spec[:, 0] + base_spec[:, 1]

        mag0 = (base_spec[:, 0].pow(2).sum(dim=(1, 2)) + 1e-8).sqrt()
        mag1 = (base_spec[:, 1].pow(2).sum(dim=(1, 2)) + 1e-8).sqrt()
        prior_logits = torch.stack([torch.log(mag0), torch.log(mag1)], dim=1)

        act_prob, sed_prob, cls_prob = self.sed_ref_fn(obj_feat_flat)
        cls_exp = cls_prob.expand(-1, sed_prob.shape[1], -1)
        sed_in = torch.cat([sed_prob, cls_exp, act_prob], dim=-1)
        sed_2d = self.sed_tf_net(sed_in).view(BJ, -1, F_dim, 2).permute(0, 3, 1, 2).contiguous()
        sed_2d = F.interpolate(sed_2d, size=(T_dim, F_dim), mode="bilinear", align_corners=False)
        sed_pair = sed_2d.view(B_dir, 4, T_dim, F_dim)

        feat_pair = obj_feat_flat.view(B_dir, 2, C, T_dim, F_dim)
        h0, h1 = feat_pair[:, 0], feat_pair[:, 1]
        joint_in = torch.cat([h0, h1, h0 - h1, sed_pair], dim=1)
        est_out = self.mask_estimator(joint_in)

        delta_logits = est_out[:, :2]
        complex_res = est_out[:, 2:].view(B_dir, 2, 2, self.n_mics, T_dim, F_dim)
        excl_masks = F.softmax(prior_logits + delta_logits, dim=1)

        tg_raw = torch.sigmoid(self.time_gate_proj(torch.cat([sed_prob, act_prob], dim=-1)))
        t_gate = F.interpolate(tg_raw.permute(0, 2, 1), size=T_dim, mode="linear", align_corners=False)
        t_gate = t_gate.view(B_dir, 2, 1, 1, T_dim, 1)

        m0 = excl_masks[:, 0].unsqueeze(1).unsqueeze(2)
        m1 = excl_masks[:, 1].unsqueeze(1).unsqueeze(2)
        out0 = m0 * sum_spec + complex_res[:, 0]
        out1 = m1 * sum_spec + complex_res[:, 1]
        out_spec = torch.stack([out0, out1], dim=1) * t_gate

        return out_spec.reshape(BJ, 2 * self.n_mics, T_dim, F_dim)


class TSE_V3(nn.Module):
    def __init__(self, **tse_kwargs):
        super().__init__()
        self.base = TSE(**tse_kwargs)
        self.n_obj = tse_kwargs.get("n_obj", 2)
        self.use_noise = tse_kwargs.get("use_noise_decoder", True)
        self.emb_dim = tse_kwargs.get("emb_dim", 64)
        self.n_mics = tse_kwargs.get("n_mics", 4)
        self.n_cls = tse_kwargs.get("n_cls", 13)
        self._cached_sed = None
        self._is_upgraded = False

    def _get_sed_probs(self, obj_feat_flat: torch.Tensor):
        BJ = obj_feat_flat.shape[0]
        device = obj_feat_flat.device
        if self._cached_sed is None:
            with torch.no_grad():
                was_tr = self.base.onoff_decoder.training
                self.base.onoff_decoder.eval()
                sed_in = obj_feat_flat.permute(0, 1, 3, 2).contiguous() if obj_feat_flat.shape[-1] == 321 else obj_feat_flat
                raw_sed = self.base.onoff_decoder(sed_in)
                self.base.onoff_decoder.train(was_tr)
            tensors = [raw_sed] if isinstance(raw_sed, torch.Tensor) else (
                [v for v in raw_sed.values() if isinstance(v, torch.Tensor)] if isinstance(raw_sed, dict)
                else [v for v in raw_sed if isinstance(v, torch.Tensor)]
            )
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
            T_sub = sed_l.shape[1] if sed_l is not None else 40
            if sed_l is None:
                sed_l = torch.zeros(BJ, T_sub, self.n_cls, device=device)
            if act_l is None:
                act_l = sed_l.max(dim=-1, keepdim=True)[0]
            if cls_l is None:
                cls_l = sed_l.mean(dim=1, keepdim=True)
            self._cached_sed = (torch.sigmoid(act_l), torch.sigmoid(sed_l), F.softmax(cls_l, dim=-1))
        return self._cached_sed

    def load_checkpoint_and_upgrade(self, ckpt_path: str, device: torch.device):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

        if any("mask_estimator" in k for k in sd.keys()):
            self._apply_v3_upgrade()
            self.load_state_dict({k.replace("module.", "").replace("model.", ""): v for k, v in sd.items()}, strict=False)
        else:
            clean_sd = {}
            for k, v in sd.items():
                k_c = k.replace("module.", "").replace("model.", "")
                if k_c.startswith("base."):
                    k_c = k_c[len("base."):]
                k_c = k_c.replace("object_splitter.orig_splitter.", "object_splitter.")
                if not any(skip in k_c for skip in ["slot_mask_net", "post_split_mamba", "sed_conditioner", "mask_strength", "post_mamba_gate"]):
                    clean_sd[k_c] = v
            self.base.load_state_dict(clean_sd, strict=False)
            self._apply_v3_upgrade()
        self.to(device)

    def _apply_v3_upgrade(self):
        if self._is_upgraded:
            return
        self.base.object_splitter = PostSplitMambaRefiner(
            orig_splitter=self.base.object_splitter,
            post_mamba_block=self.base.blocks[5],
            n_obj=self.n_obj,
            use_noise=self.use_noise,
            emb_dim=self.emb_dim
        )
        self.base.ane_conv = ExclusiveComplexMaskHead(
            orig_conv=self.base.ane_conv,
            sed_ref_fn=self._get_sed_probs,
            emb_dim=self.emb_dim,
            n_mics=self.n_mics,
            n_cls=self.n_cls,
            f_dim=321
        )
        self.base.rev_conv = ExclusiveComplexMaskHead(
            orig_conv=self.base.rev_conv,
            sed_ref_fn=self._get_sed_probs,
            emb_dim=self.emb_dim,
            n_mics=self.n_mics,
            n_cls=self.n_cls,
            f_dim=321
        )
        self._is_upgraded = True

    def configure_trainable_params(self, unfreeze_pre_fa: int = 2):
        for p in self.parameters():
            p.requires_grad = False

        if unfreeze_pre_fa > 0:
            for blk in self.base.blocks[-unfreeze_pre_fa:]:
                for p in blk.parameters():
                    p.requires_grad = True

        for mod in [self.base.object_splitter, self.base.onoff_decoder, self.base.ane_conv, self.base.rev_conv]:
            for p in mod.parameters():
                p.requires_grad = True

        if hasattr(self.base, "noise_conv") and self.base.noise_conv is not None:
            for p in self.base.noise_conv.parameters():
                p.requires_grad = True

        unused_keywords = ["asp_fc_legacy", "doa_decoder"]
        for name, p in self.named_parameters():
            if p.numel() > 1_500_000 or any(uk in name for uk in unused_keywords):
                p.requires_grad = False

    def forward(self, batch):
        self._cached_sed = None
        out = self.base(batch)
        self._cached_sed = None
        return out
