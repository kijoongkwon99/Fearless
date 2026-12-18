import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from src.models.deepasa.tse_sed_splitnet import TSE_SplitNet
from src.models.deepasa.tse_sed_v3 import ExclusiveComplexMaskHead


class CheckpointedExclusiveComplexMaskHead(ExclusiveComplexMaskHead):
    """Exact ExclusiveComplexMaskHead with gradient checkpointing on mask_estimator for safe 20GB VRAM usage."""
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
        if self.training and torch.is_grad_enabled():
            est_out = cp.checkpoint(self.mask_estimator, joint_in, use_reentrant=False)
        else:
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


class TSE_SplitNet_Exp6(TSE_SplitNet):
    """
    EXP 6: Keeps the exact 6-block SplitNet Core from EXP 5 untouched,
    upgrades ane_conv/rev_conv to SED-Gated ExclusiveComplexMaskHead,
    and supports 2-Phase low-LR unlock of Audio Encoder (up_conv) & Fusion (doa_bandsplit_embedding).
    """
    def __init__(self, split_idx: int = 3, **tse_kwargs):
        super().__init__(split_idx=split_idx, **tse_kwargs)
        self.n_mics = tse_kwargs.get("n_mics", 4)
        self.n_cls = tse_kwargs.get("n_cls", 13)
        self._cached_sed = None
        self._exp6_upgraded = False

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

    def load_exp5_and_upgrade(self, init_ufa0_ckpt: str, exp5_ckpt: str, map_location="cpu"):
        # 1. Build exact 6-block SplitNet structure & load EXP 5 best weights
        self.load_and_upgrade(init_ufa0_ckpt, map_location=map_location)
        ck5 = torch.load(exp5_ckpt, map_location=map_location, weights_only=False)
        sd5 = ck5["state_dict"] if "state_dict" in ck5 else ck5
        self.load_state_dict(sd5, strict=True)
        print(f"[EXP 6 WARM-START] Loaded EXP 5 best.ckpt strictly (val_ov={ck5.get('val_ov', 'N/A')}) from {exp5_ckpt}", flush=True)

        # 2. Wrap trained ane_conv & rev_conv with SED-Gated ExclusiveComplexMaskHead
        if not self._exp6_upgraded:
            self.base.ane_conv = CheckpointedExclusiveComplexMaskHead(
                orig_conv=self.base.ane_conv,
                sed_ref_fn=self._get_sed_probs,
                emb_dim=self.emb_dim,
                n_mics=self.n_mics,
                n_cls=self.n_cls,
                f_dim=321,
            )
            self.base.rev_conv = CheckpointedExclusiveComplexMaskHead(
                orig_conv=self.base.rev_conv,
                sed_ref_fn=self._get_sed_probs,
                emb_dim=self.emb_dim,
                n_mics=self.n_mics,
                n_cls=self.n_cls,
                f_dim=321,
            )
            self._exp6_upgraded = True

    def configure_trainable_params(self, enable_phase2_enc: bool = True):
        super().configure_trainable_params()
        # Register up_conv & doa_bandsplit_embedding as trainable for DDP bucket compatibility;
        # Phase 1 keeps them strictly frozen via lr=0 & grad-clear before opt.step().
        if enable_phase2_enc:
            for mod_name in ["up_conv", "doa_bandsplit_embedding"]:
                mod = getattr(self.base, mod_name, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = True

    def get_exp6_param_groups(self, lr_head: float = 2.5e-4, lr_core: float = 1.0e-4,
                              lr_pre: float = 3.0e-5, lr_enc: float = 1.5e-5, weight_decay: float = 1e-4):
        pipe = self.base.object_splitter
        pre_ids = set(id(p) for i in range(self.split_idx) for p in pipe.blocks[i].parameters())
        enc_ids = set()
        for mod_name in ["up_conv", "doa_bandsplit_embedding"]:
            mod = getattr(self.base, mod_name, None)
            if mod is not None:
                enc_ids.update(id(p) for p in mod.parameters())
        head_ids = set()
        for mod in [self.base.ane_conv, self.base.rev_conv]:
            for n, p in mod.named_parameters():
                if not n.startswith("orig_conv."):
                    head_ids.add(id(p))

        enc_params, pre_params, core_params, head_params = [], [], [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in enc_ids:
                enc_params.append(p)
            elif pid in pre_ids:
                pre_params.append(p)
            elif pid in head_ids:
                head_params.append(p)
            else:
                core_params.append(p)

        return [
            {"name": "enc",  "params": enc_params,  "lr": lr_enc,  "weight_decay": weight_decay},
            {"name": "pre",  "params": pre_params,  "lr": lr_pre,  "weight_decay": weight_decay},
            {"name": "core", "params": core_params, "lr": lr_core, "weight_decay": weight_decay},
            {"name": "head", "params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]

    def forward(self, batch):
        self._cached_sed = None
        return self.base(batch)
