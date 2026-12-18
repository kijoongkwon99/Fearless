import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from src.models.deepasa.tse_sed import TSE


class LightCrossSlotInteractor(nn.Module):
    """Lightweight cross-slot residual exchange (~17K params), zero-initialized for Step-0 compatibility."""
    def __init__(self, emb_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.slot_emb = nn.Parameter(torch.randn(1, 2, emb_dim, 1, 1) * 0.01)
        self.net = nn.Sequential(
            nn.Conv2d(emb_dim * 3, hidden_dim, kernel_size=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, emb_dim, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, fg_slots: torch.Tensor) -> torch.Tensor:
        # fg_slots: [B_dir, 2, D, T, F]
        x = fg_slots + self.slot_emb
        h0, h1 = x[:, 0], x[:, 1]
        B_dir = h0.shape[0]
        in0 = torch.cat([h0, h0 - h1, h0 * h1], dim=1)
        in1 = torch.cat([h1, h1 - h0, h1 * h0], dim=1)
        delta = self.net(torch.cat([in0, in1], dim=0))
        d0, d1 = delta[:B_dir], delta[B_dir:]
        return fg_slots + torch.stack([d0, d1], dim=1)


class MidBlockPreSplitter(nn.Module):
    """
    Inserted at inflection point k* (default k*=3: after B3, before B4).
    Produces 2 mutually exclusive soft-masked residual streams compatible with pretrained B4 at Step 0.
    """
    def __init__(self, emb_dim: int = 64, n_obj: int = 2, init_gamma: float = 0.05):
        super().__init__()
        self.emb_dim = emb_dim
        self.n_obj = n_obj
        self.ctx = nn.Sequential(
            nn.Conv2d(emb_dim, emb_dim, kernel_size=3, padding=1, groups=emb_dim),
            nn.GroupNorm(8, emb_dim),
            nn.SiLU(),
        )
        self.mask_head = nn.Conv2d(emb_dim, emb_dim * n_obj, kernel_size=1)
        self.slot_projs = nn.ModuleList([nn.Conv2d(emb_dim, emb_dim, kernel_size=1) for _ in range(n_obj)])
        # Orthogonal asymmetric initialization to break slot symmetry cleanly
        with torch.no_grad():
            for j, conv in enumerate(self.slot_projs):
                w = torch.empty(emb_dim, emb_dim)
                nn.init.orthogonal_(w, gain=0.5 if j == 0 else -0.5)
                conv.weight.copy_(w.view(emb_dim, emb_dim, 1, 1))
                nn.init.zeros_(conv.bias)
            nn.init.normal_(self.mask_head.weight, mean=0.0, std=1e-2)
            nn.init.zeros_(self.mask_head.bias)

        self.gamma = nn.Parameter(torch.full((1, n_obj, 1, 1, 1), init_gamma))
        self.pre_interactor = LightCrossSlotInteractor(emb_dim=emb_dim, hidden_dim=emb_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B_dir, D, T, F] -> returns [B_dir, J=2, D, T, F]
        B_dir, D, T, F_dim = h.shape
        u = self.ctx(h)
        logits = self.mask_head(u).view(B_dir, self.n_obj, D, T, F_dim)
        masks = torch.softmax(logits, dim=1)  # M^(0) + M^(1) = 1 (exclusive)
        streams = []
        for j in range(self.n_obj):
            masked = h * masks[:, j]
            streams.append(h + self.gamma[:, j] * self.slot_projs[j](masked))
        z = torch.stack(streams, dim=1)  # [B_dir, 2, D, T, F]
        return self.pre_interactor(z)


class SplitNetBackbonePipeline(nn.Module):
    """
    Executes the fixed 6 FA blocks with MidBlockPreSplitter at split_idx (k*=3),
    interleaved Cross-Slot Interactors after each post-split FA block,
    and preserves the original Terminal Object Splitter at the very end of B6.
    """
    def __init__(self, orig_blocks: nn.ModuleList, orig_splitter: nn.Module, split_idx: int = 3,
                 emb_dim: int = 64, n_obj: int = 2, use_noise: bool = True):
        super().__init__()
        self.blocks = orig_blocks
        self.orig_splitter = orig_splitter
        self.split_idx = split_idx
        self.n_layers = len(orig_blocks)
        self.n_obj = n_obj
        self.use_noise = use_noise
        self.n_slots = n_obj + (1 if use_noise else 0)
        self.emb_dim = emb_dim

        self.mid_splitter = MidBlockPreSplitter(emb_dim=emb_dim, n_obj=n_obj, init_gamma=0.01)
        self.interactors = nn.ModuleList([
            LightCrossSlotInteractor(emb_dim=emb_dim, hidden_dim=emb_dim)
            for _ in range(self.n_layers - split_idx)
        ])
        self.term_interactor = LightCrossSlotInteractor(emb_dim=emb_dim, hidden_dim=emb_dim)

    def _run_ckpt(self, mod, x):
        if self.training and torch.is_grad_enabled():
            return cp.checkpoint(mod, x, use_reentrant=False)
        return mod(x)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [B_dir, D, T, F] from frozen Audio Encoder + Fusion Module
        if self.training and torch.is_grad_enabled() and not feat.requires_grad:
            feat = feat.detach().requires_grad_(True)

        B_dir, D, T, F_dim = feat.shape

        # Stage 1: Shared Spatial Pre-Backbone (B1 .. B_{k*})
        h = feat
        for ii in range(self.split_idx):
            h = self._run_ckpt(self.blocks[ii], h)

        # Stage 2: Mid-Block Latent Pre-Splitter at k*
        z = self._run_ckpt(self.mid_splitter, h)  # [B_dir, J=2, D, T, F]

        # Stage 3: Interleaved Stream-Wise FA Refinement (Existing B_{k*+1} .. B_6)
        for offset, ii in enumerate(range(self.split_idx, self.n_layers)):
            z_flat = z.reshape(B_dir * self.n_obj, D, T, F_dim)
            z_flat = self._run_ckpt(self.blocks[ii], z_flat)
            z = z_flat.view(B_dir, self.n_obj, D, T, F_dim)
            z = self._run_ckpt(self.interactors[offset], z)

        # Stage 4: Terminal Object Splitter (maintained at the end of B6)
        # Apply original splitter to each refined stream so Step 0 matches INIT_CKPT_UFA0 exactly
        z_flat = z.reshape(B_dir * self.n_obj, D, T, F_dim)
        term_raw = self.orig_splitter(z_flat).view(B_dir, self.n_obj, self.n_slots, D, T, F_dim)
        fg = torch.stack([term_raw[:, j, j] for j in range(self.n_obj)], dim=1)  # [B_dir, J, D, T, F]
        fg = self._run_ckpt(self.term_interactor, fg)

        if self.use_noise:
            noise = term_raw[:, :, self.n_obj].mean(dim=1, keepdim=True)  # [B_dir, 1, D, T, F]
            out = torch.cat([fg, noise], dim=1)
        else:
            out = fg
        return out.reshape(B_dir, self.n_slots * D, T, F_dim)


class TSE_SplitNet(nn.Module):
    def __init__(self, split_idx: int = 3, **tse_kwargs):
        super().__init__()
        self.split_idx = split_idx
        self.emb_dim = tse_kwargs.get("emb_dim", 64)
        self.n_obj = tse_kwargs.get("n_obj", 2)
        self.use_noise = tse_kwargs.get("use_noise_decoder", True)
        self.base = TSE(**tse_kwargs)
        self._is_upgraded = False

    def load_and_upgrade(self, ckpt_path: str, map_location="cpu"):
        ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        raw_sd = ck["state_dict"] if "state_dict" in ck else ck
        model_sd = self.base.state_dict()
        clean_sd = {}
        for k, v in raw_sd.items():
            cands = [k, k.replace("model.", "", 1), k.replace("audionet.", "", 1), k.replace("module.", "", 1)]
            if "." in k:
                cands.append(k.split(".", 1)[1])
            for c in cands:
                if c in model_sd and model_sd[c].shape == v.shape:
                    clean_sd[c] = v
                    break
        missing, unexpected = self.base.load_state_dict(clean_sd, strict=False)
        print(f"[CKPT LOAD] Matched {len(clean_sd)}/{len(model_sd)} keys (missing={len(missing)}) from {ckpt_path}", flush=True)
        assert len(clean_sd) > 1000, f"Checkpoint load failed! Only {len(clean_sd)} keys matched."
        if not self._is_upgraded:
            orig_blocks = self.base.blocks
            orig_splitter = self.base.object_splitter
            # Move blocks cleanly into pipeline so every parameter is registered once
            self.base.blocks = nn.ModuleList()
            self.base.n_layers = 0
            self.base.object_splitter = SplitNetBackbonePipeline(
                orig_blocks=orig_blocks,
                orig_splitter=orig_splitter,
                split_idx=self.split_idx,
                emb_dim=self.emb_dim,
                n_obj=self.n_obj,
                use_noise=self.use_noise,
            )
            self._is_upgraded = True
        return missing, unexpected

    def configure_trainable_params(self):
        for p in self.parameters():
            p.requires_grad = False
        # Unfreeze SplitNet pipeline (6 FA blocks + mid_splitter + interactors + orig_splitter) & Multi-Decoders
        for mod_name in ["object_splitter", "ane_conv", "rev_conv", "noise_conv", "onoff_decoder"]:
            mod = getattr(self.base, mod_name, None)
            if mod is not None:
                for n, p in mod.named_parameters():
                    if "atst" not in n and "asp_fc_legacy" not in n and "doa_decoder" not in n and p.numel() <= 1_500_000:
                        p.requires_grad = True

    def get_param_groups(self, lr_main: float = 2e-4, lr_pre_ratio: float = 0.3, weight_decay: float = 1e-4):
        pipe = self.base.object_splitter
        pre_ids = set(id(p) for i in range(self.split_idx) for p in pipe.blocks[i].parameters())
        pre_params, main_params = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if id(p) in pre_ids:
                pre_params.append(p)
            else:
                main_params.append(p)
        return [
            {"params": pre_params, "lr": lr_main * lr_pre_ratio, "weight_decay": weight_decay},
            {"params": main_params, "lr": lr_main, "weight_decay": weight_decay},
        ]

    def forward(self, batch):
        return self.base(batch)
