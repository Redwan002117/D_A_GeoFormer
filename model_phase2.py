"""
Phase 2 — Siamese MaxViT-Base U-Net ("Dual-Axis GeoFormer")
============================================================

Architecture:
    Siamese shared-weight MaxViT-Base encoder (ImageNet-21k pretrained)
      -> bi-temporal Difference Module (|F_pre - F_post| fused with F_post)
      -> U-shaped decoder with skip connections
      -> 4-channel Geo-Head (background, building, road, flooded)
    Hooks extract Block Attention + Grid Attention affinity maps from every
    stage of the post-event encoder for Phase 4's attention-gated bridging.

Key tensor shapes (B = batch, H = W = 256):
    pre, post:           (B, 3, H, W)
    stage feats [0..3]:  (B, 96, 128, 128), (B, 192, 64, 64),
                         (B, 384, 32, 32), (B, 768, 16, 16)
    block attn [i]:      (B, heads, N_i, N_i)  where N_i = (Hp/w) * (Wp/w)
    grid saliency [i]:   (B, H_i, W_i)         attention received per token
    logits:              (B, 4, H, W)

Usage:
    from model_phase2 import build_dual_axis_geoformer, MaxViTBaseConfig
    model, cfg = build_dual_axis_geoformer(pretrained=True)
    out = model(pre, post)
    logits = out["logits"]                 # (B, 4, H, W)
    saliency = out["grid_saliency"]        # (B, H, W) deepest stage
    all_saliency = out["all_saliency"]     # list of (B, H_i, W_i) per stage
    all_block_attn = out["all_block_attn"] # list of (B, heads, N, N) per stage
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse the battle-tested Phase-1 building blocks
from model import (
    GeoFormerConfig,
    DualAxisGeoFormer,
    MaxViTBlock,
    DiffModule,
    UpBlock,
    SiameseMaxViTEncoder,
    _MultiHeadAttention,
    BlockAttention,
    GridAttention,
)


# ---------------------------------------------------------------------------
# MaxViT-Base config preset
# ---------------------------------------------------------------------------

@dataclass
class MaxViTBaseConfig(GeoFormerConfig):
    """
    MaxViT-Base stage dimensions (from Tu et al. 2022 / timm
    maxvit_base_tf_224.in21k):

        stage 0: 96  (1/4 resolution)
        stage 1: 192 (1/8)
        stage 2: 384 (1/16)
        stage 3: 768 (1/32)

    Windows/grids shrink as resolution drops so that global attention
    always spans the whole feature map at linear cost.
    """
    in_channels: int = 3
    stem_channels: int = 96
    stage_dims: tuple[int, ...] = (96, 192, 384, 768)
    stage_windows: tuple[int, ...] = (8, 8, 4, 2)
    stage_grids: tuple[int, ...] = (8, 4, 2, 1)
    num_heads: int = 4
    num_classes: int = 4
    use_grid_attention: bool = True
    pretrained_backbone: str = "maxvit_base_tf_224.in21k"
    pretrained: bool = True
    separate_flood_head: bool = True   # decouple flooded from structure softmax


# ---------------------------------------------------------------------------
# Attention-hook-enabled encoder
# ---------------------------------------------------------------------------

class AttentionHookEncoder(SiameseMaxViTEncoder):
    """
    SiameseMaxViTEncoder that records Block Attention matrices and Grid
    Attention saliency from every stage of the *post-event* encoder.

    The pre-event encoder still runs (shared weights) but its attention
    is not recorded to save memory — Phase 4 only needs post-event
    affinity maps for gating road/road bridging decisions.
    """

    def __init__(self, cfg: GeoFormerConfig):
        super().__init__(cfg)
        # Hook storage — populated on every forward() of the post encoder
        self.block_attn_maps: list[torch.Tensor] = []   # per stage: (B, heads, N, N)
        self.grid_saliency_maps: list[torch.Tensor] = []  # per stage: (B, H, W)
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Attach forward hooks to every MaxViTBlock in the post-encoder
        stages so we capture attention without modifying forward()."""
        for stage in self.stages:
            # BlockAttention returns (out, _attn) — we capture the attn
            h1 = stage.block_attn.attn.register_forward_hook(
                self._make_block_hook()
            )
            # GridAttention returns (out, saliency) — capture saliency
            if stage.grid_attn is not None:
                h2 = stage.grid_attn.register_forward_hook(
                    self._make_grid_hook()
                )
                self._hooks.append(h2)
            self._hooks.append(h1)

    def _make_block_hook(self):
        def hook(module, inputs, output):
            # output = (out, attn) from _MultiHeadAttention
            if isinstance(output, tuple) and len(output) == 2:
                _, attn = output
                self.block_attn_maps.append(attn.detach())
        return hook

    def _make_grid_hook(self):
        def hook(module, inputs, output):
            # output = (out, saliency) from GridAttention
            if isinstance(output, tuple) and len(output) == 2:
                _, sal = output
                self.grid_saliency_maps.append(sal.detach())
        return hook

    def clear_attention(self) -> None:
        self.block_attn_maps.clear()
        self.grid_saliency_maps.clear()

    def forward(self, x: torch.Tensor, record_attention: bool = False):
        """Returns (feats, saliencies) like the parent, plus recorded
        attention maps when record_attention=True."""
        self.clear_attention()
        feats, saliencies = super().forward(x)
        if record_attention:
            # hooks have populated self.block_attn_maps / grid_saliency_maps
            pass
        return feats, saliencies


# ---------------------------------------------------------------------------
# Full Phase-2 model with attention output
# ---------------------------------------------------------------------------

class DualAxisGeoFormerPhase2(DualAxisGeoFormer):
    """
    DualAxisGeoFormer with attention-map output.

    Additional outputs vs DualAxisGeoFormer:
        all_block_attn:   list[Tensor] — per-stage block attention (B, heads, N, N)
        all_grid_saliency: list[Tensor] — per-stage grid saliency (B, H, W)
    """

    def __init__(self, cfg: GeoFormerConfig | None = None):
        cfg = cfg or MaxViTBaseConfig()
        # Replace the plain encoder with the hook-enabled one
        super().__init__(cfg)
        self.encoder = AttentionHookEncoder(cfg)

    def forward(self, pre: torch.Tensor, post: torch.Tensor,
                record_attention: bool = True):
        # Pre-event: no attention recording (saves memory)
        feats_pre, _ = self.encoder(pre, record_attention=False)

        # Post-event: record attention for Phase 4
        self.encoder.clear_attention()
        feats_post, saliencies_post = self.encoder(post, record_attention=True)

        fused = [diff(fp, fq) for diff, fp, fq in zip(self.diffs, feats_pre, feats_post)]

        x = fused[-1]
        for i, up in enumerate(self.up_blocks):
            skip = fused[-(i + 2)]
            x = up(x, skip)

        x = self.final_up(x)
        x = F.interpolate(x, size=pre.shape[-2:], mode="bilinear", align_corners=False)

        out: dict[str, torch.Tensor] = {
            # Deepest-stage grid saliency (H, W) — Phase 4's primary gate
            "grid_saliency": saliencies_post[-1],
            # All stages' grid saliency for multi-scale bridging
            "all_grid_saliency": self.encoder.grid_saliency_maps.copy(),
            # All stages' block attention matrices
            "all_block_attn": self.encoder.block_attn_maps.copy(),
        }

        if self.cfg.separate_flood_head:
            trunk_out = self.split_trunk(x)
            structure_logits = self.structure_head(trunk_out)
            flood_logit = self.flood_head(trunk_out)
            out["structure_logits"] = structure_logits
            out["flood_logit"] = flood_logit

            log_p_flooded = -F.softplus(-flood_logit)
            log_p_not_flooded = -F.softplus(flood_logit)
            log_p_structure = F.log_softmax(structure_logits, dim=1) + log_p_not_flooded
            out["logits"] = torch.cat([log_p_structure, log_p_flooded], dim=1)
        else:
            out["logits"] = self.geo_head(x)

        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_dual_axis_geoformer(
    pretrained: bool = True,
    separate_flood_head: bool = True,
    use_grid_attention: bool = True,
    device: Optional[torch.device] = None,
) -> tuple[DualAxisGeoFormerPhase2, MaxViTBaseConfig]:
    """
    Build a Phase-2 Dual-Axis GeoFormer with MaxViT-Base config.

    Args:
        pretrained: load ImageNet-21k weights for the timm backbone
        separate_flood_head: decouple flooded from structure softmax
        use_grid_attention: False => Table 2 ablation (no grid attention)
        device: torch device to move the model to

    Returns:
        (model, cfg)
    """
    cfg = MaxViTBaseConfig(
        pretrained_backbone="maxvit_base_tf_224.in21k" if pretrained else None,
        pretrained=pretrained,
        separate_flood_head=separate_flood_head,
        use_grid_attention=use_grid_attention,
    )
    model = DualAxisGeoFormerPhase2(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = build_dual_axis_geoformer(pretrained=False, device=device)
    model.eval()

    B = 1
    pre = torch.randn(B, 3, 256, 256, device=device)
    post = torch.randn(B, 3, 256, 256, device=device)

    with torch.no_grad():
        out = model(pre, post, record_attention=True)

    print("logits:", tuple(out["logits"].shape))
    print("grid_saliency (deepest):", tuple(out["grid_saliency"].shape))
    print("all_grid_saliency stages:", [tuple(s.shape) for s in out["all_grid_saliency"]])
    print("all_block_attn stages:", [tuple(a.shape) for a in out["all_block_attn"]])
    print(f"parameters: {model.num_parameters():,}")
    print(f"device: {device}")
    print(f"cfg.pretrained_backbone: {cfg.pretrained_backbone}")
    print(f"cfg.separate_flood_head: {cfg.separate_flood_head}")
    print(f"cfg.use_grid_attention: {cfg.use_grid_attention}")
