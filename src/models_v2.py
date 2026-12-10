"""Clean v2 Spatial-MIL + Dense Defect Heatmap Multi-Backbone Classifiers.

Fixes the global-average-pooling dilution problem and cross-farm memorization:
- Extracts (B, C, 10, 10) spatial feature maps from EfficientNetV2-S or ConvNeXt-Tiny.
- Dense 1x1 defect localization head predicts a (B, 1, 10, 10) per-cell defect logit map.
- Anomaly logit fuses LogSumExp Spatial-MIL pooling (detecting even 1% localized cracks/hotspots)
  with defect-attention-pooled global context.
- Reason head pools features weighted by the spatial defect attention map (focusing strictly
  on the defect pixels rather than farm background).
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_tiny, efficientnet_v2_s


class SpatialMILDefectNet(nn.Module):
    """Multi-backbone Spatial-MIL + Dense Defect Heatmap + Attention-Pooled Reason Classifier."""

    def __init__(
        self,
        arch: str,
        n_categories: int,
        pretrained_path: Optional[Path] = None,
        freeze_bn: bool = False,
        drop_rate: float = 0.20,
        in_ch: int = 3,
        mil_mode: str = "lse",
    ):
        super().__init__()
        self.arch = arch
        self.in_ch = int(in_ch)
        self.freeze_bn = bool(freeze_bn)
        self.mil_mode = str(mil_mode)

        if arch == "efficientnet_v2_s":
            if pretrained_path is not None and pretrained_path.is_file():
                base = efficientnet_v2_s(weights=None)
                base.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
            elif pretrained_path is not None:
                base = efficientnet_v2_s(weights="DEFAULT")
            else:
                base = efficientnet_v2_s(weights=None)
            if self.in_ch != 3:
                old = base.features[0][0]
                new = nn.Conv2d(self.in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=(old.bias is not None))
                with torch.no_grad():
                    new.weight[:, :3].copy_(old.weight)
                    for c_i in range(3, self.in_ch):
                        new.weight[:, c_i : c_i + 1].copy_(old.weight[:, (c_i % 3) : (c_i % 3) + 1] * 0.15)
                    if old.bias is not None and new.bias is not None:
                        new.bias.copy_(old.bias)
                base.features[0][0] = new
            self.features = base.features
            dim = base.classifier[-1].in_features  # 1280
            self.norm = nn.Identity()
        elif arch == "convnext_tiny":
            if pretrained_path is not None and pretrained_path.is_file():
                base = convnext_tiny(weights=None)
                base.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
            elif pretrained_path is not None:
                base = convnext_tiny(weights="DEFAULT")
            else:
                base = convnext_tiny(weights=None)
            if self.in_ch != 3:
                old = base.features[0][0]
                new = nn.Conv2d(self.in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=(old.bias is not None))
                with torch.no_grad():
                    new.weight[:, :3].copy_(old.weight)
                    for c_i in range(3, self.in_ch):
                        new.weight[:, c_i : c_i + 1].copy_(old.weight[:, (c_i % 3) : (c_i % 3) + 1] * 0.15)
                    if old.bias is not None and new.bias is not None:
                        new.bias.copy_(old.bias)
                base.features[0][0] = new
            self.features = base.features
            dim = base.classifier[-1].in_features  # 768
            self.norm = nn.GroupNorm(1, dim)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

        self.spatial_head = nn.Sequential(
            nn.Conv2d(dim, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.Dropout2d(drop_rate),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        self.anom_head = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )
        self.reason_head = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(dim, max(1, int(n_categories))),
        )
        # Learnable temperature for LogSumExp MIL pooling (initialized near 2.0)
        self.mil_beta = nn.Parameter(torch.tensor(2.0))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def backbone_parameters(self):
        return list(self.features.parameters()) + list(self.norm.parameters())

    def head_parameters(self):
        return (
            list(self.spatial_head.parameters())
            + list(self.anom_head.parameters())
            + list(self.reason_head.parameters())
            + [self.mil_beta]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (anom_logit [B], cause_logits [B, K], spatial_logits [B, H', W'])."""
        feat = self.norm(self.features(x))  # (B, C, 10, 10) for 320x320 input
        z_map = self.spatial_head(feat)[:, 0]  # (B, 10, 10)
        b, h, w = z_map.shape
        n_cells = h * w
        z_flat = z_map.reshape(b, n_cells)
        beta = self.mil_beta.clamp(0.5, 6.0)
        lse_logit = torch.logsumexp(z_flat * beta, dim=1) / beta - math.log(n_cells) / beta
        if self.mil_mode == "topk":
            k_top = min(2, n_cells)
            top_logit = z_flat.topk(k_top, dim=1).values.mean(dim=1)
            mil_logit = 0.55 * top_logit + 0.45 * lse_logit
        else:
            mil_logit = lse_logit

        # Defect-attention weighted spatial pooling for global residual & reason classification
        att = torch.softmax(z_flat * (2.5 if self.mil_mode == "topk" else 1.5), dim=1).unsqueeze(1)  # (B, 1, HW)
        feat_flat = feat.reshape(b, feat.shape[1], n_cells)
        emb_att = torch.bmm(feat_flat, att.transpose(1, 2)).squeeze(-1)  # (B, C)
        emb_avg = feat_flat.mean(dim=-1)
        emb = (0.75 * emb_att + 0.25 * emb_avg) if self.mil_mode == "topk" else (0.65 * emb_att + 0.35 * emb_avg)

        glob_logit = self.anom_head(emb)[:, 0]
        anom_logit = (0.72 * mil_logit + 0.28 * glob_logit) if self.mil_mode == "topk" else (0.60 * mil_logit + 0.40 * glob_logit)
        cause_logits = self.reason_head(emb)
        return anom_logit, cause_logits, z_map


def spatial_defect_loss(
    spatial_logits: torch.Tensor,
    target_masks: torch.Tensor,
    has_mask: torch.Tensor,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    """Focal-weighted pixel-level BCE loss on samples with known 10x10 defect masks."""
    if not has_mask.any():
        return spatial_logits.sum() * 0.0
    z = spatial_logits[has_mask].float()
    t = target_masks[has_mask].float()
    if z.shape[-2:] != t.shape[-2:]:
        t = F.interpolate(t.unsqueeze(1), size=z.shape[-2:], mode="area").squeeze(1)
    t_bin = (t > 0.1).float()
    bce = F.binary_cross_entropy_with_logits(z, t_bin, reduction="none")
    pt = torch.exp(-bce)
    focal = ((1.0 - pt) ** 1.5) * bce
    w = torch.where(t_bin > 0.5, torch.full_like(t_bin, pos_weight), torch.ones_like(t_bin))
    return (focal * w).sum() / w.sum().clamp_min(1.0)


class ModelEMA:
    """Lightweight Exponential Moving Average wrapper for improved OOD calibration."""

    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])
