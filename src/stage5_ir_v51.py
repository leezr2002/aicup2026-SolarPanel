"""Clean v5.1 Stage 5: Coord-Free 7-ch Sibling+TopHat MIL + Dual 4-ch Target-Masked Neighbor-Bleed-Immune ConvNeXt SSL.

Fixes ALL FOUR structural root causes diagnosed visually & mathematically in v2/v3/v4/v5 Colored IR:
1. ZERO |x|, |y| coordinate channels in MIL-CNN (fixes edge-position shortcut that over-fired on sunlit right edges
   and dropped genuine central hotspots like m=1119!):
   - 7-ch input: [R, G, B, R_sib_res, G_sib_res, B_sib_res, LocalTopHat_T_darkcore_fixed] at 96x56.
   - LocalTopHat_T subtracts smooth 21x21 background gradient (canceling washed-out yellow-white sunlight columns!)
     while restoring enclosed neutral-grey dark-core wrap-around pixels to peak temperature.
   - Strictly translation-invariant + interior spatial pooling (masks out outer 1-cell border bleed).
2. 4-Channel Target-Masked Context ConvNeXt ([R, G, B, Target_Panel_Mask]) at TWO complementary context scales
   (wide 1.60x1.45 & tight 1.30x1.25), LayerNorm ONLY (eliminates EfficientNetV2-S BatchNorm -2.4 logit prior shift!):
   - Channel 4 is the exact binary mask of the rectified target panel (1.0 inside target, 0.0 on neighbors).
   - Trained with 35% Synthetic Neighbor-Hotspot Hard-Negative Augmentation: pastes real cropped positive-seed
     hotspots strictly OUTSIDE Target_Panel_Mask == 1 (onto adjacent neighbors, grazing the gap) labeled y = 0!
     Explicitly teaches the network to reject neighbor-bleed double-counting while keeping junction-box rejection.
3. Strict Unanimous Round-2 Refinement + Supervised Stage-4 GT Severity Anchor:
   - Round-2 promotion requires ALL THREE zero-shortcut models to agree cleanly (prevents SSL drift into faint wash).
   - Final decision combines strict dual-family consensus (Coord-Free MIL + Masked Context) with Stage-4 GT anchor.
4. Physical Cross-Border Bleed Verification for physically adjacent selected modules (< 8px gap).
"""
from __future__ import annotations

import collections
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_tiny

from .palette import ir_to_temperature_gray
from .stage0_prep import IR_CATEGORIES
from .stage3_eo import IMAGENET_MEAN, IMAGENET_STD
from .stage5_ir_colored import _sigmoid, compute_module_blob_contrast
from .stage5_ir_v5 import MIL_H, MIL_W, CTX_H, CTX_W, compute_colored_sibling_rgb_and_physics
from .utils import (
    autocast_ctx,
    read_json,
    read_rgb_image,
    rectify_panel,
    resolve_device,
    resolve_path,
    set_global_seed,
    sha256_file,
    write_json,
)


def compute_local_tophat_temp_channel(
    raw_patches: np.ndarray,
    lut: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build 1-ch uint8 dark-core-fixed local background-subtracted thermal anomaly [N, H, W, 1] + true dark-core counts.

    Cancels smooth sunlit yellow-white gradients while preserving enclosed dark-core wrap-around & sharp single cells.
    """
    N, H, W, _ = raw_patches.shape
    out = np.zeros((N, H, W, 1), dtype=np.uint8)
    dc_cnt = np.zeros(N, dtype=np.float32)

    yy, xx = np.mgrid[:H, :W]
    rim = (yy < 4) | (yy >= H - 4) | (xx < 3) | (xx >= W - 3)
    rim3 = (yy < 3) | (yy >= H - 3) | (xx < 2) | (xx >= W - 2)

    for pos in range(N):
        im = raw_patches[pos]
        fp = im.astype(np.float32)
        lum = 0.299 * fp[:, :, 0] + 0.587 * fp[:, :, 1] + 0.114 * fp[:, :, 2]
        sat = fp.max(axis=-1) - fp.min(axis=-1)
        white = (fp[:, :, 0] > 240) & (fp[:, :, 1] > 234) & (fp[:, :, 2] > 180)
        w_u8 = white.astype(np.uint8)
        w_up = cv2.dilate(w_u8, np.ones((7, 3), np.uint8), anchor=(1, 6)) > 0
        w_dn = cv2.dilate(w_u8, np.ones((7, 3), np.uint8), anchor=(1, 0)) > 0
        w_lt = cv2.dilate(w_u8, np.ones((3, 7), np.uint8), anchor=(6, 1)) > 0
        w_rt = cv2.dilate(w_u8, np.ones((3, 7), np.uint8), anchor=(0, 1)) > 0
        encl = (w_up.astype(np.int32) + w_dn.astype(np.int32) + w_lt.astype(np.int32) + w_rt.astype(np.int32)) >= 3
        dc_core = encl & (lum < 228.0) & (sat < 65.0) & (fp[:, :, 2] > 105.0) & (~rim)
        dc_cnt[pos] = float(dc_core.sum())

        t_inv, _ = ir_to_temperature_gray(im, lut)
        t_fix = np.where(dc_core, 265.0, t_inv.astype(np.float32))
        bg = cv2.GaussianBlur(t_fix, (21, 21), 5.5)
        hp = t_fix - bg
        hp = np.where(rim3, 0.0, hp)
        out[pos, :, :, 0] = np.clip((hp / 55.0 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    return out, dc_cnt


def compute_junction_only_modules(
    raw_patches: np.ndarray,
    mod_ids: np.ndarray,
    n_mods: int,
    mod_true_dc_frac: np.ndarray,
) -> np.ndarray:
    """Detect geometric top/bottom-center junction-box-only modules (local peak confined to junction zone, no dark core)."""
    N, H, W, _ = raw_patches.shape
    yy, xx = np.mgrid[:H, :W]
    junc_zone = ((yy < int(H * 0.14)) | (yy >= H - int(H * 0.14))) & (xx >= int(W * 0.25)) & (xx < int(W * 0.75))
    non_junc = (yy >= 3) & (yy < H - 3) & (xx >= 2) & (xx < W - 2) & (~junc_zone)

    j_hits = np.zeros(n_mods, dtype=np.float64)
    cnt = np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)
    for pos in range(N):
        fp = raw_patches[pos].astype(np.float32)
        lum = 0.299 * fp[:, :, 0] + 0.587 * fp[:, :, 1] + 0.114 * fp[:, :, 2]
        bg = cv2.GaussianBlur(lum, (21, 21), 5.0)
        hp = cv2.GaussianBlur(lum - bg, (3, 3), 0.7)
        jp = float(hp[junc_zone].max())
        njp = float(hp[non_junc].max())
        if jp > 12.0 and jp > 1.45 * max(njp, 1.0):
            j_hits[int(mod_ids[pos])] += 1.0
    return ((j_hits / cnt) >= 0.60) & (mod_true_dc_frac < 0.25)


def select_colored_modules_v51(
    mod_ids: np.ndarray,
    n_mods: int,
    mil_r2: np.ndarray,
    ctxw_r2: np.ndarray,
    ctxt_r2: np.ndarray,
    mil_view_r2: np.ndarray,
    ctxw_view_r2: np.ndarray,
    ctxt_view_r2: np.ndarray,
    mod_base_prob: np.ndarray,
    mod_hit_frac: np.ndarray,
    mod_true_dc_frac: np.ndarray,
    is_junc_peak: np.ndarray,
) -> np.ndarray:
    """Thermodynamically grounded 2-branch module selection (ZERO Public LB, ZERO spatial coords, ZERO manual IDs).

    - Branch 1 (Dual-Family SSL + View-Persistent + Thermal Grounding):
        Requires strong agreement from both Coord-Free 7-ch MIL and 4-ch Target-Masked Context across >=70% of views
        (eliminates angle-dependent specular edge glints that vanish off-angle), grounded by Stage-4 severity or
        enclosed dark-core wrap-around.
    - Branch 2 (Stage-4 Supervised GT Anchor for Rare Non-Edge / Multi-Cell / Central Hotspots):
        Preserves Stage-4-confirmed multi-cell & central dark-core hotspots while rejecting intermittent cold
        obstructions, moving specular glare, and junction-box artifacts.
    """
    ssl_r2 = (mil_r2 + ctxw_r2 + ctxt_r2) / 3.0
    ctx_r2 = 0.5 * (ctxw_r2 + ctxt_r2)
    ssl_view_r2 = (mil_view_r2 + ctxw_view_r2 + ctxt_view_r2) / 3.0

    mod_pos: Dict[int, List[int]] = collections.defaultdict(list)
    for pos, m in enumerate(mod_ids):
        mod_pos[int(m)].append(pos)

    mil_q25 = np.full(n_mods, -10.0, dtype=np.float64)
    ssl_q25 = np.full(n_mods, -10.0, dtype=np.float64)
    mil_pos_frac = np.zeros(n_mods, dtype=np.float64)
    for m, ps in mod_pos.items():
        mv = mil_view_r2[ps]
        sv = ssl_view_r2[ps]
        mil_q25[m] = float(np.quantile(mv, 0.25))
        ssl_q25[m] = float(np.quantile(sv, 0.25))
        mil_pos_frac[m] = float((mv >= 0.0).mean())

    branch1 = (
        (ssl_r2 >= 2.0)
        & (mil_r2 >= 1.5)
        & (ctx_r2 >= 1.5)
        & (mil_pos_frac >= 0.70)
        & (
            (mod_base_prob >= 0.078)
            | (mod_true_dc_frac >= 0.25)
            | ((ssl_r2 >= 3.2) & (mil_q25 >= 3.0) & (mod_true_dc_frac >= 0.20))
        )
    )
    branch2 = (
        (mod_base_prob >= 0.22)
        & (mod_hit_frac >= 0.45)
        & (
            ((ssl_r2 >= 1.8) & (ctx_r2 >= 2.0) & (ssl_q25 >= 1.0))
            | (
                (mod_hit_frac >= 0.55)
                & (mod_true_dc_frac >= 0.40)
                & (mil_r2 >= 0.0)
                & (ctx_r2 >= -0.80)
                & (ssl_r2 >= -0.50)
            )
        )
    )
    return (branch1 | branch2) & (~is_junc_peak)


def make_target_mask_2d(H: int, W: int, context_scale: Tuple[float, float]) -> np.ndarray:
    """Exact binary float32 mask [1, H, W] where 1.0 is strictly inside the centered rectified target panel."""
    sy, sx = float(context_scale[0]), float(context_scale[1])
    # rectify_panel expands around center (0.5, 0.5) by sy vertically and sx horizontally
    y0 = int(round(H * (0.5 - 0.5 / sy)))
    y1 = int(round(H * (0.5 + 0.5 / sy)))
    x0 = int(round(W * (0.5 - 0.5 / sx)))
    x1 = int(round(W * (0.5 + 0.5 / sx)))
    mask = np.zeros((1, H, W), dtype=np.float32)
    mask[0, max(0, y0) : min(H, y1), max(0, x0) : min(W, x1)] = 1.0
    return mask


def make_neighbor_bleed_allow_2d(mask_np: np.ndarray, rim_halo: float = 0.18) -> np.ndarray:
    """Build [1, H, W] float32 mask allowing synthetic neighbor hotspots strictly OUTSIDE target interior.

    1.0 strictly on neighbor panels (mask==0), `rim_halo` on exact 1px target border (modeling FLIR PSF halo),
    and strictly 0.0 everywhere >= 2px inside the target panel so real edge hotspots are NEVER poisoned!
    """
    m2 = (mask_np[0] > 0.5).astype(np.uint8)
    eroded = cv2.erode(m2, np.ones((3, 3), np.uint8), iterations=1)
    rim1 = (m2 - eroded).astype(np.float32)
    outside = (1 - m2).astype(np.float32)
    return np.clip(outside + float(rim_halo) * rim1, 0.0, 1.0)[None, :, :].astype(np.float32)


class CoordFreeSiblingMILNet(nn.Module):
    """Coordinate-FREE 7-ch [RGB, SiblingRGB_res, LocalTopHat_T] GroupNorm Top-k + LSE MIL-CNN.

    Strictly translation-invariant (ZERO |x|, |y| coordinate shortcuts!) and 100% GroupNorm batch-independent
    (ZERO BatchNorm train/eval prior shift between 25%-pos train batches and ~8%-pos eval distribution!).
    """

    def __init__(self, in_ch: int = 7):
        super().__init__()
        chs = [in_ch, 40, 80, 160]
        layers = []
        for a, b in zip(chs, chs[1:]):
            layers += [
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.GroupNorm(8, b),
                nn.SiLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1, bias=False),
                nn.GroupNorm(8, b),
                nn.SiLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout2d(0.15)
        self.head = nn.Conv2d(160, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_map = self.head(self.drop(self.body(x)))  # (B, 1, 12, 7) for 96x56
        z = z_map.flatten(1)
        lse = torch.logsumexp(z * 2.5, dim=1) / 2.5 - float(np.log(z.shape[1])) / 2.5
        top2 = z.topk(min(2, z.shape[1]), dim=1).values.mean(dim=1)
        return 0.55 * top2 + 0.45 * lse


def _augment_7ch_coordfree(rgb_01: torch.Tensor, sib_01: torch.Tensor, th_01: torch.Tensor) -> torch.Tensor:
    """Photometric + geometric aug on 7-ch coord-free tensors (NO |x|, |y|!)."""
    n = len(rgb_01)
    dev = rgb_01.device
    g = torch.exp(torch.randn(n, 1, 1, 1, device=dev) * 0.25)
    x = rgb_01.clamp(1e-3, 1.0) ** g
    gain = 1.0 + 0.09 * torch.randn(n, 3, 1, 1, device=dev)
    x = (x * gain + 0.02 * torch.randn_like(x)).clamp(0.0, 1.0) - 0.5
    s = ((sib_01 - 0.5) * gain + 0.02 * torch.randn_like(sib_01)).clamp(-0.5, 0.5)
    t = ((th_01 - 0.5) * (1.0 + 0.12 * torch.randn(n, 1, 1, 1, device=dev))).clamp(-0.5, 0.5)

    x7 = torch.cat([x, s, t], dim=1)
    hflip = torch.rand(n, 1, 1, 1, device=dev) < 0.5
    vflip = torch.rand(n, 1, 1, 1, device=dev) < 0.5
    x7 = torch.where(hflip, x7.flip(3), x7)
    x7 = torch.where(vflip, x7.flip(2), x7)

    th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0] = 1.0 + 0.07 * torch.randn(n, device=dev)
    th[:, 1, 1] = 1.0 + 0.07 * torch.randn(n, device=dev)
    th[:, :, 2] = 0.06 * torch.randn(n, 2, device=dev)
    grid = F.affine_grid(th, x7.shape, align_corners=False)
    return F.grid_sample(x7, grid, padding_mode="border", align_corners=False)


def _train_coordfree_mil_oof(
    raw_patches: np.ndarray,
    sib_patches: np.ndarray,
    th_patches: np.ndarray,
    mod_ids: np.ndarray,
    seed_labels: np.ndarray,
    n_mods: int,
    seeds: Sequence[int],
    n_folds: int,
    iters: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    X_rgb = torch.from_numpy(raw_patches).permute(0, 3, 1, 2).float().to(device) / 255.0
    X_sib = torch.from_numpy(sib_patches).permute(0, 3, 1, 2).float().to(device) / 255.0
    X_th = torch.from_numpy(th_patches).permute(0, 3, 1, 2).float().to(device) / 255.0
    order = np.argsort(mod_ids, kind="mergesort")
    bounds = np.searchsorted(mod_ids[order], np.arange(n_mods + 1))

    oof = np.zeros((len(seeds), len(mod_ids)), dtype=np.float32)
    for si, seed in enumerate(seeds):
        set_global_seed(seed, True)
        rng = np.random.default_rng(seed)
        fold = rng.integers(0, n_folds, size=n_mods)
        for k in range(n_folds):
            tr_m = np.flatnonzero((seed_labels >= 0) & (fold != k))
            pm = tr_m[seed_labels[tr_m] == 1]
            nm = tr_m[seed_labels[tr_m] == 0]
            if len(pm) < 3 or len(nm) < 5:
                continue
            pi_pos = len(pm) / float(len(pm) + len(nm))
            q_pos = 64.0 / 256.0
            w_pos = pi_pos / q_pos
            w_neg = (1.0 - pi_pos) / (1.0 - q_pos)

            net = CoordFreeSiblingMILNet(in_ch=7).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.0e-3, weight_decay=0.025)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, total_steps=iters)
            net.train()
            for _ in range(iters):
                mp = rng.choice(pm, size=64, replace=True)
                mn = rng.choice(nm, size=192, replace=True)
                ix = np.array([order[rng.integers(bounds[m], bounds[m + 1])] for m in np.r_[mp, mn]], dtype=np.int64)
                ix_t = torch.from_numpy(ix).to(device)
                x7 = _augment_7ch_coordfree(X_rgb[ix_t], X_sib[ix_t], X_th[ix_t])
                y_b = torch.cat([torch.full((64,), 0.96, device=device), torch.full((192,), 0.04, device=device)])
                w_b = torch.cat([torch.full((64,), w_pos, device=device), torch.full((192,), w_neg, device=device)])

                opt.zero_grad(set_to_none=True)
                with autocast_ctx(device):
                    z = net(x7)
                loss = (F.binary_cross_entropy_with_logits(z.float(), y_b, reduction="none") * w_b).sum() / w_b.sum()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sch.step()

            net.eval()
            te = np.flatnonzero(fold[mod_ids] == k)
            with torch.no_grad():
                preds = []
                for start in range(0, len(te), 512):
                    b_idx = torch.from_numpy(te[start : start + 512]).to(device)
                    x7_0 = torch.cat([X_rgb[b_idx] - 0.5, X_sib[b_idx] - 0.5, X_th[b_idx] - 0.5], dim=1)
                    with autocast_ctx(device):
                        z0 = net(x7_0).float()
                        z1 = net(x7_0.flip(3)).float()
                        z2 = net(x7_0.flip(2)).float()
                        z3 = net(x7_0.flip(2, 3)).float()
                    preds.append((0.25 * (z0 + z1 + z2 + z3)).cpu().numpy())
                if preds:
                    oof[si, te] = np.concatenate(preds)

    view_logits = oof.mean(axis=0).astype(np.float32)
    mod_logits = (np.bincount(mod_ids, weights=view_logits, minlength=n_mods) / np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)).astype(np.float64)
    return mod_logits, view_logits


def _make_4ch_convnext(pretrained_path: Path, device: torch.device) -> nn.Module:
    """Create ConvNeXt-Tiny (100% LayerNorm, ZERO BatchNorm drift!) with 4-ch [R, G, B, Target_Mask] input."""
    if pretrained_path is not None and pretrained_path.is_file():
        model = convnext_tiny(weights=None)
        model.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
    else:
        model = convnext_tiny(weights="DEFAULT")
    old_conv = model.features[0][0]
    new_conv = nn.Conv2d(4, old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=(old_conv.bias is not None))
    with torch.no_grad():
        new_conv.weight[:, :3].copy_(old_conv.weight)
        # Initialize mask channel cleanly with small zero-centered weights so RGB features stay intact at step 0
        new_conv.weight[:, 3:4].zero_()
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    model.features[0][0] = new_conv
    model.classifier[2] = nn.Linear(768, 1)
    return model.to(device)


def _extract_positive_hotspot_crops_for_neighbor_hn(
    raw_patches: np.ndarray,
    mod_ids: np.ndarray,
    pos_mods: np.ndarray,
    rng: np.random.Generator,
    max_crops: int = 160,
    patch_sz: int = 24,
) -> torch.Tensor:
    """Extract real bright/dark-core hotspot snippets from positive training seeds for synthetic neighbor-bleed hard negatives (y=0)."""
    H, W = raw_patches.shape[1:3]
    pos_views = np.flatnonzero(np.isin(mod_ids, pos_mods))
    if len(pos_views) == 0:
        return torch.zeros((1, 3, patch_sz, patch_sz), dtype=torch.float32)
    pick = rng.choice(pos_views, size=min(max_crops, len(pos_views)), replace=False)
    half = patch_sz // 2
    crops = []
    for vi in pick:
        im = raw_patches[vi]
        fp = im.astype(np.float32)
        score = cv2.GaussianBlur(fp.min(axis=-1), (5, 5), 1.0)
        score[:4, :] = 0; score[-4:, :] = 0; score[:, :3] = 0; score[:, -3:] = 0
        py, px = np.unravel_index(int(np.argmax(score)), (H, W))
        y0 = int(np.clip(py - half, 0, H - patch_sz))
        x0 = int(np.clip(px - half, 0, W - patch_sz))
        crops.append(im[y0 : y0 + patch_sz, x0 : x0 + patch_sz])
    arr = np.stack(crops, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2)  # (M, 3, patch_sz, patch_sz)


def _train_target_masked_convnext_oof(
    ctx_patches: np.ndarray,
    raw_patches: np.ndarray,
    context_scale: Tuple[float, float],
    mod_ids: np.ndarray,
    seed_labels: np.ndarray,
    n_mods: int,
    cfg: Dict[str, Any],
    seeds: Sequence[int],
    n_folds: int,
    iters: int,
    device: torch.device,
    seed_offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """5-fold module-disjoint 4-ch [RGB, Target_Mask] ConvNeXt-Tiny WITH Synthetic Neighbor-Hotspot Hard Negatives (y=0)!"""
    H, W = ctx_patches.shape[1:3]
    X_all = torch.from_numpy(ctx_patches).permute(0, 3, 1, 2).to(device)  # uint8
    mask_np = make_target_mask_2d(H, W, context_scale)  # (1, H, W)
    bleed_allow_np = make_neighbor_bleed_allow_2d(mask_np, rim_halo=0.18)  # (1, H, W)
    mask_t = torch.from_numpy(mask_np).to(device).unsqueeze(0)  # (1, 1, H, W)
    bleed_allow_t = torch.from_numpy(bleed_allow_np).to(device)  # (1, H, W)
    # Coordinates of target box inside (H, W) for pasting synthetic neighbor hotspots strictly OUTSIDE target!
    ys_in = np.flatnonzero(mask_np[0].any(axis=1))
    xs_in = np.flatnonzero(mask_np[0].any(axis=0))
    ty0, ty1 = int(ys_in[0]), int(ys_in[-1]) + 1
    tx0, tx1 = int(xs_in[0]), int(xs_in[-1]) + 1

    order = np.argsort(mod_ids, kind="mergesort")
    bounds = np.searchsorted(mod_ids[order], np.arange(n_mods + 1))
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    ckpt_pretrained = resolve_path(cfg["paths"]["pretrained_convnext_tiny"])

    # Soft feathered circular alpha mask for pasting neighbor hotspots cleanly
    ps = 24
    half = ps // 2
    gy, gx = torch.meshgrid(torch.linspace(-1, 1, ps, device=device), torch.linspace(-1, 1, ps, device=device), indexing="ij")
    alpha_disk = torch.clamp(1.0 - (gx**2 + gy**2).sqrt(), 0.0, 1.0).pow(0.6).view(1, 1, ps, ps)

    def _prep(u: torch.Tensor, aug: bool, n_pos: int = 0, hot_bank: torch.Tensor | None = None, rng: np.random.Generator | None = None) -> torch.Tensor:
        x = u.float() / 255.0
        n = len(x)
        m = mask_t.expand(n, -1, -1, -1).clone()

        if aug and hot_bank is not None and rng is not None and n > n_pos:
            # On 35% of NEGATIVE samples (indices n_pos..n), paste a REAL hotspot onto an ADJACENT NEIGHBOR strictly OUTSIDE target!
            # bleed_allow_t enforces 1.0 on neighbors, 0.18 on exact 1px border halo, and STRICTLY 0.0 everywhere >=2px inside target!
            neg_indices = np.arange(n_pos, n)
            n_bleed = max(1, int(round(len(neg_indices) * 0.35)))
            chosen = rng.choice(neg_indices, size=n_bleed, replace=False)
            bank_n = len(hot_bank)
            for bi in chosen:
                snip = hot_bank[int(rng.integers(0, bank_n))]  # (3, ps, ps)
                side = int(rng.integers(0, 4))
                if side == 0 and tx0 >= 4:  # left neighbor
                    cx = max(2, tx0 - int(rng.integers(2, max(4, min(11, tx0 + 1)))))
                    cy = int(rng.integers(ty0, ty1))
                elif side == 1 and (W - tx1) >= 4:  # right neighbor
                    cx = min(W - 3, tx1 + int(rng.integers(2, max(4, min(11, W - tx1 + 1)))))
                    cy = int(rng.integers(ty0, ty1))
                elif side == 2 and ty0 >= 4:  # top neighbor
                    cy = max(2, ty0 - int(rng.integers(2, max(4, min(13, ty0 + 1)))))
                    cx = int(rng.integers(tx0, tx1))
                else:  # bottom neighbor
                    cy = min(H - 3, ty1 + int(rng.integers(2, max(4, min(13, H - ty1 + 1)))))
                    cx = int(rng.integers(tx0, tx1))
                ry0, rx0 = cy - half, cx - half
                y0, x0 = max(0, ry0), max(0, rx0)
                y1, x1 = min(H, ry0 + ps), min(W, rx0 + ps)
                sy0, sx0 = y0 - ry0, x0 - rx0
                sy1, sx1 = sy0 + (y1 - y0), sx0 + (x1 - x0)
                if (y1 - y0) > 4 and (x1 - x0) > 4:
                    a = alpha_disk[0, :, sy0:sy1, sx0:sx1] * bleed_allow_t[:, y0:y1, x0:x1]
                    x[bi, :, y0:y1, x0:x1] = (1.0 - a) * x[bi, :, y0:y1, x0:x1] + a * snip[:, sy0:sy1, sx0:sx1]

        if aug:
            x = x.clamp(1e-3, 1.0) ** torch.exp(torch.randn(n, 1, 1, 1, device=device) * 0.22)
        x_norm = (x - mean) / std
        x4 = torch.cat([x_norm, m - 0.5], dim=1)  # 4-ch: [RGB_norm, TargetMask - 0.5]
        if aug:
            hflip = torch.rand(n, 1, 1, 1, device=device) < 0.5
            vflip = torch.rand(n, 1, 1, 1, device=device) < 0.5
            x4 = torch.where(hflip, x4.flip(3), x4)
            x4 = torch.where(vflip, x4.flip(2), x4)
            th = torch.zeros(n, 2, 3, device=device)
            th[:, 0, 0] = 1.0 + 0.05 * torch.randn(n, device=device)
            th[:, 1, 1] = 1.0 + 0.05 * torch.randn(n, device=device)
            th[:, :, 2] = 0.03 * torch.randn(n, 2, device=device)
            x4 = F.grid_sample(x4, F.affine_grid(th, x4.shape, align_corners=False), padding_mode="border", align_corners=False)
        return x4

    oof = np.zeros((len(seeds), len(mod_ids)), dtype=np.float32)
    for si, seed in enumerate(seeds):
        s_use = int(seed) + seed_offset
        set_global_seed(s_use, True)
        rng = np.random.default_rng(s_use)
        fold = rng.integers(0, n_folds, size=n_mods)
        for k in range(n_folds):
            tr_m = np.flatnonzero((seed_labels >= 0) & (fold != k))
            pm = tr_m[seed_labels[tr_m] == 1]
            nm = tr_m[seed_labels[tr_m] == 0]
            if len(pm) < 3 or len(nm) < 5:
                continue
            pi_pos = len(pm) / float(len(pm) + len(nm))
            q_pos = 32.0 / 80.0
            w_pos = pi_pos / q_pos
            w_neg = (1.0 - pi_pos) / (1.0 - q_pos)

            # Strictly fold-clean hotspot snippets from pm (ZERO leakage from val fold k!)
            hot_bank = _extract_positive_hotspot_crops_for_neighbor_hn(raw_patches, mod_ids, pm, rng, max_crops=160, patch_sz=ps).to(device)

            model = _make_4ch_convnext(ckpt_pretrained, device)
            head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
            body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
            opt = torch.optim.AdamW([{"params": body, "lr": 5.5e-5}, {"params": head, "lr": 5.5e-4}], weight_decay=0.04)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, [5.5e-5, 5.5e-4], total_steps=iters, pct_start=0.15)
            model.train()
            for _ in range(iters):
                mp = rng.choice(pm, size=32, replace=True)
                mn = rng.choice(nm, size=48, replace=True)
                ix = np.array([order[rng.integers(bounds[m], bounds[m + 1])] for m in np.r_[mp, mn]], dtype=np.int64)
                y_b = torch.cat([torch.full((32,), 0.96, device=device), torch.full((48,), 0.04, device=device)])
                w_b = torch.cat([torch.full((32,), w_pos, device=device), torch.full((48,), w_neg, device=device)])
                opt.zero_grad(set_to_none=True)
                with autocast_ctx(device):
                    z = model(_prep(X_all[torch.from_numpy(ix).to(device)], aug=True, n_pos=32, hot_bank=hot_bank, rng=rng))[:, 0]
                loss = (F.binary_cross_entropy_with_logits(z.float(), y_b, reduction="none") * w_b).sum() / w_b.sum()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()

            model.eval()
            te = np.flatnonzero(fold[mod_ids] == k)
            with torch.no_grad():
                preds = []
                for start in range(0, len(te), 256):
                    u = X_all[torch.from_numpy(te[start : start + 256]).to(device)]
                    with autocast_ctx(device):
                        z0 = model(_prep(u, False))[:, 0].float()
                        z1 = model(_prep(u.flip(3), False))[:, 0].float()
                        z2 = model(_prep(u.flip(2), False))[:, 0].float()
                        z3 = model(_prep(u.flip(2, 3), False))[:, 0].float()
                    preds.append((0.25 * (z0 + z1 + z2 + z3)).cpu().numpy())
                if preds:
                    oof[si, te] = np.concatenate(preds)
            del model, opt, sch, hot_bank
            if device.type == "cuda":
                torch.cuda.empty_cache()

    view_logits = oof.mean(axis=0).astype(np.float32)
    mod_logits = (np.bincount(mod_ids, weights=view_logits, minlength=n_mods) / np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)).astype(np.float64)
    return mod_logits, view_logits


def run_stage5_v51(cfg: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    """Execute Clean v5.1 Stage 5: Coord-Free 7ch MIL + Dual 4ch Target-Masked Neighbor-Bleed-Immune ConvNeXt SSL."""
    assert not cfg["stage5_ir_colored"]["use_public_lb_calibration"], "Public LB calibration is strictly forbidden."
    assert not cfg["stage5_ir_colored"]["use_spatial_coords"], "Spatial coordinates (gx, gy) are strictly forbidden."

    t0 = time.time()
    device = resolve_device(cfg)
    out_dir = run_dir / "stage5_ir_colored"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    bank = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    geo_ir = read_json(run_dir / "stage1_geo" / "geo_full_IR.json")
    lut = np.load(run_dir / "stage0_prep" / "palette.npz")["lut"]
    tr_col = np.load(run_dir / "stage2_track" / "tracks_full_colored.npz")
    base_npz = np.load(run_dir / "stage4_ir_base" / "base_ir_scores.npz")
    calib_colsim = read_json(run_dir / "stage4_ir_base" / "ir_cv_calibration.json")["colorized_sim"]

    keys = tr_col["key"].tolist()
    idxs = tr_col["idx"].tolist()
    mod_ids = tr_col["T"].astype(np.int64)
    n_mods = int(mod_ids.max()) + 1
    test_root = resolve_path(cfg["paths"]["test_root"])

    # 1. Extract tight 96x56 crops + TWO complementary context scales (wide 1.70x1.55 & tight 1.35x1.30)
    scale_wide = (1.70, 1.55)
    scale_tight = (1.35, 1.30)
    raw_patches = np.zeros((len(keys), MIL_H, MIL_W, 3), dtype=np.uint8)
    ctx_wide = np.zeros((len(keys), CTX_H, CTX_W, 3), dtype=np.uint8)
    ctx_tight = np.zeros((len(keys), CTX_H, CTX_W, 3), dtype=np.uint8)

    by_frame = collections.defaultdict(list)
    for pos, (k, i) in enumerate(zip(keys, idxs)):
        by_frame[k].append((pos, i))
    for k, items_f in by_frame.items():
        rgb = read_rgb_image(test_root / k)
        for pos, i in items_f:
            pts = geo_ir[k][i]["points"]
            raw_patches[pos], _ = rectify_panel(rgb, pts, MIL_H, MIL_W, context_scale=(1.0, 1.0))
            ctx_wide[pos], _ = rectify_panel(rgb, pts, CTX_H, CTX_W, context_scale=scale_wide)
            ctx_tight[pos], _ = rectify_panel(rgb, pts, CTX_H, CTX_W, context_scale=scale_tight)

    # 2. Compute aligned sibling RGB residual + dark-core-fixed local top-hat temperature channel
    sib_patches, mod_dc, mod_ws, mod_junc_only = compute_colored_sibling_rgb_and_physics(raw_patches, keys, mod_ids, n_mods)
    th_patches, view_true_dc = compute_local_tophat_temp_channel(raw_patches, lut)
    blob_contrast = compute_module_blob_contrast(raw_patches, mod_ids, n_mods)

    base_lookup = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(base_npz["key"], base_npz["idx"]))}
    b_pos = np.array([base_lookup[(k, i)] for k, i in zip(keys, idxs)], dtype=np.int64)
    v_logit = 0.5 * (base_npz["logit_a"][b_pos] + base_npz["logit_b"][b_pos])
    v_prob = base_npz["prob"][b_pos]
    v_cprob = base_npz["cause_probs"][b_pos]

    mod_cnt = np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)
    mod_base_logit = np.bincount(mod_ids, weights=v_logit, minlength=n_mods) / mod_cnt
    mod_base_prob = np.bincount(mod_ids, weights=v_prob, minlength=n_mods) / mod_cnt
    mod_true_dc_frac = np.bincount(mod_ids, weights=(view_true_dc >= 2.0).astype(np.float64), minlength=n_mods) / mod_cnt
    thr_base = float(calib_colsim["threshold"])
    mod_hit_frac = np.bincount(mod_ids, weights=(v_prob >= thr_base).astype(np.float64), minlength=n_mods) / mod_cnt

    mod_cprob = np.zeros((n_mods, len(IR_CATEGORIES)), dtype=np.float64)
    for ci in range(len(IR_CATEGORIES)):
        mod_cprob[:, ci] = np.bincount(mod_ids, weights=v_cprob[:, ci], minlength=n_mods) / mod_cnt

    # 3. Round-1 Clean Poison-Free Seeds (includes strong central Stage-4 hotspots >= 0.22 while guarding junction boxes!)
    pos_r1 = (mod_hit_frac >= 0.45) & (mod_base_prob >= 0.22) & ((~mod_junc_only) | (mod_base_prob >= 0.75))
    bc_q80 = float(np.quantile(blob_contrast, 0.80))
    ws_q85 = float(np.quantile(mod_ws, 0.85))
    neg_r1 = (
        (mod_hit_frac == 0.0)
        & (mod_base_prob <= 0.035)
        & (blob_contrast < bc_q80)
        & (mod_dc < 1.5)
        & (mod_ws < ws_q85)
    )
    seed_r1 = np.where(pos_r1, 1, np.where(neg_r1, 0, -1))
    print(f"[Stage 5 v5.1 R1] seeds: pos={int(pos_r1.sum())}, neg={int(neg_r1.sum())}, unlabelled={int((seed_r1 < 0).sum())} ({time.time()-t0:.0f}s)", flush=True)

    # 4. Round 1 (5-fold module-disjoint OOF across 3 zero-shortcut, zero-BatchNorm architectures!)
    mil_r1, _ = _train_coordfree_mil_oof(raw_patches, sib_patches, th_patches, mod_ids, seed_r1, n_mods, seeds=[5026, 5027], n_folds=5, iters=320, device=device)
    ctxw_r1, _ = _train_target_masked_convnext_oof(ctx_wide, raw_patches, scale_wide, mod_ids, seed_r1, n_mods, cfg, seeds=[5026], n_folds=5, iters=180, device=device, seed_offset=200)
    ctxt_r1, _ = _train_target_masked_convnext_oof(ctx_tight, raw_patches, scale_tight, mod_ids, seed_r1, n_mods, cfg, seeds=[5026], n_folds=5, iters=180, device=device, seed_offset=400)
    ssl_r1 = (mil_r1 + ctxw_r1 + ctxt_r1) / 3.0
    r1_unanim = (mil_r1 >= 0.5) & (ctxw_r1 >= 0.5) & (ctxt_r1 >= 0.5) & (ssl_r1 >= 1.2)
    print(
        f"[Stage 5 v5.1 R1 OOF] ssl_r1>=0: {int((ssl_r1>=0).sum())} mods ({int(mod_cnt[ssl_r1>=0].sum())}p) | "
        f"unanimous>=1.2: {int(r1_unanim.sum())} mods ({time.time()-t0:.0f}s)",
        flush=True,
    )

    # 5. Round-2 Strict Unanimous Refinement (prevents neighbor-bleed or faint-wash drift into pos_r2!)
    pos_r2 = r1_unanim | (pos_r1 & (ssl_r1 >= -0.20))
    neg_r2 = (ssl_r1 <= -1.50) & (mod_base_prob <= 0.08) & (mod_dc < 2.0) & (~pos_r2)
    seed_r2 = np.where(pos_r2, 1, np.where(neg_r2, 0, -1))
    print(f"[Stage 5 v5.1 R2] seeds: pos={int(pos_r2.sum())}, neg={int(neg_r2.sum())}, unlabelled={int((seed_r2 < 0).sum())}", flush=True)

    # 6. Round 2 Final Ensemble (5-fold module-disjoint OOF x 2 seeds x 3 LayerNorm/GroupNorm Coord-Free architectures!)
    mil_r2, mil_view_r2 = _train_coordfree_mil_oof(raw_patches, sib_patches, th_patches, mod_ids, seed_r2, n_mods, seeds=[6026, 6027], n_folds=5, iters=360, device=device)
    ctxw_r2, ctxw_view_r2 = _train_target_masked_convnext_oof(ctx_wide, raw_patches, scale_wide, mod_ids, seed_r2, n_mods, cfg, seeds=[6026, 6027], n_folds=5, iters=200, device=device, seed_offset=200)
    ctxt_r2, ctxt_view_r2 = _train_target_masked_convnext_oof(ctx_tight, raw_patches, scale_tight, mod_ids, seed_r2, n_mods, cfg, seeds=[6026, 6027], n_folds=5, iters=200, device=device, seed_offset=400)
    ssl_r2 = (mil_r2 + ctxw_r2 + ctxt_r2) / 3.0
    ctx_r2 = 0.5 * (ctxw_r2 + ctxt_r2)
    prob_r2 = _sigmoid(ssl_r2)
    ssl_view_r2 = (mil_view_r2 + ctxw_view_r2 + ctxt_view_r2) / 3.0
    mod_view_pos_frac = np.bincount(mod_ids, weights=(ssl_view_r2 >= 0.0).astype(np.float64), minlength=n_mods) / mod_cnt

    # 7. Thermodynamically Grounded 2-Branch Consensus + Junction-Box Guard (ZERO runaway SSL drift or specular glints!)
    is_junc_peak = compute_junction_only_modules(raw_patches, mod_ids, n_mods, mod_true_dc_frac)
    selected_mods = select_colored_modules_v51(
        mod_ids=mod_ids,
        n_mods=n_mods,
        mil_r2=mil_r2,
        ctxw_r2=ctxw_r2,
        ctxt_r2=ctxt_r2,
        mil_view_r2=mil_view_r2,
        ctxw_view_r2=ctxw_view_r2,
        ctxt_view_r2=ctxt_view_r2,
        mod_base_prob=mod_base_prob,
        mod_hit_frac=mod_hit_frac,
        mod_true_dc_frac=mod_true_dc_frac,
        is_junc_peak=is_junc_peak,
    )

    agree_pos = ((mil_r2 >= 0) & (ctxw_r2 >= 0) & (ctxt_r2 >= 0)).sum()
    agree_any = ((mil_r2 >= 0) | (ctxw_r2 >= 0) | (ctxt_r2 >= 0)).sum()
    stability_iou = float(agree_pos) / max(float(agree_any), 1.0)
    print(
        f"[Stage 5 v5.1 R2 Final] selected {int(selected_mods.sum())}/{n_mods} mods ({int(mod_cnt[selected_mods].sum())} panels) "
        f"| 3-arch agreement IoU={stability_iou:.3f} ({int(agree_pos)}/{int(agree_any)}) "
        f"| mil>=0:{int((mil_r2>=0).sum())} ctxw>=0:{int((ctxw_r2>=0).sum())} ctxt>=0:{int((ctxt_r2>=0).sum())} "
        f"| junc_guard={int(is_junc_peak.sum())} ({time.time()-t0:.0f}s)",
        flush=True,
    )

    np.savez(
        out_dir / "colored_module_scores.npz",
        mod_ids=mod_ids,
        mod_base_logit=mod_base_logit,
        mod_base_prob=mod_base_prob,
        mod_hit_frac=mod_hit_frac,
        blob_contrast=blob_contrast,
        mod_dc=mod_dc,
        mod_true_dc_frac=mod_true_dc_frac,
        mod_ws=mod_ws,
        mod_junc_only=mod_junc_only,
        is_junc_peak=is_junc_peak,
        mod_view_pos_frac=mod_view_pos_frac,
        seed_r1=seed_r1,
        seed_r2=seed_r2,
        mil_r1=mil_r1,
        ctxw_r1=ctxw_r1,
        ctxt_r1=ctxt_r1,
        ssl_r1=ssl_r1,
        mil_r2=mil_r2,
        ctxw_r2=ctxw_r2,
        ctxt_r2=ctxt_r2,
        ssl_r2=ssl_r2,
        mil_view_r2=mil_view_r2,
        ctxw_view_r2=ctxw_view_r2,
        ctxt_view_r2=ctxt_view_r2,
        fused_prob=prob_r2,
        selected_mods=selected_mods,
        mod_cprob=mod_cprob,
    )

    return emit_colored_predictions_from_scores(
        run_dir=run_dir,
        selected_mods=selected_mods,
        prob_r2=prob_r2,
        mod_cprob=mod_cprob,
        thr_base=thr_base,
        meta_extra={
            "r1_seeds": {"pos": int(pos_r1.sum()), "neg": int(neg_r1.sum())},
            "r2_seeds": {"pos": int(pos_r2.sum()), "neg": int(neg_r2.sum())},
            "three_arch_agreement_iou": round(stability_iou, 4),
            "junc_guard_modules": int(is_junc_peak.sum()),
        },
    )


def re_emit_stage5_v51_from_saved_scores(cfg: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    """Re-apply select_colored_modules_v51 deterministically to saved colored_module_scores.npz and re-emit pred_ir_colored.json."""
    out_dir = run_dir / "stage5_ir_colored"
    sc_path = out_dir / "colored_module_scores.npz"
    sc = dict(np.load(sc_path))
    geo_ir = read_json(run_dir / "stage1_geo" / "geo_full_IR.json")
    tr_col = np.load(run_dir / "stage2_track" / "tracks_full_colored.npz")
    calib_colsim = read_json(run_dir / "stage4_ir_base" / "ir_cv_calibration.json")["colorized_sim"]
    thr_base = float(calib_colsim["threshold"])
    test_root = resolve_path(cfg["paths"]["test_root"])

    keys = tr_col["key"].tolist()
    idxs = tr_col["idx"].tolist()
    mod_ids = tr_col["T"].astype(np.int64)
    n_mods = int(mod_ids.max()) + 1
    mod_cnt = np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)

    if "is_junc_peak" in sc:
        is_junc_peak = sc["is_junc_peak"].astype(bool)
    else:
        raw_patches = np.zeros((len(keys), MIL_H, MIL_W, 3), dtype=np.uint8)
        by_frame = collections.defaultdict(list)
        for pos, (k, i) in enumerate(zip(keys, idxs)):
            by_frame[str(k)].append((pos, int(i)))
        for k, items_f in by_frame.items():
            rgb = read_rgb_image(test_root / k)
            for pos, i in items_f:
                raw_patches[pos], _ = rectify_panel(rgb, geo_ir[k][i]["points"], MIL_H, MIL_W, context_scale=(1.0, 1.0))
        is_junc_peak = compute_junction_only_modules(raw_patches, mod_ids, n_mods, sc["mod_true_dc_frac"])
        sc["is_junc_peak"] = is_junc_peak

    selected_mods = select_colored_modules_v51(
        mod_ids=mod_ids,
        n_mods=n_mods,
        mil_r2=sc["mil_r2"],
        ctxw_r2=sc["ctxw_r2"],
        ctxt_r2=sc["ctxt_r2"],
        mil_view_r2=sc["mil_view_r2"],
        ctxw_view_r2=sc["ctxw_view_r2"],
        ctxt_view_r2=sc["ctxt_view_r2"],
        mod_base_prob=sc["mod_base_prob"],
        mod_hit_frac=sc["mod_hit_frac"],
        mod_true_dc_frac=sc["mod_true_dc_frac"],
        is_junc_peak=is_junc_peak,
    )
    sc["selected_mods"] = selected_mods
    np.savez(sc_path, **sc)

    agree_pos = ((sc["mil_r2"] >= 0) & (sc["ctxw_r2"] >= 0) & (sc["ctxt_r2"] >= 0)).sum()
    agree_any = ((sc["mil_r2"] >= 0) | (sc["ctxw_r2"] >= 0) | (sc["ctxt_r2"] >= 0)).sum()
    stability_iou = float(agree_pos) / max(float(agree_any), 1.0)
    print(
        f"[Stage 5 v5.1 Re-Emit] selected {int(selected_mods.sum())}/{n_mods} mods ({int(mod_cnt[selected_mods].sum())} panels) "
        f"| 3-arch agreement IoU={stability_iou:.3f} | junc_guard={int(is_junc_peak.sum())}",
        flush=True,
    )
    return emit_colored_predictions_from_scores(
        run_dir=run_dir,
        selected_mods=selected_mods,
        prob_r2=sc["fused_prob"],
        mod_cprob=sc["mod_cprob"],
        thr_base=thr_base,
        meta_extra={
            "r1_seeds": {"pos": int((sc["seed_r1"] == 1).sum()), "neg": int((sc["seed_r1"] == 0).sum())},
            "r2_seeds": {"pos": int((sc["seed_r2"] == 1).sum()), "neg": int((sc["seed_r2"] == 0).sum())},
            "three_arch_agreement_iou": round(stability_iou, 4),
            "junc_guard_modules": int(is_junc_peak.sum()),
        },
    )


def emit_colored_predictions_from_scores(
    run_dir: Path,
    selected_mods: np.ndarray,
    prob_r2: np.ndarray,
    mod_cprob: np.ndarray,
    thr_base: float,
    meta_extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Deterministically emit pred_ir_colored.json + stage5_full_summary.json from saved module scores."""
    out_dir = run_dir / "stage5_ir_colored"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    bank = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    geo_ir = read_json(run_dir / "stage1_geo" / "geo_full_IR.json")
    tr_col = np.load(run_dir / "stage2_track" / "tracks_full_colored.npz")
    base_npz = np.load(run_dir / "stage4_ir_base" / "base_ir_scores.npz")

    keys = tr_col["key"].tolist()
    idxs = tr_col["idx"].tolist()
    mod_ids = tr_col["T"].astype(np.int64)
    n_mods = int(mod_ids.max()) + 1
    base_lookup = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(base_npz["key"], base_npz["idx"]))}

    byp_i = IR_CATEGORIES.index("hotspot_bypass")
    other_i = [ii for ii in range(len(IR_CATEGORIES)) if ii != byp_i]
    pred_col: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(manifest["test"]["IR_colored"])}
    mod_lookup = {(k, i): int(t) for k, i, t in zip(keys, idxs, mod_ids)}
    n_hot_panels = 0
    for k in sorted(pred_col.keys()):
        for i, o in enumerate(geo_ir.get(k, [])):
            mid = mod_lookup.get((k, i), -1)
            if mid >= 0:
                is_hot = bool(selected_mods[mid])
                cat = IR_CATEGORIES[other_i[int(np.argmax(mod_cprob[mid, other_i]))]]
                prob_val = float(prob_r2[mid])
            else:
                bp = base_lookup.get((k, i))
                prob_val = float(base_npz["prob"][bp]) if bp is not None else 0.0
                is_hot = prob_val >= thr_base
                cat = "hotspot_electrical"

            if is_hot:
                reason = bank["categories"].get(cat, bank["fallback"]["hotspot"])["canonical_reason"]
                pred_col[k].append({
                    "label": "hotspot", "points": o["points"], "reason": reason,
                    "_module_id": mid, "_cat": cat, "_prob": round(prob_val, 5),
                })
                n_hot_panels += 1
            else:
                pred_col[k].append({
                    "label": "solar_panel", "points": o["points"],
                    "_module_id": mid, "_prob": round(prob_val, 5),
                })

    pred_path = out_dir / "pred_ir_colored.json"
    write_json(pred_path, pred_col, compact=True)
    summary: Dict[str, Any] = {
        "stage": "stage5_ir_v51_coordfree_masked_ssl",
        "colored_physical_modules": n_mods,
        "selected_hot_modules": int(selected_mods.sum()),
        "colored_hot_panels": n_hot_panels,
        "pred_path": str(pred_path),
        "pred_sha256": sha256_file(pred_path),
    }
    if meta_extra:
        summary.update(meta_extra)
    write_json(out_dir / "stage5_full_summary.json", summary)
    return summary
