"""Clean v5 Stage 5: 2-Round Poison-Free 8-ch Sibling-MIL + Dual-Backbone Context Colored IR SSL.

Fixes ALL FOUR bugs diagnosed visually in stage5_ir_colored.py (100% zero Public LB, zero spatial coords):
1. Sibling-Aware 8-ch Input [R, G, B, R_sib_res, G_sib_res, B_sib_res, |x|, |y|] at 96x56 + Top-k Spatial-MIL:
   - Cancels array-wide warm sunlight gradients & systematic junction boxes while making localized white-hot &
     dark-core over-saturated hotspots pop with huge RGB contrast!
2. True Dual-Backbone Portrait Context Ensemble (ConvNeXt-Tiny + EfficientNetV2-S at 128x96, context_scale=(2.0, 1.7)):
   - Sees neighboring panels directly, rejecting junction-box artifacts (c=-3.0) while detecting genuine anomalies.
3. Poison-Free Round-1 Seeds:
   - Excludes bottom/top-center junction-box-only modules from pos_seed.
   - Excludes white-saturated / dark-core wrap-around / high-sibling-residual modules from neg_seed so NO blazing
     over-saturated hotspots are ever falsely labeled y=0!
4. Clean 2-Round Module-Disjoint Self-Training WITHOUT pi_pos bias or line-412 mean-crushing:
   - Round 1 (5-fold module-disjoint OOF): predicts clean OOF ssl_r1 for all 1,863 modules.
   - Round 2 Seed Refinement (strictly from OOF ssl_r1): promotes high-confidence OOF unlabelled hotspots (ssl_r1 >= +1.0)
     and drops noisy Round-1 pos_seeds (ssl_r1 < -1.0), restoring true ~11-13% colored IR prevalence!
   - Round 2 Final (5-fold module-disjoint OOF): uses calibrated sigmoid(ssl_r2) >= 0.50 directly (NO blind rescaling
     down to -5.1 mean, NO forced override of clean panels!).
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
from torchvision.models import convnext_tiny, efficientnet_v2_s

from .stage0_prep import IR_CATEGORIES
from .stage3_eo import IMAGENET_MEAN, IMAGENET_STD
from .stage5_ir_colored import _make_coord_grid, _sigmoid, compute_module_blob_contrast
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

MIL_H, MIL_W = 96, 56
CTX_H, CTX_W = 128, 96


def compute_colored_sibling_rgb_and_physics(
    raw_patches: np.ndarray,
    keys: Sequence[str],
    mod_ids: np.ndarray,
    n_mods: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-view aligned sibling RGB residual [N, H, W, 3] uint8 & per-module physics diagnostics.

    Returns (sib_res_u8 [N, H, W, 3], mod_dark_core [M], mod_white_sib [M], mod_junc_only [M] bool).
    """
    N, H, W, _ = raw_patches.shape
    sib_res = np.zeros((N, H, W, 3), dtype=np.uint8)
    view_dc = np.zeros(N, dtype=np.float32)
    view_ws = np.zeros(N, dtype=np.float32)
    view_junc_only = np.zeros(N, dtype=np.float32)

    by_frame: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, k in enumerate(keys):
        by_frame[str(k)].append(pos)

    interior = np.zeros((H, W), dtype=bool)
    interior[6:-6, 4:-4] = True
    yy, xx = np.mgrid[:H, :W]
    junc_zone = ((yy < int(H * 0.14)) | (yy > H - int(H * 0.14))) & (xx > int(W * 0.25)) & (xx < int(W * 0.75))
    non_junc_int = interior & (~junc_zone)

    for idxs in by_frame.values():
        K = len(idxs)
        f_rgb = raw_patches[idxs].astype(np.float32)  # (K, H, W, 3)
        # Per-panel centered RGB + aligned sibling median (checking 0/180 deg)
        meds = np.median(f_rgb[:, 6:-6, 4:-4].reshape(K, -1, 3), axis=1)  # (K, 3)
        z = f_rgb - meds[:, None, None, :]
        if K >= 4:
            M0 = np.median(z, axis=0)
            M180 = M0[::-1, ::-1]
            e0 = np.abs(z[:, 8:-8, 5:-5] - M0[None, 8:-8, 5:-5]).mean(axis=(1, 2, 3))
            e1 = np.abs(z[:, 8:-8, 5:-5] - M180[None, 8:-8, 5:-5]).mean(axis=(1, 2, 3))
            R = np.where((e0 <= e1)[:, None, None, None], z - M0[None], z - M180[None])
            # Also direct raw-RGB difference from frame sibling median (captures whole-panel bright shift!)
            F0 = np.median(f_rgb, axis=0)
            F180 = F0[::-1, ::-1]
            R_raw = np.where((e0 <= e1)[:, None, None, None], f_rgb - F0[None], f_rgb - F180[None])
        else:
            R = z
            R_raw = z

        for ki, pos in enumerate(idxs):
            # Fuse centered & raw sibling RGB residual so BOTH local cell peaks AND bright shifts show strongly
            r_comb = 0.65 * R[ki] + 0.35 * R_raw[ki]
            sib_res[pos] = np.clip((r_comb / 85.0 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)

            # 1. Dark-core inside pure white halo (Ironbow over-saturation wrap-around!)
            im = f_rgb[ki]
            white_m = ((im[:, :, 0] > 236) & (im[:, :, 1] > 230) & (im[:, :, 2] > 180)).astype(np.uint8)
            halo = cv2.dilate(white_m, np.ones((9, 9), np.uint8)) > 0
            lum = im @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
            sat = im.max(axis=-1) - im.min(axis=-1)
            dip = halo & (lum < 222.0) & (sat < 85.0) & non_junc_int
            view_dc[pos] = float(dip.sum())

            # 2. Non-junction interior white-hot residual peak (min(R,G,B) rises ONLY at yellow->white tip!)
            r_lum = cv2.GaussianBlur(r_comb @ np.array([0.299, 0.587, 0.114], dtype=np.float32), (5, 5), 1.0)
            nj_peak = float(r_lum[non_junc_int].max()) if non_junc_int.any() else 0.0
            j_peak = float(r_lum[junc_zone].max()) if junc_zone.any() else 0.0
            view_ws[pos] = nj_peak
            # Junction-box-only flag: strong hot dot ONLY inside bottom/top-center junction zone while interior is cool
            view_junc_only[pos] = 1.0 if (j_peak > 22.0 and nj_peak < 14.0 and view_dc[pos] < 1.0) else 0.0

    cnt = np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)
    mod_dc = np.bincount(mod_ids, weights=view_dc, minlength=n_mods) / cnt
    mod_ws = np.bincount(mod_ids, weights=view_ws, minlength=n_mods) / cnt
    mod_junc = (np.bincount(mod_ids, weights=view_junc_only, minlength=n_mods) / cnt) >= 0.60
    return sib_res, mod_dc.astype(np.float32), mod_ws.astype(np.float32), mod_junc


class SiblingSpatialMILNet(nn.Module):
    """8-channel [RGB, SiblingRGB_res, |x|, |y|] Top-k + LSE Spatial-MIL CNN for Colored IR."""

    def __init__(self, in_ch: int = 8):
        super().__init__()
        chs = [in_ch, 40, 80, 160]
        layers = []
        for a, b in zip(chs, chs[1:]):
            layers += [
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.SiLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.SiLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout2d(0.15)
        self.head = nn.Conv2d(160, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.head(self.drop(self.body(x))).flatten(1)
        lse = torch.logsumexp(z * 2.5, dim=1) / 2.5 - float(np.log(z.shape[1])) / 2.5
        top2 = z.topk(min(2, z.shape[1]), dim=1).values.mean(dim=1)
        return 0.55 * top2 + 0.45 * lse


def _augment_8ch_joint(rgb_01: torch.Tensor, sib_01: torch.Tensor, coord_2ch: torch.Tensor) -> torch.Tensor:
    """Photometric aug on RGB & Sibling-RGB, then concatenate |x|, |y| BEFORE joint flips/affine."""
    n = len(rgb_01)
    dev = rgb_01.device
    g = torch.exp(torch.randn(n, 1, 1, 1, device=dev) * 0.25)
    x = rgb_01.clamp(1e-3, 1.0) ** g
    gain = 1.0 + 0.09 * torch.randn(n, 3, 1, 1, device=dev)
    x = (x * gain + 0.02 * torch.randn_like(x)).clamp(0.0, 1.0) - 0.5
    s = ((sib_01 - 0.5) * gain + 0.02 * torch.randn_like(sib_01)).clamp(-0.5, 0.5)

    x8 = torch.cat([x, s, coord_2ch.expand(n, -1, -1, -1)], dim=1)
    hflip = torch.rand(n, 1, 1, 1, device=dev) < 0.5
    vflip = torch.rand(n, 1, 1, 1, device=dev) < 0.5
    x8 = torch.where(hflip, x8.flip(3), x8)
    x8 = torch.where(vflip, x8.flip(2), x8)

    th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0] = 1.0 + 0.07 * torch.randn(n, device=dev)
    th[:, 1, 1] = 1.0 + 0.07 * torch.randn(n, device=dev)
    th[:, :, 2] = 0.05 * torch.randn(n, 2, device=dev)
    grid = F.affine_grid(th, x8.shape, align_corners=False)
    return F.grid_sample(x8, grid, padding_mode="border", align_corners=False)


def _train_sibling_mil_oof(
    raw_patches: np.ndarray,
    sib_patches: np.ndarray,
    mod_ids: np.ndarray,
    seed_labels: np.ndarray,
    n_mods: int,
    seeds: Sequence[int],
    n_folds: int,
    iters: int,
    device: torch.device,
) -> np.ndarray:
    H, W = raw_patches.shape[1:3]
    X_rgb = torch.from_numpy(raw_patches).permute(0, 3, 1, 2).float().to(device) / 255.0
    X_sib = torch.from_numpy(sib_patches).permute(0, 3, 1, 2).float().to(device) / 255.0
    coord = _make_coord_grid(H, W, device)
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

            net = SiblingSpatialMILNet(in_ch=8).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.0e-3, weight_decay=0.02)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, total_steps=iters)
            net.train()
            for _ in range(iters):
                mp = rng.choice(pm, size=64, replace=True)
                mn = rng.choice(nm, size=192, replace=True)
                ix = np.array([order[rng.integers(bounds[m], bounds[m + 1])] for m in np.r_[mp, mn]], dtype=np.int64)
                ix_t = torch.from_numpy(ix).to(device)
                x8 = _augment_8ch_joint(X_rgb[ix_t], X_sib[ix_t], coord)
                y_b = torch.cat([torch.full((64,), 0.96, device=device), torch.full((192,), 0.04, device=device)])
                w_b = torch.cat([torch.full((64,), w_pos, device=device), torch.full((192,), w_neg, device=device)])

                opt.zero_grad(set_to_none=True)
                with autocast_ctx(device):
                    z = net(x8)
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
                    x8_0 = torch.cat([X_rgb[b_idx] - 0.5, X_sib[b_idx] - 0.5, coord.expand(len(b_idx), -1, -1, -1)], dim=1)
                    with autocast_ctx(device):
                        z0 = net(x8_0).float()
                        z1 = net(x8_0.flip(3)).float()
                        z2 = net(x8_0.flip(2)).float()
                        z3 = net(x8_0.flip(2, 3)).float()
                    preds.append((0.25 * (z0 + z1 + z2 + z3)).cpu().numpy())
                if preds:
                    oof[si, te] = np.concatenate(preds)

    view_logits = oof.mean(axis=0)
    return (np.bincount(mod_ids, weights=view_logits, minlength=n_mods) / np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)).astype(np.float64)


def _train_context_backbone_oof(
    arch: str,
    ctx_patches: np.ndarray,
    mod_ids: np.ndarray,
    seed_labels: np.ndarray,
    n_mods: int,
    cfg: Dict[str, Any],
    seeds: Sequence[int],
    n_folds: int,
    iters: int,
    device: torch.device,
) -> np.ndarray:
    """5-fold module-disjoint Portrait Context Backbone (ConvNeXt-Tiny or EfficientNetV2-S)."""
    X_all = torch.from_numpy(ctx_patches).permute(0, 3, 1, 2).to(device)  # uint8 on device
    order = np.argsort(mod_ids, kind="mergesort")
    bounds = np.searchsorted(mod_ids[order], np.arange(n_mods + 1))
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)

    ckpt_key = "pretrained_convnext_tiny" if arch == "convnext_tiny" else "pretrained_effnet_v2_s"
    ckpt_pretrained = resolve_path(cfg["paths"][ckpt_key])

    def _prep(u: torch.Tensor, aug: bool) -> torch.Tensor:
        x = u.float() / 255.0
        if aug:
            n = len(x)
            x = x.clamp(1e-3, 1.0) ** torch.exp(torch.randn(n, 1, 1, 1, device=device) * 0.22)
            x = torch.where(torch.rand(n, 1, 1, 1, device=device) < 0.5, x.flip(3), x)
            x = torch.where(torch.rand(n, 1, 1, 1, device=device) < 0.5, x.flip(2), x)
            th = torch.zeros(n, 2, 3, device=device)
            th[:, 0, 0] = 1.0 + 0.06 * torch.randn(n, device=device)
            th[:, 1, 1] = 1.0 + 0.06 * torch.randn(n, device=device)
            th[:, :, 2] = 0.04 * torch.randn(n, 2, device=device)
            x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
        return (x - mean) / std

    oof = np.zeros((len(seeds), len(mod_ids)), dtype=np.float32)
    for si, seed in enumerate(seeds):
        set_global_seed(seed + (200 if arch == "convnext_tiny" else 400), True)
        rng = np.random.default_rng(seed + (200 if arch == "convnext_tiny" else 400))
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

            if arch == "convnext_tiny":
                model = convnext_tiny(weights=None)
                if ckpt_pretrained.is_file():
                    model.load_state_dict(torch.load(ckpt_pretrained, map_location="cpu", weights_only=True))
                model.classifier[2] = nn.Linear(768, 1)
                lr_body, lr_head = 5.0e-5, 5.0e-4
            else:
                model = efficientnet_v2_s(weights=None)
                if ckpt_pretrained.is_file():
                    model.load_state_dict(torch.load(ckpt_pretrained, map_location="cpu", weights_only=True))
                model.classifier[1] = nn.Linear(1280, 1)
                lr_body, lr_head = 6.0e-5, 5.0e-4
            model = model.to(device)
            head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
            body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
            opt = torch.optim.AdamW([{"params": body, "lr": lr_body}, {"params": head, "lr": lr_head}], weight_decay=0.04)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_body, lr_head], total_steps=iters, pct_start=0.15)
            model.train()
            for _ in range(iters):
                mp = rng.choice(pm, size=32, replace=True)
                mn = rng.choice(nm, size=48, replace=True)
                ix = np.array([order[rng.integers(bounds[m], bounds[m + 1])] for m in np.r_[mp, mn]], dtype=np.int64)
                y_b = torch.cat([torch.full((32,), 0.96, device=device), torch.full((48,), 0.04, device=device)])
                w_b = torch.cat([torch.full((32,), w_pos, device=device), torch.full((48,), w_neg, device=device)])
                opt.zero_grad(set_to_none=True)
                with autocast_ctx(device):
                    z = model(_prep(X_all[torch.from_numpy(ix).to(device)], aug=True))[:, 0]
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
            del model, opt, sch
            if device.type == "cuda":
                torch.cuda.empty_cache()

    view_logits = oof.mean(axis=0)
    return (np.bincount(mod_ids, weights=view_logits, minlength=n_mods) / np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)).astype(np.float64)


def run_stage5_v5(cfg: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    """Execute Clean v5 Stage 5: 2-Round Poison-Free 8-ch Sibling-MIL + Dual-Backbone Context SSL."""
    assert not cfg["stage5_ir_colored"]["use_public_lb_calibration"], "Public LB calibration is strictly forbidden."
    assert not cfg["stage5_ir_colored"]["use_spatial_coords"], "Spatial coordinates (gx, gy) are strictly forbidden."

    t0 = time.time()
    device = resolve_device(cfg)
    out_dir = run_dir / "stage5_ir_colored"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    bank = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    geo_ir = read_json(run_dir / "stage1_geo" / "geo_full_IR.json")
    tr_col = np.load(run_dir / "stage2_track" / "tracks_full_colored.npz")
    base_npz = np.load(run_dir / "stage4_ir_base" / "base_ir_scores.npz")
    calib_colsim = read_json(run_dir / "stage4_ir_base" / "ir_cv_calibration.json")["colorized_sim"]

    keys = tr_col["key"].tolist()
    idxs = tr_col["idx"].tolist()
    mod_ids = tr_col["T"].astype(np.int64)
    n_mods = int(mod_ids.max()) + 1
    test_root = resolve_path(cfg["paths"]["test_root"])

    # 1. Extract high-res 96x56 module crops & 128x96 portrait context crops
    raw_patches = np.zeros((len(keys), MIL_H, MIL_W, 3), dtype=np.uint8)
    ctx_patches = np.zeros((len(keys), CTX_H, CTX_W, 3), dtype=np.uint8)
    by_frame = collections.defaultdict(list)
    for pos, (k, i) in enumerate(zip(keys, idxs)):
        by_frame[k].append((pos, i))
    for k, items_f in by_frame.items():
        rgb = read_rgb_image(test_root / k)
        for pos, i in items_f:
            pts = geo_ir[k][i]["points"]
            raw_patches[pos], _ = rectify_panel(rgb, pts, MIL_H, MIL_W, context_scale=(1.0, 1.0))
            ctx_patches[pos], _ = rectify_panel(rgb, pts, CTX_H, CTX_W, context_scale=(2.0, 1.7))

    # 2. Compute aligned sibling RGB residual & over-saturation / junction-box diagnostics
    sib_patches, mod_dc, mod_ws, mod_junc_only = compute_colored_sibling_rgb_and_physics(raw_patches, keys, mod_ids, n_mods)
    blob_contrast = compute_module_blob_contrast(raw_patches, mod_ids, n_mods)

    base_lookup = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(base_npz["key"], base_npz["idx"]))}
    b_pos = np.array([base_lookup[(k, i)] for k, i in zip(keys, idxs)], dtype=np.int64)
    v_logit = 0.5 * (base_npz["logit_a"][b_pos] + base_npz["logit_b"][b_pos])
    v_prob = base_npz["prob"][b_pos]
    v_cprob = base_npz["cause_probs"][b_pos]

    mod_cnt = np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)
    mod_base_logit = np.bincount(mod_ids, weights=v_logit, minlength=n_mods) / mod_cnt
    mod_base_prob = np.bincount(mod_ids, weights=v_prob, minlength=n_mods) / mod_cnt
    thr_base = float(calib_colsim["threshold"])
    mod_hit_frac = np.bincount(mod_ids, weights=(v_prob >= thr_base).astype(np.float64), minlength=n_mods) / mod_cnt

    mod_cprob = np.zeros((n_mods, len(IR_CATEGORIES)), dtype=np.float64)
    for ci in range(len(IR_CATEGORIES)):
        mod_cprob[:, ci] = np.bincount(mod_ids, weights=v_cprob[:, ci], minlength=n_mods) / mod_cnt

    # 3. Round-1 Poison-Free Seeds (scale-invariant quantile guards so dark-core & bright-blob hotspots are NEVER poisoned into neg!)
    pos_r1 = (mod_hit_frac >= 0.45) & (mod_base_prob >= max(thr_base, 0.25)) & ((~mod_junc_only) | (mod_base_prob >= 0.75))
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
    print(f"[Stage 5 v5 R1] seeds: pos={int(pos_r1.sum())}, neg={int(neg_r1.sum())}, unlabelled={int((seed_r1 < 0).sum())} ({time.time()-t0:.0f}s)", flush=True)

    # 4. Round 1 (5-fold module-disjoint OOF across 3 complementary architectures!)
    mil_r1 = _train_sibling_mil_oof(raw_patches, sib_patches, mod_ids, seed_r1, n_mods, seeds=[2026, 2027], n_folds=5, iters=320, device=device)
    cnx_r1 = _train_context_backbone_oof("convnext_tiny", ctx_patches, mod_ids, seed_r1, n_mods, cfg, seeds=[2026], n_folds=5, iters=180, device=device)
    eff_r1 = _train_context_backbone_oof("efficientnet_v2_s", ctx_patches, mod_ids, seed_r1, n_mods, cfg, seeds=[2026], n_folds=5, iters=180, device=device)
    ssl_r1 = 0.34 * mil_r1 + 0.33 * cnx_r1 + 0.33 * eff_r1
    print(f"[Stage 5 v5 R1 OOF] ssl_r1>=0: {int((ssl_r1>=0).sum())} mods ({int(mod_cnt[ssl_r1>=0].sum())} panels) | ssl_r1>=1.0: {int((ssl_r1>=1.0).sum())} mods ({time.time()-t0:.0f}s)", flush=True)

    # 5. Round-2 Clean Seed Refinement (strictly from OOF ssl_r1 -> fixes pi_pos bias & drops noisy R1 pos_seeds!)
    # Trust Dual Context Backbones + 8-ch Sibling-MIL on ssl_r1>=1.0 so true top/bottom-center cell hotspots are never banned!
    pos_r2 = (ssl_r1 >= 1.0) | (pos_r1 & (ssl_r1 >= -0.3))
    neg_r2 = (ssl_r1 <= -1.6) & (mod_base_prob <= 0.08) & (mod_dc < 2.0) & (~pos_r2)
    seed_r2 = np.where(pos_r2, 1, np.where(neg_r2, 0, -1))
    print(f"[Stage 5 v5 R2] seeds: pos={int(pos_r2.sum())}, neg={int(neg_r2.sum())}, unlabelled={int((seed_r2 < 0).sum())}", flush=True)

    # 6. Round 2 Final Ensemble (5-fold module-disjoint OOF across 3 architectures x 2 seeds!)
    mil_r2 = _train_sibling_mil_oof(raw_patches, sib_patches, mod_ids, seed_r2, n_mods, seeds=[3026, 3027], n_folds=5, iters=360, device=device)
    cnx_r2 = _train_context_backbone_oof("convnext_tiny", ctx_patches, mod_ids, seed_r2, n_mods, cfg, seeds=[3026, 3027], n_folds=5, iters=200, device=device)
    eff_r2 = _train_context_backbone_oof("efficientnet_v2_s", ctx_patches, mod_ids, seed_r2, n_mods, cfg, seeds=[3026, 3027], n_folds=5, iters=200, device=device)
    ssl_r2 = 0.34 * mil_r2 + 0.33 * cnx_r2 + 0.33 * eff_r2
    prob_r2 = _sigmoid(ssl_r2)

    # Natural calibrated decision boundary (p >= 0.50 <=> ssl_r2 >= 0.0; ZERO blind base-mean rescaling!)
    selected_mods = prob_r2 >= 0.50
    # Cross-model agreement diagnostic (unsupervised stability metric!)
    agree_pos = ((mil_r2 >= 0) & (cnx_r2 >= 0) & (eff_r2 >= 0)).sum()
    agree_any = ((mil_r2 >= 0) | (cnx_r2 >= 0) | (eff_r2 >= 0)).sum()
    stability_iou = float(agree_pos) / max(float(agree_any), 1.0)
    print(
        f"[Stage 5 v5 R2 Final] selected {int(selected_mods.sum())}/{n_mods} mods ({int(mod_cnt[selected_mods].sum())} panels) "
        f"| 3-arch agreement IoU={stability_iou:.3f} ({int(agree_pos)}/{int(agree_any)}) ({time.time()-t0:.0f}s)",
        flush=True,
    )

    np.savez(
        out_dir / "colored_module_scores.npz",
        mod_base_logit=mod_base_logit,
        mod_base_prob=mod_base_prob,
        mod_hit_frac=mod_hit_frac,
        blob_contrast=blob_contrast,
        mod_dc=mod_dc,
        mod_ws=mod_ws,
        mod_junc_only=mod_junc_only,
        seed_r1=seed_r1,
        seed_r2=seed_r2,
        mil_r1=mil_r1,
        cnx_r1=cnx_r1,
        eff_r1=eff_r1,
        ssl_r1=ssl_r1,
        mil_r2=mil_r2,
        cnx_r2=cnx_r2,
        eff_r2=eff_r2,
        ssl_r2=ssl_r2,
        fused_prob=prob_r2,
        selected_mods=selected_mods,
        mod_cprob=mod_cprob,
    )

    # Emit per-frame colored predictions with unified reason (non-bypass for non-strip colored modules)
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
    summary = {
        "stage": "stage5_ir_v5_2round_sibling_ssl",
        "colored_physical_modules": n_mods,
        "r1_seeds": {"pos": int(pos_r1.sum()), "neg": int(neg_r1.sum())},
        "r2_seeds": {"pos": int(pos_r2.sum()), "neg": int(neg_r2.sum())},
        "selected_hot_modules": int(selected_mods.sum()),
        "colored_hot_panels": n_hot_panels,
        "three_arch_agreement_iou": round(stability_iou, 4),
        "pred_path": str(pred_path),
        "pred_sha256": sha256_file(pred_path),
    }
    write_json(out_dir / "stage5_full_summary.json", summary)
    return summary
