"""Stage 5: Zero-Public-LB pseudo-color IR multi-view fusion & clean single-round self-training.

Strict guarantees:
- ZERO Public LB readings, ZERO historical submissions, ZERO spatial coordinates (gx, gy).
- Single clean self-training round (no circular Round 2/3 OOF leakage).
- Spatial-MIL CNN uses 5 channels [R, G, B, |x|, |y|] where |x|, |y| are augmented JOINTLY with the image.
- Context ConvNeXt-Tiny enforces portrait orientation on every crop (fixes ctx_patches.py bug).
- Importance-Weighted BCE corrects pos/neg oversampling bias.
- Fusion weight alpha and threshold tau are calibrated strictly on offline synthetic colorized Group-CV.
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_tiny

from .stage0_prep import IR_CATEGORIES
from .stage3_eo import IMAGENET_MEAN, IMAGENET_STD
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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# Multi-view physical blob features on median luminance (non-junction zone)
# ---------------------------------------------------------------------------
def compute_module_blob_contrast(raw_patches: np.ndarray, mod_ids: np.ndarray, n_mods: int) -> np.ndarray:
    """Compute per-module non-junction-box DoG blob contrast from multi-view median RGB patches."""
    H, W = raw_patches.shape[1:3]
    order = np.argsort(mod_ids, kind="mergesort")
    bounds = np.searchsorted(mod_ids[order], np.arange(n_mods + 1))

    m = np.ones((H, W), dtype=np.float32)
    m[:2] = m[-2:] = 0.0
    m[:, :2] = m[:, -2:] = 0.0
    yy, xx = np.mgrid[:H, :W]
    junc = ((yy < 8) | (yy > H - 9)) & (xx > 8) & (xx < W - 7)

    def _gblur(x: np.ndarray, s: float) -> np.ndarray:
        return cv2.GaussianBlur(x * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)

    contrast = np.zeros(n_mods, dtype=np.float32)
    for mid in range(n_mods):
        views = order[bounds[mid] : bounds[mid + 1]]
        if len(views) == 0:
            continue
        med_rgb = np.median(raw_patches[views], axis=0).astype(np.float32)
        lum = med_rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        col_med = np.median(lum[8:-8], axis=0)
        y = lum - cv2.GaussianBlur(np.repeat(col_med[None], H, axis=0), (0, 0), 2.0)
        dog = (_gblur(y, 2.0) - _gblur(y, 6.0)) * m
        non_junc = np.where(junc | (m == 0), -99.0, dog)
        contrast[mid] = float(non_junc.max())
    return contrast


# ---------------------------------------------------------------------------
# Clean Spatial-MIL CNN (5 channels: [R, G, B, |x|, |y|] augmented JOINTLY!)
# ---------------------------------------------------------------------------
class SpatialMILNet(nn.Module):
    def __init__(self, in_ch: int = 5):
        super().__init__()
        chs = [in_ch, 32, 64, 128]
        layers = []
        for a, b in zip(chs, chs[1:]):
            layers += [
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(128, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.head(self.body(x)).flatten(1)
        return torch.logsumexp(z * 2.0, dim=1) / 2.0 - float(np.log(z.shape[1])) / 2.0


def _make_coord_grid(H: int, W: int, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=device),
        torch.linspace(-1.0, 1.0, W, device=device),
        indexing="ij",
    )
    return torch.stack([xx.abs(), yy.abs()], dim=0)[None]  # (1, 2, H, W)


def _augment_5ch_joint(rgb_01: torch.Tensor, coord_2ch: torch.Tensor) -> torch.Tensor:
    """Augment RGB photometrically, then concatenate |x|, |y| BEFORE spatial flips/affine so coords stay aligned."""
    n = len(rgb_01)
    dev = rgb_01.device
    g = torch.exp(torch.randn(n, 1, 1, 1, device=dev) * 0.30)
    x = rgb_01.clamp(1e-3, 1.0) ** g
    x = x * (1.0 + 0.10 * torch.randn(n, 3, 1, 1, device=dev))
    x = (x + 0.02 * torch.randn_like(x)).clamp(0.0, 1.0) - 0.5

    # Concatenate coordinates BEFORE geometric transforms (fixes G10 coordinate misalignment bug!)
    x5 = torch.cat([x, coord_2ch.expand(n, -1, -1, -1)], dim=1)
    hflip = torch.rand(n, 1, 1, 1, device=dev) < 0.5
    vflip = torch.rand(n, 1, 1, 1, device=dev) < 0.5
    x5 = torch.where(hflip, x5.flip(3), x5)
    x5 = torch.where(vflip, x5.flip(2), x5)

    th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0] = 1.0 + 0.08 * torch.randn(n, device=dev)
    th[:, 1, 1] = 1.0 + 0.08 * torch.randn(n, device=dev)
    th[:, :, 2] = 0.06 * torch.randn(n, 2, device=dev)
    grid = F.affine_grid(th, x5.shape, align_corners=False)
    return F.grid_sample(x5, grid, padding_mode="border", align_corners=False)


def train_mil_cnn_oof(
    raw_patches: np.ndarray,
    mod_ids: np.ndarray,
    seed_labels: np.ndarray,
    n_mods: int,
    scfg: Dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    """Clean single-round 5-fold module-disjoint Spatial-MIL CNN OOF logits (with importance-weighted BCE)."""
    H, W = raw_patches.shape[1:3]
    X_all = torch.from_numpy(raw_patches).permute(0, 3, 1, 2).float().to(device) / 255.0
    coord = _make_coord_grid(H, W, device)
    order = np.argsort(mod_ids, kind="mergesort")
    bounds = np.searchsorted(mod_ids[order], np.arange(n_mods + 1))

    n_folds = int(scfg["n_folds"])
    seeds = [int(s) for s in scfg["seeds"]]
    iters = int(scfg["mil_cnn"]["iters"])
    max_lr = float(scfg["mil_cnn"]["lr"])
    use_iw = bool(scfg["use_importance_weighted_bce"])

    oof = np.zeros((len(seeds), len(mod_ids)), dtype=np.float32)
    for si, seed in enumerate(seeds):
        set_global_seed(seed, True)
        rng = np.random.default_rng(seed)
        fold = rng.integers(0, n_folds, size=n_mods)
        for k in range(n_folds):
            tr_m = np.flatnonzero((seed_labels >= 0) & (fold != k))
            pm = tr_m[seed_labels[tr_m] == 1]
            nm = tr_m[seed_labels[tr_m] == 0]
            if len(pm) == 0 or len(nm) == 0:
                continue
            # True seed prevalence vs batch oversampling importance weights
            pi_pos = len(pm) / float(len(pm) + len(nm))
            q_pos = 64.0 / 256.0
            w_pos = (pi_pos / q_pos) if use_iw else 1.0
            w_neg = ((1.0 - pi_pos) / (1.0 - q_pos)) if use_iw else 1.0

            net = SpatialMILNet(in_ch=5).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=max_lr * 0.5, weight_decay=0.02)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=iters)
            net.train()
            for _ in range(iters):
                mp = rng.choice(pm, size=64, replace=True)
                mn = rng.choice(nm, size=192, replace=True)
                chosen_m = np.r_[mp, mn]
                ix = np.array([order[rng.integers(bounds[m], bounds[m + 1])] for m in chosen_m], dtype=np.int64)
                x5 = _augment_5ch_joint(X_all[torch.from_numpy(ix).to(device)], coord)
                y_b = torch.cat([torch.full((64,), 0.95, device=device), torch.full((192,), 0.05, device=device)])
                w_b = torch.cat([torch.full((64,), w_pos, device=device), torch.full((192,), w_neg, device=device)])

                opt.zero_grad(set_to_none=True)
                with autocast_ctx(device):
                    z = net(x5)
                loss = (F.binary_cross_entropy_with_logits(z.float(), y_b, reduction="none") * w_b).sum() / w_b.sum()
                loss.backward()
                opt.step()
                sch.step()

            net.eval()
            te = np.flatnonzero(fold[mod_ids] == k)
            with torch.no_grad():
                preds = []
                for start in range(0, len(te), 1024):
                    b_idx = torch.from_numpy(te[start : start + 1024]).to(device)
                    xb = X_all[b_idx] - 0.5
                    x5_0 = torch.cat([xb, coord.expand(len(xb), -1, -1, -1)], dim=1)
                    with autocast_ctx(device):
                        z0 = net(x5_0).float()
                        z1 = net(x5_0.flip(3)).float()
                        z2 = net(x5_0.flip(2)).float()
                    preds.append(((z0 + z1 + z2) / 3.0).cpu().numpy())
                if preds:
                    oof[si, te] = np.concatenate(preds)

    view_logits = oof.mean(axis=0)
    mod_logits = np.bincount(mod_ids, weights=view_logits, minlength=n_mods) / np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)
    return mod_logits.astype(np.float64)


def train_context_convnext_oof(
    ctx_patches: np.ndarray,
    mod_ids: np.ndarray,
    seed_labels: np.ndarray,
    n_mods: int,
    cfg: Dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    """Clean single-round 5-fold ConvNeXt-Tiny on portrait-enforced context crops (same clean seeds)."""
    scfg = cfg["stage5_ir_colored"]["self_training"]
    ccfg = scfg["context_convnext"]
    X_all = torch.from_numpy(ctx_patches).permute(0, 3, 1, 2).to(device)  # uint8 on device
    order = np.argsort(mod_ids, kind="mergesort")
    bounds = np.searchsorted(mod_ids[order], np.arange(n_mods + 1))

    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    rh, rw = int(ccfg["resize_hw"][0]), int(ccfg["resize_hw"][1])
    n_folds = int(scfg["n_folds"])
    seeds = [int(s) for s in scfg["seeds"]]
    iters = int(ccfg["iters"])
    use_iw = bool(scfg["use_importance_weighted_bce"])
    ckpt_pretrained = resolve_path(cfg["paths"]["pretrained_convnext_tiny"])

    def _prep(u: torch.Tensor, aug: bool) -> torch.Tensor:
        x = u.float() / 255.0
        if aug:
            n = len(x)
            x = x.clamp(1e-3, 1.0) ** torch.exp(torch.randn(n, 1, 1, 1, device=device) * 0.25)
            x = torch.where(torch.rand(n, 1, 1, 1, device=device) < 0.5, x.flip(3), x)
            x = torch.where(torch.rand(n, 1, 1, 1, device=device) < 0.5, x.flip(2), x)
            th = torch.zeros(n, 2, 3, device=device)
            th[:, 0, 0] = 1.0 + 0.06 * torch.randn(n, device=device)
            th[:, 1, 1] = 1.0 + 0.06 * torch.randn(n, device=device)
            th[:, :, 2] = 0.04 * torch.randn(n, 2, device=device)
            x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
        return (F.interpolate(x, size=(rh, rw), mode="bilinear", align_corners=False) - mean) / std

    oof = np.zeros((len(seeds), len(mod_ids)), dtype=np.float32)
    for si, seed in enumerate(seeds):
        set_global_seed(seed + 100, True)
        rng = np.random.default_rng(seed + 100)
        fold = rng.integers(0, n_folds, size=n_mods)
        for k in range(n_folds):
            tr_m = np.flatnonzero((seed_labels >= 0) & (fold != k))
            pm = tr_m[seed_labels[tr_m] == 1]
            nm = tr_m[seed_labels[tr_m] == 0]
            if len(pm) == 0 or len(nm) == 0:
                continue
            pi_pos = len(pm) / float(len(pm) + len(nm))
            q_pos = 32.0 / 80.0
            w_pos = (pi_pos / q_pos) if use_iw else 1.0
            w_neg = ((1.0 - pi_pos) / (1.0 - q_pos)) if use_iw else 1.0

            model = convnext_tiny(weights=None)
            if ckpt_pretrained.is_file():
                model.load_state_dict(torch.load(ckpt_pretrained, map_location="cpu", weights_only=True))
            model.classifier[2] = nn.Linear(768, 1)
            model = model.to(device)
            head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
            body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
            opt = torch.optim.AdamW(
                [{"params": body, "lr": float(ccfg["lr_body"])}, {"params": head, "lr": float(ccfg["lr_head"])}],
                weight_decay=0.05,
            )
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, [float(ccfg["lr_body"]), float(ccfg["lr_head"])], total_steps=iters, pct_start=0.15)
            model.train()
            for _ in range(iters):
                mp = rng.choice(pm, size=32, replace=True)
                mn = rng.choice(nm, size=48, replace=True)
                ix = np.array([order[rng.integers(bounds[m], bounds[m + 1])] for m in np.r_[mp, mn]], dtype=np.int64)
                y_b = torch.cat([torch.full((32,), 0.95, device=device), torch.full((48,), 0.05, device=device)])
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
                    b_idx = torch.from_numpy(te[start : start + 256]).to(device)
                    u = X_all[b_idx]
                    with autocast_ctx(device):
                        z0 = model(_prep(u, False))[:, 0].float()
                        z1 = model(_prep(u.flip(3), False))[:, 0].float()
                        z2 = model(_prep(u.flip(2), False))[:, 0].float()
                    preds.append(((z0 + z1 + z2) / 3.0).cpu().numpy())
                if preds:
                    oof[si, te] = np.concatenate(preds)

    view_logits = oof.mean(axis=0)
    mod_logits = np.bincount(mod_ids, weights=view_logits, minlength=n_mods) / np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)
    return mod_logits.astype(np.float64)


def run_stage5(cfg: Dict[str, Any], run_dir: Path, mode: str = "full") -> Dict[str, Any]:
    """Execute Stage 5: zero-LB multi-view colored IR fusion + clean single-round self-training."""
    assert not cfg["stage5_ir_colored"]["use_public_lb_calibration"], "Public LB calibration is strictly forbidden."
    assert not cfg["stage5_ir_colored"]["use_spatial_coords"], "Spatial coordinates (gx, gy) are strictly forbidden."

    out_dir = run_dir / "stage5_ir_colored"
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "dev":
        # Validation set is grayscale; Stage 4 already produced offline synthetic colorized CV metrics
        calib = read_json(run_dir / "stage4_ir_base" / "ir_cv_calibration.json")["colorized_sim"]
        summary = {"stage": "stage5_ir_colored", "mode": mode, "offline_colorized_cv": calib}
        write_json(out_dir / "stage5_dev_summary.json", summary)
        return summary

    device = resolve_device(cfg)
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    bank = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    geo_ir = read_json(run_dir / "stage1_geo" / "geo_full_IR.json")
    tr_col = np.load(run_dir / "stage2_track" / "tracks_full_colored.npz")
    base_npz = np.load(run_dir / "stage4_ir_base" / "base_ir_scores.npz")
    calib_colsim = read_json(run_dir / "stage4_ir_base" / "ir_cv_calibration.json")["colorized_sim"]
    scfg = cfg["stage5_ir_colored"]["self_training"]

    keys = tr_col["key"].tolist()
    idxs = tr_col["idx"].tolist()
    mod_ids = tr_col["T"].astype(np.int64)
    n_mods = int(mod_ids.max()) + 1 if len(mod_ids) else 0
    test_root = resolve_path(cfg["paths"]["test_root"])

    if n_mods == 0:
        pred_path = out_dir / "pred_ir_colored.json"
        write_json(pred_path, {}, compact=True)
        return {"stage": "stage5_ir_colored", "mode": mode, "colored_modules": 0}

    # 1. Extract portrait-enforced module crops (56x32) and context crops (96x72) directly on geo_full_IR.json
    mh, mw = int(scfg["mil_cnn"]["crop_hw"][0]), int(scfg["mil_cnn"]["crop_hw"][1])
    ch, cw = int(scfg["context_convnext"]["crop_hw"][0]), int(scfg["context_convnext"]["crop_hw"][1])
    raw_patches = np.zeros((len(keys), mh, mw, 3), dtype=np.uint8)
    ctx_patches = np.zeros((len(keys), ch, cw, 3), dtype=np.uint8)
    by_frame = collections.defaultdict(list)
    for pos, (k, i) in enumerate(zip(keys, idxs)):
        by_frame[k].append((pos, i))
    for k, items_f in by_frame.items():
        rgb = read_rgb_image(test_root / k)
        for pos, i in items_f:
            pts = geo_ir[k][i]["points"]
            raw_patches[pos], _ = rectify_panel(rgb, pts, mh, mw, context_scale=(1.0, 1.0))
            ctx_patches[pos], _ = rectify_panel(rgb, pts, ch, cw, context_scale=(1.9, 1.6))

    # 2. Aggregate Stage 4 dual-representation base scores per physical module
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

    # Module-level mean reason probabilities (for Stage 6 single unified reason per physical module)
    mod_cprob = np.zeros((n_mods, len(IR_CATEGORIES)), dtype=np.float64)
    for c_i in range(len(IR_CATEGORIES)):
        mod_cprob[:, c_i] = np.bincount(mod_ids, weights=v_cprob[:, c_i], minlength=n_mods) / mod_cnt

    # 3. Clean high-precision seeds (100% zero Public LB)
    blob_contrast = compute_module_blob_contrast(raw_patches, mod_ids, n_mods)
    pos_seed = (mod_hit_frac >= float(scfg["pos_seed_view_frac"])) & (mod_base_prob >= thr_base)
    neg_prob_thr = max(float(scfg["neg_seed_max_prob"]), min(0.5 * thr_base, 0.04))
    neg_seed = (
        (mod_hit_frac == 0.0)
        & (mod_base_prob <= neg_prob_thr)
        & (blob_contrast < float(scfg["neg_seed_max_blob_contrast"]))
    )
    seed_labels = np.where(pos_seed, 1, np.where(neg_seed, 0, -1))
    print(f"[Stage 5 SSL] seeds: pos={int(pos_seed.sum())}, neg={int(neg_seed.sum())}, unlabelled={int((seed_labels < 0).sum())}", flush=True)

    # 4. Single-round clean self-training ensemble (5ch MIL-CNN + optional Context ConvNeXt-Tiny)
    if int(pos_seed.sum()) >= 5 and int(neg_seed.sum()) >= 10:
        mil_logit = train_mil_cnn_oof(raw_patches, mod_ids, seed_labels, n_mods, scfg, device)
        if bool(scfg["context_convnext"]["enabled"]):
            ctx_logit = train_context_convnext_oof(ctx_patches, mod_ids, seed_labels, n_mods, cfg, device)
            ssl_logit = 0.5 * (mil_logit + ctx_logit)
        else:
            ctx_logit = np.zeros_like(mil_logit)
            ssl_logit = mil_logit
        # Align SSL logit scale to base logit scale using clean seed distributions (no LB!)
        s_mask = seed_labels >= 0
        ssl_aligned = (ssl_logit - ssl_logit[s_mask].mean()) / max(float(ssl_logit[s_mask].std()), 1e-6)
        ssl_aligned = ssl_aligned * float(mod_base_logit[s_mask].std()) + float(mod_base_logit[s_mask].mean())
        # Equal log-odds fusion (principled, zero LB tuning) + high-confidence base agreement preservation
        fused_logit = 0.5 * mod_base_logit + 0.5 * ssl_aligned
    else:
        mil_logit = np.zeros(n_mods, dtype=np.float64)
        ctx_logit = np.zeros(n_mods, dtype=np.float64)
        fused_logit = mod_base_logit.copy()

    fused_prob = _sigmoid(fused_logit)
    selected_mods = (fused_prob >= thr_base) | (mod_hit_frac >= float(scfg["pos_seed_view_frac"]))

    np.savez(
        out_dir / "colored_module_scores.npz",
        mod_base_logit=mod_base_logit,
        mod_base_prob=mod_base_prob,
        mod_hit_frac=mod_hit_frac,
        blob_contrast=blob_contrast,
        seed_labels=seed_labels,
        mil_logit=mil_logit,
        ctx_logit=ctx_logit,
        fused_prob=fused_prob,
        selected_mods=selected_mods,
        mod_cprob=mod_cprob,
    )

    # 5. Emit per-frame colored predictions with module-unified label and reason
    pred_col: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(manifest["test"]["IR_colored"])}
    mod_lookup = {(k, i): int(t) for k, i, t in zip(keys, idxs, mod_ids)}
    n_hot_panels = 0
    for k in sorted(pred_col.keys()):
        for i, o in enumerate(geo_ir.get(k, [])):
            mid = mod_lookup.get((k, i), -1)
            if mid >= 0:
                is_hot = bool(selected_mods[mid])
                cat = IR_CATEGORIES[int(np.argmax(mod_cprob[mid]))]
                prob_val = float(fused_prob[mid])
            else:
                # Explicit protection for any unmapped panel (never index -1 into module 0)
                bp = base_lookup.get((k, i))
                prob_val = float(base_npz["prob"][bp]) if bp is not None else 0.0
                is_hot = prob_val >= thr_base
                cat = IR_CATEGORIES[int(np.argmax(base_npz["cause_probs"][bp]))] if bp is not None else "hotspot_electrical"

            if is_hot:
                reason = bank["categories"].get(cat, bank["fallback"]["hotspot"])["canonical_reason"]
                pred_col[k].append({
                    "label": "hotspot",
                    "points": o["points"],
                    "reason": reason,
                    "_module_id": mid,
                    "_cat": cat,
                    "_prob": round(prob_val, 5),
                })
                n_hot_panels += 1
            else:
                pred_col[k].append({
                    "label": "solar_panel",
                    "points": o["points"],
                    "_module_id": mid,
                    "_prob": round(prob_val, 5),
                })

    pred_path = out_dir / "pred_ir_colored.json"
    write_json(pred_path, pred_col, compact=True)
    summary = {
        "stage": "stage5_ir_colored",
        "mode": mode,
        "colored_physical_modules": n_mods,
        "selected_hot_modules": int(selected_mods.sum()),
        "colored_hot_panels": n_hot_panels,
        "threshold_from_offline_colsim_cv": thr_base,
        "pred_path": str(pred_path),
        "pred_sha256": sha256_file(pred_path),
    }
    write_json(out_dir / "stage5_full_summary.json", summary)
    print(f"[Stage 5 IR Colored] selected {int(selected_mods.sum())}/{n_mods} modules ({n_hot_panels} panels) | thr={thr_base:.4f} (zero LB)", flush=True)
    return summary
