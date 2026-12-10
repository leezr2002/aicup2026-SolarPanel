"""Stage 4: IR dual-representation base classifier + train-validated grayscale domain rules.

Domain bridging (ZERO Public LB):
- Model A (rgb2gray): EfficientNetV2-S on standard RGB2GRAY 3-channel crops.
- Model B (palette_rel): EfficientNetV2-S trained with 50% synthetic palette colorization + LUT inversion
  + relative temperature channels [frame-stretched, frame-z, panel-z].
- Evaluates OOF on BOTH original grayscale validation folds AND synthetic palette-colorized validation folds
  (providing offline colorized calibration data for Stage 5 with zero LB leakage).
- Runs grayscale rules (bypass-diode strip detector + positive-only heat-pattern lookup + track consensus)
  directly on Stage 1's final geo_full_IR.json (eliminates G10's 47 cp=NaN panels).
"""
from __future__ import annotations

import collections
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import evaluate_f1_tiou
from .palette import (
    build_relative_temp_channels,
    colorize_gray_ir,
    ir_to_temperature_gray,
)
from .stage0_prep import IR_CATEGORIES
from .stage3_eo import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    BalancedEpochSampler,
    MultiTaskPanelClassifier,
    make_warmup_cosine_lambda,
)
from .utils import (
    autocast_ctx,
    make_worker_init_fn,
    pad_resize_panel,
    read_json,
    read_rgb_image,
    rectify_panel,
    resolve_device,
    resolve_path,
    set_global_seed,
    sha256_file,
    write_json,
)

RECT_H, RECT_W = 192, 128


# ---------------------------------------------------------------------------
# Grayscale domain rules: bypass-diode strip detector + heat-pattern lookup
# ---------------------------------------------------------------------------
def _strip_profiles(crops_u8: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = torch.from_numpy(np.ascontiguousarray(crops_u8)).to(device).float()
    y = x[:, 10:-10, 6:-6]
    y = torch.where(y > 8.0, y, torch.nan)
    ok = (~y.isnan()).float().mean(dim=(1, 2))

    def _blk(a: torch.Tensor) -> torch.Tensor:
        h = a.shape[1] // 6
        b = torch.stack([torch.nanmedian(a[:, i * h : (i + 1) * h], dim=1).values for i in range(6)], dim=1)
        w = (b.shape[2] // 2) * 2
        return b[:, :, :w].reshape(len(b), 6, w // 2, 2).nanmean(dim=-1)

    return _blk(y).cpu().numpy(), _blk(y.transpose(1, 2)).cpu().numpy(), ok.cpu().numpy()


def _strip_score(b: np.ndarray) -> np.ndarray:
    n = b.shape[2]
    prof = np.nanmedian(b, axis=1)
    best = np.zeros((len(b), 4), dtype=np.float64)
    bad = np.isnan(b).any(axis=(1, 2))
    g = 2
    w_edge = 5
    for k in range(int(0.2 * n), int(0.8 * n) + 1):
        f = k / float(n)
        if 0.46 < f < 0.54:
            continue
        l, r = prof[:, : k - g], prof[:, k + g :]
        nar, wid = (l, r) if f < 0.5 else (r, l)
        mn, mw = np.median(nar, axis=1), np.median(wid, axis=1)
        d = mn - mw
        s = np.abs(nar - mn[:, None]).mean(axis=1) + np.abs(wid - mw[:, None]).mean(axis=1) + 1.5
        lb = np.median(b[:, :, : k - g], axis=2)
        rb = np.median(b[:, :, k + g :], axis=2)
        db = ((lb - rb) if f < 0.5 else (rb - lb)).min(axis=1)
        edge = prof[:, k + g : k + g + w_edge].mean(axis=1) - prof[:, max(k - g - w_edge, 0) : k - g].mean(axis=1)
        sharp = np.clip(np.abs(edge) / np.maximum(np.abs(d), 1e-3), 0.0, 1.0)
        sc = np.minimum(d, 1.5 * db) / s * sharp
        sc[(d <= 0) | bad] = 0.0
        upd = sc > best[:, 0]
        best[upd] = np.stack([sc, np.full(len(sc), f), d, sharp], axis=1)[upd]
    return best


def detect_bypass_strips(crops_u8: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Compute [score, axis, frac_pos, step, sharpness] for (N, 192, 128) uint8 rectified gray IR crops."""
    R = np.zeros((len(crops_u8), 5), dtype=np.float32)
    for start in range(0, len(crops_u8), batch_size):
        b0, b1, ok = _strip_profiles(crops_u8[start : start + batch_size], device)
        s0, s1 = _strip_score(b0), _strip_score(b1)
        w = s1[:, 0] > s0[:, 0]
        s = np.where(w[:, None], s1, s0)
        s[ok < 0.6] = 0.0
        R[start : start + batch_size] = np.c_[s[:, 0], w.astype(np.float32), s[:, 1:]]
    return R


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = int(3 * sigma)
    coords = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(coords**2) / (2.0 * sigma**2))
    k = k / k.sum()
    x = F.conv2d(x, k[None, None, :, None], padding=(len(k) // 2, 0))
    return F.conv2d(x, k[None, None, None, :], padding=(0, len(k) // 2))


def heat_pattern_descriptors(crops_u8: np.ndarray, device: torch.device, batch_size: int = 256) -> torch.Tensor:
    """High-pass DoG heat-pattern descriptor (N, 600) for same-physical-module lookup (0 / 180 deg)."""
    outs = []
    for start in range(0, len(crops_u8), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(crops_u8[start : start + batch_size])).to(device).float()[:, None]
        m = (x > 8.0).float()
        m = -F.max_pool2d(-m, 7, 1, 3)
        n_fn = lambda s: _gaussian_blur_2d(x * m, s) / _gaussian_blur_2d(m, s).clamp_min(0.05)
        d = ((n_fn(3.0) - n_fn(16.0)) * m)[:, :, 6:-6, 6:-6]
        d = F.adaptive_avg_pool2d(d, (30, 20)).flatten(1).clamp(-25.0, 60.0)
        outs.append(d)
    return torch.cat(outs, dim=0)


def _unit_norm(d: torch.Tensor) -> torch.Tensor:
    d = d - d.mean(dim=1, keepdim=True)
    return d / d.norm(dim=1, keepdim=True).clamp_min(1e-3)


def match_gray_heat_patterns(
    train_crops_u8: np.ndarray,
    train_y: np.ndarray,
    train_groups: np.ndarray,
    test_crops_u8: np.ndarray,
    test_tracks: np.ndarray,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Positive-only track-level heat-pattern lookup against training IR panels (0 / 180 deg)."""
    Dt = heat_pattern_descriptors(train_crops_u8, device)
    De = heat_pattern_descriptors(test_crops_u8, device)
    u_tr, inv = np.unique(test_tracks, return_inverse=True)
    counts = np.bincount(inv)
    M = torch.zeros((len(u_tr), De.shape[1]), device=device)
    M.index_add_(0, torch.from_numpy(inv).to(device), De)
    M = M / torch.from_numpy(counts).to(device, dtype=torch.float32)[:, None]

    Tn = _unit_norm(Dt)
    R180 = _unit_norm(Dt.view(-1, 30, 20).flip(1, 2).flatten(1))
    qe = _unit_norm(M)
    amp = M.amax(dim=1).cpu().numpy()
    yt = torch.from_numpy(train_y).to(device)
    g04_hot = torch.from_numpy((train_groups == "G04") & (train_y == 1)).to(device)

    hc = np.zeros(len(u_tr), dtype=np.float32)
    nc = np.zeros(len(u_tr), dtype=np.float32)
    share = np.zeros(len(u_tr), dtype=np.float32)
    g04_share = np.zeros(len(u_tr), dtype=np.float32)
    k_nn = min(15, len(train_y))

    for start in range(0, len(u_tr), 256):
        c = torch.maximum(qe[start : start + 256] @ Tn.T, qe[start : start + 256] @ R180.T)
        hc[start : start + 256] = c[:, yt == 1].max(dim=1).values.cpu().numpy() if (yt == 1).any() else 0.0
        nc[start : start + 256] = c[:, yt == 0].max(dim=1).values.cpu().numpy() if (yt == 0).any() else 0.0
        top = c.topk(k_nn, dim=1).indices
        share[start : start + 256] = yt[top].float().mean(dim=1).cpu().numpy()
        g04_share[start : start + 256] = g04_hot[top].float().mean(dim=1).cpu().numpy()

    # Map back to per-panel arrays aligned with test_crops_u8
    return {
        "hc": hc[inv],
        "nc": nc[inv],
        "share": share[inv],
        "g04_share": g04_share[inv],
        "amp": amp[inv],
        "n_views": counts[inv],
    }


# ---------------------------------------------------------------------------
# Dual-representation IR dataset & trainer
# ---------------------------------------------------------------------------
class IRBaseDataset(torch.utils.data.Dataset):
    """Memmap-backed IR dataset serving 'rgb2gray' or 'palette_rel' 320x320 crops (Windows spawn safe)."""
    def __init__(
        self,
        crops_gray_path: Path,
        crops_rel_path: Path,
        labels: np.ndarray,
        cat_ids: np.ndarray,
        rep_mode: str,
        palette_rgb: np.ndarray,
        lut: np.ndarray,
        palette_aug_prob: float,
        augment: bool,
        seed: int,
    ):
        self.crops_gray_path = str(crops_gray_path)
        self.crops_rel_path = str(crops_rel_path)
        self._mm_gray = None
        self._mm_rel = None
        self._rng = None
        self.labels = labels
        self.cat_ids = cat_ids
        self.rep_mode = rep_mode
        self.palette_rgb = palette_rgb
        self.lut = lut
        self.palette_aug_prob = float(palette_aug_prob)
        self.augment = bool(augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        if self._mm_gray is None:
            self._mm_gray = np.load(self.crops_gray_path, mmap_mode="r")
            self._mm_rel = np.load(self.crops_rel_path, mmap_mode="r")
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            w_seed = (self.seed + wi.id * 9973) if wi is not None else self.seed
            self._rng = np.random.default_rng(w_seed)
        idx = int(idx)
        rng = self._rng
        if self.rep_mode == "rgb2gray":
            g = np.asarray(self._mm_gray[idx])
            if self.augment and rng.random() < self.palette_aug_prob:
                col_rgb = colorize_gray_ir(g, self.palette_rgb, rng=rng, jitter=True)
                g = cv2.cvtColor(col_rgb, cv2.COLOR_RGB2GRAY)
            img = np.repeat(g[..., None], 3, axis=-1).astype(np.float32) / 255.0
        else:
            if self.augment and rng.random() < self.palette_aug_prob:
                g = np.asarray(self._mm_gray[idx])
                col_rgb = colorize_gray_ir(g, self.palette_rgb, rng=rng, jitter=True)
                g_inv, _ = ir_to_temperature_gray(col_rgb, self.lut)
                rel = build_relative_temp_channels(g_inv, [g_inv])[0]
                img = rel.astype(np.float32) / 255.0
            else:
                img = np.asarray(self._mm_rel[idx]).astype(np.float32) / 255.0

        if self.augment:
            if rng.random() < 0.5:
                img = img[:, ::-1].copy()
            if rng.random() < 0.5:
                img = img[::-1, :].copy()
            if rng.random() < 0.5:
                img = np.clip(img * float(rng.uniform(0.85, 1.15)) + float(rng.uniform(-0.05, 0.05)), 0.0, 1.0)
        return torch.from_numpy(img.transpose(2, 0, 1)).float(), float(self.labels[idx]), int(self.cat_ids[idx])


def _extract_ir_train_caches(records: Sequence[Dict[str, Any]], size: int, lut: np.ndarray, out_dir: Path):
    p_gray = out_dir / "ir_train_gray.npy"
    p_rel = out_dir / "ir_train_rel.npy"
    p_rect = out_dir / "ir_train_rect.npy"
    meta_npz = out_dir / "ir_train_meta.npz"
    meta_json = out_dir / "ir_train_meta.json"
    if p_gray.is_file() and p_rel.is_file() and p_rect.is_file() and meta_npz.is_file() and meta_json.is_file():
        d = np.load(meta_npz)
        meta = read_json(meta_json)
        return p_gray, p_rel, np.load(p_rect, mmap_mode="r"), d["labels"], d["cat_ids"], meta["items"]

    cat_to_id = {c: i for i, c in enumerate(IR_CATEGORIES)}
    total_n = sum(len(r["objects"]) for r in records)
    out_dir.mkdir(parents=True, exist_ok=True)
    mm_g = np.lib.format.open_memmap(p_gray.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(total_n, size, size))
    mm_r = np.lib.format.open_memmap(p_rel.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(total_n, size, size, 3))
    mm_rect = np.lib.format.open_memmap(p_rect.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(total_n, RECT_H, RECT_W))
    labels, cat_ids, items = [], [], []
    cursor = 0
    for rec in records:
        rgb = read_rgb_image(resolve_path(rec["rel_image_path"]))
        g_frame, _ = ir_to_temperature_gray(rgb, lut)
        frame_pad_crops = []
        start_c = cursor
        for obj in rec["objects"]:
            pad_g = pad_resize_panel(g_frame, obj["points"], size=size)
            rect_g, _ = rectify_panel(g_frame, obj["points"], RECT_H, RECT_W)
            frame_pad_crops.append(pad_g)
            mm_g[cursor] = pad_g
            mm_rect[cursor] = rect_g
            cursor += 1
            y = 1 if obj["label"] == "hotspot" else 0
            cid = cat_to_id.get(obj.get("reason_category"), -1) if y == 1 else -1
            labels.append(y)
            cat_ids.append(cid)
            items.append((rec["image_id"], int(obj["object_index"]), rec["group"]))
        if frame_pad_crops:
            rels = build_relative_temp_channels(g_frame, frame_pad_crops)
            for k_r, rel in enumerate(rels):
                mm_r[start_c + k_r] = rel
    mm_g.flush(); mm_r.flush(); mm_rect.flush()
    del mm_g, mm_r, mm_rect
    p_gray.with_suffix(".tmp.npy").replace(p_gray)
    p_rel.with_suffix(".tmp.npy").replace(p_rel)
    p_rect.with_suffix(".tmp.npy").replace(p_rect)

    la = np.array(labels, dtype=np.int64)
    ca = np.array(cat_ids, dtype=np.int64)
    np.savez(meta_npz, labels=la, cat_ids=ca)
    write_json(meta_json, {"items": items}, compact=True)
    return p_gray, p_rel, np.load(p_rect, mmap_mode="r"), la, ca, items


def _train_one_ir_model(
    crops_gray_path: Path,
    crops_rel_path: Path,
    labels: np.ndarray,
    cat_ids: np.ndarray,
    train_idx: np.ndarray,
    rep_mode: str,
    palette_rgb: np.ndarray,
    lut: np.ndarray,
    cfg: Dict[str, Any],
    device: torch.device,
    seed: int,
    ckpt_path: Path,
) -> Path:
    if ckpt_path.is_file():
        return ckpt_path
    set_global_seed(seed, cfg["project"]["deterministic"])
    icfg = cfg["stage4_ir_base"]
    pos_idx = train_idx[labels[train_idx] == 1]
    neg_idx = train_idx[labels[train_idx] == 0]

    model = MultiTaskPanelClassifier(
        n_categories=len(IR_CATEGORIES),
        pretrained_path=resolve_path(cfg["paths"]["pretrained_effnet_v2_s"]),
        freeze_bn=bool(icfg["freeze_bn_stats"]),
    ).to(device)
    epochs = int(icfg["epochs"])
    bs = int(icfg["batch_size"])
    reason_w = float(icfg["reason_loss_weight"])
    pal_prob = float(icfg["train_palette_aug_prob"])
    bb_lr = float(icfg.get("backbone_lr", 3e-5))
    hd_lr = float(icfg.get("head_lr", 1.5e-4))
    wd = float(icfg.get("weight_decay", 1e-4))
    samples_per_epoch = int(icfg.get("samples_per_epoch", 6144))
    ratio = icfg.get("sampling_ratio_normal_to_anom", [1.0, 0.6])
    opt = torch.optim.AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": bb_lr},
            {"params": list(model.anomaly_head.parameters()) + list(model.reason_head.parameters()), "lr": hd_lr},
        ],
        weight_decay=wd,
    )
    sampler = BalancedEpochSampler(neg_idx, pos_idx, samples_per_epoch, (float(ratio[0]), float(ratio[1])), seed=seed)
    n_workers = int(cfg["project"]["num_workers"])
    ds = IRBaseDataset(
        crops_gray_path, crops_rel_path, labels, cat_ids,
        rep_mode=rep_mode, palette_rgb=palette_rgb, lut=lut,
        palette_aug_prob=pal_prob, augment=True, seed=seed + 1013,
    )
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=bs,
        sampler=sampler,
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(n_workers > 0),
        worker_init_fn=make_worker_init_fn(seed),
    )
    total_steps = max(len(dl) * epochs, 1)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, make_warmup_cosine_lambda(total_steps))
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps = 0.0, 0
        for x, y, c in dl:
            x = (x.to(device, non_blocking=True) - mean) / std
            y = y.to(device, dtype=torch.float32, non_blocking=True)
            c = c.to(device, dtype=torch.long, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device):
                logit, cause_logits = model(x)
            loss_anom = F.binary_cross_entropy_with_logits(logit.float(), y * 0.96 + 0.02)
            known = (c >= 0) & (y > 0.5)
            loss_cause = F.cross_entropy(cause_logits[known].float(), c[known]) if known.any() else logit.sum() * 0.0
            loss = loss_anom + reason_w * loss_cause
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            tot_loss += float(loss.detach())
            steps += 1
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(f"[Stage 4 IR {rep_mode} s={seed}] ep {ep}/{epochs} loss={tot_loss/max(steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    del dl, ds, sampler
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    del model, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def _load_ir_models(ckpt_paths: Sequence[Path], device: torch.device) -> List[nn.Module]:
    models = []
    for p in ckpt_paths:
        m = MultiTaskPanelClassifier(len(IR_CATEGORIES), pretrained_path=None, freeze_bn=True).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def _predict_ir_models(
    models: Sequence[nn.Module],
    imgs_3ch_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ensemble (logits [N], cause_probs [N, 3]) with 2-way horizontal flip TTA."""
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    n = len(imgs_3ch_u8)
    logits = np.zeros(n, dtype=np.float64)
    cprobs = np.zeros((n, len(IR_CATEGORIES)), dtype=np.float64)
    for start in range(0, n, batch_size):
        b = np.asarray(imgs_3ch_u8[start : start + batch_size])
        x = torch.from_numpy(b.transpose(0, 3, 1, 2)).float().to(device) / 255.0
        x = (x - mean) / std
        l_acc = torch.zeros(len(b), device=device)
        c_acc = torch.zeros((len(b), len(IR_CATEGORIES)), device=device)
        for m in models:
            with autocast_ctx(device):
                l0, c0 = m(x)
                l1, c1 = m(x.flip(3))
            l_acc += 0.5 * (l0.float() + l1.float()) / len(models)
            c_acc += 0.5 * (c0.float().softmax(-1) + c1.float().softmax(-1)) / len(models)
        logits[start : start + batch_size] = l_acc.cpu().numpy()
        cprobs[start : start + batch_size] = c_acc.cpu().numpy()
    return logits, cprobs


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _calibrate_ir_threshold(
    records: Sequence[Dict[str, Any]],
    items: Sequence[Tuple[str, int, str]],
    probs: np.ndarray,
) -> Dict[str, Any]:
    gt_by_img = {r["image_id"]: r["objects"] for r in records}
    by_img: Dict[str, List[Tuple[int, float]]] = collections.defaultdict(list)
    for pos, (img_id, obj_idx, _) in enumerate(items):
        by_img[img_id].append((obj_idx, float(probs[pos])))

    flat_probs, flat_gt, flat_cat = [], [], []
    for r in records:
        pmap = dict(by_img[r["image_id"]])
        for o in r["objects"]:
            flat_probs.append(pmap.get(int(o["object_index"]), 0.0))
            is_h = 1 if o["label"] == "hotspot" else 0
            flat_gt.append(is_h)
            flat_cat.append(o.get("reason_category") if is_h else None)
    fp_arr = np.asarray(flat_probs, dtype=np.float64)
    fg_arr = np.asarray(flat_gt, dtype=np.int64)
    cat_masks = {c: np.array([x == c for x in flat_cat], dtype=bool) for c in IR_CATEGORIES}

    cands = sorted(set(np.r_[
        np.linspace(0.04, 0.95, 92),
        np.array([0.96, 0.97, 0.98, 0.99]),
        np.quantile(probs, [0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]),
    ].tolist()))

    ranked = []
    for thr in cands:
        if thr < 0.04:
            continue
        pred_h = fp_arr >= thr
        tp_h = int(np.sum(pred_h & (fg_arr == 1)))
        fp_h = int(np.sum(pred_h & (fg_arr == 0)))
        fn_h = int(np.sum((~pred_h) & (fg_arr == 1)))
        f1_h = (2.0 * tp_h) / max(2 * tp_h + fp_h + fn_h, 1)
        hits = [int(np.sum(pred_h & m)) for m in cat_masks.values() if m.any()]
        all_ok = int(all(h >= 2 for h in hits)) if hits else 1
        ranked.append(((all_ok, f1_h, thr), float(thr)))
    ranked.sort(reverse=True)
    verify_thrs = [t for _, t in ranked[:5]]

    best = None
    for thr in verify_thrs:
        pred_by_img = {}
        cause_hit: Dict[str, int] = collections.defaultdict(int)
        cause_tot: Dict[str, int] = collections.defaultdict(int)
        for r in records:
            pmap = dict(by_img[r["image_id"]])
            preds = []
            for o in r["objects"]:
                is_hot = pmap.get(int(o["object_index"]), 0.0) >= thr
                preds.append({"label": "hotspot" if is_hot else "solar_panel", "points": o["points"]})
                if o["label"] == "hotspot" and o.get("reason_category"):
                    cause_tot[o["reason_category"]] += 1
                    if is_hot:
                        cause_hit[o["reason_category"]] += 1
            pred_by_img[r["image_id"]] = preds
        res = evaluate_f1_tiou(gt_by_img, pred_by_img)
        hits = [cause_hit[c] for c in IR_CATEGORIES if cause_tot[c] > 0]
        all_ok = int(all(h >= 2 for h in hits)) if hits else 1
        key_sc = (all_ok, res["TIoU_hotspot"], thr)
        if best is None or key_sc > best[0]:
            best = (key_sc, float(thr), res, {c: cause_hit[c] / max(cause_tot[c], 1) for c in cause_tot})
    assert best is not None
    return {
        "threshold": best[1],
        "oof_TIoU_hotspot": best[2]["TIoU_hotspot"],
        "oof_F1_TIoU": best[2]["F1_TIoU"],
        "per_cause_recall": best[3],
    }


def run_stage4(cfg: Dict[str, Any], run_dir: Path, mode: str = "full") -> Dict[str, Any]:
    """Execute Stage 4: dual-rep IR training, Group-CV (+ synthetic colorized CV), and grayscale rules."""
    device = resolve_device(cfg)
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    bank = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    pal_npz = np.load(run_dir / "stage0_prep" / "palette.npz")
    palette_rgb, lut = pal_npz["palette_rgb"], pal_npz["lut"]
    icfg = cfg["stage4_ir_base"]

    out_dir = run_dir / "stage4_ir_base"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ir_recs = manifest["train"]["IR"]
    size = int(icfg["image_size"])
    crops_gray, crops_rel, rect_gray, labels, cat_ids, items = _extract_ir_train_caches(ir_recs, size, lut, out_dir)
    groups_arr = np.array([it[2] for it in items])

    # 1. 3-fold Group-CV for BOTH Model A (rgb2gray) and Model B (palette_rel)
    oof_la_gray = np.zeros(len(items), dtype=np.float64)
    oof_lb_gray = np.zeros(len(items), dtype=np.float64)
    oof_la_colsim = np.zeros(len(items), dtype=np.float64)
    oof_lb_colsim = np.zeros(len(items), dtype=np.float64)
    oof_cp_gray = np.zeros((len(items), len(IR_CATEGORIES)), dtype=np.float64)
    oof_cp_colsim = np.zeros((len(items), len(IR_CATEGORIES)), dtype=np.float64)
    base_seed = int(icfg["seeds"][0])
    sim_rng = np.random.default_rng(base_seed + 999)

    mm_gray = np.load(crops_gray, mmap_mode="r")
    mm_rel = np.load(crops_rel, mmap_mode="r")
    for fold_name, val_groups in sorted(cfg["cv"]["ir_folds"].items()):
        val_mask = np.isin(groups_arr, list(val_groups))
        tr_idx = np.flatnonzero(~val_mask)
        va_idx = np.flatnonzero(val_mask)

        ck_a = _train_one_ir_model(crops_gray, crops_rel, labels, cat_ids, tr_idx, "rgb2gray", palette_rgb, lut, cfg, device, base_seed, ckpt_dir / f"ir_rgb2gray_{fold_name}.pt")
        ck_b = _train_one_ir_model(crops_gray, crops_rel, labels, cat_ids, tr_idx, "palette_rel", palette_rgb, lut, cfg, device, base_seed, ckpt_dir / f"ir_palrel_{fold_name}.pt")

        # Chunked OOF inference (low peak RAM for both original gray and synthetic colorized views)
        ma = _load_ir_models([ck_a], device)
        mb = _load_ir_models([ck_b], device)
        for c_start in range(0, len(va_idx), 256):
            sub = va_idx[c_start : c_start + 256]
            g_sub = np.asarray(mm_gray[sub])
            r_sub = np.asarray(mm_rel[sub])
            la, ca = _predict_ir_models(ma, np.repeat(g_sub[..., None], 3, axis=-1), device)
            lb, cb = _predict_ir_models(mb, r_sub, device)
            oof_la_gray[sub] = la
            oof_lb_gray[sub] = lb
            oof_cp_gray[sub] = 0.5 * (ca + cb)

            col_g3, col_r3 = [], []
            for g_one in g_sub:
                col_rgb = colorize_gray_ir(g_one, palette_rgb, rng=sim_rng, jitter=False)
                g_cv = cv2.cvtColor(col_rgb, cv2.COLOR_RGB2GRAY)
                col_g3.append(np.repeat(g_cv[..., None], 3, axis=-1))
                g_inv, _ = ir_to_temperature_gray(col_rgb, lut)
                col_r3.append(build_relative_temp_channels(g_inv, [g_inv])[0])
            la_c, ca_c = _predict_ir_models(ma, np.stack(col_g3, axis=0), device)
            lb_c, cb_c = _predict_ir_models(mb, np.stack(col_r3, axis=0), device)
            oof_la_colsim[sub] = la_c
            oof_lb_colsim[sub] = lb_c
            oof_cp_colsim[sub] = 0.5 * (ca_c + cb_c)
        del ma, mb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_prob_gray = _sigmoid(0.5 * (oof_la_gray + oof_lb_gray))
    oof_prob_colsim = _sigmoid(0.5 * (oof_la_colsim + oof_lb_colsim))
    calib_gray = _calibrate_ir_threshold(ir_recs, items, oof_prob_gray)
    calib_colsim = _calibrate_ir_threshold(ir_recs, items, oof_prob_colsim)
    np.savez(
        out_dir / "ir_oof_scores.npz",
        la_gray=oof_la_gray,
        lb_gray=oof_lb_gray,
        la_colsim=oof_la_colsim,
        lb_colsim=oof_lb_colsim,
        cprobs_gray=oof_cp_gray,
        cprobs_colsim=oof_cp_colsim,
        labels=labels,
        cat_ids=cat_ids,
        groups=groups_arr,
    )
    write_json(out_dir / "ir_cv_calibration.json", {"gray": calib_gray, "colorized_sim": calib_colsim})

    if mode == "dev":
        summary = {"stage": "stage4_ir_base", "mode": mode, "calib_gray": calib_gray, "calib_colsim": calib_colsim}
        write_json(out_dir / "stage4_dev_summary.json", summary)
        return summary

    # 2. Full-data multi-seed training (Model A + Model B)
    all_idx = np.arange(len(items), dtype=np.int64)
    full_a = [
        _train_one_ir_model(crops_gray, crops_rel, labels, cat_ids, all_idx, "rgb2gray", palette_rgb, lut, cfg, device, int(s), ckpt_dir / f"ir_rgb2gray_full_s{s}.pt")
        for s in icfg["seeds"]
    ]
    full_b = [
        _train_one_ir_model(crops_gray, crops_rel, labels, cat_ids, all_idx, "palette_rel", palette_rgb, lut, cfg, device, int(s), ckpt_dir / f"ir_palrel_full_s{s}.pt")
        for s in icfg["seeds"]
    ]

    # 3. Inference on ALL test IR panels in Stage 1's final geo_full_IR.json (ZERO geo1/geo2 mismatch!)
    geo_ir = read_json(run_dir / "stage1_geo" / "geo_full_IR.json")
    colored_set = set(manifest["test"]["IR_colored"])
    test_root = resolve_path(cfg["paths"]["test_root"])

    all_keys, all_idx_in_frame, all_is_col = [], [], []
    all_la, all_lb, all_cprobs = [], [], []
    gray_rect_crops, gray_keys, gray_idxs = [], [], []

    models_a = _load_ir_models(full_a, device)
    models_b = _load_ir_models(full_b, device)
    for k in sorted(geo_ir.keys()):
        objs = geo_ir[k]
        if not objs:
            continue
        rgb = read_rgb_image(test_root / k)
        is_col = k in colored_set
        g_cv = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        g_inv, _ = ir_to_temperature_gray(rgb, lut)

        pad_a_list, pad_b_gray_list = [], []
        for i, o in enumerate(objs):
            pad_a = pad_resize_panel(g_cv, o["points"], size=size)
            pad_a_list.append(np.repeat(pad_a[..., None], 3, axis=-1))
            pad_b_gray_list.append(pad_resize_panel(g_inv, o["points"], size=size))
            if not is_col:
                rg, _ = rectify_panel(g_inv, o["points"], RECT_H, RECT_W)
                gray_rect_crops.append(rg)
                gray_keys.append(k)
                gray_idxs.append(i)

        pad_a_arr = np.stack(pad_a_list, axis=0)
        pad_b_arr = np.stack(build_relative_temp_channels(g_inv, pad_b_gray_list), axis=0)
        la, ca = _predict_ir_models(models_a, pad_a_arr, device)
        lb, cb = _predict_ir_models(models_b, pad_b_arr, device)
        cprob = 0.5 * (ca + cb)

        for i in range(len(objs)):
            all_keys.append(k)
            all_idx_in_frame.append(i)
            all_is_col.append(is_col)
        all_la.append(la)
        all_lb.append(lb)
        all_cprobs.append(cprob)
    del models_a, models_b
    if device.type == "cuda":
        torch.cuda.empty_cache()

    la_arr = np.concatenate(all_la) if all_la else np.zeros(0)
    lb_arr = np.concatenate(all_lb) if all_lb else np.zeros(0)
    cp_arr = np.concatenate(all_cprobs) if all_cprobs else np.zeros((0, len(IR_CATEGORIES)))
    base_prob = _sigmoid(0.5 * (la_arr + lb_arr))

    base_scores_path = out_dir / "base_ir_scores.npz"
    np.savez(
        base_scores_path,
        key=np.array(all_keys),
        idx=np.array(all_idx_in_frame, dtype=np.int64),
        is_colored=np.array(all_is_col, dtype=bool),
        logit_a=la_arr,
        logit_b=lb_arr,
        prob=base_prob,
        cause_probs=cp_arr,
    )

    # 4. Grayscale IR rules (directly on geo_full_IR.json + tracks_full_gray.npz, zero NaNs!)
    gt_npz = np.load(run_dir / "stage2_track" / "tracks_full_gray.npz")
    tr_lookup = {(str(k), int(i)): int(t) for k, i, t in zip(gt_npz["key"], gt_npz["idx"], gt_npz["T"])}
    score_lookup = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(all_keys, all_idx_in_frame))}

    pred_gray: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_ir.keys()) if k not in colored_set}
    gr_rules = icfg["gray_rules"]
    thr_gray = float(calib_gray["threshold"])

    if gray_rect_crops:
        g_crops_arr = np.stack(gray_rect_crops, axis=0)
        g_tracks = np.array([tr_lookup.get((k, i), -(pos + 1)) for pos, (k, i) in enumerate(zip(gray_keys, gray_idxs))], dtype=np.int64)
        # Assign unique non-negative IDs to any unmapped panel (should be 0 since Stage 2 runs on geo_full_IR)
        next_tid = int(g_tracks.max()) + 1 if (g_tracks >= 0).any() else 0
        for pos in range(len(g_tracks)):
            if g_tracks[pos] < 0:
                g_tracks[pos] = next_tid
                next_tid += 1

        g_pos = np.array([score_lookup[(k, i)] for k, i in zip(gray_keys, gray_idxs)], dtype=np.int64)
        g_prob = base_prob[g_pos]
        g_cprob = cp_arr[g_pos]

        # Track-averaged base probability & consensus
        u_tr, inv = np.unique(g_tracks, return_inverse=True)
        tr_cnt = np.bincount(inv)
        tr_prob = (np.bincount(inv, g_prob) / np.maximum(tr_cnt, 1))[inv]
        tr_hit_frac = (np.bincount(inv, (g_prob >= thr_gray).astype(np.float64)) / np.maximum(tr_cnt, 1))[inv]

        # Rule A: Bypass-diode strip detector (validated on G03)
        S_strip = detect_bypass_strips(g_crops_arr, device)
        tol1, tol2 = float(gr_rules["strip_pos_thirds_tol"][0]), float(gr_rules["strip_pos_thirds_tol"][1])
        is_strip = (
            (S_strip[:, 0] > float(gr_rules["strip_score_thr"]))
            & (S_strip[:, 3] >= float(gr_rules["strip_step_thr"]))
            & ((np.abs(S_strip[:, 2] - 1.0 / 3.0) < tol1) | (np.abs(S_strip[:, 2] - 2.0 / 3.0) < tol2))
        )

        # Rule B: Positive-only heat-pattern lookup (validated via leave-one-group-out; NO match_norm deletion)
        hm = match_gray_heat_patterns(rect_gray, labels, groups_arr, g_crops_arr, g_tracks, device)
        match_hot = (
            (hm["share"] >= float(gr_rules["match_hot_min_share"]))
            & (hm["hc"] >= float(gr_rules["match_hot_min_corr"]))
            & (hm["amp"] > float(gr_rules["match_hot_min_amp"]))
            & ((hm["n_views"] >= int(gr_rules["match_hot_min_views"])) | (hm["hc"] > hm["nc"]))
        )
        # Single-view close-up guard: require >= min_views OR base classifier support OR co-occurring strong match
        strong_frames = {k for k, q in zip(gray_keys, match_hot & (g_prob >= thr_gray)) if q}
        match_hot &= (
            (hm["n_views"] >= int(gr_rules["match_hot_min_views"]))
            | (g_prob >= thr_gray)
            | np.array([k in strong_frames for k in gray_keys], dtype=bool)
        )
        is_g04_crack = hm["g04_share"] >= 0.50

        # Rule C: Base classifier + track consensus
        base_hot = (tr_prob >= thr_gray) | (
            (tr_cnt[inv] >= int(gr_rules["track_consensus_min_views"]))
            & (tr_hit_frac >= float(gr_rules["track_consensus_min_frac"]))
        )
        keep_hot = is_strip | match_hot | base_hot

        # Pack per-frame predictions (with track_id & reason category for Stage 6 module-level unification)
        for pos, (k, i) in enumerate(zip(gray_keys, gray_idxs)):
            o = geo_ir[k][i]
            if keep_hot[pos]:
                if is_strip[pos]:
                    cat = "hotspot_bypass"
                elif is_g04_crack[pos]:
                    cat = "hotspot_module_crack"
                else:
                    cat = IR_CATEGORIES[int(np.argmax(g_cprob[pos]))]
                reason = bank["categories"].get(cat, bank["fallback"]["hotspot"])["canonical_reason"]
                pred_gray[k].append({
                    "label": "hotspot",
                    "points": o["points"],
                    "reason": reason,
                    "_track_id": int(g_tracks[pos]),
                    "_cat": cat,
                    "_prob": round(float(g_prob[pos]), 5),
                    "_cause_probs": [round(float(x), 5) for x in g_cprob[pos]],
                })
            else:
                pred_gray[k].append({
                    "label": "solar_panel",
                    "points": o["points"],
                    "_track_id": int(g_tracks[pos]),
                    "_prob": round(float(g_prob[pos]), 5),
                })

    pred_gray_path = out_dir / "pred_ir_gray.json"
    write_json(pred_gray_path, pred_gray, compact=True)
    n_gray_hot = sum(1 for v in pred_gray.values() for o in v if o["label"] == "hotspot")
    summary = {
        "stage": "stage4_ir_base",
        "mode": mode,
        "calib_gray": calib_gray,
        "calib_colsim": calib_colsim,
        "gray_hot_count": n_gray_hot,
        "pred_gray_path": str(pred_gray_path),
        "base_scores_path": str(base_scores_path),
        "pred_gray_sha256": sha256_file(pred_gray_path),
    }
    write_json(out_dir / "stage4_full_summary.json", summary)
    print(f"[Stage 4 IR Base] gray CV thr={thr_gray:.4f} (OOF TIoU_hot={calib_gray['oof_TIoU_hotspot']:.4f}) | colsim OOF={calib_colsim['oof_TIoU_hotspot']:.4f} | test gray hot={n_gray_hot}", flush=True)
    return summary
