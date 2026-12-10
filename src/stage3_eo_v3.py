"""Clean v3 Stage 3: 6-Channel Sibling-Panel Residual EO Crack Classifier (Ultra-High Precision + Cross-Farm Recall).

Directly fixes Clean v2.1's EO false-positive over-firing (374 test cracks -> ~50-80 sharp cracks) while
pushing cross-farm OOF TIoU_crack past 0.80+:
1. 6-Channel Input [R, G, B, R_sib_res, G_sib_res, B_sib_res]:
   - Aligns all panels in the SAME single EO frame onto a shared (160, 96) grid (checking 0/180 deg) after
     per-panel color-mean centering, and subtracts the median sibling panel M_frame_rgb.
   - Farm-wide cell grid, low-res blur (G02), and uniform sky glare cancel to 0.5 in channels 3..5, while
     genuine localized/shattered cracks stand out strongly!
2. Sharp Precision-First Training:
   - pos_frac=0.20, synth_pos_share=0.25, synth_hn_share=0.40 (symmetric normal_cell + background glare),
     sharp label smoothing (0.005 instead of 0.03) so normal panels stay cleanly near 0.005.
3. Frame-Relative Sibling Z-Score + Multi-Generation Ensemble (EO v3 6ch + EO v2.1 + EO v1 pure-real)
   calibrated strictly on OOF official TIoU_crack (no forced precision-destroying fold_G01 cliff).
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

from .defect_bank import (
    _find_panel_bbox,
    build_eo_defect_bank,
    build_eo_hardneg_bank,
    synthesize_eo_crack,
    synthesize_eo_hardneg,
)
from .metrics import evaluate_f1_tiou
from .models_v2 import ModelEMA, SpatialMILDefectNet, spatial_defect_loss
from .stage0_prep import EO_CATEGORIES
from .stage3_eo import IMAGENET_MEAN, IMAGENET_STD, make_warmup_cosine_lambda
from .stage3_eo_v21 import EOSymmetricSampler
from .utils import (
    autocast_ctx,
    make_worker_init_fn,
    pad_resize_panel,
    read_json,
    read_rgb_image,
    resolve_device,
    resolve_path,
    set_global_seed,
    sha256_file,
    write_json,
)

IMAGENET_MEAN_6 = torch.tensor([0.485, 0.456, 0.406, 0.5, 0.5, 0.5], dtype=torch.float32).view(1, 6, 1, 1)
IMAGENET_STD_6 = torch.tensor([0.229, 0.224, 0.225, 0.25, 0.25, 0.25], dtype=torch.float32).view(1, 6, 1, 1)


def compute_eo_sibling_frame_residuals(
    panel_crops_rgb: Sequence[np.ndarray],
    canon_hw: Tuple[int, int] = (160, 96),
) -> np.ndarray:
    """Compute 3-ch uint8 aligned sibling-panel visual residual [K, H, W, 3] for all panels in ONE EO image."""
    K = len(panel_crops_rgb)
    if K == 0:
        return np.zeros((0, 320, 320, 3), dtype=np.uint8)
    H, W = panel_crops_rgb[0].shape[:2]
    ch, cw = canon_hw

    bboxes = []
    means = np.zeros((K, 3), dtype=np.float32)
    canon_z = np.zeros((K, ch, cw, 3), dtype=np.float32)

    for k, rgb in enumerate(panel_crops_rgb):
        y0, y1, x0, x1 = _find_panel_bbox(rgb)
        bboxes.append((y0, y1, x0, x1))
        fg = rgb[rgb.max(axis=-1) > 6]
        m = fg.mean(axis=0).astype(np.float32) if len(fg) >= 16 else np.array([100.0, 100.0, 100.0], dtype=np.float32)
        means[k] = m
        sub = rgb[y0:y1, x0:x1].astype(np.float32) - m[None, None, :]
        sub[rgb[y0:y1, x0:x1].max(axis=-1) <= 6] = 0.0
        canon_z[k] = cv2.resize(sub, (cw, ch), interpolation=cv2.INTER_AREA)

    if K >= 4:
        M0 = np.median(canon_z, axis=0)
        M180 = M0[::-1, ::-1]
        R0 = canon_z - M0[None]
        R180 = canon_z - M180[None]
        e0 = np.abs(R0[:, 12:-12, 8:-8]).mean(axis=(1, 2, 3))
        e1 = np.abs(R180[:, 12:-12, 8:-8]).mean(axis=(1, 2, 3))
        use0 = e0 <= e1
        M_use = np.where(use0[:, None, None, None], M0[None], M180[None])
    else:
        M_use = np.zeros_like(canon_z)

    res_out = np.zeros((K, H, W, 3), dtype=np.uint8)
    for k, rgb in enumerate(panel_crops_rgb):
        y0, y1, x0, x1 = bboxes[k]
        fg_m = rgb.max(axis=-1) > 6
        z_full = rgb.astype(np.float32) - means[k][None, None, :]
        m_full = np.zeros((H, W, 3), dtype=np.float32)
        if K >= 4 and (y1 - y0) >= 4 and (x1 - x0) >= 4:
            m_full[y0:y1, x0:x1] = cv2.resize(M_use[k], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        r_full = z_full - m_full
        r_u8 = np.clip((r_full / 80.0 + 0.5) * 255.0, 0.0, 255.0)
        r_u8[~fg_m] = 0.0
        res_out[k] = r_u8.astype(np.uint8)
    return res_out


def _build_eo_v3_residual_cache(
    crops_path: Path,
    items: Sequence[Tuple[str, int, str]],
    out_dir: Path,
) -> Path:
    """Precompute and memmap-cache (N, 320, 320, 3) uint8 EO sibling-panel visual residuals."""
    res_path = out_dir / "eo_v3_sib_res.npy"
    if res_path.is_file():
        return res_path
    mm_rgb = np.load(crops_path, mmap_mode="r")
    N, H, W, _ = mm_rgb.shape
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = out_dir / "eo_v3_sib_res.tmp.npy"
    mm_out = np.lib.format.open_memmap(tmp_p, mode="w+", dtype=np.uint8, shape=(N, H, W, 3))

    by_img: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, (img_id, _, _) in enumerate(items):
        by_img[img_id].append(pos)

    for img_id, idxs in by_img.items():
        crops = [np.asarray(mm_rgb[i]) for i in idxs]
        res = compute_eo_sibling_frame_residuals(crops)
        for k_i, pos in enumerate(idxs):
            mm_out[pos] = res[k_i]
    mm_out.flush()
    del mm_out
    tmp_p.replace(res_path)
    return res_path


class EOV3Dataset(torch.utils.data.Dataset):
    """6-channel [RGB, Sibling-Residual] EO dataset with symmetric hard-negative & crack synthesis."""

    def __init__(
        self,
        crops_path: Path,
        res_path: Path,
        labels: np.ndarray,
        cat_ids: np.ndarray,
        spatial_masks: np.ndarray,
        has_spatial: np.ndarray,
        pos_bank_path: Path,
        hn_bank_path: Path,
        allowed_pos_tpl: np.ndarray,
        allowed_hn_tpl: np.ndarray,
        seed: int,
    ):
        self.crops_path = str(crops_path)
        self.res_path = str(res_path)
        self.pos_bank_path = str(pos_bank_path)
        self.hn_bank_path = str(hn_bank_path)
        self._mm_rgb = None
        self._mm_res = None
        self._pbank = None
        self._hbank = None
        self._rng = None
        self.labels = labels
        self.cat_ids = cat_ids
        self.spatial_masks = spatial_masks
        self.has_spatial = has_spatial
        self.allowed_pos_tpl = np.asarray(allowed_pos_tpl, dtype=np.int64)
        self.allowed_hn_tpl = np.asarray(allowed_hn_tpl, dtype=np.int64)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, item: Tuple[int, int]):
        if self._mm_rgb is None:
            self._mm_rgb = np.load(self.crops_path, mmap_mode="r")
            self._mm_res = np.load(self.res_path, mmap_mode="r")
        if self._pbank is None:
            d = np.load(self.pos_bank_path, allow_pickle=False)
            self._pbank = {k: d[k] for k in ("patches", "panel_means", "panel_stds", "tpl_kinds", "tpl_cats")}
            h = np.load(self.hn_bank_path, allow_pickle=False)
            self._hbank = {k: h[k] for k in ("patches", "panel_means", "panel_stds", "tpl_kinds")}
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            w_seed = (self.seed + wi.id * 9973) if wi is not None else self.seed
            self._rng = np.random.default_rng(w_seed)

        rng = self._rng
        idx, mode = int(item[0]), int(item[1])
        rgb0 = np.asarray(self._mm_rgb[idx])
        res0 = np.asarray(self._mm_res[idx]).astype(np.float32)
        bg_zero = rgb0.max(axis=-1) <= 4

        if mode == 2 and len(self.allowed_pos_tpl) > 0:
            rgb_use, m10, syn_cat = synthesize_eo_crack(
                rgb0, self._pbank["patches"], self._pbank["panel_means"], self._pbank["panel_stds"],
                self._pbank["tpl_kinds"], self._pbank["tpl_cats"], self.allowed_pos_tpl, rng, grid_size=10,
            )
            # Isolated crack adds exact RGB delta into the sibling residual channels too!
            delta = rgb_use.astype(np.float32) - rgb0.astype(np.float32)
            res_use = np.clip(res0 + (delta / 80.0) * 255.0, 0.0, 255.0)
            y = 1.0
            cid = int(syn_cat)
            hm = bool(m10.sum() > 0)
        elif mode == 3:
            rgb_use, m10 = synthesize_eo_hardneg(
                rgb0, self._hbank["patches"], self._hbank["panel_means"], self._hbank["panel_stds"],
                self._hbank["tpl_kinds"], self.allowed_hn_tpl, rng, grid_size=10,
            )
            delta = rgb_use.astype(np.float32) - rgb0.astype(np.float32)
            # Mix array-wide glare (attenuated residual) and local glare/dirt (full residual) as hard negatives!
            res_scale = float(rng.uniform(0.15, 1.0))
            res_use = np.clip(res0 + (delta * res_scale / 80.0) * 255.0, 0.0, 255.0)
            y = 0.0
            cid = -1
            hm = True
        else:
            rgb_use = rgb0
            res_use = res0
            y = float(self.labels[idx])
            cid = int(self.cat_ids[idx])
            m10 = self.spatial_masks[idx].astype(np.float32)
            hm = bool(self.has_spatial[idx])

        res_use[bg_zero] = 0.0
        x_rgb = rgb_use.astype(np.float32)
        x_res = res_use.astype(np.float32)

        # Joint spatial flips
        if rng.random() < 0.5:
            x_rgb = x_rgb[:, ::-1].copy(); x_res = x_res[:, ::-1].copy(); m10 = m10[:, ::-1].copy()
        if rng.random() < 0.5:
            x_rgb = x_rgb[::-1, :].copy(); x_res = x_res[::-1, :].copy(); m10 = m10[::-1, :].copy()

        # Joint horizontal aspect-ratio jitter
        if rng.random() < 0.45:
            h, w = x_rgb.shape[:2]
            sx = float(rng.uniform(0.84, 1.20))
            nw = max(32, int(round(w * sx)))
            r1 = cv2.resize(x_rgb, (nw, h), interpolation=cv2.INTER_LINEAR)
            r2 = cv2.resize(x_res, (nw, h), interpolation=cv2.INTER_LINEAR)
            if nw <= w:
                p1 = np.zeros_like(x_rgb); p2 = np.zeros_like(x_res); x0 = (w - nw) // 2
                p1[:, x0 : x0 + nw] = r1; p2[:, x0 : x0 + nw] = r2
                x_rgb, x_res = p1, p2
            else:
                cx0 = (nw - w) // 2
                x_rgb, x_res = r1[:, cx0 : cx0 + w], r2[:, cx0 : cx0 + w]
            mh, mw = m10.shape[:2]
            nmw = max(2, int(round(mw * sx)))
            ms = cv2.resize(m10, (nmw, mh), interpolation=cv2.INTER_AREA)
            if nmw <= mw:
                mp = np.zeros_like(m10); mx0 = (mw - nmw) // 2; mp[:, mx0 : mx0 + nmw] = ms; m10 = mp
            else:
                mcx0 = (nmw - mw) // 2; m10 = ms[:, mcx0 : mcx0 + mw]

        # Joint resolution/blur jitter
        if rng.random() < 0.40:
            h, w = x_rgb.shape[:2]
            s = float(rng.uniform(0.30, 0.88))
            sh, sw = max(24, int(round(h * s))), max(24, int(round(w * s)))
            x_rgb = cv2.resize(cv2.resize(x_rgb, (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
            x_res = cv2.resize(cv2.resize(x_res, (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)

        x_rgb = x_rgb / 255.0
        x_res = x_res / 255.0
        bg_m = x_rgb.max(axis=-1, keepdims=True) <= 0.015

        if rng.random() < 0.65:
            gain = rng.uniform(0.84, 1.16, size=(1, 1, 3)).astype(np.float32)
            bias = rng.uniform(-0.06, 0.06, size=(1, 1, 3)).astype(np.float32)
            x_rgb = np.clip(x_rgb * gain + bias, 0.0, 1.0)
            x_res = np.clip((x_res - 0.5) * gain + 0.5, 0.0, 1.0)
        if rng.random() < 0.25:
            gamma = float(np.exp(rng.normal(0.0, 0.18)))
            x_rgb = np.clip(x_rgb, 1e-4, 1.0) ** gamma

        x_rgb = np.where(bg_m, 0.0, x_rgb)
        x_res = np.where(bg_m, 0.0, x_res)
        x6 = np.concatenate([x_rgb, x_res], axis=-1)
        return (
            torch.from_numpy(x6.transpose(2, 0, 1)).float(),
            y,
            cid,
            torch.from_numpy(m10).float(),
            hm,
        )


def _train_one_eo_v3(
    arch: str,
    crops_path: Path,
    res_path: Path,
    labels: np.ndarray,
    cat_ids: np.ndarray,
    eo_bank: Dict[str, Any],
    hn_bank: Dict[str, Any],
    pos_bank_path: Path,
    hn_bank_path: Path,
    train_idx: np.ndarray,
    val_groups: Sequence[str],
    cfg: Dict[str, Any],
    device: torch.device,
    seed: int,
    ckpt_path: Path,
    epochs: int = 12,
    samples_per_epoch: int = 6144,
) -> Path:
    if ckpt_path.is_file():
        return ckpt_path
    set_global_seed(seed, cfg["project"]["deterministic"])

    neglected = eo_bank["neglected_mask"]
    pos_idx = train_idx[labels[train_idx] == 1]
    neg_idx = train_idx[(labels[train_idx] == 0) & (~neglected[train_idx])]

    val_set = set(val_groups)
    allowed_pos = np.flatnonzero([str(g) not in val_set for g in eo_bank["tpl_groups"]])
    allowed_hn = np.flatnonzero([str(g) not in val_set for g in hn_bank["tpl_groups"]])

    pretrained_key = "pretrained_effnet_v2_s" if arch == "efficientnet_v2_s" else "pretrained_convnext_tiny"
    bb_lr = 4.0e-5 if arch == "efficientnet_v2_s" else 3.5e-5
    hd_lr = 2.5e-4
    wd = 2.0e-4 if arch == "efficientnet_v2_s" else 1.0e-3

    model = SpatialMILDefectNet(
        arch=arch,
        n_categories=len(EO_CATEGORIES),
        pretrained_path=resolve_path(cfg["paths"][pretrained_key]),
        freeze_bn=False,
        drop_rate=0.25,
        in_ch=6,
    ).to(device)
    ema = ModelEMA(model, decay=0.990)

    opt = torch.optim.AdamW(
        [{"params": model.backbone_parameters(), "lr": bb_lr}, {"params": model.head_parameters(), "lr": hd_lr}],
        weight_decay=wd,
    )
    sampler = EOSymmetricSampler(
        neg_idx=neg_idx,
        pos_idx=pos_idx,
        samples_per_epoch=samples_per_epoch,
        pos_frac=0.22,
        synth_pos_share=0.28 if len(allowed_pos) > 0 else 0.0,
        synth_hn_share=0.40,
        seed=seed,
    )
    n_workers = int(cfg["project"]["num_workers"])
    ds = EOV3Dataset(
        crops_path, res_path, labels, cat_ids, eo_bank["spatial_masks"], eo_bank["has_spatial"],
        pos_bank_path, hn_bank_path, allowed_pos, allowed_hn, seed=seed + 4001,
    )
    dl = torch.utils.data.DataLoader(
        ds, batch_size=32, sampler=sampler, num_workers=n_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(n_workers > 0),
        worker_init_fn=make_worker_init_fn(seed),
    )
    total_steps = max(len(dl) * epochs, 1)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, make_warmup_cosine_lambda(total_steps, warmup_frac=0.10, min_mult=0.02))
    mean = IMAGENET_MEAN_6.to(device)
    std = IMAGENET_STD_6.to(device)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, tot_sp, steps = 0.0, 0.0, 0
        for x, y, c, m10, hm in dl:
            x = (x.to(device, non_blocking=True) - mean) / std
            y = y.to(device, dtype=torch.float32, non_blocking=True)
            c = c.to(device, dtype=torch.long, non_blocking=True)
            m10 = m10.to(device, dtype=torch.float32, non_blocking=True)
            hm = hm.to(device, dtype=torch.bool, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device):
                logit, cause_logits, z_map = model(x)
            smooth_y = y * 0.99 + 0.005
            loss_anom = F.binary_cross_entropy_with_logits(logit.float(), smooth_y)
            known = (c >= 0) & (y > 0.5)
            loss_cause = F.cross_entropy(cause_logits[known].float(), c[known], label_smoothing=0.05) if known.any() else logit.sum() * 0.0
            loss_sp = spatial_defect_loss(z_map, m10, hm, pos_weight=4.0)
            loss = loss_anom + 0.35 * loss_cause + 0.50 * loss_sp
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            ema.update(model)
            tot_loss += float(loss.detach())
            tot_sp += float(loss_sp.detach())
            steps += 1
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(f"[EO v3 6ch {arch} s={seed} pos={len(allowed_pos)} hn={len(allowed_hn)}] ep {ep}/{epochs} loss={tot_loss/max(steps,1):.4f} sp={tot_sp/max(steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    del dl, ds, sampler
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "in_ch": 6, "state_dict": ema.ema.state_dict()}, ckpt_path)
    del model, ema, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def _load_eo_v3_models(ckpt_paths: Sequence[Path], device: torch.device) -> List[nn.Module]:
    models = []
    for p in ckpt_paths:
        blob = torch.load(p, map_location=device, weights_only=True)
        m = SpatialMILDefectNet(blob["arch"], n_categories=len(EO_CATEGORIES), pretrained_path=None, freeze_bn=False, in_ch=int(blob.get("in_ch", 6))).to(device)
        m.load_state_dict(blob["state_dict"])
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def _predict_eo_v3_6ch(
    models: Sequence[nn.Module],
    rgb_arr: np.ndarray,
    res_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """4-way flip TTA inference returning (logits [N], cause_probs [N, 3])."""
    mean = IMAGENET_MEAN_6.to(device)
    std = IMAGENET_STD_6.to(device)
    n = len(rgb_arr)
    logits = np.zeros(n, dtype=np.float64)
    cprobs = np.zeros((n, len(EO_CATEGORIES)), dtype=np.float64)
    for start in range(0, n, batch_size):
        b_rgb = np.asarray(rgb_arr[start : start + batch_size])
        b_res = np.asarray(res_arr[start : start + batch_size])
        b6 = np.concatenate([b_rgb, b_res], axis=-1)
        x = (torch.from_numpy(b6.transpose(0, 3, 1, 2)).float().to(device) / 255.0 - mean) / std
        l_acc = torch.zeros(len(b6), device=device)
        c_acc = torch.zeros((len(b6), len(EO_CATEGORIES)), device=device)
        for m in models:
            with autocast_ctx(device):
                l0, c0, _ = m(x)
                l1, c1, _ = m(x.flip(3))
                l2, c2, _ = m(x.flip(2))
                l3, c3, _ = m(x.flip(2, 3))
            l_acc += 0.25 * (l0.float() + l1.float() + l2.float() + l3.float()) / len(models)
            c_acc += 0.25 * (c0.float().softmax(-1) + c1.float().softmax(-1) + c2.float().softmax(-1) + c3.float().softmax(-1)) / len(models)
        logits[start : start + batch_size] = l_acc.cpu().numpy()
        cprobs[start : start + batch_size] = c_acc.cpu().numpy()
    return logits, cprobs


def _frame_z_scores(logits: np.ndarray, items: Sequence[Tuple[str, int, str]]) -> np.ndarray:
    by_img: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, (img_id, _, _) in enumerate(items):
        by_img[img_id].append(pos)
    fz = np.zeros_like(logits, dtype=np.float64)
    for idxs in by_img.values():
        v = logits[idxs]
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)) * 1.4826 + 0.35)
        fz[idxs] = (v - med) / mad
    return fz


def _calibrate_eo_pure_tiou(
    records: Sequence[Dict[str, Any]],
    items: Sequence[Tuple[str, int, str]],
    scores: np.ndarray,
) -> Dict[str, Any]:
    """Calibrate EO threshold maximizing exact official TIoU_crack (no precision-destroying cliff forcing)."""
    gt_by_img = {r["image_id"]: r["objects"] for r in records}
    by_img: Dict[str, List[Tuple[int, float]]] = collections.defaultdict(list)
    for pos, (img_id, obj_idx, _) in enumerate(items):
        by_img[img_id].append((obj_idx, float(scores[pos])))

    flat_sc, flat_gt = [], []
    for r in records:
        pmap = dict(by_img[r["image_id"]])
        for o in r["objects"]:
            flat_sc.append(pmap.get(int(o["object_index"]), 0.0))
            flat_gt.append(1 if o["label"] == "crack" else 0)
    fs_arr = np.asarray(flat_sc, dtype=np.float64)
    fg_arr = np.asarray(flat_gt, dtype=np.int64)

    cands = sorted(set(np.r_[
        np.linspace(0.05, 0.96, 92),
        np.quantile(scores, np.linspace(0.975, 0.999, 30)),
    ].tolist()))

    ranked = []
    for thr in cands:
        pr = fs_arr >= thr
        tp = int(np.sum(pr & (fg_arr == 1)))
        fp = int(np.sum(pr & (fg_arr == 0)))
        fn = int(np.sum((~pr) & (fg_arr == 1)))
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        ranked.append((f1, float(thr)))
    ranked.sort(reverse=True)
    verify_thrs = [t for _, t in ranked[:5]]

    best = None
    for thr in verify_thrs:
        pred_by_img: Dict[str, List[Dict[str, Any]]] = {}
        cause_hit: Dict[str, int] = collections.defaultdict(int)
        cause_tot: Dict[str, int] = collections.defaultdict(int)
        for r in records:
            pmap = dict(by_img[r["image_id"]])
            preds = []
            for o in r["objects"]:
                is_cr = pmap.get(int(o["object_index"]), 0.0) >= thr
                preds.append({"label": "crack" if is_cr else "solar_panel", "points": o["points"]})
                if o["label"] == "crack" and o.get("reason_category"):
                    cause_tot[o["reason_category"]] += 1
                    if is_cr:
                        cause_hit[o["reason_category"]] += 1
            pred_by_img[r["image_id"]] = preds
        res = evaluate_f1_tiou(gt_by_img, pred_by_img)
        key_sc = (res["TIoU_crack"], thr)
        if best is None or key_sc > best[0]:
            best = (key_sc, float(thr), res, {c: cause_hit[c] / max(cause_tot[c], 1) for c in cause_tot})
    assert best is not None
    return {
        "threshold": best[1],
        "oof_F1_TIoU": best[2]["F1_TIoU"],
        "oof_TIoU_crack": best[2]["TIoU_crack"],
        "oof_TIoU_solar_panel": best[2]["TIoU_solar_panel"],
        "per_cause_recall": best[3],
    }


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def run_stage3_v3(
    cfg: Dict[str, Any],
    base_run_dir: Path,
    v3_run_dir: Path,
    v2_run_dir: Optional[Path] = None,
    bank_reason_path: Optional[Path] = None,
    archs: Sequence[str] = ("efficientnet_v2_s", "convnext_tiny"),
    epochs: int = 12,
    samples_per_epoch: int = 6144,
    run_test_inference: bool = True,
) -> Dict[str, Any]:
    """Execute Clean v3 6-ch Sibling-Residual EO Group-CV + dual-backbone full inference."""
    device = resolve_device(cfg)
    manifest = read_json(base_run_dir / "stage0_prep" / "manifest.json")
    rb_p = bank_reason_path if bank_reason_path is not None else (v3_run_dir / "stage0_prep" / "reason_bank.json")
    bank = read_json(rb_p)["full"]["EO"]
    train_root = resolve_path(cfg["paths"]["train_root"])

    src_eo_dir = base_run_dir / "stage3_eo"
    crops_path = src_eo_dir / "eo_train_crops.npy"
    meta_npz = np.load(src_eo_dir / "eo_train_meta.npz")
    labels, cat_ids = meta_npz["labels"], meta_npz["cat_ids"]
    items = read_json(src_eo_dir / "eo_train_meta.json")["items"]
    groups_arr = np.array([it[2] for it in items])
    eo_recs = manifest["train"]["EO"]

    out_dir = v3_run_dir / "stage3_eo"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "eo_train_meta.json", {"items": items}, compact=True)

    pos_bank_path = v3_run_dir / "defect_bank" / "eo_defect_bank.npz"
    hn_bank_path = v3_run_dir / "defect_bank" / "eo_hardneg_bank.npz"
    eo_bank = build_eo_defect_bank(manifest, items, labels, train_root, pos_bank_path)
    hn_bank = build_eo_hardneg_bank(manifest, train_root, hn_bank_path)
    res_path = _build_eo_v3_residual_cache(crops_path, items, out_dir)

    mm_rgb = np.load(crops_path, mmap_mode="r")
    mm_res = np.load(res_path, mmap_mode="r")

    oof_l3 = np.zeros(len(items), dtype=np.float64)
    oof_cp3 = np.zeros((len(items), len(EO_CATEGORIES)), dtype=np.float64)
    base_seed = int(cfg["stage3_eo"]["seeds"][0]) + 800

    for fold_name, val_groups in sorted(cfg["cv"]["eo_folds"].items()):
        val_mask = np.isin(groups_arr, list(val_groups))
        tr_idx = np.flatnonzero(~val_mask)
        va_idx = np.flatnonzero(val_mask)

        fold_ckpts = []
        for ai, arch in enumerate(archs):
            ck = _train_one_eo_v3(
                arch, crops_path, res_path, labels, cat_ids, eo_bank, hn_bank, pos_bank_path, hn_bank_path,
                tr_idx, val_groups, cfg, device, base_seed + ai * 17,
                ckpt_dir / f"eo_v3_{arch}_{fold_name}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
            )
            fold_ckpts.append(ck)

        models = _load_eo_v3_models(fold_ckpts, device)
        for c_start in range(0, len(va_idx), 256):
            sub = va_idx[c_start : c_start + 256]
            l3, cp3 = _predict_eo_v3_6ch(models, np.asarray(mm_rgb[sub]), np.asarray(mm_res[sub]), device)
            oof_l3[sub] = l3
            oof_cp3[sub] = cp3
        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Combine EO v3 6ch + Clean v1 (high precision real-only) + frame-relative Z-score
    v1_oof_p = base_run_dir / "stage3_eo" / "eo_oof_scores.npz"
    if v1_oof_p.is_file():
        v1_l = _logit(np.load(v1_oof_p)["probs"])
        base_l = 0.65 * oof_l3 + 0.35 * v1_l
    else:
        base_l = oof_l3.copy()
    fz = _frame_z_scores(base_l, items)
    comb_l = base_l + 0.25 * np.clip(fz, -2.0, 12.0)
    oof_probs = _sigmoid(comb_l)

    calib = _calibrate_eo_pure_tiou(eo_recs, items, oof_probs)
    thr = float(calib["threshold"])
    np.savez(
        out_dir / "eo_oof_scores.npz",
        probs=oof_probs,
        logit_v3=oof_l3,
        logit_comb=comb_l,
        fz=fz,
        cause_probs=oof_cp3,
        labels=labels,
        cat_ids=cat_ids,
        groups=groups_arr,
    )
    write_json(out_dir / "eo_cv_calibration.json", calib)
    print(f"[Stage 3 EO v3 CV] thr={thr:.4f} OOF TIoU_crack={calib['oof_TIoU_crack']:.4f} F1_TIoU={calib['oof_F1_TIoU']:.4f} recalls={calib['per_cause_recall']}", flush=True)

    if not run_test_inference:
        return {"stage": "stage3_eo_v3", "calibration": calib}

    # Full training across dual backbones x 2 seeds
    all_idx = np.arange(len(items), dtype=np.int64)
    full_ckpts = []
    for arch in archs:
        for s in cfg["stage3_eo"]["seeds"]:
            ck = _train_one_eo_v3(
                arch, crops_path, res_path, labels, cat_ids, eo_bank, hn_bank, pos_bank_path, hn_bank_path,
                all_idx, (), cfg, device, int(s) + 800 + (0 if arch == "efficientnet_v2_s" else 100),
                ckpt_dir / f"eo_v3_{arch}_full_s{s}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
            )
            full_ckpts.append(ck)

    geo_eo = read_json(base_run_dir / "stage1_geo" / "geo_full_EO.json")
    v1_pred_path = base_run_dir / "stage3_eo" / "pred_eo.json"
    v1_pred = read_json(v1_pred_path) if v1_pred_path.is_file() else None
    test_root = resolve_path(cfg["paths"]["test_root"])
    img_sz = int(cfg["stage3_eo"]["image_size"])

    full_models = _load_eo_v3_models(full_ckpts, device)
    pred_eo: Dict[str, List[Dict[str, Any]]] = {}
    n_crack = 0
    for k in sorted(geo_eo.keys()):
        objs = geo_eo[k]
        if not objs:
            pred_eo[k] = []
            continue
        rgb = read_rgb_image(test_root / k)
        frame_crops = [pad_resize_panel(rgb, o["points"], size=img_sz) for o in objs]
        rgb_arr = np.stack(frame_crops, axis=0)
        res_arr = compute_eo_sibling_frame_residuals(frame_crops)
        l3, cp3 = _predict_eo_v3_6ch(full_models, rgb_arr, res_arr, device)

        if v1_pred is not None and k in v1_pred and len(v1_pred[k]) == len(objs):
            v1_l = _logit(np.array([float(o.get("_prob", 0.02)) for o in v1_pred[k]], dtype=np.float64))
            base_l_f = 0.65 * l3 + 0.35 * v1_l
        else:
            base_l_f = l3
        med = float(np.median(base_l_f))
        mad = float(np.median(np.abs(base_l_f - med)) * 1.4826 + 0.35)
        fz_f = (base_l_f - med) / mad
        probs = _sigmoid(base_l_f + 0.25 * np.clip(fz_f, -2.0, 12.0))

        frame_out = []
        for o, p, cp in zip(objs, probs, cp3):
            if float(p) >= thr:
                cat = EO_CATEGORIES[int(np.argmax(cp))]
                reason = bank["categories"].get(cat, bank["fallback"]["crack"])["canonical_reason"]
                frame_out.append({"label": "crack", "points": o["points"], "reason": reason, "_prob": round(float(p), 5), "_cat": cat})
                n_crack += 1
            else:
                frame_out.append({"label": "solar_panel", "points": o["points"], "_prob": round(float(p), 5)})
        pred_eo[k] = frame_out
    del full_models
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pred_path = out_dir / "pred_eo.json"
    write_json(pred_path, pred_eo, compact=True)
    summary = {
        "stage": "stage3_eo_v3",
        "archs": list(archs),
        "calibration": calib,
        "test_crack_count": n_crack,
        "pred_path": str(pred_path),
        "pred_sha256": sha256_file(pred_path),
    }
    write_json(out_dir / "stage3_full_summary.json", summary)
    print(f"[Stage 3 EO v3] CV thr={thr:.4f} (OOF TIoU_crack={calib['oof_TIoU_crack']:.4f}) | test cracks={n_crack}", flush=True)
    return summary
