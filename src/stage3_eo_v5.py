"""Clean v5 Stage 3: Real-Only Positives + Explicit Bird-Poop/Glare Hard-Negative 6-ch EO Crack Classifier.

Fixes ALL EO precision/recall failure modes observed visually on Clean v3 & Clean v4:
1. ZERO synthetic white-blob crack pasting (eliminates bird-poop / weed / splatter false positives!).
2. 100% REAL crack positives (with real EO/label_by_myself spatial defect supervision + realistic flips/color/scale).
3. Explicit hard-negative training: real whole panels containing user-labeled background/normal_cell +
   real bird-poop/glare hard-negative synthesis labeled STRICTLY y=0 (teaching anti-bird-poop immunity!).
4. Fixed-scale 6-ch [RGB, Aligned Sibling-Panel Residual] (NO aggressive per-panel Z-norm dust amplification!).
5. Top-k Spatial-MIL (mil_mode='topk') + low realistic pos_frac=0.16 + sharp label_smoothing=0.005 +
   pure probability fusion with Real-Only Clean v1 + Stage-2 EO Multi-View Track Consensus (ZERO Z-score override!).
"""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import Polygon
import torch
import torch.nn as nn
import torch.nn.functional as F

from .defect_bank import (
    build_eo_defect_bank,
    build_eo_hardneg_bank,
    synthesize_eo_hardneg,
)
from .models_v2 import ModelEMA, SpatialMILDefectNet, spatial_defect_loss
from .stage0_prep import EO_CATEGORIES
from .stage3_eo import make_warmup_cosine_lambda
from .stage3_eo_v3 import (
    IMAGENET_MEAN_6,
    IMAGENET_STD_6,
    _build_eo_v3_residual_cache,
    _calibrate_eo_pure_tiou,
    _logit,
    _sigmoid,
    compute_eo_sibling_frame_residuals,
)
from .utils import (
    autocast_ctx,
    make_worker_init_fn,
    pad_resize_panel,
    read_json,
    read_rgb_image,
    resolve_device,
    resolve_label_by_myself_dir,
    resolve_path,
    set_global_seed,
    write_json,
)


def find_real_eo_hardneg_panel_mask(
    manifest: Dict[str, Any],
    items: Sequence[Tuple[str, int, str]],
    labels: np.ndarray,
    train_root: Path,
) -> np.ndarray:
    """Return boolean mask [N] of real normal panels overlapping EO/label_by_myself background/normal_cell boxes."""
    lbm_dir = resolve_label_by_myself_dir(train_root, "EO")
    mask = np.zeros(len(items), dtype=bool)
    if not lbm_dir.is_dir():
        return mask

    rec_map = {r["image_id"]: r for r in manifest["train"]["EO"]}
    pos_map = {(img_id, int(oi)): pos for pos, (img_id, oi, _) in enumerate(items)}

    for jp in sorted(lbm_dir.glob("*.json")):
        stem = jp.stem
        img_id = f"train/EO/image/{stem}.jpg"
        if img_id not in rec_map:
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        hn_polys = []
        for s in data.get("shapes", []):
            lbl = str(s.get("label", ""))
            if lbl in ("background", "normal_cell"):
                pts = np.asarray(s.get("points", []), dtype=np.float64)
                if len(pts) == 2:
                    (x0, y0), (x1, y1) = pts
                    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
                if len(pts) >= 3:
                    p = Polygon(pts)
                    if not p.is_valid:
                        p = p.buffer(0)
                    if p.area > 4.0:
                        hn_polys.append(p)
        if not hn_polys:
            continue
        for o in rec_map[img_id]["objects"]:
            pos = pos_map.get((img_id, int(o["object_index"])))
            if pos is None or labels[pos] != 0:
                continue
            op = Polygon(o["points"])
            if not op.is_valid:
                op = op.buffer(0)
            if any(op.intersects(hp) and op.intersection(hp).area > 4.0 for hp in hn_polys):
                mask[pos] = True
    return mask


class EORealOnlySampler(torch.utils.data.Sampler[Tuple[int, int]]):
    """Samples 100% REAL positives (mode 1) + real negatives (mode 0) + real/synth bird-poop hard negatives (mode 3).

    NEVER generates synthetic positive crack blobs (eliminating bird-poop confusion)!
    """

    def __init__(
        self,
        neg_idx: np.ndarray,
        pos_idx: np.ndarray,
        real_hn_idx: np.ndarray,
        samples_per_epoch: int,
        pos_frac: float = 0.16,
        real_hn_share: float = 0.20,
        synth_hn_share: float = 0.30,
        seed: int = 2026,
    ):
        self.neg_idx = np.asarray(neg_idx, dtype=np.int64)
        self.pos_idx = np.asarray(pos_idx, dtype=np.int64)
        self.real_hn_idx = np.asarray(real_hn_idx, dtype=np.int64)
        self.samples_per_epoch = int(samples_per_epoch)
        self.pos_frac = float(pos_frac)
        self.real_hn_share = float(real_hn_share) if len(self.real_hn_idx) > 0 else 0.0
        self.synth_hn_share = float(synth_hn_share)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 7919)
        self.epoch += 1
        n_pos = max(1, int(round(self.samples_per_epoch * self.pos_frac)))
        n_neg = self.samples_per_epoch - n_pos
        n_real_hn = int(round(n_neg * self.real_hn_share))
        n_syn_hn = int(round(n_neg * self.synth_hn_share))
        n_std_neg = max(0, n_neg - n_real_hn - n_syn_hn)

        out: List[Tuple[int, int]] = []
        for idx in rng.choice(self.pos_idx, size=n_pos, replace=True):
            out.append((int(idx), 1))
        for idx in rng.choice(self.neg_idx, size=n_std_neg, replace=True):
            out.append((int(idx), 0))
        if n_real_hn > 0:
            for idx in rng.choice(self.real_hn_idx, size=n_real_hn, replace=True):
                out.append((int(idx), 0))
        for idx in rng.choice(self.neg_idx, size=n_syn_hn, replace=True):
            out.append((int(idx), 3))
        rng.shuffle(out)
        return iter(out)


class EOV5Dataset(torch.utils.data.Dataset):
    """6-ch fixed-scale [RGB, Sibling Residual] dataset with 100% real positives & bird-poop hard-neg synthesis."""

    def __init__(
        self,
        crops_path: Path,
        res_path: Path,
        labels: np.ndarray,
        cat_ids: np.ndarray,
        spatial_masks: np.ndarray,
        has_spatial: np.ndarray,
        hn_bank_path: Path,
        allowed_hn_tpl: np.ndarray,
        seed: int,
    ):
        self.crops_path = str(crops_path)
        self.res_path = str(res_path)
        self.hn_bank_path = str(hn_bank_path)
        self._mm_rgb = None
        self._mm_res = None
        self._hbank = None
        self._rng = None
        self.labels = labels
        self.cat_ids = cat_ids
        self.spatial_masks = spatial_masks
        self.has_spatial = has_spatial
        self.allowed_hn_tpl = np.asarray(allowed_hn_tpl, dtype=np.int64)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, item: Tuple[int, int]):
        if self._mm_rgb is None:
            self._mm_rgb = np.load(self.crops_path, mmap_mode="r")
            self._mm_res = np.load(self.res_path, mmap_mode="r")
        if self._hbank is None:
            d = np.load(self.hn_bank_path, allow_pickle=False)
            self._hbank = {k: d[k] for k in ("patches", "panel_means", "panel_stds", "tpl_kinds")}
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            w_seed = (self.seed + wi.id * 9973) if wi is not None else self.seed
            self._rng = np.random.default_rng(w_seed)

        rng = self._rng
        idx, mode = int(item[0]), int(item[1])
        rgb = np.asarray(self._mm_rgb[idx])
        res = np.asarray(self._mm_res[idx])

        if mode == 3 and len(self.allowed_hn_tpl) > 0:
            # Paste real bird-poop / weed / glare / normal-cell patches STRICTLY as y=0!
            rgb_new, m10 = synthesize_eo_hardneg(
                rgb,
                self._hbank["patches"],
                self._hbank["panel_means"],
                self._hbank["panel_stds"],
                self._hbank["tpl_kinds"],
                self.allowed_hn_tpl,
                rng,
                grid_size=10,
            )
            delta = rgb_new.astype(np.float32) - rgb.astype(np.float32)
            # Bird poop / weeds appear in BOTH RGB and sibling residual!
            res_new = np.clip(res.astype(np.float32) + (delta / 80.0) * 255.0, 0.0, 255.0).astype(np.uint8)
            res_new[rgb_new.max(axis=-1) <= 6] = 0
            rgb, res = rgb_new, res_new
            y = 0.0
            cid = -1
            hm = True
        else:
            y = float(self.labels[idx])
            cid = int(self.cat_ids[idx])
            m10 = self.spatial_masks[idx].astype(np.float32)
            hm = bool(self.has_spatial[idx])

        x_rgb = rgb.astype(np.float32)
        x_res = res.astype(np.float32)
        if rng.random() < 0.5:
            x_rgb = x_rgb[:, ::-1].copy()
            x_res = x_res[:, ::-1].copy()
            m10 = m10[:, ::-1].copy()
        if rng.random() < 0.5:
            x_rgb = x_rgb[::-1, :].copy()
            x_res = x_res[::-1, :].copy()
            m10 = m10[::-1, :].copy()
        k90 = int(rng.integers(0, 4))
        if k90:
            x_rgb = np.rot90(x_rgb, k90).copy()
            x_res = np.rot90(x_res, k90).copy()
            m10 = np.rot90(m10, k90).copy()

        # Realistic mild resolution jitter (>= 0.65 so real cracks stay sharp!)
        if rng.random() < 0.30:
            h, w = x_rgb.shape[:2]
            s = float(rng.uniform(0.65, 0.94))
            sh, sw = max(64, int(round(h * s))), max(64, int(round(w * s)))
            x_rgb = cv2.resize(cv2.resize(x_rgb, (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
            x_res = cv2.resize(cv2.resize(x_res, (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)

        x_rgb = x_rgb / 255.0
        x_res = x_res / 255.0
        bg_m = x_rgb.max(axis=-1, keepdims=True) <= 0.015
        if rng.random() < 0.65:
            gain = rng.uniform(0.84, 1.18, size=(1, 1, 3)).astype(np.float32)
            bias = rng.uniform(-0.06, 0.06, size=(1, 1, 3)).astype(np.float32)
            x_rgb = np.clip(x_rgb * gain + bias, 0.0, 1.0)
            x_res = np.clip((x_res - 0.5) * gain + 0.5, 0.0, 1.0)
        if rng.random() < 0.25:
            gamma = float(np.exp(rng.normal(0.0, 0.16)))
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


def _train_one_eo_v5(
    arch: str,
    crops_path: Path,
    res_path: Path,
    labels: np.ndarray,
    cat_ids: np.ndarray,
    eo_bank: Dict[str, Any],
    hn_bank: Dict[str, Any],
    hn_bank_path: Path,
    real_hn_mask: np.ndarray,
    train_idx: np.ndarray,
    val_groups: Sequence[str],
    cfg: Dict[str, Any],
    device: torch.device,
    seed: int,
    ckpt_path: Path,
    epochs: int = 10,
    samples_per_epoch: int = 5120,
) -> Path:
    if ckpt_path.is_file():
        return ckpt_path
    set_global_seed(seed, cfg["project"]["deterministic"])

    neglected = eo_bank["neglected_mask"]
    pos_idx = train_idx[labels[train_idx] == 1]
    neg_idx = train_idx[(labels[train_idx] == 0) & (~neglected[train_idx])]
    real_hn_idx = train_idx[(labels[train_idx] == 0) & (~neglected[train_idx]) & real_hn_mask[train_idx]]

    val_set = set(val_groups)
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
        mil_mode="topk",
    ).to(device)
    ema = ModelEMA(model, decay=0.990)

    opt = torch.optim.AdamW(
        [{"params": model.backbone_parameters(), "lr": bb_lr}, {"params": model.head_parameters(), "lr": hd_lr}],
        weight_decay=wd,
    )
    sampler = EORealOnlySampler(
        neg_idx=neg_idx,
        pos_idx=pos_idx,
        real_hn_idx=real_hn_idx,
        samples_per_epoch=samples_per_epoch,
        pos_frac=0.16,
        real_hn_share=0.20,
        synth_hn_share=0.30,
        seed=seed,
    )
    n_workers = int(cfg["project"]["num_workers"])
    ds = EOV5Dataset(
        crops_path, res_path, labels, cat_ids, eo_bank["spatial_masks"], eo_bank["has_spatial"],
        hn_bank_path, allowed_hn, seed=seed + 8001,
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
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            print(f"[EO v5 Real+HN {arch} s={seed} pos={len(pos_idx)} rhn={len(real_hn_idx)} shn={len(allowed_hn)}] ep {ep}/{epochs} loss={tot_loss/max(steps,1):.4f} sp={tot_sp/max(steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    del dl, ds, sampler
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "in_ch": 6, "mil_mode": "topk", "state_dict": ema.ema.state_dict()}, ckpt_path)
    del model, ema, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def _load_eo_v5_models(ckpt_paths: Sequence[Path], device: torch.device) -> List[nn.Module]:
    models = []
    for p in ckpt_paths:
        blob = torch.load(p, map_location=device, weights_only=True)
        m = SpatialMILDefectNet(
            blob["arch"], n_categories=len(EO_CATEGORIES), pretrained_path=None,
            freeze_bn=False, in_ch=int(blob.get("in_ch", 6)), mil_mode=str(blob.get("mil_mode", "topk")),
        ).to(device)
        m.load_state_dict(blob["state_dict"])
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def _predict_eo_v5_6ch(
    models: Sequence[nn.Module],
    rgb_arr: np.ndarray,
    res_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    mean = IMAGENET_MEAN_6.to(device)
    std = IMAGENET_STD_6.to(device)
    n = len(rgb_arr)
    logits = np.zeros(n, dtype=np.float64)
    cprobs = np.zeros((n, len(EO_CATEGORIES)), dtype=np.float64)
    for start in range(0, n, batch_size):
        b6 = np.concatenate([np.asarray(rgb_arr[start : start + batch_size]), np.asarray(res_arr[start : start + batch_size])], axis=-1)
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


def run_stage3_v5(
    cfg: Dict[str, Any],
    base_run_dir: Path,
    v3_run_dir: Path,
    v5_run_dir: Path,
    archs: Sequence[str] = ("efficientnet_v2_s", "convnext_tiny"),
    epochs: int = 10,
    samples_per_epoch: int = 5120,
) -> Dict[str, Any]:
    """Train Clean v5 Real-Only + Bird-Poop Hard-Negative 6-ch EO Group-CV + 4 full models + test raw logits."""
    device = resolve_device(cfg)
    manifest = read_json(base_run_dir / "stage0_prep" / "manifest.json")
    train_root = resolve_path(cfg["paths"]["train_root"])

    src_eo_dir = base_run_dir / "stage3_eo"
    crops_path = src_eo_dir / "eo_train_crops.npy"
    meta_npz = np.load(src_eo_dir / "eo_train_meta.npz")
    labels, cat_ids = meta_npz["labels"], meta_npz["cat_ids"]
    items = read_json(src_eo_dir / "eo_train_meta.json")["items"]
    groups_arr = np.array([it[2] for it in items])
    eo_recs = manifest["train"]["EO"]

    out_dir = v5_run_dir / "stage3_eo_v5"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "eo_train_meta.json", {"items": items}, compact=True)

    # Reuse already-built v3 sibling residual cache & defect banks!
    res_path = v3_run_dir / "stage3_eo" / "eo_v3_sib_res.npy"
    if not res_path.is_file():
        res_path = _build_eo_v3_residual_cache(crops_path, items, out_dir)
    pos_bank_path = v3_run_dir / "defect_bank" / "eo_defect_bank.npz"
    hn_bank_path = v3_run_dir / "defect_bank" / "eo_hardneg_bank.npz"
    eo_bank = build_eo_defect_bank(manifest, items, labels, train_root, pos_bank_path)
    hn_bank = build_eo_hardneg_bank(manifest, train_root, hn_bank_path)
    real_hn_mask = find_real_eo_hardneg_panel_mask(manifest, items, labels, train_root)
    print(f"[EO v5 Prep] real_hardneg_panels={int(real_hn_mask.sum())}, hn_bank_patches={len(hn_bank['patches'])}", flush=True)

    mm_rgb = np.load(crops_path, mmap_mode="r")
    mm_res = np.load(res_path, mmap_mode="r")

    oof_path = out_dir / "eo_v5_oof_raw.npz"
    base_seed = int(cfg["stage3_eo"]["seeds"][0]) + 2000
    if not oof_path.is_file():
        oof_l5 = np.zeros(len(items), dtype=np.float64)
        oof_cp5 = np.zeros((len(items), len(EO_CATEGORIES)), dtype=np.float64)
        for fold_name, val_groups in sorted(cfg["cv"]["eo_folds"].items()):
            val_mask = np.isin(groups_arr, list(val_groups))
            tr_idx = np.flatnonzero(~val_mask)
            va_idx = np.flatnonzero(val_mask)

            fold_ckpts = []
            for ai, arch in enumerate(archs):
                ck = _train_one_eo_v5(
                    arch, crops_path, res_path, labels, cat_ids, eo_bank, hn_bank, hn_bank_path, real_hn_mask,
                    tr_idx, val_groups, cfg, device, base_seed + ai * 31,
                    ckpt_dir / f"eo_v5_{arch}_{fold_name}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
                )
                fold_ckpts.append(ck)

            models = _load_eo_v5_models(fold_ckpts, device)
            for cs in range(0, len(va_idx), 256):
                sub = va_idx[cs : cs + 256]
                l5, cp5 = _predict_eo_v5_6ch(models, np.asarray(mm_rgb[sub]), np.asarray(mm_res[sub]), device)
                oof_l5[sub] = l5
                oof_cp5[sub] = cp5
            del models
            if device.type == "cuda":
                torch.cuda.empty_cache()

        calib = _calibrate_eo_pure_tiou(eo_recs, items, _sigmoid(oof_l5))
        np.savez(
            oof_path,
            logit_v5=oof_l5,
            probs=_sigmoid(oof_l5),
            cause_probs=oof_cp5,
            real_hn_mask=real_hn_mask,
            labels=labels,
            cat_ids=cat_ids,
            groups=groups_arr,
        )
        write_json(out_dir / "eo_v5_cv_calibration.json", calib)
        print(f"[EO v5 Raw CV] thr={calib['threshold']:.4f} OOF TIoU_crack={calib['oof_TIoU_crack']:.4f} recalls={calib['per_cause_recall']}", flush=True)

    # Full models (2 archs x 2 seeds)
    all_idx = np.arange(len(items), dtype=np.int64)
    full_ckpts = []
    for arch in archs:
        for s in cfg["stage3_eo"]["seeds"]:
            ck = _train_one_eo_v5(
                arch, crops_path, res_path, labels, cat_ids, eo_bank, hn_bank, hn_bank_path, real_hn_mask,
                all_idx, (), cfg, device, int(s) + 2000 + (0 if arch == "efficientnet_v2_s" else 100),
                ckpt_dir / f"eo_v5_{arch}_full_s{s}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
            )
            full_ckpts.append(ck)

    test_cache = out_dir / "test_eo_v5_raw_logits.npz"
    if not test_cache.is_file():
        geo_eo = read_json(base_run_dir / "stage1_geo" / "geo_full_EO.json")
        test_root = resolve_path(cfg["paths"]["test_root"])
        img_sz = int(cfg["stage3_eo"]["image_size"])
        models = _load_eo_v5_models(full_ckpts, device)
        non_empty_keys = [k for k in sorted(geo_eo.keys()) if geo_eo[k]]

        def _prep_frame(k: str):
            objs = geo_eo[k]
            rgb = read_rgb_image(test_root / k)
            crops = [pad_resize_panel(rgb, o["points"], size=img_sz) for o in objs]
            rgb_arr = np.stack(crops, axis=0)
            res_arr = compute_eo_sibling_frame_residuals(crops)
            return k, rgb_arr, res_arr

        keys_all, idxs_all, logits_all, cprobs_all = [], [], [], []
        t0 = time.time()
        max_inflight = 6
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs: collections.deque = collections.deque()
            it_keys = iter(non_empty_keys)
            for _ in range(min(max_inflight, len(non_empty_keys))):
                futs.append(pool.submit(_prep_frame, next(it_keys)))
            fi = 0
            while futs:
                k, rgb_arr, res_arr = futs.popleft().result()
                try:
                    futs.append(pool.submit(_prep_frame, next(it_keys)))
                except StopIteration:
                    pass
                fi += 1
                l5, cp5 = _predict_eo_v5_6ch(models, rgb_arr, res_arr, device, batch_size=64)
                del rgb_arr, res_arr
                n_o = len(l5)
                keys_all.extend([k] * n_o)
                idxs_all.extend(range(n_o))
                logits_all.append(l5.astype(np.float64))
                cprobs_all.append(cp5.astype(np.float64))
                if fi % 100 == 0 or fi == len(non_empty_keys):
                    print(f"[EO v5 Raw Test Logits] {fi}/{len(non_empty_keys)} frames ({len(keys_all)} panels, {time.time()-t0:.0f}s)", flush=True)
        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

        np.savez(
            test_cache,
            key=np.array(keys_all),
            idx=np.array(idxs_all, dtype=np.int64),
            logit_v5=np.concatenate(logits_all, axis=0),
            cause_probs=np.concatenate(cprobs_all, axis=0),
        )
        print(f"[EO v5 Raw Test Logits] Saved {len(keys_all)} exact logits -> {test_cache}", flush=True)
    return {"stage": "stage3_eo_v5", "test_cache": str(test_cache)}
