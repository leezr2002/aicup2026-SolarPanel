"""Clean v2 Stage 3: Anti-shortcut Cross-Farm EO Crack Classifier (Spatial-MIL + Dense Defect Supervision).

Key improvements over Clean v1 (strictly zero Public LB, 100% fold-disjoint):
1. Leak-free label_by_myself defect bank: Reinhard color-matched crack-cell / shatter / dot synthesis
   onto normal panels across ALL training groups (breaks G01/G04/G07 farm-identity shortcut).
2. Excludes 13 neglected_crack panels from negative training pool (removes label noise).
3. SpatialMILDefectNet with 10x10 dense defect heatmap head supervised by pixel-level crack masks
   and all-zero normal masks (prevents 1-cell cracks from being diluted by Global Average Pooling).
4. Anti-shortcut scale/blur jitter (0.25x..0.85x) + per-channel tint/grayscale invariance (breaks G02 vs G04
   resolution & glass-tint shortcut).
5. Dual-backbone diversity (EfficientNetV2-S + ConvNeXt-Tiny) + EMA weight averaging + 4-way flip TTA.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .defect_bank import build_eo_defect_bank, synthesize_eo_crack
from .models_v2 import ModelEMA, SpatialMILDefectNet, spatial_defect_loss
from .stage0_prep import EO_CATEGORIES
from .stage3_eo import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    calibrate_eo_threshold_cv,
    make_warmup_cosine_lambda,
)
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


class EOAntiShortcutSampler(torch.utils.data.Sampler[Tuple[int, int]]):
    """Yields (crop_idx, mode_flag) tuples: 0=real_neg, 1=real_pos, 2=synth_pos_on_neg.

    Guarantees rotating full-dataset coverage of all normal panels across epochs while mixing
    real training-fold cracks with synthetic cross-farm cracks pasted onto diverse normal panels.
    """

    def __init__(
        self,
        neg_idx: np.ndarray,
        pos_idx: np.ndarray,
        samples_per_epoch: int,
        pos_frac: float = 0.42,
        synth_pos_share: float = 0.55,
        seed: int = 2026,
    ):
        self.neg_idx = np.asarray(neg_idx, dtype=np.int64)
        self.pos_idx = np.asarray(pos_idx, dtype=np.int64)
        self.samples_per_epoch = int(samples_per_epoch)
        n_pos_tot = int(round(self.samples_per_epoch * float(pos_frac)))
        self.n_synth = int(round(n_pos_tot * float(synth_pos_share))) if len(self.neg_idx) else 0
        self.n_real_pos = max(n_pos_tot - self.n_synth, 0) if len(self.pos_idx) else 0
        self.n_neg = max(self.samples_per_epoch - self.n_synth - self.n_real_pos, 0) if len(self.neg_idx) else 0
        self.seed = int(seed)
        self.epoch = 0
        self._neg_cursor = 0
        self._neg_perm = np.empty(0, dtype=np.int64)

    def _draw_neg_rotating(self, count: int, rng: np.random.Generator) -> np.ndarray:
        if count <= 0 or len(self.neg_idx) == 0:
            return np.empty(0, dtype=np.int64)
        out = []
        need = count
        while need > 0:
            if self._neg_cursor >= len(self._neg_perm):
                self._neg_perm = rng.permutation(self.neg_idx)
                self._neg_cursor = 0
            take = min(need, len(self._neg_perm) - self._neg_cursor)
            out.append(self._neg_perm[self._neg_cursor : self._neg_cursor + take])
            self._neg_cursor += take
            need -= take
        return np.concatenate(out)

    def _draw_pool(self, pool: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
        if count <= 0 or len(pool) == 0:
            return np.empty(0, dtype=np.int64)
        reps = count // len(pool)
        rem = count % len(pool)
        chunks = [rng.permutation(pool) for _ in range(reps)]
        if rem > 0:
            chunks.append(rng.choice(pool, size=rem, replace=False))
        return np.concatenate(chunks)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        self.epoch += 1
        negs = self._draw_neg_rotating(self.n_neg, rng)
        syn_hosts = self._draw_neg_rotating(self.n_synth, rng)
        rpos = self._draw_pool(self.pos_idx, self.n_real_pos, rng)
        pairs = (
            [(int(i), 0) for i in negs]
            + [(int(i), 1) for i in rpos]
            + [(int(i), 2) for i in syn_hosts]
        )
        order = rng.permutation(len(pairs))
        return iter([pairs[int(k)] for k in order])

    def __len__(self) -> int:
        return self.n_neg + self.n_real_pos + self.n_synth


def _augment_eo_v2(
    img_u8: np.ndarray,
    mask_10: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Domain-invariant EO augmentation: resolution/blur jitter + per-channel tint + joint flips."""
    x = img_u8.astype(np.float32)
    m = mask_10.astype(np.float32)

    # Joint spatial flips (image + 10x10 spatial defect mask stay 100% aligned!)
    if rng.random() < 0.5:
        x = x[:, ::-1].copy()
        m = m[:, ::-1].copy()
    if rng.random() < 0.5:
        x = x[::-1, :].copy()
        m = m[::-1, :].copy()

    # Anti-shortcut horizontal aspect-ratio jitter (destroys black-bar width farm shortcut!)
    if rng.random() < 0.50:
        h, w = x.shape[:2]
        sx = float(rng.uniform(0.82, 1.22))
        nw = max(32, int(round(w * sx)))
        xs = cv2.resize(x, (nw, h), interpolation=cv2.INTER_LINEAR)
        if nw <= w:
            x_pad = np.zeros_like(x)
            x0 = (w - nw) // 2
            x_pad[:, x0 : x0 + nw] = xs
            x = x_pad
        else:
            cx0 = (nw - w) // 2
            x = xs[:, cx0 : cx0 + w]
        mh, mw = m.shape[:2]
        nmw = max(2, int(round(mw * sx)))
        ms = cv2.resize(m, (nmw, mh), interpolation=cv2.INTER_AREA)
        if nmw <= mw:
            m_pad = np.zeros_like(m)
            mx0 = (mw - nmw) // 2
            m_pad[:, mx0 : mx0 + nmw] = ms
            m = m_pad
        else:
            mcx0 = (nmw - mw) // 2
            m = ms[:, mcx0 : mcx0 + mw]

    # Anti-shortcut resolution/blur simulation (breaks G02 far-away vs G04 close-up shortcut!)
    if rng.random() < 0.45:
        h, w = x.shape[:2]
        s = float(rng.uniform(0.25, 0.85))
        sh, sw = max(24, int(round(h * s))), max(24, int(round(w * s)))
        small = cv2.resize(x, (sw, sh), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    x = x / 255.0
    bg_mask = x.max(axis=-1, keepdims=True) <= 0.015

    # Per-channel color tint & exposure jitter (breaks rooftop glass-color shortcut!)
    if rng.random() < 0.70:
        gain = rng.uniform(0.82, 1.18, size=(1, 1, 3)).astype(np.float32)
        bias = rng.uniform(-0.07, 0.07, size=(1, 1, 3)).astype(np.float32)
        x = np.clip(x * gain + bias, 0.0, 1.0)
    if rng.random() < 0.35:
        gamma = float(np.exp(rng.normal(0.0, 0.20)))
        x = np.clip(x, 1e-4, 1.0) ** gamma
    if rng.random() < 0.20:
        # Grayscale luminance projection forces texture/edge features over color tint
        lum = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
        mix = float(rng.uniform(0.5, 1.0))
        x = x * (1.0 - mix) + np.repeat(lum, 3, axis=-1) * mix
    if rng.random() < 0.25:
        x = np.clip(x + rng.normal(0.0, 0.018, size=x.shape).astype(np.float32), 0.0, 1.0)

    x = np.where(bg_mask, 0.0, x)
    return x, m


class EOV2Dataset(torch.utils.data.Dataset):
    """Memmap-backed EO dataset with fold-clean on-the-fly Reinhard crack synthesis + spatial masks."""

    def __init__(
        self,
        crops_path: Path,
        labels: np.ndarray,
        cat_ids: np.ndarray,
        spatial_masks: np.ndarray,
        has_spatial: np.ndarray,
        bank_path: Path,
        allowed_tpl_indices: np.ndarray,
        seed: int,
    ):
        self.crops_path = str(crops_path)
        self.bank_path = str(bank_path)
        self._mmap = None
        self._bank = None
        self._rng = None
        self.labels = labels
        self.cat_ids = cat_ids
        self.spatial_masks = spatial_masks
        self.has_spatial = has_spatial
        self.allowed_tpl_indices = np.asarray(allowed_tpl_indices, dtype=np.int64)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, item: Tuple[int, int]):
        if self._mmap is None:
            self._mmap = np.load(self.crops_path, mmap_mode="r")
        if self._bank is None:
            d = np.load(self.bank_path, allow_pickle=False)
            self._bank = {
                "patches": d["patches"],
                "panel_means": d["panel_means"],
                "panel_stds": d["panel_stds"],
                "tpl_kinds": d["tpl_kinds"],
                "tpl_cats": d["tpl_cats"],
            }
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            w_seed = (self.seed + wi.id * 9973) if wi is not None else self.seed
            self._rng = np.random.default_rng(w_seed)

        idx, mode = int(item[0]), int(item[1])
        img = np.asarray(self._mmap[idx])

        if mode == 2 and len(self.allowed_tpl_indices) > 0:
            aug_img, m10, syn_cat = synthesize_eo_crack(
                img,
                self._bank["patches"],
                self._bank["panel_means"],
                self._bank["panel_stds"],
                self._bank["tpl_kinds"],
                self._bank["tpl_cats"],
                self.allowed_tpl_indices,
                self._rng,
                grid_size=10,
            )
            y = 1.0
            cid = int(syn_cat)
            hm = bool(m10.sum() > 0)
            img_use = aug_img
        else:
            y = float(self.labels[idx])
            cid = int(self.cat_ids[idx])
            m10 = self.spatial_masks[idx].astype(np.float32)
            hm = bool(self.has_spatial[idx])
            img_use = img

        x, m10 = _augment_eo_v2(img_use, m10, self._rng)
        return (
            torch.from_numpy(x.transpose(2, 0, 1)).float(),
            y,
            cid,
            torch.from_numpy(m10).float(),
            hm,
        )


def _train_one_eo_v2(
    arch: str,
    crops_path: Path,
    labels: np.ndarray,
    cat_ids: np.ndarray,
    eo_bank: Dict[str, Any],
    bank_path: Path,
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

    # Strictly filter label_by_myself templates to groups NOT in val_groups!
    val_set = set(val_groups)
    tpl_groups = eo_bank["tpl_groups"]
    allowed_tpl = np.flatnonzero([str(g) not in val_set for g in tpl_groups]) if len(tpl_groups) else np.empty(0, dtype=np.int64)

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
    ).to(device)
    ema = ModelEMA(model, decay=0.990)

    opt = torch.optim.AdamW(
        [
            {"params": model.backbone_parameters(), "lr": bb_lr},
            {"params": model.head_parameters(), "lr": hd_lr},
        ],
        weight_decay=wd,
    )
    sampler = EOAntiShortcutSampler(
        neg_idx=neg_idx,
        pos_idx=pos_idx,
        samples_per_epoch=samples_per_epoch,
        pos_frac=0.42,
        synth_pos_share=0.55 if len(allowed_tpl) > 0 else 0.0,
        seed=seed,
    )
    n_workers = int(cfg["project"]["num_workers"])
    ds = EOV2Dataset(
        crops_path=crops_path,
        labels=labels,
        cat_ids=cat_ids,
        spatial_masks=eo_bank["spatial_masks"],
        has_spatial=eo_bank["has_spatial"],
        bank_path=bank_path,
        allowed_tpl_indices=allowed_tpl,
        seed=seed + 1009,
    )
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=32,
        sampler=sampler,
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(n_workers > 0),
        worker_init_fn=make_worker_init_fn(seed),
    )
    total_steps = max(len(dl) * epochs, 1)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, make_warmup_cosine_lambda(total_steps, warmup_frac=0.10, min_mult=0.02))
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)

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
            smooth_y = y * 0.94 + 0.03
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
            print(f"[EO v2 {arch} s={seed} tpl={len(allowed_tpl)}] ep {ep}/{epochs} loss={tot_loss/max(steps,1):.4f} sp={tot_sp/max(steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    del dl, ds, sampler
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "state_dict": ema.ema.state_dict()}, ckpt_path)
    del model, ema, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def _load_eo_v2_models(ckpt_paths: Sequence[Path], device: torch.device) -> List[nn.Module]:
    models = []
    for p in ckpt_paths:
        blob = torch.load(p, map_location=device, weights_only=True)
        m = SpatialMILDefectNet(blob["arch"], n_categories=len(EO_CATEGORIES), pretrained_path=None, freeze_bn=False).to(device)
        m.load_state_dict(blob["state_dict"])
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def _predict_eo_v2_crops(
    models: Sequence[nn.Module],
    crops_or_path: np.ndarray | Path,
    indices: Optional[Sequence[int]],
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ensemble inference with 4-way flip TTA returning (probs [N], cause_probs [N, 3])."""
    crops = np.load(crops_or_path, mmap_mode="r") if isinstance(crops_or_path, (Path, str)) else crops_or_path
    idxs = np.arange(len(crops), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    logits = np.zeros(len(idxs), dtype=np.float64)
    cprobs = np.zeros((len(idxs), len(EO_CATEGORIES)), dtype=np.float64)

    for start in range(0, len(idxs), batch_size):
        b_idx = idxs[start : start + batch_size]
        x = torch.from_numpy(np.asarray(crops[b_idx]).transpose(0, 3, 1, 2)).float().to(device) / 255.0
        x = (x - mean) / std
        l_acc = torch.zeros(len(b_idx), device=device)
        c_acc = torch.zeros((len(b_idx), len(EO_CATEGORIES)), device=device)
        for m in models:
            with autocast_ctx(device):
                l0, c0, _ = m(x)
                l1, c1, _ = m(x.flip(3))
                l2, c2, _ = m(x.flip(2))
                l3, c3, _ = m(x.flip(2, 3))
            l_acc += 0.25 * (l0.float() + l1.float() + l2.float() + l3.float()) / len(models)
            c_acc += 0.25 * (c0.float().softmax(-1) + c1.float().softmax(-1) + c2.float().softmax(-1) + c3.float().softmax(-1)) / len(models)
        logits[start : start + len(b_idx)] = l_acc.cpu().numpy()
        cprobs[start : start + len(b_idx)] = c_acc.cpu().numpy()
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    return probs, cprobs


def run_stage3_v2(
    cfg: Dict[str, Any],
    base_run_dir: Path,
    v2_run_dir: Path,
    bank_reason_path: Optional[Path] = None,
    archs: Sequence[str] = ("efficientnet_v2_s", "convnext_tiny"),
    epochs: int = 12,
    samples_per_epoch: int = 6144,
    run_test_inference: bool = True,
) -> Dict[str, Any]:
    """Execute Clean v2 Stage 3 EO Group-CV + dual-backbone full inference."""
    device = resolve_device(cfg)
    manifest = read_json(base_run_dir / "stage0_prep" / "manifest.json")
    rb_p = bank_reason_path if bank_reason_path is not None else (base_run_dir / "stage0_prep" / "reason_bank.json")
    bank = read_json(rb_p)["full"]["EO"]
    train_root = resolve_path(cfg["paths"]["train_root"])

    # Reuse existing Stage 3 EO crop memmap cache from base_run_dir
    src_eo_dir = base_run_dir / "stage3_eo"
    crops_path = src_eo_dir / "eo_train_crops.npy"
    meta_npz = np.load(src_eo_dir / "eo_train_meta.npz")
    labels, cat_ids = meta_npz["labels"], meta_npz["cat_ids"]
    items = read_json(src_eo_dir / "eo_train_meta.json")["items"]
    groups_arr = np.array([it[2] for it in items])
    eo_recs = manifest["train"]["EO"]

    out_dir = v2_run_dir / "stage3_eo"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Copy meta json so eval_benchmark can read self-contained v2 stage3_eo dir
    write_json(out_dir / "eo_train_meta.json", {"items": items}, compact=True)

    bank_path = v2_run_dir / "defect_bank" / "eo_defect_bank.npz"
    eo_bank = build_eo_defect_bank(manifest, items, labels, train_root, bank_path)

    oof_probs = np.zeros(len(items), dtype=np.float64)
    oof_cprobs = np.zeros((len(items), len(EO_CATEGORIES)), dtype=np.float64)
    base_seed = int(cfg["stage3_eo"]["seeds"][0])

    for fold_name, val_groups in sorted(cfg["cv"]["eo_folds"].items()):
        val_mask = np.isin(groups_arr, list(val_groups))
        tr_idx = np.flatnonzero(~val_mask)
        va_idx = np.flatnonzero(val_mask)

        fold_ckpts = []
        for ai, arch in enumerate(archs):
            ck = _train_one_eo_v2(
                arch=arch,
                crops_path=crops_path,
                labels=labels,
                cat_ids=cat_ids,
                eo_bank=eo_bank,
                bank_path=bank_path,
                train_idx=tr_idx,
                val_groups=val_groups,
                cfg=cfg,
                device=device,
                seed=base_seed + ai * 17,
                ckpt_path=ckpt_dir / f"eo_v2_{arch}_{fold_name}.pt",
                epochs=epochs,
                samples_per_epoch=samples_per_epoch,
            )
            fold_ckpts.append(ck)

        models = _load_eo_v2_models(fold_ckpts, device)
        vp, vcp = _predict_eo_v2_crops(models, crops_path, va_idx, device)
        oof_probs[va_idx] = vp
        oof_cprobs[va_idx] = vcp
        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    calib = calibrate_eo_threshold_cv(eo_recs, items, oof_probs, min_cause_recall=float(cfg["stage3_eo"]["min_cause_recall_floor"]))
    thr = float(calib["threshold"])
    np.savez(
        out_dir / "eo_oof_scores.npz",
        probs=oof_probs,
        cause_probs=oof_cprobs,
        labels=labels,
        cat_ids=cat_ids,
        groups=groups_arr,
    )
    write_json(out_dir / "eo_cv_calibration.json", calib)
    print(f"[Stage 3 EO v2 CV] thr={thr:.4f} OOF TIoU_crack={calib['oof_TIoU_crack']:.4f} F1_TIoU={calib['oof_F1_TIoU']:.4f} recalls={calib['per_cause_recall']}", flush=True)

    if not run_test_inference:
        summary = {"stage": "stage3_eo_v2", "calibration": calib}
        write_json(out_dir / "stage3_v2_cv_summary.json", summary)
        return summary

    # Full training (all groups, all label_by_myself templates) across dual backbones x 2 seeds
    all_idx = np.arange(len(items), dtype=np.int64)
    full_ckpts = []
    for arch in archs:
        for s in cfg["stage3_eo"]["seeds"]:
            ck = _train_one_eo_v2(
                arch=arch,
                crops_path=crops_path,
                labels=labels,
                cat_ids=cat_ids,
                eo_bank=eo_bank,
                bank_path=bank_path,
                train_idx=all_idx,
                val_groups=(),
                cfg=cfg,
                device=device,
                seed=int(s) + (0 if arch == "efficientnet_v2_s" else 100),
                ckpt_path=ckpt_dir / f"eo_v2_{arch}_full_s{s}.pt",
                epochs=epochs,
                samples_per_epoch=samples_per_epoch,
            )
            full_ckpts.append(ck)

    geo_eo = read_json(base_run_dir / "stage1_geo" / "geo_full_EO.json")
    test_root = resolve_path(cfg["paths"]["test_root"])
    img_sz = int(cfg["stage3_eo"]["image_size"])
    full_models = _load_eo_v2_models(full_ckpts, device)
    pred_eo: Dict[str, List[Dict[str, Any]]] = {}
    n_crack = 0
    for k in sorted(geo_eo.keys()):
        objs = geo_eo[k]
        if not objs:
            pred_eo[k] = []
            continue
        rgb = read_rgb_image(test_root / k)
        frame_crops = np.stack([pad_resize_panel(rgb, o["points"], size=img_sz) for o in objs], axis=0)
        probs, cprobs = _predict_eo_v2_crops(full_models, frame_crops, None, device)
        frame_out = []
        for o, p, cp in zip(objs, probs, cprobs):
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
        "stage": "stage3_eo_v2",
        "archs": list(archs),
        "calibration": calib,
        "test_crack_count": n_crack,
        "pred_path": str(pred_path),
        "pred_sha256": sha256_file(pred_path),
    }
    write_json(out_dir / "stage3_full_summary.json", summary)
    print(f"[Stage 3 EO v2] CV thr={thr:.4f} (OOF TIoU_crack={calib['oof_TIoU_crack']:.4f}) | test cracks={n_crack}", flush=True)
    return summary
