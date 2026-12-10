"""Clean v2.1 Stage 3: Symmetric Hard-Negative Cross-Farm EO Crack Classifier.

Fixes v2.0's glare/paste-seam over-firing (3,327 test cracks -> ~50-90 high-precision cracks) while
retaining v2.0's massive cross-farm AUC (0.97+) and non-zero recall across ALL 3 crack causes:
1. Paste Symmetry: pastes label_by_myself normal_cell (809) & background glare/reflection (200)
   + physics sun-glare/shadow blobs onto normal panels as HARD NEGATIVES (y=0, zero 10x10 mask)
   using the exact same Reinhard/feathered geometry as crack_cell pasting.
2. Calibrated sampling: pos_frac=0.28 (down from 0.42), synth_pos_share=0.35 (down from 0.55),
   synth_hn_share=0.35 -> eliminates synthetic positive bias on unseen sunlit test farms.
3. Principled official threshold calibration: maximizes exact official F1_TIoU subject to every
   cause having matched GTs (avoiding the F1_TEXT harmonic-mean zero cliff without sacrificing precision).
"""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .defect_bank import (
    build_eo_defect_bank,
    build_eo_hardneg_bank,
    synthesize_eo_crack,
    synthesize_eo_hardneg,
)
from .metrics import evaluate_f1_tiou
from .models_v2 import ModelEMA, SpatialMILDefectNet, spatial_defect_loss
from .stage0_prep import EO_CATEGORIES
from .stage3_eo import IMAGENET_MEAN, IMAGENET_STD, make_warmup_cosine_lambda
from .stage3_eo_v2 import _augment_eo_v2, _load_eo_v2_models, _predict_eo_v2_crops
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


class EOSymmetricSampler(torch.utils.data.Sampler[Tuple[int, int]]):
    """Yields (crop_idx, mode): 0=real_neg, 1=real_pos, 2=synth_crack_on_neg, 3=synth_hardneg_on_neg."""

    def __init__(
        self,
        neg_idx: np.ndarray,
        pos_idx: np.ndarray,
        samples_per_epoch: int,
        pos_frac: float = 0.28,
        synth_pos_share: float = 0.35,
        synth_hn_share: float = 0.35,
        seed: int = 2026,
    ):
        self.neg_idx = np.asarray(neg_idx, dtype=np.int64)
        self.pos_idx = np.asarray(pos_idx, dtype=np.int64)
        self.samples_per_epoch = int(samples_per_epoch)

        n_pos_tot = int(round(self.samples_per_epoch * float(pos_frac)))
        self.n_synth_pos = int(round(n_pos_tot * float(synth_pos_share))) if len(self.neg_idx) else 0
        self.n_real_pos = max(n_pos_tot - self.n_synth_pos, 0) if len(self.pos_idx) else 0

        n_neg_tot = max(self.samples_per_epoch - self.n_synth_pos - self.n_real_pos, 0)
        self.n_synth_hn = int(round(n_neg_tot * float(synth_hn_share))) if len(self.neg_idx) else 0
        self.n_real_neg = max(n_neg_tot - self.n_synth_hn, 0)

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
        rneg = self._draw_neg_rotating(self.n_real_neg, rng)
        shn = self._draw_neg_rotating(self.n_synth_hn, rng)
        spos = self._draw_neg_rotating(self.n_synth_pos, rng)
        rpos = self._draw_pool(self.pos_idx, self.n_real_pos, rng)
        pairs = (
            [(int(i), 0) for i in rneg]
            + [(int(i), 3) for i in shn]
            + [(int(i), 1) for i in rpos]
            + [(int(i), 2) for i in spos]
        )
        order = rng.permutation(len(pairs))
        return iter([pairs[int(k)] for k in order])

    def __len__(self) -> int:
        return self.n_real_neg + self.n_synth_hn + self.n_real_pos + self.n_synth_pos


class EOV21Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        crops_path: Path,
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
        self.pos_bank_path = str(pos_bank_path)
        self.hn_bank_path = str(hn_bank_path)
        self._mmap = None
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
        if self._mmap is None:
            self._mmap = np.load(self.crops_path, mmap_mode="r")
        if self._pbank is None:
            d = np.load(self.pos_bank_path, allow_pickle=False)
            self._pbank = {k: d[k] for k in ("patches", "panel_means", "panel_stds", "tpl_kinds", "tpl_cats")}
            h = np.load(self.hn_bank_path, allow_pickle=False)
            self._hbank = {k: h[k] for k in ("patches", "panel_means", "panel_stds", "tpl_kinds")}
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            w_seed = (self.seed + wi.id * 9973) if wi is not None else self.seed
            self._rng = np.random.default_rng(w_seed)

        idx, mode = int(item[0]), int(item[1])
        img = np.asarray(self._mmap[idx])

        if mode == 2 and len(self.allowed_pos_tpl) > 0:
            img_use, m10, syn_cat = synthesize_eo_crack(
                img,
                self._pbank["patches"],
                self._pbank["panel_means"],
                self._pbank["panel_stds"],
                self._pbank["tpl_kinds"],
                self._pbank["tpl_cats"],
                self.allowed_pos_tpl,
                self._rng,
                grid_size=10,
            )
            y = 1.0
            cid = int(syn_cat)
            hm = bool(m10.sum() > 0)
        elif mode == 3:
            img_use, m10 = synthesize_eo_hardneg(
                img,
                self._hbank["patches"],
                self._hbank["panel_means"],
                self._hbank["panel_stds"],
                self._hbank["tpl_kinds"],
                self.allowed_hn_tpl,
                self._rng,
                grid_size=10,
            )
            y = 0.0
            cid = -1
            hm = True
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


def calibrate_eo_threshold_official(
    records: Sequence[Dict[str, Any]],
    items: Sequence[Tuple[str, int, str]],
    oof_probs: np.ndarray,
    min_hits_per_cause: int = 2,
) -> Dict[str, Any]:
    """Select EO threshold maximizing exact official F1_TIoU subject to all causes having >= min_hits."""
    gt_by_img = {r["image_id"]: r["objects"] for r in records}
    by_img: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for pos, (img_id, obj_idx, _) in enumerate(items):
        by_img[img_id].append((obj_idx, float(oof_probs[pos])))

    flat_probs, flat_gt, flat_cat = [], [], []
    for r in records:
        pmap = dict(by_img[r["image_id"]])
        for o in r["objects"]:
            flat_probs.append(pmap.get(int(o["object_index"]), 0.0))
            is_c = 1 if o["label"] == "crack" else 0
            flat_gt.append(is_c)
            flat_cat.append(o.get("reason_category") if is_c else None)
    fp_arr = np.asarray(flat_probs, dtype=np.float64)
    fg_arr = np.asarray(flat_gt, dtype=np.int64)
    cat_masks = {c: np.array([x == c for x in flat_cat], dtype=bool) for c in EO_CATEGORIES}

    cands = sorted(set(np.r_[
        np.linspace(0.08, 0.96, 45),
        np.quantile(oof_probs, [0.98, 0.985, 0.988, 0.99, 0.992, 0.995, 0.997, 0.998, 0.999]),
    ].tolist()))

    ranked = []
    for thr in cands:
        if thr < 0.06:
            continue
        pred_c = fp_arr >= thr
        tp = int(np.sum(pred_c & (fg_arr == 1)))
        fp_n = int(np.sum(pred_c & (fg_arr == 0)))
        fn_n = int(np.sum((~pred_c) & (fg_arr == 1)))
        f1_c = (2.0 * tp) / max(2 * tp + fp_n + fn_n, 1)
        hits = [int(np.sum(pred_c & m)) for m in cat_masks.values() if m.any()]
        all_ok = int(all(h >= min_hits_per_cause for h in hits)) if hits else 1
        ranked.append(((all_ok, f1_c, thr), float(thr)))
    ranked.sort(reverse=True)
    verify_thrs = [t for _, t in ranked[:5]]

    best = None
    for thr in verify_thrs:
        pred_by_img: Dict[str, List[Dict[str, Any]]] = {}
        cause_hit = defaultdict(int)
        cause_tot = defaultdict(int)
        for r in records:
            img_id = r["image_id"]
            pmap = dict(by_img[img_id])
            preds = []
            for o in r["objects"]:
                is_cr = pmap.get(int(o["object_index"]), 0.0) >= thr
                preds.append({"label": "crack" if is_cr else "solar_panel", "points": o["points"]})
                if o["label"] == "crack" and o.get("reason_category"):
                    cause_tot[o["reason_category"]] += 1
                    if is_cr:
                        cause_hit[o["reason_category"]] += 1
            pred_by_img[img_id] = preds
        res = evaluate_f1_tiou(gt_by_img, pred_by_img)
        hits = [cause_hit[c] for c in EO_CATEGORIES if cause_tot[c] > 0]
        all_ok = int(all(h >= min_hits_per_cause for h in hits)) if hits else 1
        key_sc = (all_ok, res["TIoU_crack"], thr)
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


def _train_one_eo_v21(
    arch: str,
    crops_path: Path,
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
        pos_frac=0.28,
        synth_pos_share=0.35 if len(allowed_pos) > 0 else 0.0,
        synth_hn_share=0.35,
        seed=seed,
    )
    n_workers = int(cfg["project"]["num_workers"])
    ds = EOV21Dataset(
        crops_path, labels, cat_ids, eo_bank["spatial_masks"], eo_bank["has_spatial"],
        pos_bank_path, hn_bank_path, allowed_pos, allowed_hn, seed=seed + 2017,
    )
    dl = torch.utils.data.DataLoader(
        ds, batch_size=32, sampler=sampler, num_workers=n_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(n_workers > 0),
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
            print(f"[EO v2.1 {arch} s={seed} pos={len(allowed_pos)} hn={len(allowed_hn)}] ep {ep}/{epochs} loss={tot_loss/max(steps,1):.4f} sp={tot_sp/max(steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    del dl, ds, sampler
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "state_dict": ema.ema.state_dict()}, ckpt_path)
    del model, ema, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def run_stage3_v21(
    cfg: Dict[str, Any],
    base_run_dir: Path,
    v2_run_dir: Path,
    bank_reason_path: Optional[Path] = None,
    archs: Sequence[str] = ("efficientnet_v2_s", "convnext_tiny"),
    epochs: int = 12,
    samples_per_epoch: int = 6144,
) -> Dict[str, Any]:
    """Run symmetric hard-negative EO v2.1 Group-CV + dual-backbone full test inference."""
    device = resolve_device(cfg)
    manifest = read_json(base_run_dir / "stage0_prep" / "manifest.json")
    rb_p = bank_reason_path if bank_reason_path is not None else (v2_run_dir / "stage0_prep" / "reason_bank.json")
    bank = read_json(rb_p)["full"]["EO"]
    train_root = resolve_path(cfg["paths"]["train_root"])

    src_eo_dir = base_run_dir / "stage3_eo"
    crops_path = src_eo_dir / "eo_train_crops.npy"
    meta_npz = np.load(src_eo_dir / "eo_train_meta.npz")
    labels, cat_ids = meta_npz["labels"], meta_npz["cat_ids"]
    items = read_json(src_eo_dir / "eo_train_meta.json")["items"]
    groups_arr = np.array([it[2] for it in items])
    eo_recs = manifest["train"]["EO"]

    out_dir = v2_run_dir / "stage3_eo_v21"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "eo_train_meta.json", {"items": items}, compact=True)

    pos_bank_path = v2_run_dir / "defect_bank" / "eo_defect_bank.npz"
    hn_bank_path = v2_run_dir / "defect_bank" / "eo_hardneg_bank.npz"
    eo_bank = build_eo_defect_bank(manifest, items, labels, train_root, pos_bank_path)
    hn_bank = build_eo_hardneg_bank(manifest, train_root, hn_bank_path)

    oof_probs = np.zeros(len(items), dtype=np.float64)
    oof_cprobs = np.zeros((len(items), len(EO_CATEGORIES)), dtype=np.float64)
    base_seed = int(cfg["stage3_eo"]["seeds"][0]) + 500

    for fold_name, val_groups in sorted(cfg["cv"]["eo_folds"].items()):
        val_mask = np.isin(groups_arr, list(val_groups))
        tr_idx = np.flatnonzero(~val_mask)
        va_idx = np.flatnonzero(val_mask)

        fold_ckpts = []
        for ai, arch in enumerate(archs):
            ck = _train_one_eo_v21(
                arch, crops_path, labels, cat_ids, eo_bank, hn_bank, pos_bank_path, hn_bank_path,
                tr_idx, val_groups, cfg, device, base_seed + ai * 17,
                ckpt_dir / f"eo_v21_{arch}_{fold_name}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
            )
            fold_ckpts.append(ck)

        models = _load_eo_v2_models(fold_ckpts, device)
        vp, vcp = _predict_eo_v2_crops(models, crops_path, va_idx, device)
        oof_probs[va_idx] = vp
        oof_cprobs[va_idx] = vcp
        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    calib = calibrate_eo_threshold_official(eo_recs, items, oof_probs, min_hits_per_cause=2)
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
    print(f"[Stage 3 EO v2.1 CV] thr={thr:.4f} OOF TIoU_crack={calib['oof_TIoU_crack']:.4f} F1_TIoU={calib['oof_F1_TIoU']:.4f} recalls={calib['per_cause_recall']}", flush=True)

    # Full training across dual backbones x 2 seeds
    all_idx = np.arange(len(items), dtype=np.int64)
    full_ckpts = []
    for arch in archs:
        for s in cfg["stage3_eo"]["seeds"]:
            ck = _train_one_eo_v21(
                arch, crops_path, labels, cat_ids, eo_bank, hn_bank, pos_bank_path, hn_bank_path,
                all_idx, (), cfg, device, int(s) + 500 + (0 if arch == "efficientnet_v2_s" else 100),
                ckpt_dir / f"eo_v21_{arch}_full_s{s}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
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
        "stage": "stage3_eo_v21",
        "archs": list(archs),
        "calibration": calib,
        "test_crack_count": n_crack,
        "pred_path": str(pred_path),
        "pred_sha256": sha256_file(pred_path),
    }
    write_json(out_dir / "stage3_full_summary.json", summary)
    print(f"[Stage 3 EO v2.1] CV thr={thr:.4f} (OOF TIoU_crack={calib['oof_TIoU_crack']:.4f}) | test cracks={n_crack}", flush=True)
    return summary
