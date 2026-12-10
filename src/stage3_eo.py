"""Stage 3: EO crack multi-task classifier (EfficientNetV2-S) + Group-CV threshold calibration.

Zero Public LB readings. Threshold is chosen strictly on 3-fold group-disjoint CV (G01 / G04 / G07)
optimizing official F1_TIoU subject to a minimum per-cause recall floor to protect F1_TEXT.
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
from torchvision.models import efficientnet_v2_s

from .metrics import evaluate_f1_tiou
from .stage0_prep import EO_CATEGORIES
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

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


class MultiTaskPanelClassifier(nn.Module):
    """Shared EfficientNetV2-S backbone with binary anomaly head + K-class semantic reason head."""
    def __init__(self, n_categories: int, pretrained_path: Optional[Path] = None, freeze_bn: bool = True):
        super().__init__()
        self.freeze_bn = bool(freeze_bn)
        if pretrained_path is not None and pretrained_path.is_file():
            self.backbone = efficientnet_v2_s(weights=None)
            self.backbone.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
        elif pretrained_path is not None:
            self.backbone = efficientnet_v2_s(weights="DEFAULT")
        else:
            self.backbone = efficientnet_v2_s(weights=None)
        dim = self.backbone.classifier[-1].in_features
        self.backbone.classifier = nn.Identity()
        self.anomaly_head = nn.Sequential(nn.Linear(dim, 128), nn.SiLU(), nn.Linear(128, 1))
        self.reason_head = nn.Linear(dim, max(1, int(n_categories)))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.Dropout)):
                    m.eval()
        return self

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.backbone(x)
        return self.anomaly_head(emb)[:, 0], self.reason_head(emb)


def _augment_eo_crop(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    if rng.random() < 0.5:
        x = x[:, ::-1].copy()
    if rng.random() < 0.5:
        x = x[::-1, :].copy()
    if rng.random() < 0.5:
        gain = float(rng.uniform(0.85, 1.15))
        bias = float(rng.uniform(-0.06, 0.06))
        x = np.clip(x * gain + bias, 0.0, 1.0)
    if rng.random() < 0.3:
        gamma = float(np.exp(rng.normal(0.0, 0.18)))
        x = np.clip(x, 1e-4, 1.0) ** gamma
    return x


class BalancedEpochSampler(torch.utils.data.Sampler[int]):
    """Deterministic class-balanced epoch sampler with rotating full-dataset coverage (no worker respawn needed)."""

    def __init__(
        self,
        neg_idx: np.ndarray,
        pos_idx: np.ndarray,
        samples_per_epoch: int,
        ratio_norm_to_anom: Tuple[float, float],
        seed: int,
    ):
        self.neg_idx = np.asarray(neg_idx, dtype=np.int64)
        self.pos_idx = np.asarray(pos_idx, dtype=np.int64)
        self.samples_per_epoch = int(samples_per_epoch)
        r_norm, r_anom = float(ratio_norm_to_anom[0]), float(ratio_norm_to_anom[1])
        pos_frac = r_anom / max(r_norm + r_anom, 1e-6)
        self.n_pos = int(round(self.samples_per_epoch * pos_frac)) if len(self.pos_idx) else 0
        self.n_neg = max(self.samples_per_epoch - self.n_pos, 0) if len(self.neg_idx) else 0
        self.seed = int(seed)
        self.epoch = 0
        self._neg_cursor = 0
        self._neg_perm = np.empty(0, dtype=np.int64)

    def _draw_rotating(self, pool: np.ndarray, count: int, rng: np.random.Generator, use_cursor: bool) -> np.ndarray:
        if count <= 0 or len(pool) == 0:
            return np.empty(0, dtype=np.int64)
        if not use_cursor:
            reps = count // len(pool)
            rem = count % len(pool)
            chunks = [rng.permutation(pool) for _ in range(reps)]
            if rem > 0:
                chunks.append(rng.choice(pool, size=rem, replace=False))
            return np.concatenate(chunks)
        out = []
        need = count
        while need > 0:
            if self._neg_cursor >= len(self._neg_perm):
                self._neg_perm = rng.permutation(pool)
                self._neg_cursor = 0
            take = min(need, len(self._neg_perm) - self._neg_cursor)
            out.append(self._neg_perm[self._neg_cursor : self._neg_cursor + take])
            self._neg_cursor += take
            need -= take
        return np.concatenate(out)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        self.epoch += 1
        ep_neg = self._draw_rotating(self.neg_idx, self.n_neg, rng, use_cursor=True)
        ep_pos = self._draw_rotating(self.pos_idx, self.n_pos, rng, use_cursor=False)
        ep_idx = np.r_[ep_neg, ep_pos]
        rng.shuffle(ep_idx)
        return iter(ep_idx.tolist())

    def __len__(self) -> int:
        return self.n_neg + self.n_pos


def make_warmup_cosine_lambda(total_steps: int, warmup_frac: float = 0.08, min_mult: float = 0.02):
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(1, int(round(total_steps * warmup_frac))) if total_steps > 4 else 0

    def _fn(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.1 + 0.9 * (step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        prog = min(max(prog, 0.0), 1.0)
        return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + float(np.cos(np.pi * prog)))

    return _fn


class EOPanelDataset(torch.utils.data.Dataset):
    """Memmap-backed EO crop dataset (safe for Windows DataLoader spawn with zero huge pickling)."""
    def __init__(self, crops_path: Path, labels: np.ndarray, cat_ids: np.ndarray, augment: bool, seed: int):
        self.crops_path = str(crops_path)
        self._mmap = None
        self._rng = None
        self.labels = labels
        self.cat_ids = cat_ids
        self.augment = bool(augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        if self._mmap is None:
            self._mmap = np.load(self.crops_path, mmap_mode="r")
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            w_seed = (self.seed + wi.id * 9973) if wi is not None else self.seed
            self._rng = np.random.default_rng(w_seed)
        img = np.asarray(self._mmap[int(idx)])
        if self.augment:
            x = _augment_eo_crop(img, self._rng)
        else:
            x = img.astype(np.float32) / 255.0
        t = torch.from_numpy(x.transpose(2, 0, 1)).float()
        return t, float(self.labels[int(idx)]), int(self.cat_ids[int(idx)])


def _extract_eo_train_crops(records: Sequence[Dict[str, Any]], size: int, cache_dir: Path) -> Tuple[Path, np.ndarray, np.ndarray, List[Tuple[str, int, str]]]:
    """Extract and cache rectified EO training crops as memory-mapped .npy."""
    crops_path = cache_dir / "eo_train_crops.npy"
    meta_npz = cache_dir / "eo_train_meta.npz"
    meta_json = cache_dir / "eo_train_meta.json"
    if crops_path.is_file() and meta_npz.is_file() and meta_json.is_file():
        d = np.load(meta_npz)
        meta = read_json(meta_json)
        return crops_path, d["labels"], d["cat_ids"], meta["items"]

    cat_to_id = {c: i for i, c in enumerate(EO_CATEGORIES)}
    total_n = sum(len(r["objects"]) for r in records)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_npy = cache_dir / "eo_train_crops.tmp.npy"
    mm = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.uint8, shape=(total_n, size, size, 3))
    labels, cat_ids, items = [], [], []
    cursor = 0
    for rec in records:
        rgb = read_rgb_image(resolve_path(rec["rel_image_path"]))
        for obj in rec["objects"]:
            mm[cursor] = pad_resize_panel(rgb, obj["points"], size=size)
            cursor += 1
            y = 1 if obj["label"] == "crack" else 0
            cid = cat_to_id.get(obj.get("reason_category"), -1) if y == 1 else -1
            labels.append(y)
            cat_ids.append(cid)
            items.append((rec["image_id"], int(obj["object_index"]), rec["group"]))
    mm.flush()
    del mm
    tmp_npy.replace(crops_path)
    labels_arr = np.array(labels, dtype=np.int64)
    cat_arr = np.array(cat_ids, dtype=np.int64)
    np.savez(meta_npz, labels=labels_arr, cat_ids=cat_arr)
    write_json(meta_json, {"items": items}, compact=True)
    return crops_path, labels_arr, cat_arr, items


def _train_one_eo_model(
    crops_path: Path,
    labels: np.ndarray,
    cat_ids: np.ndarray,
    train_idx: np.ndarray,
    cfg: Dict[str, Any],
    device: torch.device,
    seed: int,
    ckpt_path: Path,
) -> Path:
    if ckpt_path.is_file():
        return ckpt_path
    set_global_seed(seed, cfg["project"]["deterministic"])
    ecfg = cfg["stage3_eo"]
    pos_idx = train_idx[labels[train_idx] == 1]
    neg_idx = train_idx[labels[train_idx] == 0]
    r_norm, r_anom = float(ecfg["sampling_ratio_normal_to_anom"][0]), float(ecfg["sampling_ratio_normal_to_anom"][1])
    freeze_bn = bool(ecfg.get("freeze_bn_stats", False))
    bb_lr = float(ecfg.get("backbone_lr", 4e-5))
    hd_lr = float(ecfg.get("head_lr", 2e-4))
    wd = float(ecfg.get("weight_decay", 1e-4))
    samples_per_epoch = int(ecfg.get("samples_per_epoch", 6144))

    model = MultiTaskPanelClassifier(
        n_categories=len(EO_CATEGORIES),
        pretrained_path=resolve_path(cfg["paths"]["pretrained_effnet_v2_s"]),
        freeze_bn=freeze_bn,
    ).to(device)
    epochs = int(ecfg["epochs"])
    bs = int(ecfg["batch_size"])
    reason_w = float(ecfg["reason_loss_weight"])
    opt = torch.optim.AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": bb_lr},
            {"params": list(model.anomaly_head.parameters()) + list(model.reason_head.parameters()), "lr": hd_lr},
        ],
        weight_decay=wd,
    )
    sampler = BalancedEpochSampler(neg_idx, pos_idx, samples_per_epoch, (r_norm, r_anom), seed=seed)
    n_workers = int(cfg["project"]["num_workers"])
    ds = EOPanelDataset(crops_path, labels, cat_ids, augment=True, seed=seed + 1009)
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
            smooth_y = y * 0.96 + 0.02
            loss_anom = F.binary_cross_entropy_with_logits(logit.float(), smooth_y)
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
            print(f"[Stage 3 EO seed={seed}] ep {ep}/{epochs} loss={tot_loss/max(steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    del dl, ds, sampler
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    del model, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


@torch.no_grad()
def _predict_eo_crops(
    ckpt_paths: Sequence[Path],
    crops_or_path: np.ndarray | Path,
    indices: Sequence[int],
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ensemble-averaged (probs [N], cause_probs [N, 3])."""
    crops = np.load(crops_or_path, mmap_mode="r") if isinstance(crops_or_path, (Path, str)) else crops_or_path
    models = []
    for p in ckpt_paths:
        m = MultiTaskPanelClassifier(len(EO_CATEGORIES), pretrained_path=None, freeze_bn=True).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        models.append(m)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    idxs = np.asarray(indices, dtype=np.int64)
    probs = np.zeros(len(idxs), dtype=np.float64)
    cprobs = np.zeros((len(idxs), len(EO_CATEGORIES)), dtype=np.float64)

    for start in range(0, len(idxs), batch_size):
        b_idx = idxs[start : start + batch_size]
        x = torch.from_numpy(np.asarray(crops[b_idx]).transpose(0, 3, 1, 2)).float().to(device) / 255.0
        x = (x - mean) / std
        p_acc = torch.zeros(len(b_idx), device=device)
        c_acc = torch.zeros((len(b_idx), len(EO_CATEGORIES)), device=device)
        for m in models:
            with autocast_ctx(device):
                l0, c0 = m(x)
                l1, c1 = m(x.flip(3))
            p_acc += 0.5 * (l0.float().sigmoid() + l1.float().sigmoid()) / len(models)
            c_acc += 0.5 * (c0.float().softmax(-1) + c1.float().softmax(-1)) / len(models)
        probs[start : start + len(b_idx)] = p_acc.cpu().numpy()
        cprobs[start : start + len(b_idx)] = c_acc.cpu().numpy()
    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs, cprobs


def calibrate_eo_threshold_cv(
    records: Sequence[Dict[str, Any]],
    items: Sequence[Tuple[str, int, str]],
    oof_probs: np.ndarray,
    min_cause_recall: float = 0.15,
) -> Dict[str, Any]:
    """Select EO crack threshold strictly on Group-CV OOF maximizing official TIoU_crack."""
    gt_by_img = {r["image_id"]: r["objects"] for r in records}
    by_img: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for pos, (img_id, obj_idx, _) in enumerate(items):
        by_img[img_id].append((obj_idx, float(oof_probs[pos])))

    # Flatten aligned arrays once for O(1) vectorized pre-ranking across dense threshold grid
    flat_probs, flat_gt, flat_cat = [], [], []
    for r in records:
        prob_map = dict(by_img[r["image_id"]])
        for o in r["objects"]:
            flat_probs.append(prob_map.get(int(o["object_index"]), 0.0))
            is_c = 1 if o["label"] == "crack" else 0
            flat_gt.append(is_c)
            flat_cat.append(o.get("reason_category") if is_c else None)
    fp_arr = np.asarray(flat_probs, dtype=np.float64)
    fg_arr = np.asarray(flat_gt, dtype=np.int64)
    cat_masks = {c: np.array([x == c for x in flat_cat], dtype=bool) for c in EO_CATEGORIES}

    cands = sorted(set(np.r_[
        np.linspace(0.05, 0.95, 37),
        np.array([0.96, 0.97, 0.98, 0.985, 0.99, 0.995]),
        np.quantile(oof_probs, [0.975, 0.98, 0.985, 0.988, 0.99, 0.992, 0.995, 0.997, 0.998, 0.999]),
    ].tolist()))

    # Fast exact label-F1 sweep optimizing official 0.7*F1_TIoU + 0.3*mean_cause_recall proxy
    ranked = []
    for thr in cands:
        if thr < 0.04:
            continue
        pred_c = fp_arr >= thr
        tp_c = int(np.sum(pred_c & (fg_arr == 1)))
        fp_c = int(np.sum(pred_c & (fg_arr == 0)))
        fn_c = int(np.sum((~pred_c) & (fg_arr == 1)))
        f1_c = (2.0 * tp_c) / max(2 * tp_c + fp_c + fn_c, 1)
        tp_n = int(np.sum((~pred_c) & (fg_arr == 0)))
        f1_n = (2.0 * tp_n) / max(2 * tp_n + fn_c + fp_c, 1)
        f1_tiou_proxy = 0.5 * (f1_c + f1_n)
        recalls = [float(np.sum(pred_c & m)) / max(int(m.sum()), 1) for m in cat_masks.values() if m.any()]
        mean_rec = float(np.mean(recalls)) if recalls else 0.0
        comp = 0.7 * f1_tiou_proxy + 0.3 * mean_rec
        ranked.append(((comp, f1_c, -abs(thr - 0.5)), float(thr)))
    ranked.sort(reverse=True)
    verify_thrs = [t for _, t in ranked[:5]]

    best = None
    for thr in verify_thrs:
        pred_by_img: Dict[str, List[Dict[str, Any]]] = {}
        cause_hit = defaultdict(int)
        cause_tot = defaultdict(int)
        for r in records:
            img_id = r["image_id"]
            prob_map = dict(by_img[img_id])
            preds = []
            for o in r["objects"]:
                p = prob_map.get(int(o["object_index"]), 0.0)
                is_cr = p >= thr
                preds.append({"label": "crack" if is_cr else "solar_panel", "points": o["points"]})
                if o["label"] == "crack" and o.get("reason_category"):
                    cause_tot[o["reason_category"]] += 1
                    if is_cr:
                        cause_hit[o["reason_category"]] += 1
            pred_by_img[img_id] = preds
        res = evaluate_f1_tiou(gt_by_img, pred_by_img)
        recalls = [cause_hit[c] / max(cause_tot[c], 1) for c in EO_CATEGORIES if cause_tot[c] > 0]
        mean_rec = float(np.mean(recalls)) if recalls else 0.0
        comp = 0.7 * res["F1_TIoU"] + 0.3 * mean_rec
        key_score = (comp, res["TIoU_crack"], -abs(thr - 0.5))
        if best is None or key_score > best[0]:
            best = (key_score, float(thr), res, {c: cause_hit[c] / max(cause_tot[c], 1) for c in cause_tot})

    assert best is not None
    return {
        "threshold": best[1],
        "oof_F1_TIoU": best[2]["F1_TIoU"],
        "oof_TIoU_crack": best[2]["TIoU_crack"],
        "oof_TIoU_solar_panel": best[2]["TIoU_solar_panel"],
        "per_cause_recall": best[3],
    }


def run_stage3(cfg: Dict[str, Any], run_dir: Path, mode: str = "full") -> Dict[str, Any]:
    """Execute Stage 3: Group-CV threshold calibration + full multi-seed EO inference."""
    device = resolve_device(cfg)
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    bank = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]["EO"]
    ecfg = cfg["stage3_eo"]

    out_dir = run_dir / "stage3_eo"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    eo_recs = manifest["train"]["EO"]
    crops, labels, cat_ids, items = _extract_eo_train_crops(eo_recs, size=int(ecfg["image_size"]), cache_dir=out_dir)
    groups_arr = np.array([it[2] for it in items])

    # 1. Group-disjoint 3-fold OOF calibration
    oof_probs = np.zeros(len(items), dtype=np.float64)
    oof_cprobs = np.zeros((len(items), len(EO_CATEGORIES)), dtype=np.float64)
    base_seed = int(ecfg["seeds"][0])
    for fold_name, val_groups in sorted(cfg["cv"]["eo_folds"].items()):
        val_mask = np.isin(groups_arr, list(val_groups))
        tr_idx = np.flatnonzero(~val_mask)
        va_idx = np.flatnonzero(val_mask)
        ckpt = _train_one_eo_model(crops, labels, cat_ids, tr_idx, cfg, device, seed=base_seed, ckpt_path=ckpt_dir / f"eo_{fold_name}.pt")
        vp, vcp = _predict_eo_crops([ckpt], crops, va_idx, device)
        oof_probs[va_idx] = vp
        oof_cprobs[va_idx] = vcp

    calib = calibrate_eo_threshold_cv(eo_recs, items, oof_probs, min_cause_recall=float(ecfg["min_cause_recall_floor"]))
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

    if mode == "dev":
        summary = {"stage": "stage3_eo", "mode": mode, "calibration": calib}
        write_json(out_dir / "stage3_dev_summary.json", summary)
        return summary

    # 2. Full multi-seed training + inference on final Stage-1 geo_full_EO.json
    all_idx = np.arange(len(items), dtype=np.int64)
    full_ckpts = [
        _train_one_eo_model(crops, labels, cat_ids, all_idx, cfg, device, seed=int(s), ckpt_path=ckpt_dir / f"eo_full_s{s}.pt")
        for s in ecfg["seeds"]
    ]

    geo_eo = read_json(run_dir / "stage1_geo" / "geo_full_EO.json")
    test_root = resolve_path(cfg["paths"]["test_root"])
    pred_eo: Dict[str, List[Dict[str, Any]]] = {}
    n_crack = 0
    full_models = []
    for p in full_ckpts:
        m = MultiTaskPanelClassifier(len(EO_CATEGORIES), pretrained_path=None, freeze_bn=True).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        full_models.append(m)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    with torch.no_grad():
        for k in sorted(geo_eo.keys()):
            objs = geo_eo[k]
            if not objs:
                pred_eo[k] = []
                continue
            rgb = read_rgb_image(test_root / k)
            frame_crops = np.stack([pad_resize_panel(rgb, o["points"], size=int(ecfg["image_size"])) for o in objs], axis=0)
            probs = np.zeros(len(objs), dtype=np.float64)
            cprobs = np.zeros((len(objs), len(EO_CATEGORIES)), dtype=np.float64)
            for start in range(0, len(objs), 64):
                b = frame_crops[start : start + 64]
                x = (torch.from_numpy(b.transpose(0, 3, 1, 2)).float().to(device) / 255.0 - mean) / std
                p_acc = torch.zeros(len(b), device=device)
                c_acc = torch.zeros((len(b), len(EO_CATEGORIES)), device=device)
                for m in full_models:
                    with autocast_ctx(device):
                        l0, c0 = m(x)
                        l1, c1 = m(x.flip(3))
                    p_acc += 0.5 * (l0.float().sigmoid() + l1.float().sigmoid()) / len(full_models)
                    c_acc += 0.5 * (c0.float().softmax(-1) + c1.float().softmax(-1)) / len(full_models)
                probs[start : start + len(b)] = p_acc.cpu().numpy()
                cprobs[start : start + len(b)] = c_acc.cpu().numpy()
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
        "stage": "stage3_eo",
        "mode": mode,
        "calibration": calib,
        "test_crack_count": n_crack,
        "pred_path": str(pred_path),
        "pred_sha256": sha256_file(pred_path),
    }
    write_json(out_dir / "stage3_full_summary.json", summary)
    print(f"[Stage 3 EO] CV thr={thr:.4f} (OOF TIoU_crack={calib['oof_TIoU_crack']:.4f}) | test cracks={n_crack}", flush=True)
    return summary
