"""Clean v2 Stage 4: Anti-Shortcut Dual-Representation IR Hotspot Classifier (Spatial-MIL + label_by_myself).

Key improvements over Clean v1 (strictly zero Public LB, 100% fold-disjoint):
1. Leak-free label_by_myself IR thermal bank:
   - Synthesizes true hotspot_point / hotspot_region delta-T signatures AND physics 1/3-panel bypass-diode
     strips onto normal panels across ALL training groups (breaks G02/G04 farm-identity shortcut and
     teaches bypass-diode geometry even when G03 is held out!).
   - Synthesizes benign_hot (junction-box / benign warm spot) HARD NEGATIVES onto normal panels (y=0,
     zero spatial mask) AND oversamples real benign_hot panels 5x to slash false positives!
2. SpatialMILDefectNet with 10x10 dense defect heatmap head supervised by pixel-level hotspot masks
   and all-zero normal / benign_hot masks (tiny 1% hotspots are never diluted by global pooling!).
3. Anti-shortcut resolution/blur jitter + synthetic palette colorization applied AFTER delta-T synthesis.
4. Dual-backbone + dual-representation ensemble (EfficientNetV2-S rgb2gray + EfficientNetV2-S palette_rel
   + ConvNeXt-Tiny palette_rel) + EMA + 4-way flip TTA.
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

from .defect_bank import build_ir_defect_bank, synthesize_ir_thermal
from .models_v2 import ModelEMA, SpatialMILDefectNet, spatial_defect_loss
from .palette import build_relative_temp_channels, colorize_gray_ir, ir_to_temperature_gray
from .stage0_prep import IR_CATEGORIES
from .stage3_eo import IMAGENET_MEAN, IMAGENET_STD, make_warmup_cosine_lambda
from .stage4_ir_base import (
    RECT_H,
    RECT_W,
    _calibrate_ir_threshold,
    _sigmoid,
    detect_bypass_strips,
    match_gray_heat_patterns,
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


class IRAntiShortcutSampler(torch.utils.data.Sampler[Tuple[int, int]]):
    """Yields (crop_idx, mode_flag): 0=real_neg, 1=real_pos, 2=synth_hotspot_on_neg, 3=synth_benign_on_neg."""

    def __init__(
        self,
        neg_idx: np.ndarray,
        pos_idx: np.ndarray,
        hard_neg_idx: np.ndarray,
        samples_per_epoch: int,
        pos_frac: float = 0.42,
        synth_pos_share: float = 0.50,
        synth_benign_share: float = 0.35,
        seed: int = 2026,
    ):
        self.neg_idx = np.asarray(neg_idx, dtype=np.int64)
        self.pos_idx = np.asarray(pos_idx, dtype=np.int64)
        self.hard_neg_idx = np.asarray(hard_neg_idx, dtype=np.int64)
        self.samples_per_epoch = int(samples_per_epoch)

        n_pos_tot = int(round(self.samples_per_epoch * float(pos_frac)))
        self.n_synth_pos = int(round(n_pos_tot * float(synth_pos_share))) if len(self.neg_idx) else 0
        self.n_real_pos = max(n_pos_tot - self.n_synth_pos, 0) if len(self.pos_idx) else 0

        n_neg_tot = max(self.samples_per_epoch - self.n_synth_pos - self.n_real_pos, 0)
        self.n_synth_ben = int(round(n_neg_tot * float(synth_benign_share))) if len(self.neg_idx) else 0
        self.n_hard_neg = min(len(self.hard_neg_idx) * 5, n_neg_tot // 6) if len(self.hard_neg_idx) else 0
        self.n_real_neg = max(n_neg_tot - self.n_synth_ben - self.n_hard_neg, 0)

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
        rng = np.random.default_rng(self.seed + self.epoch * 1013)
        self.epoch += 1
        rneg = self._draw_neg_rotating(self.n_real_neg, rng)
        hneg = self._draw_pool(self.hard_neg_idx, self.n_hard_neg, rng)
        sben = self._draw_neg_rotating(self.n_synth_ben, rng)
        rpos = self._draw_pool(self.pos_idx, self.n_real_pos, rng)
        spos = self._draw_neg_rotating(self.n_synth_pos, rng)

        pairs = (
            [(int(i), 0) for i in rneg]
            + [(int(i), 0) for i in hneg]
            + [(int(i), 3) for i in sben]
            + [(int(i), 1) for i in rpos]
            + [(int(i), 2) for i in spos]
        )
        order = rng.permutation(len(pairs))
        return iter([pairs[int(k)] for k in order])

    def __len__(self) -> int:
        return self.n_real_neg + self.n_hard_neg + self.n_synth_ben + self.n_real_pos + self.n_synth_pos


class IRV2Dataset(torch.utils.data.Dataset):
    """Memmap-backed IR dataset with fold-clean thermal synthesis (hotspot + benign_hot) & palette domain aug."""

    def __init__(
        self,
        crops_gray_path: Path,
        crops_rel_path: Path,
        labels: np.ndarray,
        cat_ids: np.ndarray,
        spatial_masks: np.ndarray,
        has_spatial: np.ndarray,
        bank_path: Path,
        allowed_tpl_indices: np.ndarray,
        rep_mode: str,
        palette_rgb: np.ndarray,
        lut: np.ndarray,
        palette_aug_prob: float,
        seed: int,
    ):
        self.crops_gray_path = str(crops_gray_path)
        self.crops_rel_path = str(crops_rel_path)
        self.bank_path = str(bank_path)
        self._mm_gray = None
        self._mm_rel = None
        self._bank = None
        self._rng = None
        self.labels = labels
        self.cat_ids = cat_ids
        self.spatial_masks = spatial_masks
        self.has_spatial = has_spatial
        self.allowed_tpl_indices = np.asarray(allowed_tpl_indices, dtype=np.int64)
        self.rep_mode = rep_mode
        self.palette_rgb = palette_rgb
        self.lut = lut
        self.palette_aug_prob = float(palette_aug_prob)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, item: Tuple[int, int]):
        if self._mm_gray is None:
            self._mm_gray = np.load(self.crops_gray_path, mmap_mode="r")
            self._mm_rel = np.load(self.crops_rel_path, mmap_mode="r")
        if self._bank is None:
            d = np.load(self.bank_path, allow_pickle=False)
            self._bank = {
                "delta_t": d["delta_t"],
                "rel_box": d["rel_box"],
                "tpl_kinds": d["tpl_kinds"],
                "tpl_cats": d["tpl_cats"],
            }
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            w_seed = (self.seed + wi.id * 9973) if wi is not None else self.seed
            self._rng = np.random.default_rng(w_seed)

        rng = self._rng
        idx, mode = int(item[0]), int(item[1])
        g = np.asarray(self._mm_gray[idx])

        synthesized = False
        if mode == 2:
            g, m10, syn_cat = synthesize_ir_thermal(
                g, self._bank["delta_t"], self._bank["rel_box"],
                self._bank["tpl_kinds"], self._bank["tpl_cats"],
                self.allowed_tpl_indices, "hotspot", rng, grid_size=10,
            )
            y = 1.0
            cid = int(syn_cat)
            hm = bool(m10.sum() > 0)
            synthesized = True
        elif mode == 3 and len(self.allowed_tpl_indices) > 0:
            g, m10, _ = synthesize_ir_thermal(
                g, self._bank["delta_t"], self._bank["rel_box"],
                self._bank["tpl_kinds"], self._bank["tpl_cats"],
                self.allowed_tpl_indices, "benign_hot", rng, grid_size=10,
            )
            y = 0.0
            cid = -1
            hm = True
            synthesized = True
        else:
            y = float(self.labels[idx])
            cid = int(self.cat_ids[idx])
            m10 = self.spatial_masks[idx].astype(np.float32)
            hm = bool(self.has_spatial[idx])

        # Resolution/blur jitter in temperature space BEFORE palette mapping (anti-scale shortcut)
        if rng.random() < 0.35:
            h, w = g.shape[:2]
            s = float(rng.uniform(0.35, 0.90))
            sh, sw = max(24, int(round(h * s))), max(24, int(round(w * s)))
            g = cv2.resize(cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
            synthesized = True

        # Build representation (rgb2gray or palette_rel) with 50% synthetic test-palette colorization
        use_pal = rng.random() < self.palette_aug_prob
        if self.rep_mode == "rgb2gray":
            if use_pal:
                col_rgb = colorize_gray_ir(g, self.palette_rgb, rng=rng, jitter=True)
                g_out = cv2.cvtColor(col_rgb, cv2.COLOR_RGB2GRAY)
            else:
                g_out = g
            img = np.repeat(g_out[..., None], 3, axis=-1).astype(np.float32) / 255.0
        else:
            if use_pal:
                col_rgb = colorize_gray_ir(g, self.palette_rgb, rng=rng, jitter=True)
                g_inv, _ = ir_to_temperature_gray(col_rgb, self.lut)
                rel = build_relative_temp_channels(g_inv, [g_inv])[0]
                img = rel.astype(np.float32) / 255.0
            elif synthesized:
                rel = build_relative_temp_channels(g, [g])[0]
                img = rel.astype(np.float32) / 255.0
            else:
                img = np.asarray(self._mm_rel[idx]).astype(np.float32) / 255.0

        # Joint spatial flips + horizontal aspect-ratio jitter (destroys black-bar width farm shortcut!)
        if rng.random() < 0.5:
            img = img[:, ::-1].copy()
            m10 = m10[:, ::-1].copy()
        if rng.random() < 0.5:
            img = img[::-1, :].copy()
            m10 = m10[::-1, :].copy()
        if rng.random() < 0.50:
            h, w = img.shape[:2]
            sx = float(rng.uniform(0.82, 1.22))
            nw = max(32, int(round(w * sx)))
            xs = cv2.resize(img, (nw, h), interpolation=cv2.INTER_LINEAR)
            if nw <= w:
                x_pad = np.zeros_like(img)
                x0 = (w - nw) // 2
                x_pad[:, x0 : x0 + nw] = xs
                img = x_pad
            else:
                cx0 = (nw - w) // 2
                img = xs[:, cx0 : cx0 + w]
            mh, mw = m10.shape[:2]
            nmw = max(2, int(round(mw * sx)))
            ms = cv2.resize(m10, (nmw, mh), interpolation=cv2.INTER_AREA)
            if nmw <= mw:
                m_pad = np.zeros_like(m10)
                mx0 = (mw - nmw) // 2
                m_pad[:, mx0 : mx0 + nmw] = ms
                m10 = m_pad
            else:
                mcx0 = (nmw - mw) // 2
                m10 = ms[:, mcx0 : mcx0 + mw]
        if rng.random() < 0.5:
            bg = img.max(axis=-1, keepdims=True) <= 0.015
            img = np.clip(img * float(rng.uniform(0.84, 1.16)) + float(rng.uniform(-0.06, 0.06)), 0.0, 1.0)
            img = np.where(bg, 0.0, img)

        return (
            torch.from_numpy(img.transpose(2, 0, 1)).float(),
            y,
            cid,
            torch.from_numpy(m10).float(),
            hm,
        )


def _train_one_ir_v2(
    arch: str,
    rep_mode: str,
    crops_gray_path: Path,
    crops_rel_path: Path,
    labels: np.ndarray,
    cat_ids: np.ndarray,
    ir_bank: Dict[str, Any],
    bank_path: Path,
    train_idx: np.ndarray,
    val_groups: Sequence[str],
    palette_rgb: np.ndarray,
    lut: np.ndarray,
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

    pos_idx = train_idx[labels[train_idx] == 1]
    neg_idx = train_idx[labels[train_idx] == 0]
    ben_mask = ir_bank["benign_hard_neg"]
    hard_neg_idx = train_idx[(labels[train_idx] == 0) & ben_mask[train_idx]]

    val_set = set(val_groups)
    tpl_groups = ir_bank["tpl_groups"]
    allowed_tpl = np.flatnonzero([str(g) not in val_set for g in tpl_groups]) if len(tpl_groups) else np.empty(0, dtype=np.int64)

    pretrained_key = "pretrained_effnet_v2_s" if arch == "efficientnet_v2_s" else "pretrained_convnext_tiny"
    freeze_bn = (arch == "efficientnet_v2_s")  # Preserves ImageNet BN across palette domain shift
    bb_lr = 3.0e-5 if arch == "efficientnet_v2_s" else 3.5e-5
    hd_lr = 2.0e-4
    wd = 2.0e-4 if arch == "efficientnet_v2_s" else 1.0e-3

    model = SpatialMILDefectNet(
        arch=arch,
        n_categories=len(IR_CATEGORIES),
        pretrained_path=resolve_path(cfg["paths"][pretrained_key]),
        freeze_bn=freeze_bn,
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
    sampler = IRAntiShortcutSampler(
        neg_idx=neg_idx,
        pos_idx=pos_idx,
        hard_neg_idx=hard_neg_idx,
        samples_per_epoch=samples_per_epoch,
        pos_frac=0.42,
        synth_pos_share=0.50,
        synth_benign_share=0.35 if len(allowed_tpl) > 0 else 0.0,
        seed=seed,
    )
    n_workers = int(cfg["project"]["num_workers"])
    ds = IRV2Dataset(
        crops_gray_path=crops_gray_path,
        crops_rel_path=crops_rel_path,
        labels=labels,
        cat_ids=cat_ids,
        spatial_masks=ir_bank["spatial_masks"],
        has_spatial=ir_bank["has_spatial"],
        bank_path=bank_path,
        allowed_tpl_indices=allowed_tpl,
        rep_mode=rep_mode,
        palette_rgb=palette_rgb,
        lut=lut,
        palette_aug_prob=float(cfg["stage4_ir_base"]["train_palette_aug_prob"]),
        seed=seed + 1013,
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
            print(f"[IR v2 {arch} {rep_mode} s={seed} tpl={len(allowed_tpl)}] ep {ep}/{epochs} loss={tot_loss/max(steps,1):.4f} sp={tot_sp/max(steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    del dl, ds, sampler
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "rep_mode": rep_mode, "state_dict": ema.ema.state_dict()}, ckpt_path)
    del model, ema, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def _load_ir_v2_models(ckpt_paths: Sequence[Path], device: torch.device) -> List[nn.Module]:
    models = []
    for p in ckpt_paths:
        blob = torch.load(p, map_location=device, weights_only=True)
        m = SpatialMILDefectNet(blob["arch"], n_categories=len(IR_CATEGORIES), pretrained_path=None, freeze_bn=False).to(device)
        m.load_state_dict(blob["state_dict"])
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def _predict_ir_v2_models(
    models: Sequence[nn.Module],
    imgs_3ch_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ensemble inference with 4-way flip TTA returning (logits [N], cause_probs [N, 3])."""
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    n = len(imgs_3ch_u8)
    logits = np.zeros(n, dtype=np.float64)
    cprobs = np.zeros((n, len(IR_CATEGORIES)), dtype=np.float64)
    for start in range(0, n, batch_size):
        b = np.asarray(imgs_3ch_u8[start : start + batch_size])
        x = (torch.from_numpy(b.transpose(0, 3, 1, 2)).float().to(device) / 255.0 - mean) / std
        l_acc = torch.zeros(len(b), device=device)
        c_acc = torch.zeros((len(b), len(IR_CATEGORIES)), device=device)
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


def run_stage4_v2(
    cfg: Dict[str, Any],
    base_run_dir: Path,
    v2_run_dir: Path,
    bank_reason_path: Optional[Path] = None,
    epochs: int = 12,
    samples_per_epoch: int = 6144,
    run_test_inference: bool = True,
) -> Dict[str, Any]:
    """Execute Clean v2 Stage 4 IR Group-CV + dual-backbone dual-representation full inference + gray rules."""
    device = resolve_device(cfg)
    manifest = read_json(base_run_dir / "stage0_prep" / "manifest.json")
    rb_p = bank_reason_path if bank_reason_path is not None else (base_run_dir / "stage0_prep" / "reason_bank.json")
    bank = read_json(rb_p)["full"]["IR"]
    pal_npz = np.load(base_run_dir / "stage0_prep" / "palette.npz")
    palette_rgb, lut = pal_npz["palette_rgb"], pal_npz["lut"]
    train_root = resolve_path(cfg["paths"]["train_root"])
    icfg = cfg["stage4_ir_base"]

    # Reuse existing Stage 4 IR crop memmap caches from base_run_dir
    src_ir_dir = base_run_dir / "stage4_ir_base"
    crops_gray = src_ir_dir / "ir_train_gray.npy"
    crops_rel = src_ir_dir / "ir_train_rel.npy"
    rect_gray = np.load(src_ir_dir / "ir_train_rect.npy", mmap_mode="r")
    meta_npz = np.load(src_ir_dir / "ir_train_meta.npz")
    labels, cat_ids = meta_npz["labels"], meta_npz["cat_ids"]
    items = read_json(src_ir_dir / "ir_train_meta.json")["items"]
    groups_arr = np.array([it[2] for it in items])
    ir_recs = manifest["train"]["IR"]

    out_dir = v2_run_dir / "stage4_ir_base"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "ir_train_meta.json", {"items": items}, compact=True)

    bank_path = v2_run_dir / "defect_bank" / "ir_defect_bank.npz"
    ir_bank = build_ir_defect_bank(manifest, items, labels, lut, train_root, bank_path)
    print(f"[IR v2 Bank] templates={len(ir_bank['delta_t'])}, benign_hard_neg={int(ir_bank['benign_hard_neg'].sum())}, pos_spatial={int((ir_bank['has_spatial'] & (labels==1)).sum())}", flush=True)

    # 3-model ensemble per fold:
    #   A (rgb2gray): EfficientNetV2-S
    #   B (palette_rel): EfficientNetV2-S + ConvNeXt-Tiny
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

        ck_a = _train_one_ir_v2(
            "efficientnet_v2_s", "rgb2gray", crops_gray, crops_rel, labels, cat_ids, ir_bank, bank_path,
            tr_idx, val_groups, palette_rgb, lut, cfg, device, base_seed,
            ckpt_dir / f"ir_v2_eff_rgb2gray_{fold_name}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        )
        ck_b1 = _train_one_ir_v2(
            "efficientnet_v2_s", "palette_rel", crops_gray, crops_rel, labels, cat_ids, ir_bank, bank_path,
            tr_idx, val_groups, palette_rgb, lut, cfg, device, base_seed + 11,
            ckpt_dir / f"ir_v2_eff_palrel_{fold_name}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        )
        ck_b2 = _train_one_ir_v2(
            "convnext_tiny", "palette_rel", crops_gray, crops_rel, labels, cat_ids, ir_bank, bank_path,
            tr_idx, val_groups, palette_rgb, lut, cfg, device, base_seed + 29,
            ckpt_dir / f"ir_v2_cnx_palrel_{fold_name}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        )

        ma = _load_ir_v2_models([ck_a], device)
        mb = _load_ir_v2_models([ck_b1, ck_b2], device)
        for c_start in range(0, len(va_idx), 256):
            sub = va_idx[c_start : c_start + 256]
            g_sub = np.asarray(mm_gray[sub])
            r_sub = np.asarray(mm_rel[sub])
            la, ca = _predict_ir_v2_models(ma, np.repeat(g_sub[..., None], 3, axis=-1), device)
            lb, cb = _predict_ir_v2_models(mb, r_sub, device)
            oof_la_gray[sub] = la
            oof_lb_gray[sub] = lb
            oof_cp_gray[sub] = 0.4 * ca + 0.6 * cb

            col_g3, col_r3 = [], []
            for g_one in g_sub:
                col_rgb = colorize_gray_ir(g_one, palette_rgb, rng=sim_rng, jitter=False)
                g_cv = cv2.cvtColor(col_rgb, cv2.COLOR_RGB2GRAY)
                col_g3.append(np.repeat(g_cv[..., None], 3, axis=-1))
                g_inv, _ = ir_to_temperature_gray(col_rgb, lut)
                col_r3.append(build_relative_temp_channels(g_inv, [g_inv])[0])
            la_c, ca_c = _predict_ir_v2_models(ma, np.stack(col_g3, axis=0), device)
            lb_c, cb_c = _predict_ir_v2_models(mb, np.stack(col_r3, axis=0), device)
            oof_la_colsim[sub] = la_c
            oof_lb_colsim[sub] = lb_c
            oof_cp_colsim[sub] = 0.4 * ca_c + 0.6 * cb_c
        del ma, mb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Weight palette_rel (2 backbones) 0.60 and rgb2gray (1 backbone) 0.40
    oof_prob_gray = _sigmoid(0.40 * oof_la_gray + 0.60 * oof_lb_gray)
    oof_prob_colsim = _sigmoid(0.35 * oof_la_colsim + 0.65 * oof_lb_colsim)
    calib_gray = _calibrate_ir_threshold(ir_recs, items, oof_prob_gray)
    calib_colsim = _calibrate_ir_threshold(ir_recs, items, oof_prob_colsim)
    np.savez(
        out_dir / "ir_oof_scores.npz",
        la_gray=oof_la_gray,
        lb_gray=oof_lb_gray,
        la_colsim=oof_la_colsim,
        lb_colsim=oof_lb_colsim,
        prob_gray=oof_prob_gray,
        prob_colsim=oof_prob_colsim,
        cprobs_gray=oof_cp_gray,
        cprobs_colsim=oof_cp_colsim,
        labels=labels,
        cat_ids=cat_ids,
        groups=groups_arr,
    )
    write_json(out_dir / "ir_cv_calibration.json", {"gray": calib_gray, "colorized_sim": calib_colsim})
    print(f"[Stage 4 IR v2 CV] gray TIoU_hot={calib_gray['oof_TIoU_hotspot']:.4f} thr={calib_gray['threshold']:.4f} | colsim TIoU_hot={calib_colsim['oof_TIoU_hotspot']:.4f} thr={calib_colsim['threshold']:.4f}", flush=True)

    if not run_test_inference:
        summary = {"stage": "stage4_ir_v2", "calib_gray": calib_gray, "calib_colsim": calib_colsim}
        write_json(out_dir / "stage4_v2_cv_summary.json", summary)
        return summary

    # Full-data multi-backbone training
    all_idx = np.arange(len(items), dtype=np.int64)
    full_a, full_b = [], []
    for s in icfg["seeds"]:
        full_a.append(_train_one_ir_v2(
            "efficientnet_v2_s", "rgb2gray", crops_gray, crops_rel, labels, cat_ids, ir_bank, bank_path,
            all_idx, (), palette_rgb, lut, cfg, device, int(s),
            ckpt_dir / f"ir_v2_eff_rgb2gray_full_s{s}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        ))
        full_b.append(_train_one_ir_v2(
            "efficientnet_v2_s", "palette_rel", crops_gray, crops_rel, labels, cat_ids, ir_bank, bank_path,
            all_idx, (), palette_rgb, lut, cfg, device, int(s) + 11,
            ckpt_dir / f"ir_v2_eff_palrel_full_s{s}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        ))
        full_b.append(_train_one_ir_v2(
            "convnext_tiny", "palette_rel", crops_gray, crops_rel, labels, cat_ids, ir_bank, bank_path,
            all_idx, (), palette_rgb, lut, cfg, device, int(s) + 29,
            ckpt_dir / f"ir_v2_cnx_palrel_full_s{s}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        ))

    geo_ir = read_json(base_run_dir / "stage1_geo" / "geo_full_IR.json")
    colored_set = set(manifest["test"]["IR_colored"])
    test_root = resolve_path(cfg["paths"]["test_root"])
    size = int(icfg["image_size"])

    all_keys, all_idx_in_frame, all_is_col = [], [], []
    all_la, all_lb, all_cprobs = [], [], []
    gray_rect_crops, gray_keys, gray_idxs = [], [], []

    models_a = _load_ir_v2_models(full_a, device)
    models_b = _load_ir_v2_models(full_b, device)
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
        la, ca = _predict_ir_v2_models(models_a, pad_a_arr, device)
        lb, cb = _predict_ir_v2_models(models_b, pad_b_arr, device)
        cprob = 0.4 * ca + 0.6 * cb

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
    is_col_arr = np.array(all_is_col, dtype=bool)
    w_a = np.where(is_col_arr, 0.35, 0.40)
    base_prob = _sigmoid(w_a * la_arr + (1.0 - w_a) * lb_arr)

    base_scores_path = out_dir / "base_ir_scores.npz"
    np.savez(
        base_scores_path,
        key=np.array(all_keys),
        idx=np.array(all_idx_in_frame, dtype=np.int64),
        is_colored=is_col_arr,
        logit_a=la_arr,
        logit_b=lb_arr,
        prob=base_prob,
        cause_probs=cp_arr,
    )

    # Grayscale IR rules (directly on geo_full_IR.json + tracks_full_gray.npz, zero NaNs!)
    gt_npz = np.load(base_run_dir / "stage2_track" / "tracks_full_gray.npz")
    tr_lookup = {(str(k), int(i)): int(t) for k, i, t in zip(gt_npz["key"], gt_npz["idx"], gt_npz["T"])}
    score_lookup = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(all_keys, all_idx_in_frame))}

    pred_gray: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_ir.keys()) if k not in colored_set}
    gr_rules = icfg["gray_rules"]
    thr_gray = float(calib_gray["threshold"])

    if gray_rect_crops:
        g_crops_arr = np.stack(gray_rect_crops, axis=0)
        g_tracks = np.array([tr_lookup.get((k, i), -(pos + 1)) for pos, (k, i) in enumerate(zip(gray_keys, gray_idxs))], dtype=np.int64)
        next_tid = int(g_tracks.max()) + 1 if (g_tracks >= 0).any() else 0
        for pos in range(len(g_tracks)):
            if g_tracks[pos] < 0:
                g_tracks[pos] = next_tid
                next_tid += 1

        g_pos = np.array([score_lookup[(k, i)] for k, i in zip(gray_keys, gray_idxs)], dtype=np.int64)
        g_prob = base_prob[g_pos]
        g_cprob = cp_arr[g_pos]

        u_tr, inv = np.unique(g_tracks, return_inverse=True)
        tr_cnt = np.bincount(inv)
        tr_prob = (np.bincount(inv, g_prob) / np.maximum(tr_cnt, 1))[inv]
        tr_hit_frac = (np.bincount(inv, (g_prob >= thr_gray).astype(np.float64)) / np.maximum(tr_cnt, 1))[inv]

        S_strip = detect_bypass_strips(g_crops_arr, device)
        tol1, tol2 = float(gr_rules["strip_pos_thirds_tol"][0]), float(gr_rules["strip_pos_thirds_tol"][1])
        is_strip = (
            (S_strip[:, 0] > float(gr_rules["strip_score_thr"]))
            & (S_strip[:, 3] >= float(gr_rules["strip_step_thr"]))
            & ((np.abs(S_strip[:, 2] - 1.0 / 3.0) < tol1) | (np.abs(S_strip[:, 2] - 2.0 / 3.0) < tol2))
        )

        hm = match_gray_heat_patterns(rect_gray, labels, groups_arr, g_crops_arr, g_tracks, device)
        match_hot = (
            (hm["share"] >= float(gr_rules["match_hot_min_share"]))
            & (hm["hc"] >= float(gr_rules["match_hot_min_corr"]))
            & (hm["amp"] > float(gr_rules["match_hot_min_amp"]))
            & ((hm["n_views"] >= int(gr_rules["match_hot_min_views"])) | (hm["hc"] > hm["nc"]))
        )
        strong_frames = {k for k, q in zip(gray_keys, match_hot & (g_prob >= thr_gray)) if q}
        match_hot &= (
            (hm["n_views"] >= int(gr_rules["match_hot_min_views"]))
            | (g_prob >= thr_gray)
            | np.array([k in strong_frames for k in gray_keys], dtype=bool)
        )
        is_g04_crack = hm["g04_share"] >= 0.50

        base_hot = (tr_prob >= thr_gray) | (
            (tr_cnt[inv] >= int(gr_rules["track_consensus_min_views"]))
            & (tr_hit_frac >= float(gr_rules["track_consensus_min_frac"]))
        )
        keep_hot = is_strip | match_hot | base_hot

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
        "stage": "stage4_ir_v2",
        "calib_gray": calib_gray,
        "calib_colsim": calib_colsim,
        "gray_hot_count": n_gray_hot,
        "pred_gray_path": str(pred_gray_path),
        "base_scores_path": str(base_scores_path),
        "pred_gray_sha256": sha256_file(pred_gray_path),
    }
    write_json(out_dir / "stage4_full_summary.json", summary)
    print(f"[Stage 4 IR v2] gray thr={thr_gray:.4f} (OOF TIoU_hot={calib_gray['oof_TIoU_hotspot']:.4f}) | colsim OOF={calib_colsim['oof_TIoU_hotspot']:.4f} | test gray hot={n_gray_hot}", flush=True)
    return summary
