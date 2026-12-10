"""Clean v3 Stage 4: Sibling-Panel Residual Thermal Spatial-MIL IR Hotspot Classifier.

Key breakthroughs over Clean v2 (100% zero Public LB, 100% fold-disjoint, single-frame test-time valid):
1. Pixel-Aligned Sibling-Panel Residual Input [Ch0=Self-Contrast, Ch1=Sibling-Residual(P_i - M_frame), Ch2=Frame-Stretched]:
   - Aligns all panels within the SAME single image onto a shared (160, 96) canonical grid (checking 0/180 deg)
     and subtracts the median sibling panel M_frame.
   - Systematic junction boxes (G04/G07/G11 benign_hot) and array-wide edge glare (G12) cancel out in Ch1,
     while isolated true hotspots (G01/G02/G03/G04 + Private LB) blaze at full amplitude!
2. Clean handling of all new IR label_by_myself annotations:
   - Excludes all 8 neglected_hotpot panels from negative training pool (keeps validation GT 100% unmodified official GT).
   - Uses non-same-source DIFF_BEN (train_0387/0479/0555) + ORIG_BEN as fold-clean synthetic benign_hot templates.
   - Keeps high-amplitude same-source G04 SAME_BEN (train_1018/0983/0905/0799) as real hard negatives ONLY (never pasted
     randomly, letting Ch1 sibling-residual separate them cleanly without hurting true-hotspot recall).
3. Dual-backbone SpatialMILDefectNet (EfficientNetV2-S + ConvNeXt-Tiny) + EMA + 4-way TTA + sibling-residual Z-score
   + physical bypass-diode 1/3-strip routing (detect_bypass_strips).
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

from .defect_bank import _find_panel_bbox, build_ir_defect_bank, synthesize_ir_thermal
from .models_v2 import ModelEMA, SpatialMILDefectNet, spatial_defect_loss
from .palette import colorize_gray_ir, ir_to_temperature_gray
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
from .stage4_ir_v2 import IRAntiShortcutSampler, _load_ir_v2_models, _predict_ir_v2_models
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


def compute_ir_sibling_frame_channels(
    panel_crops_u8: Sequence[np.ndarray],
    fg_thr: int = 8,
    canon_hw: Tuple[int, int] = (160, 96),
) -> Tuple[np.ndarray, np.ndarray]:
    """Build 3-ch [Self-Contrast, Aligned Sibling Residual, Frame-Stretched] uint8 crops & scalar fz_sib per panel.

    Operates strictly within ONE single image (100% test-time valid on both gray and LUT-inverted colored IR).
    Returns (crops_3ch [K, H, W, 3] uint8, fz_sib [K] float32).
    """
    K = len(panel_crops_u8)
    if K == 0:
        return np.zeros((0, 320, 320, 3), dtype=np.uint8), np.zeros(0, dtype=np.float32)

    H, W = panel_crops_u8[0].shape[:2]
    ch, cw = canon_hw

    # 1. Extract panel bounding boxes, internal medians, and canonical (160, 96) centered maps
    bboxes = []
    meds = np.zeros(K, dtype=np.float32)
    canon_z = np.zeros((K, ch, cw), dtype=np.float32)
    all_fg_samples = []

    for k, g in enumerate(panel_crops_u8):
        y0, y1, x0, x1 = _find_panel_bbox(g)
        bboxes.append((y0, y1, x0, x1))
        fg = g[g > fg_thr]
        if len(fg) >= 16:
            med = float(np.median(fg))
            all_fg_samples.append(fg[:: max(1, len(fg) // 512)])
        else:
            med = 60.0
        meds[k] = med
        sub = g[y0:y1, x0:x1].astype(np.float32) - med
        sub[g[y0:y1, x0:x1] <= fg_thr] = 0.0
        canon_z[k] = cv2.resize(sub, (cw, ch), interpolation=cv2.INTER_AREA)

    if all_fg_samples:
        cat_fg = np.concatenate(all_fg_samples)
        p1, p99 = np.percentile(cat_fg, [1.0, 99.5])
        span = max(float(p99 - p1), 15.0)
    else:
        p1, span = 0.0, 255.0

    # 2. Compute pixel-aligned sibling median M_frame (checking 0 / 180 deg orientation per panel)
    if K >= 4:
        M0 = np.median(canon_z, axis=0)
        M180 = M0[::-1, ::-1]
        R0 = canon_z - M0[None]
        R180 = canon_z - M180[None]
        e0 = np.abs(R0[:, 12:-12, 8:-8]).mean(axis=(1, 2))
        e1 = np.abs(R180[:, 12:-12, 8:-8]).mean(axis=(1, 2))
        use0 = e0 <= e1
        R_canon = np.where(use0[:, None, None], R0, R180)
        M_use = np.where(use0[:, None, None], M0[None], M180[None])
    else:
        R_canon = canon_z
        M_use = np.zeros_like(canon_z)

    # Scalar sibling-residual Z-score on smoothed 40x24 map (suppresses 1-pixel hot noise)
    R_small = np.stack([cv2.resize(R_canon[k], (24, 40), interpolation=cv2.INTER_AREA) for k in range(K)], axis=0)
    rmax = R_small[:, 2:-2, 2:-2].max(axis=(1, 2))
    fm = float(np.median(rmax))
    fmad = float(np.median(np.abs(rmax - fm)) * 1.4826 + 3.0)
    fz_sib = ((rmax - fm) / fmad).astype(np.float32)

    # 3. Assemble 3-channel uint8 crops
    out = np.zeros((K, H, W, 3), dtype=np.uint8)
    for k, g in enumerate(panel_crops_u8):
        y0, y1, x0, x1 = bboxes[k]
        gf = g.astype(np.float32)
        fg_m = g > fg_thr
        z_full = gf - meds[k]
        m_full = np.zeros((H, W), dtype=np.float32)
        if K >= 4 and (y1 - y0) >= 4 and (x1 - x0) >= 4:
            m_full[y0:y1, x0:x1] = cv2.resize(M_use[k], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        r_full = z_full - m_full

        c0 = np.clip((z_full / 40.0 + 0.5) * 255.0, 0.0, 255.0)
        c1 = np.clip((r_full / 35.0 + 0.5) * 255.0, 0.0, 255.0)
        c2 = np.clip(((gf - p1) / span) * 255.0, 0.0, 255.0)

        ch3 = np.stack([c0, c1, c2], axis=-1)
        ch3[~fg_m] = 0.0
        out[k] = ch3.astype(np.uint8)

    return out, fz_sib


def _build_ir_v3_train_cache(
    crops_gray_path: Path,
    items: Sequence[Tuple[str, int, str]],
    out_dir: Path,
) -> Tuple[Path, np.ndarray]:
    """Precompute and memmap-cache (N, 320, 320, 3) Sibling-Residual IR training crops + scalar fz_sib."""
    sib_path = out_dir / "ir_v3_sib.npy"
    fz_path = out_dir / "ir_v3_fz_sib.npy"
    if sib_path.is_file() and fz_path.is_file():
        return sib_path, np.load(fz_path)

    mm_g = np.load(crops_gray_path, mmap_mode="r")
    N, H, W = mm_g.shape
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = out_dir / "ir_v3_sib.tmp.npy"
    mm_out = np.lib.format.open_memmap(tmp_p, mode="w+", dtype=np.uint8, shape=(N, H, W, 3))
    fz_arr = np.zeros(N, dtype=np.float32)

    by_img: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, (img_id, _, _) in enumerate(items):
        by_img[img_id].append(pos)

    for img_id, idxs in by_img.items():
        crops = [np.asarray(mm_g[i]) for i in idxs]
        ch3, fz = compute_ir_sibling_frame_channels(crops)
        for k_i, pos in enumerate(idxs):
            mm_out[pos] = ch3[k_i]
            fz_arr[pos] = fz[k_i]
    mm_out.flush()
    del mm_out
    tmp_p.replace(sib_path)
    np.save(fz_path, fz_arr)
    return sib_path, fz_arr


class IRV3Dataset(torch.utils.data.Dataset):
    """Memmap-backed Sibling-Residual IR dataset with fold-clean hotspot/benign_hot synthesis & palette domain aug."""

    def __init__(
        self,
        crops_gray_path: Path,
        crops_sib_path: Path,
        labels: np.ndarray,
        cat_ids: np.ndarray,
        spatial_masks: np.ndarray,
        has_spatial: np.ndarray,
        bank_path: Path,
        allowed_tpl_indices: np.ndarray,
        palette_rgb: np.ndarray,
        lut: np.ndarray,
        palette_aug_prob: float,
        seed: int,
    ):
        self.crops_gray_path = str(crops_gray_path)
        self.crops_sib_path = str(crops_sib_path)
        self.bank_path = str(bank_path)
        self._mm_gray = None
        self._mm_sib = None
        self._bank = None
        self._rng = None
        self.labels = labels
        self.cat_ids = cat_ids
        self.spatial_masks = spatial_masks
        self.has_spatial = has_spatial
        self.allowed_tpl_indices = np.asarray(allowed_tpl_indices, dtype=np.int64)
        self.palette_rgb = palette_rgb
        self.lut = lut
        self.palette_aug_prob = float(palette_aug_prob)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, item: Tuple[int, int]):
        if self._mm_gray is None:
            self._mm_gray = np.load(self.crops_gray_path, mmap_mode="r")
            self._mm_sib = np.load(self.crops_sib_path, mmap_mode="r")
        if self._bank is None:
            d = np.load(self.bank_path, allow_pickle=False)
            self._bank = {k: d[k] for k in ("delta_t", "rel_box", "tpl_kinds", "tpl_cats")}
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            w_seed = (self.seed + wi.id * 9973) if wi is not None else self.seed
            self._rng = np.random.default_rng(w_seed)

        rng = self._rng
        idx, mode = int(item[0]), int(item[1])
        g0 = np.asarray(self._mm_gray[idx])
        sib = np.asarray(self._mm_sib[idx]).astype(np.float32)  # [Ch0=self, Ch1=sib_res, Ch2=frame_stretch]
        fg_m = g0 > 6

        if mode == 2:
            # Synthesize isolated true hotspot -> adds delta_T to ALL 3 channels (Ch0, Ch1 sibling residual, Ch2)!
            g_new, m10, syn_cat = synthesize_ir_thermal(
                g0, self._bank["delta_t"], self._bank["rel_box"],
                self._bank["tpl_kinds"], self._bank["tpl_cats"],
                self.allowed_tpl_indices, "hotspot", rng, grid_size=10,
            )
            dt_map = np.maximum(g_new.astype(np.float32) - g0.astype(np.float32), 0.0)
            sib[..., 0] = np.clip(sib[..., 0] + (dt_map / 40.0) * 255.0, 0.0, 255.0)
            sib[..., 1] = np.clip(sib[..., 1] + (dt_map / 35.0) * 255.0, 0.0, 255.0)
            sib[..., 2] = np.clip(sib[..., 2] + (dt_map / 140.0) * 255.0, 0.0, 255.0)
            y = 1.0
            cid = int(syn_cat)
            hm = bool(m10.sum() > 0)
        elif mode == 3 and len(self.allowed_tpl_indices) > 0:
            # Synthesize systematic benign_hot -> appears in Ch0 & Ch2, mostly cancelled in Ch1 sibling residual!
            g_new, m10, _ = synthesize_ir_thermal(
                g0, self._bank["delta_t"], self._bank["rel_box"],
                self._bank["tpl_kinds"], self._bank["tpl_cats"],
                self.allowed_tpl_indices, "benign_hot", rng, grid_size=10,
            )
            dt_map = np.maximum(g_new.astype(np.float32) - g0.astype(np.float32), 0.0)
            sib_leak = float(rng.uniform(0.0, 0.40))
            sib[..., 0] = np.clip(sib[..., 0] + (dt_map / 40.0) * 255.0, 0.0, 255.0)
            sib[..., 1] = np.clip(sib[..., 1] + (dt_map * sib_leak / 35.0) * 255.0, 0.0, 255.0)
            sib[..., 2] = np.clip(sib[..., 2] + (dt_map / 140.0) * 255.0, 0.0, 255.0)
            y = 0.0
            cid = -1
            hm = True
        else:
            y = float(self.labels[idx])
            cid = int(self.cat_ids[idx])
            m10 = self.spatial_masks[idx].astype(np.float32)
            hm = bool(self.has_spatial[idx])

        # Palette-inversion domain simulation: LUT quantization / thermal ISP sharpening halo / gamma jitter
        if rng.random() < self.palette_aug_prob:
            if rng.random() < 0.5:
                blur = cv2.GaussianBlur(sib, (0, 0), float(rng.uniform(0.8, 1.8)))
                sib = np.clip(sib + float(rng.uniform(0.10, 0.45)) * (sib - blur), 0.0, 255.0)
            # Mild quantization + per-channel contrast jitter matching LUT round-trip
            q_step = float(rng.choice([2.0, 4.0, 6.0]))
            sib = np.round(sib / q_step) * q_step
            ch_gain = rng.uniform(0.85, 1.18, size=(1, 1, 3)).astype(np.float32)
            ch_bias = rng.uniform(-12.0, 12.0, size=(1, 1, 3)).astype(np.float32)
            sib = np.clip((sib - 127.5) * ch_gain + 127.5 + ch_bias, 0.0, 255.0)

        sib[~fg_m] = 0.0
        img = sib / 255.0

        # Anti-shortcut resolution/blur + joint flips + aspect-ratio jitter
        if rng.random() < 0.35:
            h, w = img.shape[:2]
            s = float(rng.uniform(0.40, 0.90))
            sh, sw = max(24, int(round(h * s))), max(24, int(round(w * s)))
            img = cv2.resize(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            img = img[:, ::-1].copy()
            m10 = m10[:, ::-1].copy()
        if rng.random() < 0.5:
            img = img[::-1, :].copy()
            m10 = m10[::-1, :].copy()
        if rng.random() < 0.45:
            h, w = img.shape[:2]
            sx = float(rng.uniform(0.84, 1.20))
            nw = max(32, int(round(w * sx)))
            xs = cv2.resize(img, (nw, h), interpolation=cv2.INTER_LINEAR)
            if nw <= w:
                xp = np.zeros_like(img); x0 = (w - nw) // 2; xp[:, x0 : x0 + nw] = xs; img = xp
            else:
                cx0 = (nw - w) // 2; img = xs[:, cx0 : cx0 + w]
            mh, mw = m10.shape[:2]
            nmw = max(2, int(round(mw * sx)))
            ms = cv2.resize(m10, (nmw, mh), interpolation=cv2.INTER_AREA)
            if nmw <= mw:
                mp = np.zeros_like(m10); mx0 = (mw - nmw) // 2; mp[:, mx0 : mx0 + nmw] = ms; m10 = mp
            else:
                mcx0 = (nmw - mw) // 2; m10 = ms[:, mcx0 : mcx0 + mw]

        return (
            torch.from_numpy(img.transpose(2, 0, 1)).float(),
            y,
            cid,
            torch.from_numpy(m10).float(),
            hm,
        )


def _train_one_ir_v3(
    arch: str,
    crops_gray_path: Path,
    crops_sib_path: Path,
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

    neglected = ir_bank["neglected_hot_mask"]
    pos_idx = train_idx[labels[train_idx] == 1]
    neg_idx = train_idx[(labels[train_idx] == 0) & (~neglected[train_idx])]

    # Combine non-same-source DIFF_BEN/ORIG_BEN + real G04 SAME_BEN as real hard negatives in tr_idx
    hard_mask = ir_bank["benign_hard_neg"] | ir_bank["same_source_benign"]
    hard_neg_idx = train_idx[(labels[train_idx] == 0) & (~neglected[train_idx]) & hard_mask[train_idx]]

    val_set = set(val_groups)
    tpl_groups = ir_bank["tpl_groups"]
    allowed_tpl = np.flatnonzero([str(g) not in val_set for g in tpl_groups]) if len(tpl_groups) else np.empty(0, dtype=np.int64)

    pretrained_key = "pretrained_effnet_v2_s" if arch == "efficientnet_v2_s" else "pretrained_convnext_tiny"
    freeze_bn = (arch == "efficientnet_v2_s")
    bb_lr = 3.5e-5 if arch == "efficientnet_v2_s" else 3.5e-5
    hd_lr = 2.2e-4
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
        [{"params": model.backbone_parameters(), "lr": bb_lr}, {"params": model.head_parameters(), "lr": hd_lr}],
        weight_decay=wd,
    )
    sampler = IRAntiShortcutSampler(
        neg_idx=neg_idx,
        pos_idx=pos_idx,
        hard_neg_idx=hard_neg_idx,
        samples_per_epoch=samples_per_epoch,
        pos_frac=0.24,
        synth_pos_share=0.35,
        synth_benign_share=0.35 if len(allowed_tpl) > 0 else 0.0,
        seed=seed,
    )
    n_workers = int(cfg["project"]["num_workers"])
    ds = IRV3Dataset(
        crops_gray_path, crops_sib_path, labels, cat_ids,
        ir_bank["spatial_masks"], ir_bank["has_spatial"], bank_path, allowed_tpl,
        palette_rgb, lut, float(cfg["stage4_ir_base"]["train_palette_aug_prob"]), seed=seed + 3011,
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
            print(f"[IR v3 {arch} s={seed} tpl={len(allowed_tpl)} hn={len(hard_neg_idx)}] ep {ep}/{epochs} loss={tot_loss/max(steps,1):.4f} sp={tot_sp/max(steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    del dl, ds, sampler
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "rep_mode": "sibling_res", "state_dict": ema.ema.state_dict()}, ckpt_path)
    del model, ema, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def run_stage4_v3(
    cfg: Dict[str, Any],
    base_run_dir: Path,
    v3_run_dir: Path,
    v2_run_dir: Optional[Path] = None,
    bank_reason_path: Optional[Path] = None,
    epochs: int = 12,
    samples_per_epoch: int = 6144,
    run_test_inference: bool = True,
) -> Dict[str, Any]:
    """Execute Clean v3 Sibling-Residual IR Group-CV + dual-backbone full inference + gray rules."""
    device = resolve_device(cfg)
    manifest = read_json(base_run_dir / "stage0_prep" / "manifest.json")
    rb_p = bank_reason_path if bank_reason_path is not None else (v3_run_dir / "stage0_prep" / "reason_bank.json")
    bank = read_json(rb_p)["full"]["IR"]
    pal_npz = np.load(base_run_dir / "stage0_prep" / "palette.npz")
    palette_rgb, lut = pal_npz["palette_rgb"], pal_npz["lut"]
    train_root = resolve_path(cfg["paths"]["train_root"])
    icfg = cfg["stage4_ir_base"]

    src_ir_dir = base_run_dir / "stage4_ir_base"
    crops_gray = src_ir_dir / "ir_train_gray.npy"
    rect_gray = np.load(src_ir_dir / "ir_train_rect.npy", mmap_mode="r")
    meta_npz = np.load(src_ir_dir / "ir_train_meta.npz")
    labels, cat_ids = meta_npz["labels"], meta_npz["cat_ids"]
    items = read_json(src_ir_dir / "ir_train_meta.json")["items"]
    groups_arr = np.array([it[2] for it in items])
    ir_recs = manifest["train"]["IR"]

    out_dir = v3_run_dir / "stage4_ir_base"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "ir_train_meta.json", {"items": items}, compact=True)

    # 1. Build upgraded IR defect bank (with 8 neglected_hotpot + DIFF_BEN + separated SAME_BEN)
    bank_path = v3_run_dir / "defect_bank" / "ir_defect_bank_v3.npz"
    ir_bank = build_ir_defect_bank(manifest, items, labels, lut, train_root, bank_path)
    print(
        f"[IR v3 Bank] synth_templates={len(ir_bank['delta_t'])}, neglected_hot={int(ir_bank['neglected_hot_mask'].sum())}, "
        f"diff_ben_panels={int(ir_bank['benign_hard_neg'].sum())}, same_src_ben_panels={int(ir_bank['same_source_benign'].sum())}",
        flush=True,
    )

    # 2. Precompute sibling-residual 3-ch training crops & fz_sib
    sib_path, fz_gray = _build_ir_v3_train_cache(crops_gray, items, out_dir)
    mm_gray = np.load(crops_gray, mmap_mode="r")
    mm_sib = np.load(sib_path, mmap_mode="r")

    by_img: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, (img_id, _, _) in enumerate(items):
        by_img[img_id].append(pos)

    # 3. 3-fold Group-Disjoint CV (EfficientNetV2-S + ConvNeXt-Tiny on Sibling-Residual 3-ch)
    oof_l_gray = np.zeros(len(items), dtype=np.float64)
    oof_l_colsim = np.zeros(len(items), dtype=np.float64)
    oof_cp_gray = np.zeros((len(items), len(IR_CATEGORIES)), dtype=np.float64)
    oof_cp_colsim = np.zeros((len(items), len(IR_CATEGORIES)), dtype=np.float64)
    fz_colsim = np.zeros(len(items), dtype=np.float32)

    base_seed = int(icfg["seeds"][0]) + 700
    sim_rng = np.random.default_rng(base_seed + 999)

    for fold_name, val_groups in sorted(cfg["cv"]["ir_folds"].items()):
        val_mask = np.isin(groups_arr, list(val_groups))
        tr_idx = np.flatnonzero(~val_mask)
        va_idx = np.flatnonzero(val_mask)

        ck_eff = _train_one_ir_v3(
            "efficientnet_v2_s", crops_gray, sib_path, labels, cat_ids, ir_bank, bank_path,
            tr_idx, val_groups, palette_rgb, lut, cfg, device, base_seed,
            ckpt_dir / f"ir_v3_eff_sib_{fold_name}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        )
        ck_cnx = _train_one_ir_v3(
            "convnext_tiny", crops_gray, sib_path, labels, cat_ids, ir_bank, bank_path,
            tr_idx, val_groups, palette_rgb, lut, cfg, device, base_seed + 23,
            ckpt_dir / f"ir_v3_cnx_sib_{fold_name}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        )

        models = _load_ir_v2_models([ck_eff, ck_cnx], device)
        # Grayscale OOF inference
        for c_start in range(0, len(va_idx), 256):
            sub = va_idx[c_start : c_start + 256]
            lg, cg = _predict_ir_v2_models(models, np.asarray(mm_sib[sub]), device)
            oof_l_gray[sub] = lg
            oof_cp_gray[sub] = cg

        # Realistic Colorized-Domain-Shift OOF inference (WHOLE-FRAME colorize -> LUT invert -> frame sibling residual!)
        val_img_ids = sorted({items[i][0] for i in va_idx})
        n_bins = len(palette_rgb)
        for img_id in val_img_ids:
            idxs = by_img[img_id]
            raw_crops = [np.asarray(mm_gray[pos]) for pos in idxs]
            # Compute ONE shared [p1, p99.5] across the entire frame (matches real thermal camera ISP!)
            fg_vals = [g[g > 10][:: max(1, (g > 10).sum() // 512)] for g in raw_crops if (g > 10).any()]
            if fg_vals:
                cat_fg = np.concatenate(fg_vals)
                lo, hi = np.percentile(cat_fg, [1.0, 99.5])
                span = max(float(hi - lo), 15.0)
            else:
                lo, span = 0.0, 255.0
            inv_crops = []
            for g in raw_crops:
                fg = g > 10
                norm = np.clip((g.astype(np.float32) - lo) / span, 0.0, 1.0)
                idx_p = np.clip(np.round(norm * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)
                col_rgb = np.clip(np.round(palette_rgb[idx_p]), 0, 255).astype(np.uint8)
                col_rgb[~fg] = 0
                g_inv, _ = ir_to_temperature_gray(col_rgb, lut)
                inv_crops.append(g_inv)
            col_sib, fz_c = compute_ir_sibling_frame_channels(inv_crops)
            lc, cc = _predict_ir_v2_models(models, col_sib, device)
            for k_i, pos in enumerate(idxs):
                oof_l_colsim[pos] = lc[k_i]
                oof_cp_colsim[pos] = cc[k_i]
                fz_colsim[pos] = fz_c[k_i]

        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Fuse IR v3 sibling-residual logit + optional IR v2 logit (if present) + clean sibling Z-score
    if v2_run_dir is not None and (v2_run_dir / "stage4_ir_base" / "ir_oof_scores.npz").is_file():
        v2_oof = np.load(v2_run_dir / "stage4_ir_base" / "ir_oof_scores.npz")
        v2_lg = 0.40 * v2_oof["la_gray"] + 0.60 * v2_oof["lb_gray"]
        v2_lc = 0.35 * v2_oof["la_colsim"] + 0.65 * v2_oof["lb_colsim"]
        comb_lg = 0.65 * oof_l_gray + 0.35 * v2_lg + 0.25 * np.clip(fz_gray, -2.0, 12.0)
        comb_lc = 0.65 * oof_l_colsim + 0.35 * v2_lc + 0.25 * np.clip(fz_colsim, -2.0, 12.0)
        comb_cg = 0.60 * oof_cp_gray + 0.40 * v2_oof["cprobs_gray"]
        comb_cc = 0.60 * oof_cp_colsim + 0.40 * v2_oof["cprobs_colsim"]
    else:
        comb_lg = oof_l_gray + 0.25 * np.clip(fz_gray, -2.0, 12.0)
        comb_lc = oof_l_colsim + 0.25 * np.clip(fz_colsim, -2.0, 12.0)
        comb_cg, comb_cc = oof_cp_gray, oof_cp_colsim

    # Also compute pure-physics bypass-strip detector on training OOF to aid bypass cause routing!
    S_tr_strip = detect_bypass_strips(rect_gray, device)
    gr_rules = icfg["gray_rules"]
    tol1, tol2 = float(gr_rules["strip_pos_thirds_tol"][0]), float(gr_rules["strip_pos_thirds_tol"][1])
    tr_is_strip = (
        (S_tr_strip[:, 0] > float(gr_rules["strip_score_thr"]))
        & (S_tr_strip[:, 3] >= float(gr_rules["strip_step_thr"]))
        & ((np.abs(S_tr_strip[:, 2] - 1.0 / 3.0) < tol1) | (np.abs(S_tr_strip[:, 2] - 2.0 / 3.0) < tol2))
    )
    # Boost bypass cause probability when physical 1/3-strip triggers
    byp_id = IR_CATEGORIES.index("hotspot_bypass")
    comb_cg[tr_is_strip, byp_id] += 2.0
    comb_cc[tr_is_strip, byp_id] += 2.0

    prob_gray = _sigmoid(comb_lg)
    prob_colsim = _sigmoid(comb_lc)
    calib_gray = _calibrate_ir_threshold(ir_recs, items, prob_gray)
    calib_colsim = _calibrate_ir_threshold(ir_recs, items, prob_colsim)

    np.savez(
        out_dir / "ir_oof_scores.npz",
        la_gray=oof_l_gray,
        lb_gray=comb_lg,
        la_colsim=oof_l_colsim,
        lb_colsim=comb_lc,
        prob_gray=prob_gray,
        prob_colsim=prob_colsim,
        fz_gray=fz_gray,
        fz_colsim=fz_colsim,
        tr_is_strip=tr_is_strip,
        cprobs_gray=comb_cg,
        cprobs_colsim=comb_cc,
        labels=labels,
        cat_ids=cat_ids,
        groups=groups_arr,
    )
    write_json(out_dir / "ir_cv_calibration.json", {"gray": calib_gray, "colorized_sim": calib_colsim})
    print(
        f"[Stage 4 IR v3 CV] gray TIoU_hot={calib_gray['oof_TIoU_hotspot']:.4f} thr={calib_gray['threshold']:.4f} "
        f"| colsim TIoU_hot={calib_colsim['oof_TIoU_hotspot']:.4f} thr={calib_colsim['threshold']:.4f}",
        flush=True,
    )

    if not run_test_inference:
        summary = {"stage": "stage4_ir_v3", "calib_gray": calib_gray, "calib_colsim": calib_colsim}
        write_json(out_dir / "stage4_v3_cv_summary.json", summary)
        return summary

    # 4. Full-data multi-seed dual-backbone training
    all_idx = np.arange(len(items), dtype=np.int64)
    full_ckpts = []
    for s in icfg["seeds"]:
        full_ckpts.append(_train_one_ir_v3(
            "efficientnet_v2_s", crops_gray, sib_path, labels, cat_ids, ir_bank, bank_path,
            all_idx, (), palette_rgb, lut, cfg, device, int(s) + 700,
            ckpt_dir / f"ir_v3_eff_sib_full_s{s}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        ))
        full_ckpts.append(_train_one_ir_v3(
            "convnext_tiny", crops_gray, sib_path, labels, cat_ids, ir_bank, bank_path,
            all_idx, (), palette_rgb, lut, cfg, device, int(s) + 723,
            ckpt_dir / f"ir_v3_cnx_sib_full_s{s}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
        ))

    # 5. Test inference on ALL 696 IR test frames (exact same sibling-residual pipeline!)
    geo_ir = read_json(base_run_dir / "stage1_geo" / "geo_full_IR.json")
    colored_set = set(manifest["test"]["IR_colored"])
    test_root = resolve_path(cfg["paths"]["test_root"])
    size = int(icfg["image_size"])

    v2_base_lookup = None
    v2_base = None
    if v2_run_dir is not None and (v2_run_dir / "stage4_ir_base" / "base_ir_scores.npz").is_file():
        v2_base = np.load(v2_run_dir / "stage4_ir_base" / "base_ir_scores.npz")
        v2_base_lookup = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(v2_base["key"], v2_base["idx"]))}

    all_keys, all_idx_in_frame, all_is_col = [], [], []
    all_l3, all_comb_l, all_cprobs, all_fz = [], [], [], []
    gray_rect_crops, gray_keys, gray_idxs = [], [], []

    models = _load_ir_v2_models(full_ckpts, device)
    for k in sorted(geo_ir.keys()):
        objs = geo_ir[k]
        if not objs:
            continue
        rgb = read_rgb_image(test_root / k)
        is_col = k in colored_set
        g_inv, _ = ir_to_temperature_gray(rgb, lut)

        pad_crops = []
        for i, o in enumerate(objs):
            pad_crops.append(pad_resize_panel(g_inv, o["points"], size=size))
            if not is_col:
                rg, _ = rectify_panel(g_inv, o["points"], RECT_H, RECT_W)
                gray_rect_crops.append(rg)
                gray_keys.append(k)
                gray_idxs.append(i)

        sib_crops, fz_f = compute_ir_sibling_frame_channels(pad_crops)
        l3, cp3 = _predict_ir_v2_models(models, sib_crops, device)

        if v2_base is not None and v2_base_lookup is not None:
            v2_pos = np.array([v2_base_lookup[(k, i)] for i in range(len(objs))], dtype=np.int64)
            wa = 0.35 if is_col else 0.40
            v2_l = wa * v2_base["logit_a"][v2_pos] + (1.0 - wa) * v2_base["logit_b"][v2_pos]
            comb_l = 0.65 * l3 + 0.35 * v2_l + 0.25 * np.clip(fz_f, -2.0, 12.0)
            cp = 0.60 * cp3 + 0.40 * v2_base["cause_probs"][v2_pos]
        else:
            comb_l = l3 + 0.25 * np.clip(fz_f, -2.0, 12.0)
            cp = cp3

        for i in range(len(objs)):
            all_keys.append(k)
            all_idx_in_frame.append(i)
            all_is_col.append(is_col)
        all_l3.append(l3)
        all_comb_l.append(comb_l)
        all_cprobs.append(cp)
        all_fz.append(fz_f)

    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()

    l3_arr = np.concatenate(all_l3) if all_l3 else np.zeros(0)
    comb_arr = np.concatenate(all_comb_l) if all_comb_l else np.zeros(0)
    cp_arr = np.concatenate(all_cprobs) if all_cprobs else np.zeros((0, len(IR_CATEGORIES)))
    fz_arr = np.concatenate(all_fz) if all_fz else np.zeros(0)
    is_col_arr = np.array(all_is_col, dtype=bool)
    base_prob = _sigmoid(comb_arr)

    base_scores_path = out_dir / "base_ir_scores.npz"
    np.savez(
        base_scores_path,
        key=np.array(all_keys),
        idx=np.array(all_idx_in_frame, dtype=np.int64),
        is_colored=is_col_arr,
        logit_a=comb_arr,
        logit_b=comb_arr,
        logit_v3_raw=l3_arr,
        fz_sib=fz_arr,
        prob=base_prob,
        cause_probs=cp_arr,
    )

    # 6. Grayscale IR rules (directly on geo_full_IR.json + tracks_full_gray.npz, zero NaNs!)
    gt_npz = np.load(base_run_dir / "stage2_track" / "tracks_full_gray.npz")
    tr_lookup = {(str(k), int(i)): int(t) for k, i, t in zip(gt_npz["key"], gt_npz["idx"], gt_npz["T"])}
    score_lookup = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(all_keys, all_idx_in_frame))}

    pred_gray: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_ir.keys()) if k not in colored_set}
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
        "stage": "stage4_ir_v3",
        "calib_gray": calib_gray,
        "calib_colsim": calib_colsim,
        "gray_hot_count": n_gray_hot,
        "pred_gray_path": str(pred_gray_path),
        "base_scores_path": str(base_scores_path),
        "pred_gray_sha256": sha256_file(pred_gray_path),
    }
    write_json(out_dir / "stage4_full_summary.json", summary)
    print(f"[Stage 4 IR v3] gray thr={thr_gray:.4f} (OOF TIoU_hot={calib_gray['oof_TIoU_hotspot']:.4f}) | colsim OOF={calib_colsim['oof_TIoU_hotspot']:.4f} | test gray hot={n_gray_hot}", flush=True)
    return summary
