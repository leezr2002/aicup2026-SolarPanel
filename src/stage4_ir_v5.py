"""Clean v5 Stage 4: Direct-RGB 6-ch Realistic White-Saturation + Sibling-RGB Residual Top-k MIL IR Classifier.

Fixes the colored-IR over-saturation blind spot of palette-LUT-inverted Stage 4 models:
1. Direct 6-ch RGB Input [Ch0..2 = Direct RGB (gray replicated on gray IR; true Ironbow RGB on colored IR),
   Ch3..5 = Aligned Sibling-Panel RGB Residual] at zero-padding rectified (256, 160):
   - Eliminates lossy palette.npz LUT inversion where white-clipped / dark-core wrap-around hotspots turned 'cool'!
2. Realistic Camera Over-Exposure & Dark-Core Wrap-Around Training Augmentation (colorize_gray_ir_realistic):
   - 55% of training samples are rendered through Ironbow with realistic high-exposure white clipping and
     saturated dark-core wrap-around (100% pure camera physics, zero test/LB leakage).
   - 45% remain native grayscale thermal so gray IR precision stays ultra-high.
3. Exact clean label_by_myself handling (8 neglected_hotpot masked out; DIFF_BEN in fold-clean synthetic bank;
   SAME_BEN as real hard negatives only; NO edge-destroying fake negatives preserving G02 corner hotspots!).
4. Dual-backbone Top-k Spatial-MIL (EfficientNetV2-S + ConvNeXt-Tiny) + EMA + 4-way TTA.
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

from .defect_bank import build_ir_defect_bank, synthesize_ir_thermal
from .eval_benchmark_v5 import colorize_gray_ir_realistic
from .models_v2 import ModelEMA, SpatialMILDefectNet, spatial_defect_loss
from .stage0_prep import IR_CATEGORIES
from .stage3_eo import make_warmup_cosine_lambda
from .stage3_eo_v3 import IMAGENET_MEAN_6, IMAGENET_STD_6
from .stage4_ir_base import RECT_H, RECT_W, _calibrate_ir_threshold, _sigmoid
from .stage4_ir_v2 import IRAntiShortcutSampler
from .utils import (
    autocast_ctx,
    make_worker_init_fn,
    read_json,
    read_rgb_image,
    rectify_panel,
    resolve_device,
    resolve_path,
    set_global_seed,
    write_json,
)

IR_V5_H, IR_V5_W = 256, 160


def compute_ir_v5_frame_6ch_rgb(rect_rgb_list: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Build 6-ch [Direct RGB, Aligned Sibling-RGB Residual] uint8 [K, H, W, 6] & scalar fz_sib_rgb [K] for ONE IR frame."""
    K = len(rect_rgb_list)
    if K == 0:
        return np.zeros((0, RECT_H, RECT_W, 6), dtype=np.uint8), np.zeros(0, dtype=np.float32)

    H, W = rect_rgb_list[0].shape[:2]
    f_rgb = np.stack([np.asarray(im, dtype=np.float32) for im in rect_rgb_list], axis=0)  # (K, H, W, 3)
    meds = np.median(f_rgb[:, 6:-6, 4:-4].reshape(K, -1, 3), axis=1)
    cz = f_rgb - meds[:, None, None, :]

    if K >= 4:
        M0 = np.median(cz, axis=0)
        M180 = M0[::-1, ::-1]
        e0 = np.abs(cz[:, 12:-12, 8:-8] - M0[None, 12:-12, 8:-8]).mean(axis=(1, 2, 3))
        e1 = np.abs(cz[:, 12:-12, 8:-8] - M180[None, 12:-12, 8:-8]).mean(axis=(1, 2, 3))
        R_z = np.where((e0 <= e1)[:, None, None, None], cz - M0[None], cz - M180[None])
        F0 = np.median(f_rgb, axis=0)
        F180 = F0[::-1, ::-1]
        R_raw = np.where((e0 <= e1)[:, None, None, None], f_rgb - F0[None], f_rgb - F180[None])
        R = 0.70 * R_z + 0.30 * R_raw
    else:
        R = cz

    # Scalar sibling-residual Z-score on 40x24 luminance residual
    rmax = np.zeros(K, dtype=np.float32)
    for k in range(K):
        r_lum = R[k] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        rs = cv2.resize(r_lum, (24, 40), interpolation=cv2.INTER_AREA)
        rmax[k] = float(rs[2:-2, 2:-2].max())
    if K >= 3:
        fm = float(np.median(rmax))
        fmad = float(np.median(np.abs(rmax - fm)) * 1.4826 + 3.0)
        fz = ((rmax - fm) / fmad).astype(np.float32)
    else:
        fz = np.zeros(K, dtype=np.float32)

    res_u8 = np.clip((R / 60.0 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    out = np.concatenate([np.clip(f_rgb, 0.0, 255.0).astype(np.uint8), res_u8], axis=-1)
    return out, fz


def _build_ir_v5_sib_cache(
    rect_gray_path: Path,
    items: Sequence[Tuple[str, int, str]],
    out_dir: Path,
) -> Path:
    """Precompute aligned frame-sibling median M_frame [N, 192, 96] float16 for fast on-the-fly realistic RGB synthesis."""
    sib_med_path = out_dir / "ir_v5_sib_median.npy"
    if sib_med_path.is_file():
        return sib_med_path

    mm_r = np.load(rect_gray_path, mmap_mode="r")
    N = len(items)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = out_dir / "ir_v5_sib_median.tmp.npy"
    mm_out = np.lib.format.open_memmap(tmp_p, mode="w+", dtype=np.uint8, shape=(N, RECT_H, RECT_W))

    by_img: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, (img_id, _, _) in enumerate(items):
        by_img[img_id].append(pos)

    for idxs in by_img.values():
        K = len(idxs)
        crops = np.stack([np.asarray(mm_r[i], dtype=np.float32) for i in idxs], axis=0)
        meds = np.median(crops[:, 6:-6, 4:-4].reshape(K, -1), axis=1)
        cz = crops - meds[:, None, None]
        if K >= 4:
            M0 = np.median(cz, axis=0)
            M180 = M0[::-1, ::-1]
            e0 = np.abs(cz[:, 12:-12, 8:-8] - M0[None, 12:-12, 8:-8]).mean(axis=(1, 2))
            e1 = np.abs(cz[:, 12:-12, 8:-8] - M180[None, 12:-12, 8:-8]).mean(axis=(1, 2))
            M_use = np.where((e0 <= e1)[:, None, None], M0[None], M180[None])
            sib_ref = np.clip(meds[:, None, None] + M_use, 0.0, 255.0).astype(np.uint8)
        else:
            sib_ref = np.clip(np.broadcast_to(meds[:, None, None], crops.shape), 0.0, 255.0).astype(np.uint8)
        for ki, pos in enumerate(idxs):
            mm_out[pos] = sib_ref[ki]

    mm_out.flush()
    del mm_out
    tmp_p.replace(sib_med_path)
    return sib_med_path


class IRV5Dataset(torch.utils.data.Dataset):
    """Direct-RGB 6-ch IR dataset with realistic high-exposure white-saturation & dark-core Ironbow synthesis."""

    def __init__(
        self,
        rect_gray_path: Path,
        sib_med_path: Path,
        labels: np.ndarray,
        cat_ids: np.ndarray,
        spatial_masks: np.ndarray,
        has_spatial: np.ndarray,
        bank_path: Path,
        allowed_tpl_indices: np.ndarray,
        palette_rgb: np.ndarray,
        color_prob: float,
        seed: int,
    ):
        self.rect_gray_path = str(rect_gray_path)
        self.sib_med_path = str(sib_med_path)
        self.bank_path = str(bank_path)
        self._mm_g = None
        self._mm_s = None
        self._bank = None
        self._rng = None
        self.labels = labels
        self.cat_ids = cat_ids
        self.spatial_masks = spatial_masks
        self.has_spatial = has_spatial
        self.allowed_tpl_indices = np.asarray(allowed_tpl_indices, dtype=np.int64)
        self.palette_rgb = palette_rgb
        self.color_prob = float(color_prob)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, item: Tuple[int, int]):
        if self._mm_g is None:
            self._mm_g = np.load(self.rect_gray_path, mmap_mode="r")
            self._mm_s = np.load(self.sib_med_path, mmap_mode="r")
        if self._bank is None:
            d = np.load(self.bank_path, allow_pickle=False)
            self._bank = {k: d[k] for k in ("delta_t", "rel_box", "tpl_kinds", "tpl_cats")}
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            w_seed = (self.seed + wi.id * 9973) if wi is not None else self.seed
            self._rng = np.random.default_rng(w_seed)

        rng = self._rng
        idx, mode = int(item[0]), int(item[1])
        g0 = np.asarray(self._mm_g[idx])
        s0 = np.asarray(self._mm_s[idx])

        if mode == 2:
            g_use, m10, syn_cat = synthesize_ir_thermal(
                g0, self._bank["delta_t"], self._bank["rel_box"],
                self._bank["tpl_kinds"], self._bank["tpl_cats"],
                self.allowed_tpl_indices, "hotspot", rng, grid_size=8,
            )
            s_use = s0
            y = 1.0
            cid = int(syn_cat)
            m85 = cv2.resize(m10, (5, 8), interpolation=cv2.INTER_AREA)
            hm = bool(m85.sum() > 0)
        elif mode == 3 and len(self.allowed_tpl_indices) > 0:
            # Systematic benign_hot appears on BOTH panel AND sibling median (with small residual jitter)
            g_use, _, _ = synthesize_ir_thermal(
                g0, self._bank["delta_t"], self._bank["rel_box"],
                self._bank["tpl_kinds"], self._bank["tpl_cats"],
                self.allowed_tpl_indices, "benign_hot", rng, grid_size=8,
            )
            dt = np.maximum(g_use.astype(np.float32) - g0.astype(np.float32), 0.0)
            s_use = np.clip(s0.astype(np.float32) + dt * float(rng.uniform(0.75, 1.00)), 0.0, 255.0).astype(np.uint8)
            y = 0.0
            cid = -1
            m85 = np.zeros((8, 5), dtype=np.float32)
            hm = True
        else:
            g_use, s_use = g0, s0
            y = float(self.labels[idx])
            cid = int(self.cat_ids[idx])
            m10 = self.spatial_masks[idx].astype(np.float32)
            m85 = cv2.resize(m10, (5, 8), interpolation=cv2.INTER_AREA)
            hm = bool(self.has_spatial[idx])

        # Render BOTH panel & sibling reference through IDENTICAL camera domain (native gray OR realistic Ironbow!)
        if rng.random() < self.color_prob:
            # Shared frame-level exposure/over-exposure transform applied identically to panel and sibling ref!
            overexp = rng.random() < 0.50
            if overexp:
                gain = float(rng.uniform(1.08, 1.38))
                shift = float(rng.uniform(18.0, 55.0))
                g_exp = g_use.astype(np.float32) * gain + shift
                s_exp = s_use.astype(np.float32) * gain + shift
                sat_g = g_exp > 268.0
                g_c = np.clip(g_exp, 0.0, 255.0).astype(np.uint8)
                s_c = np.clip(s_exp, 0.0, 255.0).astype(np.uint8)
            else:
                sat_g = np.zeros_like(g_use, dtype=bool)
                g_c, s_c = g_use, s_use
            # Colorize concatenated [g_c, s_c] with ONE shared palette/JPEG pass so sibling contrast stays exact!
            both = np.concatenate([g_c, s_c], axis=1)
            rgb_both = colorize_gray_ir_realistic(both, self.palette_rgb, rng, overexpose_prob=0.0)
            rgb_p = rgb_both[:, :RECT_W].copy()
            rgb_s = rgb_both[:, RECT_W:].copy()
            if sat_g.any() and rng.random() < 0.55:
                halo = cv2.dilate(sat_g.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                rgb_p[halo] = np.clip(rgb_p[halo].astype(np.int32) + 35, 0, 255).astype(np.uint8)
                core = cv2.erode(sat_g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                if core.any():
                    gv = int(rng.integers(140, 205))
                    rgb_p[core] = np.array([gv, gv, gv], dtype=np.uint8)
        else:
            rgb_p = np.repeat(g_use[:, :, None], 3, axis=-1)
            rgb_s = np.repeat(s_use[:, :, None], 3, axis=-1)

        # Compute direct 6-ch [RGB, Sibling-RGB Residual]
        fp = rgb_p.astype(np.float32)
        fs = rgb_s.astype(np.float32)
        mp = np.median(fp[6:-6, 4:-4].reshape(-1, 3), axis=0)
        ms = np.median(fs[6:-6, 4:-4].reshape(-1, 3), axis=0)
        r_comb = 0.70 * ((fp - mp) - (fs - ms)) + 0.30 * (fp - fs)
        res_u8 = np.clip((r_comb / 60.0 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)

        x_rgb = cv2.resize(rgb_p, (IR_V5_W, IR_V5_H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x_res = cv2.resize(res_u8, (IR_V5_W, IR_V5_H), interpolation=cv2.INTER_LINEAR).astype(np.float32)

        if rng.random() < 0.5:
            x_rgb = x_rgb[:, ::-1].copy()
            x_res = x_res[:, ::-1].copy()
            m85 = m85[:, ::-1].copy()
        if rng.random() < 0.5:
            x_rgb = x_rgb[::-1, :].copy()
            x_res = x_res[::-1, :].copy()
            m85 = m85[::-1, :].copy()
        if rng.random() < 0.30:
            s = float(rng.uniform(0.68, 0.94))
            sh, sw = max(48, int(round(IR_V5_H * s))), max(32, int(round(IR_V5_W * s)))
            x_rgb = cv2.resize(cv2.resize(x_rgb, (sw, sh), interpolation=cv2.INTER_AREA), (IR_V5_W, IR_V5_H), interpolation=cv2.INTER_LINEAR)
            x_res = cv2.resize(cv2.resize(x_res, (sw, sh), interpolation=cv2.INTER_AREA), (IR_V5_W, IR_V5_H), interpolation=cv2.INTER_LINEAR)

        x_rgb = x_rgb / 255.0
        x_res = x_res / 255.0
        if rng.random() < 0.55:
            gain = rng.uniform(0.86, 1.15, size=(1, 1, 3)).astype(np.float32)
            bias = rng.uniform(-0.04, 0.04, size=(1, 1, 3)).astype(np.float32)
            x_rgb = np.clip(x_rgb * gain + bias, 0.0, 1.0)
            x_res = np.clip((x_res - 0.5) * gain + 0.5, 0.0, 1.0)

        x6 = np.concatenate([x_rgb, x_res], axis=-1)
        return (
            torch.from_numpy(x6.transpose(2, 0, 1)).float(),
            y,
            cid,
            torch.from_numpy(m85).float(),
            hm,
        )


def _train_one_ir_v5(
    arch: str,
    rect_gray_path: Path,
    sib_med_path: Path,
    labels: np.ndarray,
    cat_ids: np.ndarray,
    bank: Dict[str, Any],
    bank_path: Path,
    train_idx: np.ndarray,
    val_groups: Sequence[str],
    palette_rgb: np.ndarray,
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

    neglected = bank["neglected_hot_mask"]
    hard_mask = bank["benign_hard_neg"] | bank["same_source_benign"]
    pos_idx = train_idx[labels[train_idx] == 1]
    neg_idx = train_idx[(labels[train_idx] == 0) & (~neglected[train_idx])]
    hn_idx = train_idx[(labels[train_idx] == 0) & (~neglected[train_idx]) & hard_mask[train_idx]]

    val_set = set(val_groups)
    allowed_tpl = np.flatnonzero([str(g) not in val_set for g in bank["tpl_groups"]])

    pretrained_key = "pretrained_effnet_v2_s" if arch == "efficientnet_v2_s" else "pretrained_convnext_tiny"
    bb_lr = 4.0e-5 if arch == "efficientnet_v2_s" else 3.5e-5
    hd_lr = 2.5e-4
    wd = 2.0e-4 if arch == "efficientnet_v2_s" else 1.0e-3

    model = SpatialMILDefectNet(
        arch=arch,
        n_categories=len(IR_CATEGORIES),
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
    sampler = IRAntiShortcutSampler(
        neg_idx=neg_idx,
        pos_idx=pos_idx,
        hard_neg_idx=hn_idx,
        samples_per_epoch=samples_per_epoch,
        pos_frac=0.24,
        synth_pos_share=0.40 if len(allowed_tpl) > 0 else 0.0,
        synth_benign_share=0.35 if len(allowed_tpl) > 0 else 0.0,
        seed=seed,
    )
    n_workers = int(cfg["project"]["num_workers"])
    ds = IRV5Dataset(
        rect_gray_path, sib_med_path, labels, cat_ids, bank["spatial_masks"], bank["has_spatial"],
        bank_path, allowed_tpl, palette_rgb, color_prob=0.55, seed=seed + 9001,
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
        for x, y, c, m85, hm in dl:
            x = (x.to(device, non_blocking=True) - mean) / std
            y = y.to(device, dtype=torch.float32, non_blocking=True)
            c = c.to(device, dtype=torch.long, non_blocking=True)
            m85 = m85.to(device, dtype=torch.float32, non_blocking=True)
            hm = hm.to(device, dtype=torch.bool, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device):
                logit, cause_logits, z_map = model(x)
            smooth_y = y * 0.99 + 0.005
            loss_anom = F.binary_cross_entropy_with_logits(logit.float(), smooth_y)
            known = (c >= 0) & (y > 0.5)
            loss_cause = F.cross_entropy(cause_logits[known].float(), c[known], label_smoothing=0.05) if known.any() else logit.sum() * 0.0
            loss_sp = spatial_defect_loss(z_map, m85, hm, pos_weight=4.0)
            loss = loss_anom + 0.30 * loss_cause + 0.50 * loss_sp
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            ema.update(model)
            tot_loss += float(loss.detach())
            tot_sp += float(loss_sp.detach())
            steps += 1
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            print(f"[IR v5 6chRGB {arch} s={seed} hn={len(hn_idx)}] ep {ep}/{epochs} loss={tot_loss/max(steps,1):.4f} sp={tot_sp/max(steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    del dl, ds, sampler
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "in_ch": 6, "mil_mode": "topk", "state_dict": ema.ema.state_dict()}, ckpt_path)
    del model, ema, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def _load_ir_v5_models(ckpt_paths: Sequence[Path], device: torch.device) -> List[nn.Module]:
    models = []
    for p in ckpt_paths:
        blob = torch.load(p, map_location=device, weights_only=True)
        m = SpatialMILDefectNet(
            blob["arch"], n_categories=len(IR_CATEGORIES), pretrained_path=None,
            freeze_bn=False, in_ch=int(blob.get("in_ch", 6)), mil_mode=str(blob.get("mil_mode", "topk")),
        ).to(device)
        m.load_state_dict(blob["state_dict"])
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def _predict_ir_v5_6ch(
    models: Sequence[nn.Module],
    ch6_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 96,
) -> Tuple[np.ndarray, np.ndarray]:
    mean = IMAGENET_MEAN_6.to(device)
    std = IMAGENET_STD_6.to(device)
    n = len(ch6_arr)
    logits = np.zeros(n, dtype=np.float64)
    cprobs = np.zeros((n, len(IR_CATEGORIES)), dtype=np.float64)
    for start in range(0, n, batch_size):
        b_raw = np.asarray(ch6_arr[start : start + batch_size])
        b_res = np.stack([
            np.concatenate([
                cv2.resize(im[:, :, :3], (IR_V5_W, IR_V5_H), interpolation=cv2.INTER_LINEAR),
                cv2.resize(im[:, :, 3:], (IR_V5_W, IR_V5_H), interpolation=cv2.INTER_LINEAR),
            ], axis=-1)
            for im in b_raw
        ], axis=0)
        x = (torch.from_numpy(b_res.transpose(0, 3, 1, 2)).float().to(device) / 255.0 - mean) / std
        l_acc = torch.zeros(len(b_res), device=device)
        c_acc = torch.zeros((len(b_res), len(IR_CATEGORIES)), device=device)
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


def run_stage4_v5(
    cfg: Dict[str, Any],
    base_run_dir: Path,
    v3_run_dir: Path,
    v5_run_dir: Path,
    archs: Sequence[str] = ("efficientnet_v2_s", "convnext_tiny"),
    epochs: int = 10,
    samples_per_epoch: int = 5120,
) -> Dict[str, Any]:
    """Train Clean v5 Direct-RGB 6-ch Realistic Saturation IR Group-CV + 4 full models + test raw logits."""
    device = resolve_device(cfg)
    manifest = read_json(base_run_dir / "stage0_prep" / "manifest.json")
    pal = np.load(base_run_dir / "stage0_prep" / "palette.npz")
    palette_rgb, lut = pal["palette_rgb"], pal["lut"]
    train_root = resolve_path(cfg["paths"]["train_root"])

    src_ir_dir = base_run_dir / "stage4_ir_base"
    rect_gray_path = src_ir_dir / "ir_train_rect.npy"
    meta_npz = np.load(src_ir_dir / "ir_train_meta.npz")
    labels, cat_ids = meta_npz["labels"], meta_npz["cat_ids"]
    items = read_json(src_ir_dir / "ir_train_meta.json")["items"]
    groups_arr = np.array([it[2] for it in items])
    ir_recs = manifest["train"]["IR"]

    out_dir = v5_run_dir / "stage4_ir_v5"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "ir_train_meta.json", {"items": items}, compact=True)

    bank_path = v3_run_dir / "defect_bank" / "ir_defect_bank_v3.npz"
    bank = build_ir_defect_bank(manifest, items, labels, lut, train_root, bank_path)
    sib_med_path = _build_ir_v5_sib_cache(rect_gray_path, items, out_dir)
    mm_rect = np.load(rect_gray_path, mmap_mode="r")

    by_img: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, (img_id, _, _) in enumerate(items):
        by_img[img_id].append(pos)

    oof_path = out_dir / "ir_v5_oof_raw.npz"
    base_seed = int(cfg["stage4_ir_base"]["seeds"][0]) + 2500
    if not oof_path.is_file():
        oof_lg = np.zeros(len(items), dtype=np.float64)
        oof_lc = np.zeros(len(items), dtype=np.float64)
        oof_lcr = np.zeros(len(items), dtype=np.float64)  # realistic over-saturated colsim!
        oof_cpg = np.zeros((len(items), len(IR_CATEGORIES)), dtype=np.float64)
        oof_cpc = np.zeros((len(items), len(IR_CATEGORIES)), dtype=np.float64)
        fz_g = np.zeros(len(items), dtype=np.float32)
        fz_c = np.zeros(len(items), dtype=np.float32)
        fz_cr = np.zeros(len(items), dtype=np.float32)

        for fold_name, val_groups in sorted(cfg["cv"]["ir_folds"].items()):
            val_mask = np.isin(groups_arr, list(val_groups))
            tr_idx = np.flatnonzero(~val_mask)
            va_idx = np.flatnonzero(val_mask)

            fold_ckpts = []
            for ai, arch in enumerate(archs):
                ck = _train_one_ir_v5(
                    arch, rect_gray_path, sib_med_path, labels, cat_ids, bank, bank_path,
                    tr_idx, val_groups, palette_rgb, cfg, device, base_seed + ai * 37,
                    ckpt_dir / f"ir_v5_{arch}_{fold_name}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
                )
                fold_ckpts.append(ck)

            models = _load_ir_v5_models(fold_ckpts, device)
            va_set = set(va_idx.tolist())
            va_imgs = sorted({items[i][0] for i in va_idx})
            rng_c = np.random.default_rng(base_seed + 101)
            rng_cr = np.random.default_rng(base_seed + 202)

            g_crops, c_crops, cr_crops, pos_list = [], [], [], []
            for img_id in va_imgs:
                idxs = [p for p in by_img[img_id] if p in va_set]
                raw_g = [np.asarray(mm_rect[p]) for p in idxs]
                # 1. Native gray replicated to RGB
                ch6_g, fz_gi = compute_ir_v5_frame_6ch_rgb([np.repeat(g[:, :, None], 3, axis=-1) for g in raw_g])
                # 2. Standard whole-frame Ironbow colsim (ONE shared palette transform for ALL K panels in frame!)
                cat_fg = np.concatenate([g[6:-6, 4:-4].reshape(-1)[::4] for g in raw_g])
                p1, p99 = np.percentile(cat_fg, [1.0, 99.5])
                span = max(float(p99 - p1), 15.0)
                norm_g = [np.clip((g.astype(np.float32) - p1) / span * 255.0, 0.0, 255.0).astype(np.uint8) for g in raw_g]
                strip_std = np.concatenate(norm_g, axis=1)
                rgb_strip_std = colorize_gray_ir_realistic(strip_std, palette_rgb, rng_c, overexpose_prob=0.0)
                rgb_std = [rgb_strip_std[:, ki * RECT_W : (ki + 1) * RECT_W] for ki in range(len(raw_g))]
                ch6_c, fz_ci = compute_ir_v5_frame_6ch_rgb(rgb_std)
                # 3. Realistic over-exposed + dark-core wrap-around Ironbow colsim (ONE shared palette & exposure for frame!)
                overexp = rng_cr.random() < 0.55
                gain = float(rng_cr.uniform(1.10, 1.35)) if overexp else 1.0
                shift = float(rng_cr.uniform(20.0, 50.0)) if overexp else 0.0
                exp_list = [np.clip((g.astype(np.float32) - p1) / span * 255.0, 0.0, 255.0) * gain + shift for g in raw_g]
                strip_cr = np.concatenate([np.clip(e, 0.0, 255.0).astype(np.uint8) for e in exp_list], axis=1)
                rgb_strip_cr = colorize_gray_ir_realistic(strip_cr, palette_rgb, rng_cr, overexpose_prob=0.0)
                rgb_real = []
                for ki, gn in enumerate(exp_list):
                    im = rgb_strip_cr[:, ki * RECT_W : (ki + 1) * RECT_W].copy()
                    sat = gn > 268.0
                    if sat.any():
                        halo = cv2.dilate(sat.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        im[halo] = np.clip(im[halo].astype(np.int32) + 35, 0, 255).astype(np.uint8)
                        core = cv2.erode(sat.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                        if core.any():
                            im[core] = np.array([175, 175, 175], dtype=np.uint8)
                    rgb_real.append(im)
                ch6_cr, fz_cri = compute_ir_v5_frame_6ch_rgb(rgb_real)

                for ki, pos in enumerate(idxs):
                    g_crops.append(ch6_g[ki]); fz_g[pos] = fz_gi[ki]
                    c_crops.append(ch6_c[ki]); fz_c[pos] = fz_ci[ki]
                    cr_crops.append(ch6_cr[ki]); fz_cr[pos] = fz_cri[ki]
                    pos_list.append(pos)

            pa = np.asarray(pos_list, dtype=np.int64)
            lg, cpg = _predict_ir_v5_6ch(models, np.stack(g_crops, axis=0), device)
            lc, cpc = _predict_ir_v5_6ch(models, np.stack(c_crops, axis=0), device)
            lcr, _ = _predict_ir_v5_6ch(models, np.stack(cr_crops, axis=0), device)
            oof_lg[pa] = lg; oof_cpg[pa] = cpg
            oof_lc[pa] = lc; oof_cpc[pa] = cpc
            oof_lcr[pa] = lcr
            del models, g_crops, c_crops, cr_crops
            if device.type == "cuda":
                torch.cuda.empty_cache()

        cg = _calibrate_ir_threshold(ir_recs, items, _sigmoid(oof_lg))
        cc = _calibrate_ir_threshold(ir_recs, items, _sigmoid(oof_lc))
        ccr = _calibrate_ir_threshold(ir_recs, items, _sigmoid(oof_lcr))
        np.savez(
            oof_path,
            logit_gray=oof_lg, logit_colsim=oof_lc, logit_colreal=oof_lcr,
            cprobs_gray=oof_cpg, cprobs_colsim=oof_cpc,
            fz_gray=fz_g, fz_colsim=fz_c, fz_colreal=fz_cr,
            labels=labels, cat_ids=cat_ids, groups=groups_arr,
        )
        write_json(out_dir / "ir_v5_cv_calibration.json", {"gray": cg, "colsim": cc, "colreal": ccr})
        print(
            f"[IR v5 Raw CV] gray={cg['oof_TIoU_hotspot']:.4f} | colsim={cc['oof_TIoU_hotspot']:.4f} | col_oversat={ccr['oof_TIoU_hotspot']:.4f}",
            flush=True,
        )

    # Full models (2 archs x 2 seeds)
    all_idx = np.arange(len(items), dtype=np.int64)
    full_ckpts = []
    for arch in archs:
        for s in cfg["stage4_ir_base"]["seeds"]:
            ck = _train_one_ir_v5(
                arch, rect_gray_path, sib_med_path, labels, cat_ids, bank, bank_path,
                all_idx, (), palette_rgb, cfg, device, int(s) + 2500 + (0 if arch == "efficientnet_v2_s" else 100),
                ckpt_dir / f"ir_v5_{arch}_full_s{s}.pt", epochs=epochs, samples_per_epoch=samples_per_epoch,
            )
            full_ckpts.append(ck)

    test_cache = out_dir / "test_ir_v5_raw_logits.npz"
    if not test_cache.is_file():
        geo_ir = read_json(base_run_dir / "stage1_geo" / "geo_full_IR.json")
        test_root = resolve_path(cfg["paths"]["test_root"])
        colored_set = set(manifest["test"]["IR_colored"])
        models = _load_ir_v5_models(full_ckpts, device)

        keys_all, idxs_all, is_col_all, logits_all, cprobs_all, fz_all = [], [], [], [], [], []
        for k in sorted(geo_ir.keys()):
            objs = geo_ir[k]
            if not objs:
                continue
            rgb = read_rgb_image(test_root / k)
            # Direct RGB on colored IR; replicated gray on gray IR!
            crops_rgb = [rectify_panel(rgb, o["points"], RECT_H, RECT_W)[0] for o in objs]
            ch6, fz_i = compute_ir_v5_frame_6ch_rgb(crops_rgb)
            lg, cp = _predict_ir_v5_6ch(models, ch6, device)
            n_o = len(objs)
            keys_all.extend([k] * n_o)
            idxs_all.extend(range(n_o))
            is_col_all.extend([k in colored_set] * n_o)
            logits_all.append(lg.astype(np.float64))
            cprobs_all.append(cp.astype(np.float64))
            fz_all.append(fz_i.astype(np.float32))
        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

        np.savez(
            test_cache,
            key=np.array(keys_all),
            idx=np.array(idxs_all, dtype=np.int64),
            is_colored=np.array(is_col_all, dtype=bool),
            logit_v5=np.concatenate(logits_all, axis=0),
            cause_probs=np.concatenate(cprobs_all, axis=0),
            fz_sib=np.concatenate(fz_all, axis=0),
        )
        print(f"[IR v5 Raw Test Logits] Saved {len(keys_all)} exact 6-ch direct-RGB logits -> {test_cache}", flush=True)
    return {"stage": "stage4_ir_v5", "test_cache": str(test_cache)}
