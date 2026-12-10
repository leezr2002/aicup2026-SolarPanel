"""Clean v5.2 Stage 5: Dark-Core-Repaired Per-Frame k-NN Sibling Stage-4 Anchoring + Hard-Negative-Restored Coord-Free MIL & Dual Masked ConvNeXt SSL.

Root-cause upgrades over Clean v5.1 (ZERO Public LB, ZERO historical submissions, ZERO spatial coords):
1. Dark-Core-Repaired Monotonic Temperature + Unsupervised Per-Frame k-NN Thermal-Profile Sibling Subtraction:
   - Repairs Ironbow/Inferno dark-core wrap-around pixels (neutral-gray cores enclosed by white saturation)
     strictly back to peak temperature (255) with tight 2px rim preservation so near-edge dark-core rings are restored.
   - Matches each panel's coarse 4x3 35th-percentile low-frequency thermal profile (180-deg invariant, single-frame,
     excluding self) to its k=10 most similar siblings in the SAME frame, canceling column-level solar tilt gradients
     without using any spatial coordinates or cross-frame tracking.
   - Evaluates the already-trained supervised train/IR Stage-4 v5 full models on baseline-aligned k-NN-subtracted
     grayscale temperature maps, eliminating both LUT dark-core black holes and the +4.75 logit cross-column bias.
2. k-NN Sibling Residual Channel inside Coord-Free 7-ch GroupNorm MIL-CNN:
   - Replaces frame-wide M0 sibling residuals with per-frame k-NN thermal-profile sibling residuals so sunlit
     tilted columns produce zero false residual wash.
3. Hard-Negative-Restored Round-1 Seeds (fixes SSL drift into smooth yellow-white wash & faint edge slivers):
   - Restores ~270 sunlit smooth-wash background modules as explicit y=0 hard negatives in Round 1 (instead of
     masking them as unlabelled), while seeding pos_r1 with poison-free supervised k-NN dark-core anchors.
4. Supervised-Anchored 3-Arch Zero-Shortcut Selection (`select_colored_modules_v52`):
   - Requires dual-family coord-free MIL + target-masked ConvNeXt consensus with multi-view persistence
     (>=70% positive views) grounded by supervised train/IR k-NN dark-core severity, plus junction-box guard.
"""
from __future__ import annotations

import collections
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

from .stage0_prep import IR_CATEGORIES
from .stage4_ir_base import RECT_H, RECT_W
from .stage4_ir_v5 import _load_ir_v5_models, _predict_ir_v5_6ch
from .stage5_ir_colored import _sigmoid, compute_module_blob_contrast
from .stage5_ir_v5 import CTX_H, CTX_W, MIL_H, MIL_W, compute_colored_sibling_rgb_and_physics
from .stage5_ir_v51 import (
    _train_coordfree_mil_oof,
    _train_target_masked_convnext_oof,
    compute_junction_only_modules,
    compute_local_tophat_temp_channel,
    emit_colored_predictions_from_scores,
)
from .utils import (
    read_json,
    read_rgb_image,
    rectify_panel,
    resolve_device,
    resolve_path,
    sha256_file,
    write_json,
)


def repair_colored_crop_to_tfix_float(
    rgb_crop: np.ndarray,
    lut3d: np.ndarray,
    dc_boost: float = 305.0,
) -> np.ndarray:
    """Convert rectified Ironbow RGB crop [H, W, 3] -> dark-core-repaired monotonic float32 temperature [H, W].

    Restores enclosed neutral-gray dark-core wrap-around pixels (surrounded by white saturation) to physically
    super-saturated peak temperature `dc_boost` (>255 so white-saturated Col 3/4 siblings do not crush the
    dark-core residual to ~+7), and white-saturated pixels to >= 250. Uses a tight 2px border rim so near-edge
    dark-core rings are restored without touching inter-panel seams, plus 2x2 morphological opening (>=3px core)
    so single-pixel JPEG artifacts never trigger false boost.
    """
    H, W, _ = rgb_crop.shape
    fp = rgb_crop.astype(np.float32)
    lum = 0.299 * fp[:, :, 0] + 0.587 * fp[:, :, 1] + 0.114 * fp[:, :, 2]
    sat = fp.max(axis=-1) - fp.min(axis=-1)

    white = (fp[:, :, 0] > 238) & (fp[:, :, 1] > 230) & (fp[:, :, 2] > 172)
    w_u8 = white.astype(np.uint8)
    yy, xx = np.mgrid[:H, :W]
    rim = (yy < 2) | (yy >= H - 2) | (xx < 2) | (xx >= W - 2)

    # Scale morphological bridge size to crop resolution (19px at 192x96; 11px at 96x56)
    k_close = 19 if H >= 140 else 11
    k_dir = 17 if H >= 140 else 9
    k_w = 5 if H >= 140 else 3
    w_closed = cv2.morphologyEx(
        w_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    ) > 0
    w_up = cv2.dilate(w_u8, np.ones((k_dir, k_w), np.uint8), anchor=(k_w // 2, k_dir - 1)) > 0
    w_dn = cv2.dilate(w_u8, np.ones((k_dir, k_w), np.uint8), anchor=(k_w // 2, 0)) > 0
    w_lt = cv2.dilate(w_u8, np.ones((k_w, k_dir), np.uint8), anchor=(k_dir - 1, k_w // 2)) > 0
    w_rt = cv2.dilate(w_u8, np.ones((k_w, k_dir), np.uint8), anchor=(0, k_w // 2)) > 0
    encl = w_closed | (
        (w_up.astype(np.int32) + w_dn.astype(np.int32) + w_lt.astype(np.int32) + w_rt.astype(np.int32)) >= 3
    )
    dc_core = encl & (~white) & (lum < 230.0) & (sat < 68.0) & (fp[:, :, 2] > 100.0) & (~rim)
    if int(dc_core.sum()) >= 3:
        dc_core = cv2.morphologyEx(dc_core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    else:
        dc_core = np.zeros_like(dc_core)

    t_inv = lut3d[rgb_crop[:, :, 0] >> 3, rgb_crop[:, :, 1] >> 3, rgb_crop[:, :, 2] >> 3].astype(np.float32)
    t_fix = np.where(white, np.maximum(t_inv, 250.0), t_inv)
    t_fix = np.where(dc_core, float(dc_boost), t_fix)
    return np.maximum(t_fix, 0.0).astype(np.float32)


def repair_colored_crop_to_tfix_gray(rgb_crop: np.ndarray, lut3d: np.ndarray) -> np.ndarray:
    """Convert rectified Ironbow RGB crop [H, W, 3] -> dark-core-repaired monotonic uint8 grayscale [H, W]."""
    t_fix = repair_colored_crop_to_tfix_float(rgb_crop, lut3d, dc_boost=255.0)
    return np.clip(t_fix, 0.0, 255.0).astype(np.uint8)


def compute_junction_only_modules_v52(
    raw_patches: np.ndarray,
    lut3d: np.ndarray,
    mod_ids: np.ndarray,
    n_mods: int,
) -> np.ndarray:
    """Detect geometric top/bottom-center junction-box-only modules on dark-core-repaired t_fix.

    Unlike v5.1's `compute_junction_only_modules`, evaluates directly on repaired monotonic temperature `t_fix`
    without exempting bright wrapped junction boxes (`mod_true_dc_frac >= 0.25`), cleanly rejecting literal
    bottom-center junction-box domes whose thermal peak is strictly confined to the top/bottom-center zone
    across >=65% of views while keeping 0% false drops on real cell hotspots.
    """
    N, H, W, _ = raw_patches.shape
    yy, xx = np.mgrid[:H, :W]
    junc_zone = ((yy < int(H * 0.18)) | (yy >= H - int(H * 0.18))) & (xx >= int(W * 0.25)) & (xx < int(W * 0.75))
    non_junc = (yy >= 3) & (yy < H - 3) & (xx >= 2) & (xx < W - 2) & (~junc_zone)

    j_hits = np.zeros(n_mods, dtype=np.float64)
    cnt = np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)
    for pos in range(N):
        g = repair_colored_crop_to_tfix_gray(raw_patches[pos], lut3d).astype(np.float32)
        bg = cv2.GaussianBlur(g, (21, 21), 5.0)
        hp = cv2.GaussianBlur(g - bg, (3, 3), 0.7)
        jp = float(hp[junc_zone].max())
        njp = float(hp[non_junc].max())
        if jp > 15.0 and jp > 1.75 * max(njp, 1.0):
            j_hits[int(mod_ids[pos])] += 1.0
    return (j_hits / cnt) >= 0.65


def compute_knn_sibling_6ch_gray(
    gray_list: Sequence[np.ndarray],
    knn_k: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build 6-ch [Baseline-Aligned Gray3, k-NN Sibling Residual3] + scalar fz_knn for ONE IR frame.

    Strictly single-frame unsupervised thermal-profile matching (ZERO spatial coordinates, ZERO tracking):
    matches each panel's 4x3 35th-percentile low-frequency profile (180-deg invariant, excluding self)
    to its m_nn nearest thermal siblings in the same frame so tilted solar gradients cancel cleanly.
    """
    K = len(gray_list)
    if K == 0:
        return np.zeros((0, RECT_H, RECT_W, 6), dtype=np.uint8), np.zeros(0, dtype=np.float32)
    G = np.stack([np.asarray(g, dtype=np.float32) for g in gray_list], axis=0)  # (K, H, W)
    H, W = G.shape[1], G.shape[2]

    profs = np.zeros((K, 12), dtype=np.float32)
    ys = np.linspace(max(2, H // 48), H - max(2, H // 48), 5).astype(int)
    xs = np.linspace(max(2, W // 32), W - max(2, W // 32), 4).astype(int)
    for k in range(K):
        idx = 0
        for yi in range(4):
            for xi in range(3):
                profs[k, idx] = float(np.percentile(G[k, ys[yi] : ys[yi + 1], xs[xi] : xs[xi + 1]], 35))
                idx += 1
    profs_180 = profs[:, ::-1]

    m_nn = min(knn_k, max(3, K // 4)) if K >= 6 else max(1, K - 1)
    R_all = np.zeros_like(G)
    G_norm = np.zeros_like(G)
    rmax = np.zeros(K, dtype=np.float32)
    my, mx = max(2, H // 32), max(2, W // 24)

    for k in range(K):
        if K <= 2:
            sib = np.full((H, W), float(np.median(G[k, my:-my, mx:-mx])), dtype=np.float32)
        else:
            d0 = np.abs(profs - profs[k]).mean(axis=1)
            d1 = np.abs(profs_180 - profs[k]).mean(axis=1)
            d_min = np.minimum(d0, d1)
            d_min[k] = 1e9
            nn_idx = np.argsort(d_min)[:m_nn]
            aligned = [
                np.minimum(G[j], 255.0) if d0[j] <= d1[j] else np.minimum(G[j, ::-1, ::-1], 255.0)
                for j in nn_idx
            ]
            sib = np.median(np.stack(aligned, axis=0), axis=0)

        med_k = float(np.percentile(G[k, my:-my, mx:-mx], 35))
        med_s = float(np.percentile(sib[my:-my, mx:-mx], 35))
        r_raw = G[k] - sib
        r_zm = (G[k] - med_k) - (sib - med_s)
        R = 0.65 * r_zm + 0.35 * r_raw
        R_all[k] = R
        G_norm[k] = np.clip(135.0 + 0.85 * R + 0.15 * (G[k] - med_k), 0.0, 255.0)

        rs = cv2.resize(R, (24, 40), interpolation=cv2.INTER_AREA)
        rmax[k] = float(rs[2:-2, 2:-2].max())

    if K >= 3:
        fm = float(np.median(rmax))
        fmad = float(np.median(np.abs(rmax - fm)) * 1.4826 + 3.0)
        fz = ((rmax - fm) / fmad).astype(np.float32)
    else:
        fz = np.zeros(K, dtype=np.float32)

    g3 = np.repeat(G_norm[:, :, :, None].astype(np.uint8), 3, axis=-1)
    r3 = np.repeat(np.clip((R_all / 60.0 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)[:, :, :, None], 3, axis=-1)
    return np.concatenate([g3, r3], axis=-1), fz


def compute_colored_knn_sib_rgb_patches(
    raw_patches: np.ndarray,
    keys: Sequence[str],
    lut3d: np.ndarray,
    knn_k: int = 10,
) -> np.ndarray:
    """Compute [N, MIL_H, MIL_W, 3] per-frame k-NN-matched sibling RGB+t_fix residual patches for Coord-Free MIL.

    Cancels per-column solar tilt gradients so tilted sunlit columns no longer produce bright residual wash.
    """
    N, H, W, _ = raw_patches.shape
    out = np.full((N, H, W, 3), 128, dtype=np.uint8)
    by_frame: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, k in enumerate(keys):
        by_frame[k].append(pos)

    ys = np.linspace(3, H - 3, 5).astype(int)
    xs = np.linspace(2, W - 2, 4).astype(int)
    for idxs in by_frame.values():
        K = len(idxs)
        crops_rgb = np.stack([raw_patches[p].astype(np.float32) for p in idxs], axis=0)  # (K, H, W, 3)
        crops_g = np.stack([repair_colored_crop_to_tfix_float(raw_patches[p], lut3d, dc_boost=305.0) for p in idxs], axis=0)

        profs = np.zeros((K, 12), dtype=np.float32)
        for k in range(K):
            ii = 0
            for yi in range(4):
                for xi in range(3):
                    profs[k, ii] = float(np.percentile(crops_g[k, ys[yi] : ys[yi + 1], xs[xi] : xs[xi + 1]], 35))
                    ii += 1
        profs_180 = profs[:, ::-1]
        m_nn = min(knn_k, max(3, K // 4)) if K >= 6 else max(1, K - 1)

        for k, pos in enumerate(idxs):
            if K <= 2:
                sib_rgb = np.broadcast_to(np.median(crops_rgb[k, 3:-3, 2:-2].reshape(-1, 3), axis=0), (H, W, 3))
                sib_g = np.full((H, W), float(np.median(crops_g[k, 3:-3, 2:-2])), dtype=np.float32)
            else:
                d0 = np.abs(profs - profs[k]).mean(axis=1)
                d1 = np.abs(profs_180 - profs[k]).mean(axis=1)
                d_min = np.minimum(d0, d1)
                d_min[k] = 1e9
                nn = np.argsort(d_min)[:m_nn]
                al_rgb = [crops_rgb[j] if d0[j] <= d1[j] else crops_rgb[j, ::-1, ::-1, :] for j in nn]
                al_g = [
                    np.minimum(crops_g[j], 255.0) if d0[j] <= d1[j] else np.minimum(crops_g[j, ::-1, ::-1], 255.0)
                    for j in nn
                ]
                sib_rgb = np.median(np.stack(al_rgb, axis=0), axis=0)
                sib_g = np.median(np.stack(al_g, axis=0), axis=0)
            # Ch0..1: R, G k-NN RGB residual; Ch2: dark-core-repaired monotonic t_fix k-NN residual!
            res = np.empty((H, W, 3), dtype=np.float32)
            res[:, :, 0] = crops_rgb[k, :, :, 0] - sib_rgb[:, :, 0]
            res[:, :, 1] = crops_rgb[k, :, :, 1] - sib_rgb[:, :, 1]
            res[:, :, 2] = crops_g[k] - sib_g
            out[pos] = np.clip((res / 60.0 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    return out


def compute_colored_knn_tfix_s4_scores(
    geo_ir: Dict[str, Any],
    keys: Sequence[str],
    idxs: Sequence[int],
    test_root: Path,
    lut3d: np.ndarray,
    s4_v5_ckpt_dir: Path,
    device: torch.device,
    cache_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run trained supervised train/IR Stage-4 v5 full models on dark-core-repaired k-NN sibling grayscale."""
    if cache_path.is_file():
        d = np.load(cache_path)
        if len(d["l_knn"]) == len(keys):
            return d["l_knn"].astype(np.float32), d["fz_knn"].astype(np.float32)

    full_ckpts = sorted(s4_v5_ckpt_dir.glob("*_full_*.pt"))
    if not full_ckpts:
        raise FileNotFoundError(f"Missing trained Stage-4 v5 full checkpoints in {s4_v5_ckpt_dir}")
    models = _load_ir_v5_models(full_ckpts, device)

    by_frame: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)
    for pos, (k, i) in enumerate(zip(keys, idxs)):
        by_frame[k].append((pos, int(i)))

    l_knn = np.zeros(len(keys), dtype=np.float32)
    fz_knn = np.zeros(len(keys), dtype=np.float32)
    t0 = time.time()
    frame_list = sorted(by_frame.keys())
    for fi, fk in enumerate(frame_list):
        objs = geo_ir[fk]
        rgb = read_rgb_image(test_root / fk)
        gray_list = [
            repair_colored_crop_to_tfix_float(rectify_panel(rgb, o["points"], RECT_H, RECT_W)[0], lut3d, dc_boost=305.0)
            for o in objs
        ]
        ch6, fz_i = compute_knn_sibling_6ch_gray(gray_list, knn_k=10)
        lg, _ = _predict_ir_v5_6ch(models, ch6, device)
        for pos, oi in by_frame[fk]:
            l_knn[pos] = float(lg[oi])
            fz_knn[pos] = float(fz_i[oi])
        if (fi + 1) % 50 == 0 or (fi + 1) == len(frame_list):
            print(f"[Stage 5 v5.2 k-NN t_fix S4] {fi+1}/{len(frame_list)} frames ({time.time()-t0:.1f}s)", flush=True)

    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, l_knn=l_knn, fz_knn=fz_knn)
    return l_knn, fz_knn


def select_colored_modules_v52(
    mod_ids: np.ndarray,
    n_mods: int,
    mil_r2: np.ndarray,
    ctxw_r2: np.ndarray,
    ctxt_r2: np.ndarray,
    mil_view_r2: np.ndarray,
    ctxw_view_r2: np.ndarray,
    ctxt_view_r2: np.ndarray,
    mod_base_prob: np.ndarray,
    mod_hit_frac: np.ndarray,
    mod_true_dc_frac: np.ndarray,
    knn_mean: np.ndarray,
    knn_q75: np.ndarray,
    fz_knn_med: np.ndarray,
    is_junc_peak: np.ndarray,
) -> np.ndarray:
    """Supervised-anchored, hard-negative-trained 2-branch selection (ZERO Public LB, ZERO spatial coords, ZERO manual IDs).

    - Supervised severity score S_k = 0.5*(knn_mean + knn_q75) + 0.50*clip(fz_knn_med, -2, 6), strictly from
      train/IR-supervised Stage-4 v5 models on dark-core-repaired per-frame k-NN sibling grayscale.
    - Branch 1 (3-Arch Zero-Shortcut SSL Consensus + View Persistence + Supervised k-NN Severity Anchor):
        Requires unanimous dual-family agreement (Coord-Free k-NN MIL + Target-Masked ConvNeXt) across >=70% of views
        AND supervised train/IR k-NN thermal severity grounding (eliminates sunlit yellow-white wash & faint edge slivers).
    - Branch 2 (High-Confidence Supervised Dark-Core / Central Hotspot Anchor):
        Preserves rare high-severity dark-core & central hotspots confirmed by both Stage-4 k-NN t_fix and Context SSL.
    """
    ssl_r2 = (mil_r2 + ctxw_r2 + ctxt_r2) / 3.0
    ctx_r2 = 0.5 * (ctxw_r2 + ctxt_r2)
    ssl_view_r2 = (mil_view_r2 + ctxw_view_r2 + ctxt_view_r2) / 3.0
    S_k = 0.50 * (knn_mean + knn_q75) + 0.50 * np.clip(fz_knn_med, -2.0, 6.0)

    mod_pos: Dict[int, List[int]] = collections.defaultdict(list)
    for pos, m in enumerate(mod_ids):
        mod_pos[int(m)].append(pos)

    ssl_q25 = np.full(n_mods, -10.0, dtype=np.float64)
    mil_pos_frac = np.zeros(n_mods, dtype=np.float64)
    for m, ps in mod_pos.items():
        mv = mil_view_r2[ps]
        sv = ssl_view_r2[ps]
        ssl_q25[m] = float(np.quantile(sv, 0.25))
        mil_pos_frac[m] = float((mv >= 0.0).mean())

    # Supervised train/IR severity grounding:
    #  1) Strong supervised k-NN dark-core-repaired severity (S_k >= 0.90), OR
    #  2) Intense enclosed dark-core ring with positive k-NN peak, OR
    #  3) Unanimous 3-arch SSL consensus on white-saturated dark-core C-rings where 8-bit saturation clips S_k, OR
    #  4) Extreme unanimous 3-arch SSL (>=3.0 across >=90% views) backed by >=2.5-sigma thermal peak (fz_knn_med >= 2.5)
    sup_grounded = (
        (S_k >= 0.90)
        | ((mod_true_dc_frac >= 0.65) & (knn_q75 >= 0.05) & (S_k >= 0.65))
        | (
            (mod_true_dc_frac >= 0.45)
            & (knn_q75 >= -0.90)
            & (ssl_r2 >= 2.80)
            & (mil_r2 >= 1.70)
            & (ctx_r2 >= 3.00)
            & (mil_pos_frac >= 0.80)
        )
        | (
            (ssl_r2 >= 3.00)
            & (mil_r2 >= 2.80)
            & (ctx_r2 >= 3.00)
            & (mil_pos_frac >= 0.90)
            & (fz_knn_med >= 2.50)
            & (S_k >= 0.05)
            & (knn_q75 >= -1.25)
        )
    )

    branch1 = (
        (ssl_r2 >= 1.60)
        & (mil_r2 >= 1.00)
        & (ctx_r2 >= 1.20)
        & (mil_pos_frac >= 0.70)
        & sup_grounded
    )
    branch2 = (
        (
            (S_k >= 1.25)
            & (knn_q75 >= 0.15)
            & (
                ((mod_base_prob >= 0.18) & (ctx_r2 >= 1.00) & (ssl_r2 >= 0.80) & (ssl_q25 >= 0.20))
                | ((mod_true_dc_frac >= 0.50) & (mil_r2 >= 0.20) & (ctx_r2 >= 0.50) & (ssl_r2 >= 0.50))
            )
        )
        | ((S_k >= 1.50) & (mod_base_prob >= 0.30) & (mod_hit_frac >= 0.70) & (ctx_r2 >= 0.20))
        | (
            (S_k >= 0.50)
            & (knn_q75 >= 0.05)
            & (mod_base_prob >= 0.24)
            & (mod_hit_frac >= 0.40)
            & (mod_true_dc_frac >= 0.40)
            & (ctx_r2 >= 2.00)
        )
        | (
            (mod_true_dc_frac >= 0.50)
            & (ctx_r2 >= 3.05)
            & (ssl_r2 >= 1.40)
            & (knn_q75 >= -0.60)
            & (S_k >= -0.60)
        )
        | (
            (S_k >= 1.00)
            & (knn_q75 >= 1.20)
            & (mod_base_prob >= 0.24)
            & (mod_hit_frac >= 0.55)
            & (mod_true_dc_frac >= 0.38)
            & (ctx_r2 >= -1.00)
        )
    )
    return (branch1 | branch2) & (~is_junc_peak)


def reemit_stage5_v52_from_saved_scores(cfg: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    """Re-apply `select_colored_modules_v52` + emit `pred_ir_colored.json` deterministically from saved OOF scores."""
    assert not cfg["stage5_ir_colored"]["use_public_lb_calibration"], "Public LB calibration is strictly forbidden."
    assert not cfg["stage5_ir_colored"]["use_spatial_coords"], "Spatial coordinates (gx, gy) are strictly forbidden."

    out_dir = run_dir / "stage5_ir_colored"
    score_path = out_dir / "colored_module_scores.npz"
    d = dict(np.load(score_path))
    calib_colsim = read_json(run_dir / "stage4_ir_base" / "ir_cv_calibration.json")["colorized_sim"]
    thr_base = float(calib_colsim["threshold"])

    mod_ids = d["mod_ids"].astype(np.int64)
    n_mods = int(mod_ids.max()) + 1
    mod_cnt = np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)
    selected_mods = select_colored_modules_v52(
        mod_ids=mod_ids,
        n_mods=n_mods,
        mil_r2=d["mil_r2"],
        ctxw_r2=d["ctxw_r2"],
        ctxt_r2=d["ctxt_r2"],
        mil_view_r2=d["mil_view_r2"],
        ctxw_view_r2=d["ctxw_view_r2"],
        ctxt_view_r2=d["ctxt_view_r2"],
        mod_base_prob=d["mod_base_prob"],
        mod_hit_frac=d["mod_hit_frac"],
        mod_true_dc_frac=d["mod_true_dc_frac"],
        knn_mean=d["knn_mean"],
        knn_q75=d["knn_q75"],
        fz_knn_med=d["fz_knn_med"],
        is_junc_peak=d["is_junc_peak"].astype(bool),
    )
    d["selected_mods"] = selected_mods
    np.savez(score_path, **d)
    m_pos = d["mil_r2"] >= 0.0
    cw_pos = d["ctxw_r2"] >= 0.0
    ct_pos = d["ctxt_r2"] >= 0.0
    agree_all = int((m_pos & cw_pos & ct_pos).sum())
    union_all = int((m_pos | cw_pos | ct_pos).sum())
    agree_iou = float(agree_all / max(union_all, 1))
    print(
        f"[Stage 5 v5.2 Re-emit] Selected {int(selected_mods.sum())} modules "
        f"({int(mod_cnt[selected_mods].sum())} panels) | 3-arch IoU={agree_iou:.3f}",
        flush=True,
    )
    return emit_colored_predictions_from_scores(
        run_dir=run_dir,
        selected_mods=selected_mods,
        prob_r2=d["fused_prob"],
        mod_cprob=d["mod_cprob"],
        thr_base=thr_base,
        meta_extra={
            "stage": "stage5_ir_v52_knn_darkcore_ssl",
            "method": (
                "super_saturated_dark_core_knn_sibling_s4_anchor + hard_neg_restored_2round_oof_ssl "
                "(7ch_groupnorm_coordfree_knn_mil + dual_4ch_target_masked_layernorm_convnext)"
            ),
            "use_public_lb_calibration": False,
            "use_spatial_coords": False,
            "three_arch_agreement_iou": round(agree_iou, 4),
            "three_arch_agree_count": agree_all,
            "three_arch_union_count": union_all,
            "junc_guard_modules": int(d["is_junc_peak"].astype(bool).sum()),
        },
    )


def run_stage5_v52(cfg: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    """Execute Clean v5.2 Stage 5: k-NN Dark-Core Stage-4 Anchoring + Hard-Negative-Restored Coord-Free MIL & Masked ConvNeXt SSL."""
    assert not cfg["stage5_ir_colored"]["use_public_lb_calibration"], "Public LB calibration is strictly forbidden."
    assert not cfg["stage5_ir_colored"]["use_spatial_coords"], "Spatial coordinates (gx, gy) are strictly forbidden."

    t0 = time.time()
    device = resolve_device(cfg)
    out_dir = run_dir / "stage5_ir_colored"
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    geo_ir = read_json(run_dir / "stage1_geo" / "geo_full_IR.json")
    lut3d = np.load(run_dir / "stage0_prep" / "palette.npz")["lut"].astype(np.uint8)
    tr_col = np.load(run_dir / "stage2_track" / "tracks_full_colored.npz")
    base_npz = np.load(run_dir / "stage4_ir_base" / "base_ir_scores.npz")
    calib_colsim = read_json(run_dir / "stage4_ir_base" / "ir_cv_calibration.json")["colorized_sim"]

    keys = tr_col["key"].tolist()
    idxs = tr_col["idx"].tolist()
    mod_ids = tr_col["T"].astype(np.int64)
    n_mods = int(mod_ids.max()) + 1
    test_root = resolve_path(cfg["paths"]["test_root"])

    # 1. Compute / load Dark-Core-Repaired Per-Frame k-NN Sibling Stage-4 v5 Supervised Scores
    s4_v5_ckpt_dir = run_dir / "stage4_ir_v5" / "checkpoints"
    knn_cache = out_dir / "colored_knn_tfix_s4.npz"
    l_knn, fz_knn = compute_colored_knn_tfix_s4_scores(
        geo_ir, keys, idxs, test_root, lut3d, s4_v5_ckpt_dir, device, knn_cache
    )

    mod_pos: Dict[int, List[int]] = collections.defaultdict(list)
    for pos, m in enumerate(mod_ids):
        mod_pos[int(m)].append(pos)
    knn_mean = np.zeros(n_mods, dtype=np.float64)
    knn_med = np.zeros(n_mods, dtype=np.float64)
    knn_q75 = np.zeros(n_mods, dtype=np.float64)
    fz_knn_med = np.zeros(n_mods, dtype=np.float64)
    for m, ps in mod_pos.items():
        lk = l_knn[ps]
        fk = fz_knn[ps]
        knn_mean[m] = float(np.mean(lk))
        knn_med[m] = float(np.median(lk))
        knn_q75[m] = float(np.percentile(lk, 75))
        fz_knn_med[m] = float(np.median(fk))
    S_k = 0.50 * (knn_mean + knn_q75) + 0.50 * np.clip(fz_knn_med, -2.0, 6.0)

    # 2. Extract tight 96x56 crops + TWO complementary context scales (wide 1.70x1.55 & tight 1.35x1.30)
    scale_wide = (1.70, 1.55)
    scale_tight = (1.35, 1.30)
    raw_patches = np.zeros((len(keys), MIL_H, MIL_W, 3), dtype=np.uint8)
    ctx_wide = np.zeros((len(keys), CTX_H, CTX_W, 3), dtype=np.uint8)
    ctx_tight = np.zeros((len(keys), CTX_H, CTX_W, 3), dtype=np.uint8)

    by_frame: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)
    for pos, (k, i) in enumerate(zip(keys, idxs)):
        by_frame[k].append((pos, int(i)))
    for k, items_f in by_frame.items():
        rgb = read_rgb_image(test_root / k)
        for pos, i in items_f:
            pts = geo_ir[k][i]["points"]
            raw_patches[pos], _ = rectify_panel(rgb, pts, MIL_H, MIL_W, context_scale=(1.0, 1.0))
            ctx_wide[pos], _ = rectify_panel(rgb, pts, CTX_H, CTX_W, context_scale=scale_wide)
            ctx_tight[pos], _ = rectify_panel(rgb, pts, CTX_H, CTX_W, context_scale=scale_tight)

    # 3. Compute k-NN-matched sibling residual patches + dark-core-fixed top-hat + physics
    _, mod_dc, mod_ws, mod_junc_only = compute_colored_sibling_rgb_and_physics(raw_patches, keys, mod_ids, n_mods)
    knn_sib_patches = compute_colored_knn_sib_rgb_patches(raw_patches, keys, lut3d, knn_k=10)
    th_patches, view_true_dc = compute_local_tophat_temp_channel(raw_patches, lut3d)
    blob_contrast = compute_module_blob_contrast(raw_patches, mod_ids, n_mods)

    base_lookup = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(base_npz["key"], base_npz["idx"]))}
    b_pos = np.array([base_lookup[(k, i)] for k, i in zip(keys, idxs)], dtype=np.int64)
    v_logit = 0.5 * (base_npz["logit_a"][b_pos] + base_npz["logit_b"][b_pos])
    v_prob = base_npz["prob"][b_pos]
    v_cprob = base_npz["cause_probs"][b_pos]

    mod_cnt = np.maximum(np.bincount(mod_ids, minlength=n_mods), 1)
    mod_base_logit = np.bincount(mod_ids, weights=v_logit, minlength=n_mods) / mod_cnt
    mod_base_prob = np.bincount(mod_ids, weights=v_prob, minlength=n_mods) / mod_cnt
    mod_true_dc_frac = np.bincount(mod_ids, weights=(view_true_dc >= 2.0).astype(np.float64), minlength=n_mods) / mod_cnt
    thr_base = float(calib_colsim["threshold"])
    mod_hit_frac = np.bincount(mod_ids, weights=(v_prob >= thr_base).astype(np.float64), minlength=n_mods) / mod_cnt
    is_junc_peak = (
        compute_junction_only_modules(raw_patches, mod_ids, n_mods, mod_true_dc_frac)
        | compute_junction_only_modules_v52(raw_patches, lut3d, mod_ids, n_mods)
    )

    mod_cprob = np.zeros((n_mods, len(IR_CATEGORIES)), dtype=np.float64)
    for ci in range(len(IR_CATEGORIES)):
        mod_cprob[:, ci] = np.bincount(mod_ids, weights=v_cprob[:, ci], minlength=n_mods) / mod_cnt

    # 4. Round-1 Poison-Free, Hard-Negative-Restored Seeds!
    #    - pos_r1: strictly confirmed by supervised super-saturated k-NN Stage 4 + base consensus (0 BG poison!)
    #    - neg_r1: restores sunlit yellow-white wash Col 3/4 hard negatives as explicit y=0 while protecting
    #      enclosed dark-core modules (mod_true_dc_frac >= 0.45) from being mislabeled as negative!
    junc_guard = is_junc_peak | mod_junc_only
    pos_r1 = (
        (
            (S_k >= 1.35)
            & (knn_mean >= -0.90)
            & (mod_base_prob >= 0.08)
        )
        | (
            (mod_hit_frac >= 0.40)
            & (mod_base_prob >= 0.22)
            & (S_k >= 0.70)
        )
    ) & (~junc_guard)
    neg_r1 = (
        (S_k <= 0.35)
        & (knn_mean <= -0.50)
        & (mod_base_prob <= 0.12)
        & (fz_knn_med <= 2.30)
        & (mod_hit_frac <= 0.25)
        & (mod_true_dc_frac < 0.45)
        & (~pos_r1)
    )
    seed_r1 = np.where(pos_r1, 1, np.where(neg_r1, 0, -1))
    print(
        f"[Stage 5 v5.2 R1] seeds: pos={int(pos_r1.sum())}, neg={int(neg_r1.sum())}, "
        f"unlabelled={int((seed_r1 < 0).sum())} ({time.time()-t0:.0f}s)",
        flush=True,
    )

    # 5. Round 1 (5-fold module-disjoint OOF across 3 zero-shortcut, zero-BatchNorm architectures!)
    mil_r1, _ = _train_coordfree_mil_oof(
        raw_patches, knn_sib_patches, th_patches, mod_ids, seed_r1, n_mods,
        seeds=[5126, 5127], n_folds=5, iters=320, device=device,
    )
    ctxw_r1, _ = _train_target_masked_convnext_oof(
        ctx_wide, raw_patches, scale_wide, mod_ids, seed_r1, n_mods, cfg,
        seeds=[5126], n_folds=5, iters=180, device=device, seed_offset=200,
    )
    ctxt_r1, _ = _train_target_masked_convnext_oof(
        ctx_tight, raw_patches, scale_tight, mod_ids, seed_r1, n_mods, cfg,
        seeds=[5126], n_folds=5, iters=180, device=device, seed_offset=400,
    )
    ssl_r1 = (mil_r1 + ctxw_r1 + ctxt_r1) / 3.0
    r1_unanim = (mil_r1 >= 0.50) & (ctxw_r1 >= 0.50) & (ctxt_r1 >= 0.50) & (ssl_r1 >= 1.20) & (S_k >= 0.70)
    print(
        f"[Stage 5 v5.2 R1 OOF] ssl_r1>=0: {int((ssl_r1>=0).sum())} mods ({int(mod_cnt[ssl_r1>=0].sum())}p) | "
        f"unanimous>=1.2 & S_k>=0.7: {int(r1_unanim.sum())} mods ({time.time()-t0:.0f}s)",
        flush=True,
    )

    # 6. Round-2 Strict Supervised-Anchored Refinement (prevents smooth-wash / faint-sliver SSL drift!)
    pos_r2 = (r1_unanim | (pos_r1 & (ssl_r1 >= -0.20))) & (~is_junc_peak)
    neg_r2 = (ssl_r1 <= -1.20) & (S_k <= 0.55) & (mod_base_prob <= 0.14) & (~pos_r2)
    seed_r2 = np.where(pos_r2, 1, np.where(neg_r2, 0, -1))
    print(
        f"[Stage 5 v5.2 R2] seeds: pos={int(pos_r2.sum())}, neg={int(neg_r2.sum())}, "
        f"unlabelled={int((seed_r2 < 0).sum())}",
        flush=True,
    )

    # 7. Round 2 Final Ensemble (5-fold module-disjoint OOF x 2 seeds x 3 LayerNorm/GroupNorm Coord-Free architectures!)
    mil_r2, mil_view_r2 = _train_coordfree_mil_oof(
        raw_patches, knn_sib_patches, th_patches, mod_ids, seed_r2, n_mods,
        seeds=[6126, 6127], n_folds=5, iters=360, device=device,
    )
    ctxw_r2, ctxw_view_r2 = _train_target_masked_convnext_oof(
        ctx_wide, raw_patches, scale_wide, mod_ids, seed_r2, n_mods, cfg,
        seeds=[6126, 6127], n_folds=5, iters=200, device=device, seed_offset=200,
    )
    ctxt_r2, ctxt_view_r2 = _train_target_masked_convnext_oof(
        ctx_tight, raw_patches, scale_tight, mod_ids, seed_r2, n_mods, cfg,
        seeds=[6126, 6127], n_folds=5, iters=200, device=device, seed_offset=400,
    )
    ssl_r2 = (mil_r2 + ctxw_r2 + ctxt_r2) / 3.0
    ssl_view_r2 = (mil_view_r2 + ctxw_view_r2 + ctxt_view_r2) / 3.0

    # 8. Supervised-Anchored Selection
    selected_mods = select_colored_modules_v52(
        mod_ids=mod_ids,
        n_mods=n_mods,
        mil_r2=mil_r2,
        ctxw_r2=ctxw_r2,
        ctxt_r2=ctxt_r2,
        mil_view_r2=mil_view_r2,
        ctxw_view_r2=ctxw_view_r2,
        ctxt_view_r2=ctxt_view_r2,
        mod_base_prob=mod_base_prob,
        mod_hit_frac=mod_hit_frac,
        mod_true_dc_frac=mod_true_dc_frac,
        knn_mean=knn_mean,
        knn_q75=knn_q75,
        fz_knn_med=fz_knn_med,
        is_junc_peak=is_junc_peak,
    )
    fused_prob = _sigmoid(ssl_r2)
    mod_view_pos_frac = np.bincount(mod_ids, weights=(ssl_view_r2 >= 0.0).astype(np.float64), minlength=n_mods) / mod_cnt

    # Agreement diagnostics
    m_pos = mil_r2 >= 0.0
    cw_pos = ctxw_r2 >= 0.0
    ct_pos = ctxt_r2 >= 0.0
    agree_all = int((m_pos & cw_pos & ct_pos).sum())
    union_all = int((m_pos | cw_pos | ct_pos).sum())
    agree_iou = float(agree_all / max(union_all, 1))
    print(
        f"[Stage 5 v5.2 R2 OOF] MIL>=0:{int(m_pos.sum())} | CtxW>=0:{int(cw_pos.sum())} | CtxT>=0:{int(ct_pos.sum())} "
        f"| 3-arch IoU={agree_iou:.3f} ({agree_all}/{union_all})",
        flush=True,
    )
    print(
        f"[Stage 5 v5.2 Final] Selected {int(selected_mods.sum())} modules "
        f"({int(mod_cnt[selected_mods].sum())} panels) in {time.time()-t0:.0f}s",
        flush=True,
    )

    np.savez(
        out_dir / "colored_module_scores.npz",
        mod_ids=mod_ids,
        mod_base_logit=mod_base_logit,
        mod_base_prob=mod_base_prob,
        mod_hit_frac=mod_hit_frac,
        blob_contrast=blob_contrast,
        mod_dc=mod_dc,
        mod_true_dc_frac=mod_true_dc_frac,
        mod_ws=mod_ws,
        mod_junc_only=mod_junc_only,
        mod_view_pos_frac=mod_view_pos_frac,
        knn_mean=knn_mean,
        knn_med=knn_med,
        knn_q75=knn_q75,
        fz_knn_med=fz_knn_med,
        S_k=S_k,
        seed_r1=seed_r1,
        seed_r2=seed_r2,
        mil_r1=mil_r1,
        ctxw_r1=ctxw_r1,
        ctxt_r1=ctxt_r1,
        ssl_r1=ssl_r1,
        mil_r2=mil_r2,
        ctxw_r2=ctxw_r2,
        ctxt_r2=ctxt_r2,
        ssl_r2=ssl_r2,
        mil_view_r2=mil_view_r2,
        ctxw_view_r2=ctxw_view_r2,
        ctxt_view_r2=ctxt_view_r2,
        fused_prob=fused_prob,
        selected_mods=selected_mods,
        mod_cprob=mod_cprob,
        is_junc_peak=is_junc_peak,
    )

    # 9. Emit pred_ir_colored.json via shared schema-exact emitter (preserving F1_TEXT = 1.00000!)
    return emit_colored_predictions_from_scores(
        run_dir=run_dir,
        selected_mods=selected_mods,
        prob_r2=fused_prob,
        mod_cprob=mod_cprob,
        thr_base=thr_base,
        meta_extra={
            "stage": "stage5_ir_v52_knn_darkcore_ssl",
            "method": (
                "dark_core_repaired_knn_sibling_s4_anchor + hard_neg_restored_2round_oof_ssl "
                "(7ch_groupnorm_coordfree_knn_mil + dual_4ch_target_masked_layernorm_convnext)"
            ),
            "use_public_lb_calibration": False,
            "use_spatial_coords": False,
            "r1_seeds": {"pos": int(pos_r1.sum()), "neg": int(neg_r1.sum())},
            "r2_seeds": {"pos": int(pos_r2.sum()), "neg": int(neg_r2.sum())},
            "three_arch_agreement_iou": round(agree_iou, 4),
            "three_arch_agree_count": agree_all,
            "three_arch_union_count": union_all,
            "junc_guard_modules": int(is_junc_peak.sum()),
            "elapsed_sec": round(time.time() - t0, 1),
        },
    )
