"""Leak-free fine-grained defect & hard-negative bank built from official train/label_by_myself.

Strict zero-leakage guarantees:
- Only reads annotations on official training images (data/9_16_train_set/train/{EO,IR}/label_by_myself).
- Every extracted template carries its source `group` (G01..G12) so cross-farm CV folds filter
  strictly to `template_group not in val_groups`.
- Never writes to or modifies anything inside data/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .palette import ir_to_temperature_gray
from .stage0_prep import EO_CATEGORIES, IR_CATEGORIES
from .utils import (
    min_area_quad,
    read_json,
    read_rgb_image,
    rectify_panel,
    resolve_label_by_myself_dir,
    resolve_path,
    to_shapely_poly,
)

EO_CAT_TO_ID = {c: i for i, c in enumerate(EO_CATEGORIES)}
IR_CAT_TO_ID = {c: i for i, c in enumerate(IR_CATEGORIES)}


def _poly_points_from_shape(shape: Dict[str, Any]) -> np.ndarray:
    pts = np.asarray(shape.get("points", []), dtype=np.float32)
    if len(pts) == 2:
        x0, y0 = float(min(pts[0, 0], pts[1, 0])), float(min(pts[0, 1], pts[1, 1]))
        x1, y1 = float(max(pts[0, 0], pts[1, 0])), float(max(pts[0, 1], pts[1, 1]))
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return pts


def _panel_pad_homography(points: Sequence[Sequence[float]], size: int = 320) -> Tuple[np.ndarray, int, int, int, int]:
    """Return exact 3x3 homography mapping original image coords -> pad_resize_panel(size, size) canvas."""
    pts = np.asarray(points, dtype=np.float32)
    rect = cv2.minAreaRect(pts)
    _, (w, h), _ = rect
    long_side = max(w, h, 4.0)
    short_side = max(min(w, h), 4.0)
    scale = size / long_side
    th = max(8, min(size, int(round(long_side * scale))))
    tw = max(8, min(size, int(round(short_side * scale))))

    q = min_area_quad(points).astype(np.float32)
    e = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    w_len = float((e[0] + e[2]) * 0.5)
    h_len = float((e[1] + e[3]) * 0.5)
    if w_len > h_len:
        q = np.roll(q, -1, axis=0)

    y0 = (size - th) // 2
    x0 = (size - tw) // 2
    dst = np.float32([
        [x0, y0],
        [x0 + tw - 1.0, y0],
        [x0 + tw - 1.0, y0 + th - 1.0],
        [x0, y0 + th - 1.0],
    ])
    M = cv2.getPerspectiveTransform(q, dst)
    return M, y0, x0, th, tw


def _rasterize_shapes_to_grid(
    shapes_pts: Sequence[np.ndarray],
    M: np.ndarray,
    canvas_size: int = 320,
    grid_size: int = 10,
) -> np.ndarray:
    """Project original-image polygons into pad_resize_panel canvas and pool to (grid_size, grid_size) mask."""
    mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    for pts in shapes_pts:
        if len(pts) < 3:
            continue
        p_in = pts.reshape(-1, 1, 2).astype(np.float32)
        p_out = cv2.perspectiveTransform(p_in, M).reshape(-1, 2)
        cv2.fillPoly(mask, [np.round(p_out).astype(np.int32)], 255)
    small = cv2.resize(mask, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    return (small > 12).astype(np.uint8)


def _feathered_ellipse_or_rect(h: int, w: int, margin: float = 0.18) -> np.ndarray:
    """Smooth [0, 1] blending weight mask fading cleanly to 0 at patch edges."""
    yy = np.linspace(-1.0, 1.0, max(h, 1), dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, max(w, 1), dtype=np.float32)[None, :]
    dy = np.clip((1.0 - np.abs(yy)) / max(margin, 1e-3), 0.0, 1.0)
    dx = np.clip((1.0 - np.abs(xx)) / max(margin, 1e-3), 0.0, 1.0)
    return (dy * dx).astype(np.float32)


def _find_panel_bbox(img: np.ndarray) -> Tuple[int, int, int, int]:
    """Return (y0, y1, x0, x1) of the non-black rectified panel region inside a padded 320x320 crop."""
    fg = (img.max(axis=-1) > 4) if img.ndim == 3 else (img > 4)
    ys, xs = np.where(fg)
    if len(ys) < 16:
        return 16, img.shape[0] - 16, 64, img.shape[1] - 64
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


# ---------------------------------------------------------------------------
# EO Defect Bank
# ---------------------------------------------------------------------------
def build_eo_defect_bank(
    manifest: Dict[str, Any],
    items: Sequence[Tuple[str, int, str]],
    labels: np.ndarray,
    train_root: Path,
    cache_path: Path,
    patch_size: int = 48,
    grid_size: int = 10,
) -> Dict[str, Any]:
    """Extract EO crack-cell templates, neglected_crack ignore flags, and 10x10 spatial defect masks."""
    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    d_my = resolve_label_by_myself_dir(train_root, "EO")
    n_items = len(items)
    neglected_mask = np.zeros(n_items, dtype=bool)
    spatial_masks = np.zeros((n_items, grid_size, grid_size), dtype=np.uint8)
    has_spatial = (labels == 0).copy()  # Normal panels have known all-zero spatial mask

    if not d_my.is_dir():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            patches=np.zeros((0, patch_size, patch_size, 3), dtype=np.uint8),
            panel_means=np.zeros((0, 3), dtype=np.float32),
            panel_stds=np.zeros((0, 3), dtype=np.float32),
            tpl_groups=np.array([], dtype="<U8"),
            tpl_kinds=np.array([], dtype="<U16"),
            tpl_cats=np.zeros(0, dtype=np.int64),
            neglected_mask=neglected_mask,
            spatial_masks=spatial_masks,
            has_spatial=has_spatial,
        )
        return {k: v for k, v in np.load(cache_path).items()}

    # Index official EO records by image stem and map (image_id, obj_idx) -> item position
    rec_by_id = {Path(r["image_id"]).stem: r for r in manifest["train"]["EO"]}
    pos_lookup = {(img_id, int(obj_idx)): pos for pos, (img_id, obj_idx, _) in enumerate(items)}

    patches_list, means_list, stds_list = [], [], []
    groups_list, kinds_list, cats_list = [], [], []

    group_default_cat = {
        "G01": EO_CAT_TO_ID["crack_surface"],
        "G04": EO_CAT_TO_ID["crack_conductive"],
        "G07": EO_CAT_TO_ID["crack_impact"],
    }

    for jf in sorted(d_my.glob("*.json")):
        rec = rec_by_id.get(jf.stem)
        if rec is None:
            continue
        grp = rec["group"]
        my_j = json.loads(jf.read_text(encoding="utf-8"))
        shapes = my_j.get("shapes", [])
        if not shapes:
            continue
        rgb = read_rgb_image(resolve_path(rec["rel_image_path"]))

        # Precompute official GT panel shapely polygons for this frame
        gt_polys = [(o, to_shapely_poly(o["points"])) for o in rec["objects"]]
        panel_crack_pts: Dict[int, List[np.ndarray]] = {}

        # Estimate reference normal panel color stats on this frame
        norm_pixels = []
        for s in shapes:
            if s.get("label") == "normal_cell":
                pts = _poly_points_from_shape(s)
                if len(pts) >= 3:
                    p_crop, _ = rectify_panel(rgb, pts, 24, 24)
                    norm_pixels.append(p_crop.reshape(-1, 3))
        if norm_pixels:
            all_np = np.concatenate(norm_pixels, axis=0).astype(np.float32)
            frame_mean = all_np.mean(axis=0)
            frame_std = np.maximum(all_np.std(axis=0), 8.0)
        else:
            frame_mean = np.array([110.0, 115.0, 125.0], dtype=np.float32)
            frame_std = np.array([25.0, 25.0, 25.0], dtype=np.float32)

        for s in shapes:
            lbl = str(s.get("label", ""))
            pts = _poly_points_from_shape(s)
            sp = to_shapely_poly(pts)
            if sp is None or sp.area <= 1.0:
                continue

            # Find parent official GT panel
            best_o, best_cov = None, 0.0
            for o, gp in gt_polys:
                if gp is None or gp.area <= 0:
                    continue
                cov = sp.intersection(gp).area / sp.area
                if cov > best_cov:
                    best_cov = cov
                    best_o = o

            if lbl == "neglected_crack":
                if best_o is not None and best_cov > 0.35:
                    pos = pos_lookup.get((rec["image_id"], int(best_o["object_index"])))
                    if pos is not None and labels[pos] == 0:
                        neglected_mask[pos] = True
                        has_spatial[pos] = False
                continue

            if lbl.startswith("crack_"):
                # Extract rectified crack cell/dot template
                crop, _ = rectify_panel(rgb, pts, patch_size, patch_size)
                # Use parent panel's mean/std if available, else frame normal-cell mean/std
                p_mean, p_std = frame_mean, frame_std
                if best_o is not None and best_cov > 0.35:
                    pos = pos_lookup.get((rec["image_id"], int(best_o["object_index"])))
                    if pos is not None:
                        panel_crack_pts.setdefault(pos, []).append(pts)
                    cat_str = best_o.get("reason_category")
                    cat_id = EO_CAT_TO_ID.get(cat_str, group_default_cat.get(grp, 0))
                else:
                    cat_id = group_default_cat.get(grp, 0)
                patches_list.append(crop)
                means_list.append(p_mean.astype(np.float32))
                stds_list.append(p_std.astype(np.float32))
                groups_list.append(grp)
                kinds_list.append("dot" if "dot" in lbl else "cell")
                cats_list.append(cat_id)

        # Rasterize 10x10 defect masks for every GT crack panel in this frame that has crack shapes
        for pos, pts_list in panel_crack_pts.items():
            if labels[pos] == 1:
                obj_idx = items[pos][1]
                o_match = next((o for o in rec["objects"] if int(o["object_index"]) == int(obj_idx)), None)
                if o_match is not None:
                    M, _, _, _, _ = _panel_pad_homography(o_match["points"], size=320)
                    spatial_masks[pos] = _rasterize_shapes_to_grid(pts_list, M, canvas_size=320, grid_size=grid_size)
                    if spatial_masks[pos].sum() > 0:
                        has_spatial[pos] = True

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        patches=np.stack(patches_list, axis=0) if patches_list else np.zeros((0, patch_size, patch_size, 3), dtype=np.uint8),
        panel_means=np.stack(means_list, axis=0) if means_list else np.zeros((0, 3), dtype=np.float32),
        panel_stds=np.stack(stds_list, axis=0) if stds_list else np.zeros((0, 3), dtype=np.float32),
        tpl_groups=np.array(groups_list, dtype="<U8"),
        tpl_kinds=np.array(kinds_list, dtype="<U16"),
        tpl_cats=np.array(cats_list, dtype=np.int64),
        neglected_mask=neglected_mask,
        spatial_masks=spatial_masks,
        has_spatial=has_spatial,
    )
    d = np.load(cache_path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def synthesize_eo_crack(
    norm_img: np.ndarray,
    patches: np.ndarray,
    panel_means: np.ndarray,
    panel_stds: np.ndarray,
    tpl_kinds: np.ndarray,
    tpl_cats: np.ndarray,
    allowed_indices: np.ndarray,
    rng: np.random.Generator,
    grid_size: int = 10,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Synthesize a photorealistic cross-farm EO crack onto a normal panel using Reinhard color matching.

    Returns (aug_img_u8 [320,320,3], mask_grid_f32 [grid_size,grid_size], synth_cat_id).
    """
    H, W = norm_img.shape[:2]
    out = norm_img.astype(np.float32).copy()
    mask_full = np.zeros((H, W), dtype=np.float32)
    if len(allowed_indices) == 0:
        return norm_img.copy(), np.zeros((grid_size, grid_size), dtype=np.float32), -1

    y0, y1, x0, x1 = _find_panel_bbox(norm_img)
    ph, pw = max(y1 - y0, 16), max(x1 - x0, 16)
    interior = out[y0 + 2 : max(y0 + 3, y1 - 2), x0 + 2 : max(x0 + 3, x1 - 2)]
    fg_pix = interior[interior.max(axis=-1) > 8]
    if len(fg_pix) < 32:
        return norm_img.copy(), np.zeros((grid_size, grid_size), dtype=np.float32), -1
    tgt_mean = fg_pix.mean(axis=0)
    tgt_std = np.maximum(fg_pix.std(axis=0), 8.0)

    cell_pool = allowed_indices[tpl_kinds[allowed_indices] == "cell"]
    dot_pool = allowed_indices[tpl_kinds[allowed_indices] == "dot"]
    if len(cell_pool) == 0:
        cell_pool = allowed_indices

    mode_r = rng.random()
    if mode_r < 0.15 and len(dot_pool) > 0:
        mode = "dot"
    elif mode_r < 0.50:
        mode = "shatter"
    else:
        mode = "cluster"

    def _color_match_patch(ti: int, th: int, tw: int) -> np.ndarray:
        p = patches[ti].astype(np.float32)
        if rng.random() < 0.5:
            p = p[:, ::-1]
        if rng.random() < 0.5:
            p = p[::-1, :]
        if rng.random() < 0.5:
            p = np.rot90(p, int(rng.integers(0, 4)))
        # Reinhard color transfer preserving crack luminance contrast relative to its original panel
        src_m = panel_means[ti]
        src_s = np.maximum(panel_stds[ti], 8.0)
        gain = float(rng.uniform(0.85, 1.20))
        matched = (p - src_m) * (tgt_std / src_s) * gain + tgt_mean
        matched = np.clip(matched, 0.0, 255.0)
        return cv2.resize(matched, (tw, th), interpolation=cv2.INTER_AREA)

    chosen_cat = -1
    if mode == "dot":
        ti = int(rng.choice(dot_pool))
        chosen_cat = int(tpl_cats[ti])
        dh = max(8, int(round(ph * float(rng.uniform(0.05, 0.12)))))
        dw = max(8, int(round(pw * float(rng.uniform(0.08, 0.18)))))
        cy = int(rng.integers(y0 + dh // 2, max(y0 + dh // 2 + 1, y1 - dh // 2)))
        cx = int(rng.integers(x0 + dw // 2, max(x0 + dw // 2 + 1, x1 - dw // 2)))
        sy0, sx0 = max(y0, cy - dh // 2), max(x0, cx - dw // 2)
        sy1, sx1 = min(y1, sy0 + dh), min(x1, sx0 + dw)
        patch = _color_match_patch(ti, sy1 - sy0, sx1 - sx0)
        w_m = _feathered_ellipse_or_rect(sy1 - sy0, sx1 - sx0, margin=0.35)[..., None] * float(rng.uniform(0.80, 1.0))
        out[sy0:sy1, sx0:sx1] = out[sy0:sy1, sx0:sx1] * (1.0 - w_m) + patch * w_m
        mask_full[sy0:sy1, sx0:sx1] = np.maximum(mask_full[sy0:sy1, sx0:sx1], w_m[..., 0])
    elif mode == "cluster":
        n_rows = int(rng.choice([8, 10, 12]))
        n_cols = int(rng.choice([5, 6]))
        ch = max(10, ph // n_rows)
        cw = max(10, pw // n_cols)
        n_cells = int(rng.integers(1, 7))
        r0 = int(rng.integers(0, max(1, n_rows - 1)))
        c0 = int(rng.integers(0, max(1, n_cols - 1)))
        ti_base = int(rng.choice(cell_pool))
        chosen_cat = int(tpl_cats[ti_base])
        same_cat = cell_pool[tpl_cats[cell_pool] == chosen_cat]
        sub_pool = same_cat if len(same_cat) > 0 else cell_pool
        coords = [(r0, c0)]
        for _ in range(n_cells - 1):
            br, bc = coords[int(rng.integers(0, len(coords)))]
            nr = int(np.clip(br + int(rng.choice([-1, 0, 1])), 0, n_rows - 1))
            nc = int(np.clip(bc + int(rng.choice([-1, 0, 1])), 0, n_cols - 1))
            coords.append((nr, nc))
        for rr, cc in set(coords):
            ti = int(rng.choice(sub_pool))
            sy0 = y0 + int(round(rr * ph / n_rows))
            sy1 = min(y1, y0 + int(round((rr + 1) * ph / n_rows)))
            sx0 = x0 + int(round(cc * pw / n_cols))
            sx1 = min(x1, x0 + int(round((cc + 1) * pw / n_cols)))
            if sy1 - sy0 < 4 or sx1 - sx0 < 4:
                continue
            patch = _color_match_patch(ti, sy1 - sy0, sx1 - sx0)
            alpha = float(rng.uniform(0.70, 0.96))
            w_m = _feathered_ellipse_or_rect(sy1 - sy0, sx1 - sx0, margin=0.20)[..., None] * alpha
            out[sy0:sy1, sx0:sx1] = out[sy0:sy1, sx0:sx1] * (1.0 - w_m) + patch * w_m
            mask_full[sy0:sy1, sx0:sx1] = np.maximum(mask_full[sy0:sy1, sx0:sx1], w_m[..., 0])
    else:
        # Shattered multi-cell / surface-crack synthesis covering 35%..95% of panel
        n_rows = int(rng.choice([8, 10, 12]))
        n_cols = int(rng.choice([5, 6]))
        ti_base = int(rng.choice(cell_pool))
        chosen_cat = int(tpl_cats[ti_base])
        same_cat = cell_pool[tpl_cats[cell_pool] == chosen_cat]
        sub_pool = same_cat if len(same_cat) > 0 else cell_pool
        cov_frac = float(rng.uniform(0.35, 0.95))
        alpha = float(rng.uniform(0.65, 0.92))
        for rr in range(n_rows):
            for cc in range(n_cols):
                if rng.random() > cov_frac:
                    continue
                ti = int(rng.choice(sub_pool))
                sy0 = y0 + int(round(rr * ph / n_rows))
                sy1 = min(y1, y0 + int(round((rr + 1) * ph / n_rows)))
                sx0 = x0 + int(round(cc * pw / n_cols))
                sx1 = min(x1, x0 + int(round((cc + 1) * pw / n_cols)))
                if sy1 - sy0 < 4 or sx1 - sx0 < 4:
                    continue
                patch = _color_match_patch(ti, sy1 - sy0, sx1 - sx0)
                w_m = _feathered_ellipse_or_rect(sy1 - sy0, sx1 - sx0, margin=0.16)[..., None] * alpha
                out[sy0:sy1, sx0:sx1] = out[sy0:sy1, sx0:sx1] * (1.0 - w_m) + patch * w_m
                mask_full[sy0:sy1, sx0:sx1] = np.maximum(mask_full[sy0:sy1, sx0:sx1], w_m[..., 0])

    # Keep black border strictly black (match pad_resize_panel geometry)
    bg_zero = norm_img.max(axis=-1) <= 2
    out[bg_zero] = 0.0
    mask_full[bg_zero] = 0.0
    grid_mask = cv2.resize(mask_full, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    grid_mask = (grid_mask > 0.08).astype(np.float32)
    return np.clip(out, 0.0, 255.0).astype(np.uint8), grid_mask, chosen_cat


# ---------------------------------------------------------------------------
# IR Defect & Hard-Negative (benign_hot) Bank
# ---------------------------------------------------------------------------
# Same-source G04 benign_hot frames whose isolated self-contrast (50.0) overlaps true hotspots (58.8):
# kept as real hard negatives (where sibling-panel residual separates them: 39.6 vs 63.3) but
# excluded from random synthetic negative pasting so true-hotspot recall is never suppressed.
IR_NO_SYNTH_BENIGN_STEMS = frozenset({"train_1018", "train_0983", "train_0905", "train_0799"})


def build_ir_defect_bank(
    manifest: Dict[str, Any],
    items: Sequence[Tuple[str, int, str]],
    labels: np.ndarray,
    lut: np.ndarray,
    train_root: Path,
    cache_path: Path,
    tpl_size: int = 32,
    grid_size: int = 10,
) -> Dict[str, Any]:
    """Extract IR excess-temperature templates (hotspot_point, hotspot_region, benign_hot),
    neglected_hotpot ignore mask, and 10x10 spatial defect masks."""
    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=False)
        if "neglected_hot_mask" in d.files and "same_source_benign" in d.files:
            return {k: d[k] for k in d.files}

    d_my = resolve_label_by_myself_dir(train_root, "IR")
    n_items = len(items)
    benign_hard_neg = np.zeros(n_items, dtype=bool)
    same_source_benign = np.zeros(n_items, dtype=bool)
    neglected_hot_mask = np.zeros(n_items, dtype=bool)
    spatial_masks = np.zeros((n_items, grid_size, grid_size), dtype=np.uint8)
    has_spatial = (labels == 0).copy()

    if not d_my.is_dir():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            delta_t=np.zeros((0, tpl_size, tpl_size), dtype=np.float32),
            rel_box=np.zeros((0, 4), dtype=np.float32),
            tpl_groups=np.array([], dtype="<U8"),
            tpl_kinds=np.array([], dtype="<U16"),
            tpl_cats=np.zeros(0, dtype=np.int64),
            benign_hard_neg=benign_hard_neg,
            same_source_benign=same_source_benign,
            neglected_hot_mask=neglected_hot_mask,
            spatial_masks=spatial_masks,
            has_spatial=has_spatial,
        )
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    rec_by_id = {Path(r["image_id"]).stem: r for r in manifest["train"]["IR"]}
    pos_lookup = {(img_id, int(obj_idx)): pos for pos, (img_id, obj_idx, _) in enumerate(items)}

    dt_list, rel_list, groups_list, kinds_list, cats_list = [], [], [], [], []

    for jf in sorted(d_my.glob("*.json")):
        rec = rec_by_id.get(jf.stem)
        if rec is None:
            continue
        grp = rec["group"]
        is_same_src_ben = jf.stem in IR_NO_SYNTH_BENIGN_STEMS
        my_j = json.loads(jf.read_text(encoding="utf-8"))
        shapes = my_j.get("shapes", [])
        if not shapes:
            continue
        rgb = read_rgb_image(resolve_path(rec["rel_image_path"]))
        g_frame, _ = ir_to_temperature_gray(rgb, lut)
        gt_polys = [(o, to_shapely_poly(o["points"])) for o in rec["objects"]]
        panel_hot_pts: Dict[int, List[np.ndarray]] = {}

        for s in shapes:
            lbl = str(s.get("label", ""))
            if lbl not in ("hotspot_point", "hotspot_region", "benign_hot", "neglected_hotpot", "neglected_hotspot"):
                continue
            pts = _poly_points_from_shape(s)
            sp = to_shapely_poly(pts)
            if sp is None or sp.area <= 1.0:
                continue

            best_o, best_cov = None, 0.0
            for o, gp in gt_polys:
                if gp is None or gp.area <= 0:
                    continue
                cov = sp.intersection(gp).area / sp.area
                if cov > best_cov:
                    best_cov = cov
                    best_o = o
            if best_o is None or best_cov < 0.30:
                continue

            pos = pos_lookup.get((rec["image_id"], int(best_o["object_index"])))
            if lbl in ("neglected_hotpot", "neglected_hotspot"):
                if pos is not None and labels[pos] == 0:
                    neglected_hot_mask[pos] = True
                    has_spatial[pos] = False
                continue

            M, y0, x0, th, tw = _panel_pad_homography(best_o["points"], size=320)
            p_warp = cv2.warpPerspective(g_frame, M, (320, 320), flags=cv2.INTER_LINEAR, borderValue=0)

            p_out = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), M).reshape(-1, 2)
            dx0 = max(x0, int(np.floor(p_out[:, 0].min())))
            dx1 = min(x0 + tw, int(np.ceil(p_out[:, 0].max())))
            dy0 = max(y0, int(np.floor(p_out[:, 1].min())))
            dy1 = min(y0 + th, int(np.ceil(p_out[:, 1].max())))
            if dx1 - dx0 < 3 or dy1 - dy0 < 3:
                continue

            def_mask = np.zeros((320, 320), dtype=np.uint8)
            cv2.fillPoly(def_mask, [np.round(p_out).astype(np.int32)], 1)
            bg_mask = (p_warp > 6) & (def_mask == 0)
            bg_val = float(np.median(p_warp[bg_mask])) if bg_mask.sum() > 20 else float(np.median(p_warp[p_warp > 6])) if (p_warp > 6).any() else 60.0

            sub = np.maximum(p_warp[dy0:dy1, dx0:dx1].astype(np.float32) - bg_val, 0.0)
            sub_m = def_mask[dy0:dy1, dx0:dx1].astype(np.float32)
            if sub_m.sum() > 0:
                sub = sub * cv2.GaussianBlur(sub_m, (0, 0), 1.2)
            if float(sub.max()) < 4.0:
                continue
            dt_32 = cv2.resize(sub, (tpl_size, tpl_size), interpolation=cv2.INTER_AREA)

            rel_cy = ((0.5 * (dy0 + dy1)) - y0) / max(float(th), 1.0)
            rel_cx = ((0.5 * (dx0 + dx1)) - x0) / max(float(tw), 1.0)
            rel_h = (dy1 - dy0) / max(float(th), 1.0)
            rel_w = (dx1 - dx0) / max(float(tw), 1.0)

            cat_id = -1
            if lbl == "benign_hot":
                if pos is not None and labels[pos] == 0:
                    if is_same_src_ben:
                        same_source_benign[pos] = True
                    else:
                        benign_hard_neg[pos] = True
                if is_same_src_ben:
                    # Do NOT add high-amplitude same-source G04 benign_hot to random synthetic pasting bank!
                    continue
            else:
                cat_str = best_o.get("reason_category")
                cat_id = IR_CAT_TO_ID.get(cat_str, 0)
                if pos is not None and labels[pos] == 1:
                    panel_hot_pts.setdefault(pos, []).append(pts)

            dt_list.append(dt_32.astype(np.float32))
            rel_list.append(np.array([rel_cy, rel_cx, rel_h, rel_w], dtype=np.float32))
            groups_list.append(grp)
            kinds_list.append(lbl)
            cats_list.append(cat_id)

        for pos, pts_list in panel_hot_pts.items():
            if labels[pos] == 1:
                obj_idx = items[pos][1]
                o_match = next((o for o in rec["objects"] if int(o["object_index"]) == int(obj_idx)), None)
                if o_match is not None:
                    M, _, _, _, _ = _panel_pad_homography(o_match["points"], size=320)
                    spatial_masks[pos] = _rasterize_shapes_to_grid(pts_list, M, canvas_size=320, grid_size=grid_size)
                    if spatial_masks[pos].sum() > 0:
                        has_spatial[pos] = True

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        delta_t=np.stack(dt_list, axis=0) if dt_list else np.zeros((0, tpl_size, tpl_size), dtype=np.float32),
        rel_box=np.stack(rel_list, axis=0) if rel_list else np.zeros((0, 4), dtype=np.float32),
        tpl_groups=np.array(groups_list, dtype="<U8"),
        tpl_kinds=np.array(kinds_list, dtype="<U16"),
        tpl_cats=np.array(cats_list, dtype=np.int64),
        benign_hard_neg=benign_hard_neg,
        same_source_benign=same_source_benign,
        neglected_hot_mask=neglected_hot_mask,
        spatial_masks=spatial_masks,
        has_spatial=has_spatial,
    )
    d = np.load(cache_path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def synthesize_ir_thermal(
    gray_panel: np.ndarray,
    delta_t_bank: np.ndarray,
    rel_box_bank: np.ndarray,
    tpl_kinds: np.ndarray,
    tpl_cats: np.ndarray,
    allowed_indices: np.ndarray,
    mode: str,
    rng: np.random.Generator,
    grid_size: int = 10,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Additively synthesize a true IR hotspot (point/region/bypass-strip) or benign_hot hard negative.

    mode in {'hotspot', 'benign_hot'}.
    Returns (new_gray_u8 [320,320], mask_grid_f32 [grid_size,grid_size], cat_id).
    """
    H, W = gray_panel.shape[:2]
    out = gray_panel.astype(np.float32).copy()
    mask_full = np.zeros((H, W), dtype=np.float32)
    y0, y1, x0, x1 = _find_panel_bbox(gray_panel)
    ph, pw = max(y1 - y0, 16), max(x1 - x0, 16)
    bg_zero = gray_panel <= 2

    if mode == "benign_hot":
        ben_pool = allowed_indices[tpl_kinds[allowed_indices] == "benign_hot"]
        if len(ben_pool) == 0:
            return gray_panel.copy(), np.zeros((grid_size, grid_size), dtype=np.float32), -1
        ti = int(rng.choice(ben_pool))
        dt = delta_t_bank[ti].copy()
        rcy, rcx, rh, rw = rel_box_bank[ti]
        # Keep benign warm spots realistic (often near edge/junction zone, moderate amplitude)
        if rng.random() < 0.5:
            rcy = 1.0 - rcy
        if rng.random() < 0.5:
            rcx = 1.0 - rcx
        rcy = float(np.clip(rcy + rng.normal(0.0, 0.05), 0.06, 0.94))
        rcx = float(np.clip(rcx + rng.normal(0.0, 0.08), 0.12, 0.88))
        sh = max(6, int(round(ph * float(np.clip(rh * rng.uniform(0.8, 1.25), 0.04, 0.25)))))
        sw = max(6, int(round(pw * float(np.clip(rw * rng.uniform(0.8, 1.25), 0.06, 0.35)))))
        cy = y0 + int(round(rcy * ph))
        cx = x0 + int(round(rcx * pw))
        sy0, sx0 = max(y0, cy - sh // 2), max(x0, cx - sw // 2)
        sy1, sx1 = min(y1, sy0 + sh), min(x1, sx0 + sw)
        if sy1 - sy0 >= 4 and sx1 - sx0 >= 4:
            dt_r = cv2.resize(dt, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_LINEAR)
            dt_r = dt_r * _feathered_ellipse_or_rect(sy1 - sy0, sx1 - sx0, margin=0.30) * float(rng.uniform(0.70, 1.15))
            out[sy0:sy1, sx0:sx1] += dt_r
        out[bg_zero] = 0.0
        return np.clip(out, 0.0, 255.0).astype(np.uint8), np.zeros((grid_size, grid_size), dtype=np.float32), -1

    # Positive hotspot synthesis: 20% physics bypass-diode 1/3 strip, 80% real label_by_myself delta-T templates
    hot_pool = allowed_indices[(tpl_kinds[allowed_indices] == "hotspot_point") | (tpl_kinds[allowed_indices] == "hotspot_region")]
    if rng.random() < 0.22 or len(hot_pool) == 0:
        # Physics-grounded bypass-diode 1/3 longitudinal strip warm elevation
        amp = float(rng.uniform(22.0, 58.0))
        if rng.random() < 0.75:
            # Longitudinal strip along long axis (1/3 of panel width)
            s_w = max(8, int(round(pw / 3.0)))
            side = int(rng.choice([0, 1, 2]))
            sx0 = x0 + int(round(side * pw / 3.0))
            sx1 = min(x1, sx0 + s_w)
            sy0, sy1 = y0 + 2, y1 - 2
        else:
            s_h = max(8, int(round(ph / 3.0)))
            side = int(rng.choice([0, 1, 2]))
            sy0 = y0 + int(round(side * ph / 3.0))
            sy1 = min(y1, sy0 + s_h)
            sx0, sx1 = x0 + 2, x1 - 2
        if sy1 - sy0 >= 4 and sx1 - sx0 >= 4:
            w_m = _feathered_ellipse_or_rect(sy1 - sy0, sx1 - sx0, margin=0.12)
            noise = rng.normal(1.0, 0.08, size=(sy1 - sy0, sx1 - sx0)).astype(np.float32)
            out[sy0:sy1, sx0:sx1] += amp * w_m * np.clip(noise, 0.75, 1.25)
            mask_full[sy0:sy1, sx0:sx1] = np.maximum(mask_full[sy0:sy1, sx0:sx1], w_m)
        cat_id = IR_CAT_TO_ID["hotspot_bypass"]
    else:
        n_spots = 1 if rng.random() < 0.75 else 2
        cat_id = 0
        for _ in range(n_spots):
            ti = int(rng.choice(hot_pool))
            cat_id = int(tpl_cats[ti])
            dt = delta_t_bank[ti].copy()
            if rng.random() < 0.5:
                dt = dt[:, ::-1]
            if rng.random() < 0.5:
                dt = dt[::-1, :]
            _, _, rh, rw = rel_box_bank[ti]
            scale_s = float(rng.uniform(0.75, 1.35))
            sh = max(8, int(round(ph * float(np.clip(rh * scale_s, 0.06, 0.55)))))
            sw = max(8, int(round(pw * float(np.clip(rw * scale_s, 0.08, 0.70)))))
            cy = int(rng.integers(y0 + sh // 2, max(y0 + sh // 2 + 1, y1 - sh // 2)))
            cx = int(rng.integers(x0 + sw // 2, max(x0 + sw // 2 + 1, x1 - sw // 2)))
            sy0, sx0 = max(y0, cy - sh // 2), max(x0, cx - sw // 2)
            sy1, sx1 = min(y1, sy0 + sh), min(x1, sx0 + sw)
            if sy1 - sy0 < 4 or sx1 - sx0 < 4:
                continue
            dt_r = cv2.resize(dt, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_LINEAR)
            w_m = _feathered_ellipse_or_rect(sy1 - sy0, sx1 - sx0, margin=0.25)
            gain = float(rng.uniform(0.70, 1.40))
            out[sy0:sy1, sx0:sx1] += dt_r * w_m * gain
            mask_full[sy0:sy1, sx0:sx1] = np.maximum(mask_full[sy0:sy1, sx0:sx1], (dt_r > (dt_r.max() * 0.25)).astype(np.float32) * w_m)

    out[bg_zero] = 0.0
    mask_full[bg_zero] = 0.0
    grid_mask = cv2.resize(mask_full, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    grid_mask = (grid_mask > 0.08).astype(np.float32)
    return np.clip(out, 0.0, 255.0).astype(np.uint8), grid_mask, cat_id


# ---------------------------------------------------------------------------
# EO Hard-Negative Bank (normal_cell + background glare/reflection paste symmetry)
# ---------------------------------------------------------------------------
def build_eo_hardneg_bank(
    manifest: Dict[str, Any],
    train_root: Path,
    cache_path: Path,
    patch_size: int = 48,
) -> Dict[str, Any]:
    """Extract normal_cell (809) & background glare/reflection (200) patches for symmetric hard-negative pasting."""
    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    d_my = resolve_label_by_myself_dir(train_root, "EO")
    rec_by_id = {Path(r["image_id"]).stem: r for r in manifest["train"]["EO"]}
    patches_list, means_list, stds_list, groups_list, kinds_list = [], [], [], [], []

    if d_my.is_dir():
        for jf in sorted(d_my.glob("*.json")):
            rec = rec_by_id.get(jf.stem)
            if rec is None:
                continue
            grp = rec["group"]
            my_j = json.loads(jf.read_text(encoding="utf-8"))
            shapes = my_j.get("shapes", [])
            if not shapes:
                continue
            rgb = read_rgb_image(resolve_path(rec["rel_image_path"]))

            norm_pixels = []
            for s in shapes:
                if s.get("label") == "normal_cell":
                    pts = _poly_points_from_shape(s)
                    if len(pts) >= 3:
                        p_crop, _ = rectify_panel(rgb, pts, 24, 24)
                        norm_pixels.append(p_crop.reshape(-1, 3))
            if norm_pixels:
                all_np = np.concatenate(norm_pixels, axis=0).astype(np.float32)
                f_mean = all_np.mean(axis=0)
                f_std = np.maximum(all_np.std(axis=0), 8.0)
            else:
                f_mean = np.array([110.0, 115.0, 125.0], dtype=np.float32)
                f_std = np.array([25.0, 25.0, 25.0], dtype=np.float32)

            for s in shapes:
                lbl = str(s.get("label", ""))
                if lbl not in ("normal_cell", "background"):
                    continue
                pts = _poly_points_from_shape(s)
                if len(pts) < 3:
                    continue
                crop, _ = rectify_panel(rgb, pts, patch_size, patch_size)
                patches_list.append(crop)
                means_list.append(f_mean.astype(np.float32))
                stds_list.append(f_std.astype(np.float32))
                groups_list.append(grp)
                kinds_list.append(lbl)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        patches=np.stack(patches_list, axis=0) if patches_list else np.zeros((0, patch_size, patch_size, 3), dtype=np.uint8),
        panel_means=np.stack(means_list, axis=0) if means_list else np.zeros((0, 3), dtype=np.float32),
        panel_stds=np.stack(stds_list, axis=0) if stds_list else np.zeros((0, 3), dtype=np.float32),
        tpl_groups=np.array(groups_list, dtype="<U8"),
        tpl_kinds=np.array(kinds_list, dtype="<U16"),
    )
    d = np.load(cache_path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def synthesize_eo_hardneg(
    norm_img: np.ndarray,
    hn_patches: np.ndarray,
    hn_means: np.ndarray,
    hn_stds: np.ndarray,
    hn_kinds: np.ndarray,
    allowed_indices: np.ndarray,
    rng: np.random.Generator,
    grid_size: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize symmetric hard-negative EO panel (pasted normal_cell, background glare, or smooth glare blob).

    Eliminates paste-seam and glare/reflection shortcuts so the classifier fires ONLY on true crack texture!
    Returns (aug_img_u8 [320,320,3], zeros [grid_size,grid_size]).
    """
    out = norm_img.astype(np.float32).copy()
    y0, y1, x0, x1 = _find_panel_bbox(norm_img)
    ph, pw = max(y1 - y0, 16), max(x1 - x0, 16)
    bg_zero = norm_img.max(axis=-1) <= 2

    interior = out[y0 + 2 : max(y0 + 3, y1 - 2), x0 + 2 : max(x0 + 3, x1 - 2)]
    fg_pix = interior[interior.max(axis=-1) > 8]
    if len(fg_pix) < 32:
        return norm_img.copy(), np.zeros((grid_size, grid_size), dtype=np.float32)
    tgt_mean = fg_pix.mean(axis=0)
    tgt_std = np.maximum(fg_pix.std(axis=0), 8.0)

    nc_pool = allowed_indices[hn_kinds[allowed_indices] == "normal_cell"] if len(allowed_indices) else np.empty(0, dtype=np.int64)
    bg_pool = allowed_indices[hn_kinds[allowed_indices] == "background"] if len(allowed_indices) else np.empty(0, dtype=np.int64)

    r = rng.random()
    if r < 0.45 and len(nc_pool) > 0:
        # Exact same cell-cluster pasting geometry as synthesize_eo_crack, but using NORMAL cells!
        n_rows = int(rng.choice([8, 10, 12]))
        n_cols = int(rng.choice([5, 6]))
        n_cells = int(rng.integers(1, 8))
        r0 = int(rng.integers(0, max(1, n_rows - 1)))
        c0 = int(rng.integers(0, max(1, n_cols - 1)))
        coords = [(r0, c0)]
        for _ in range(n_cells - 1):
            br, bc = coords[int(rng.integers(0, len(coords)))]
            nr = int(np.clip(br + int(rng.choice([-1, 0, 1])), 0, n_rows - 1))
            nc = int(np.clip(bc + int(rng.choice([-1, 0, 1])), 0, n_cols - 1))
            coords.append((nr, nc))
        for rr, cc in set(coords):
            ti = int(rng.choice(nc_pool))
            sy0 = y0 + int(round(rr * ph / n_rows))
            sy1 = min(y1, y0 + int(round((rr + 1) * ph / n_rows)))
            sx0 = x0 + int(round(cc * pw / n_cols))
            sx1 = min(x1, x0 + int(round((cc + 1) * pw / n_cols)))
            if sy1 - sy0 < 4 or sx1 - sx0 < 4:
                continue
            p = hn_patches[ti].astype(np.float32)
            if rng.random() < 0.5:
                p = p[:, ::-1]
            if rng.random() < 0.5:
                p = p[::-1, :]
            matched = np.clip((p - hn_means[ti]) * (tgt_std / np.maximum(hn_stds[ti], 8.0)) * float(rng.uniform(0.85, 1.20)) + tgt_mean, 0.0, 255.0)
            patch = cv2.resize(matched, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_AREA)
            w_m = _feathered_ellipse_or_rect(sy1 - sy0, sx1 - sx0, margin=0.20)[..., None] * float(rng.uniform(0.70, 0.96))
            out[sy0:sy1, sx0:sx1] = out[sy0:sy1, sx0:sx1] * (1.0 - w_m) + patch * w_m
    elif r < 0.72 and len(bg_pool) > 0:
        # Paste real background/glare/reflection patch
        ti = int(rng.choice(bg_pool))
        dh = max(12, int(round(ph * float(rng.uniform(0.12, 0.45)))))
        dw = max(12, int(round(pw * float(rng.uniform(0.15, 0.55)))))
        sy0 = int(rng.integers(y0, max(y0 + 1, y1 - dh + 1)))
        sx0 = int(rng.integers(x0, max(x0 + 1, x1 - dw + 1)))
        sy1, sx1 = min(y1, sy0 + dh), min(x1, sx0 + dw)
        patch = cv2.resize(hn_patches[ti].astype(np.float32), (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_LINEAR)
        w_m = _feathered_ellipse_or_rect(sy1 - sy0, sx1 - sx0, margin=0.35)[..., None] * float(rng.uniform(0.40, 0.85))
        out[sy0:sy1, sx0:sx1] = out[sy0:sy1, sx0:sx1] * (1.0 - w_m) + patch * w_m
    else:
        # Pure physics synthetic sun-glare / cloud reflection / shadow blob (group-independent!)
        dh = max(14, int(round(ph * float(rng.uniform(0.10, 0.50)))))
        dw = max(14, int(round(pw * float(rng.uniform(0.15, 0.60)))))
        sy0 = int(rng.integers(y0, max(y0 + 1, y1 - dh + 1)))
        sx0 = int(rng.integers(x0, max(x0 + 1, x1 - dw + 1)))
        sy1, sx1 = min(y1, sy0 + dh), min(x1, sx0 + dw)
        w_m = _feathered_ellipse_or_rect(sy1 - sy0, sx1 - sx0, margin=0.45)[..., None]
        if rng.random() < 0.70:
            # Bright sun/sky glare
            delta = float(rng.uniform(35.0, 120.0))
            out[sy0:sy1, sx0:sx1] = out[sy0:sy1, sx0:sx1] + w_m * delta
        else:
            # Soft shadow / dirt smudge
            scale_d = float(rng.uniform(0.45, 0.75))
            out[sy0:sy1, sx0:sx1] = out[sy0:sy1, sx0:sx1] * (1.0 - w_m * (1.0 - scale_d))

    out[bg_zero] = 0.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8), np.zeros((grid_size, grid_size), dtype=np.float32)
