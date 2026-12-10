"""Unsupervised thermal palette extraction, inversion LUT, and forward synthetic colorization.

Uses ONLY unlabeled foreground pixels from pseudo-color IR images (zero labels, zero Public LB).
Provides:
1. Unsupervised 256-bin luminance-ordered palette curve + 32^3 arc-length inversion LUT.
2. Fast detection of colored vs grayscale IR frames.
3. Forward colorization of grayscale training IR images (with optional contrast/gamma/halo jitter)
   for Stage 4 domain-bridged training and Stage 5 offline colorized Group-CV.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from .utils import read_rgb_image


def is_colored_ir(img_rgb: np.ndarray, sat_thr: float = 12.0, fg_sum_thr: int = 30) -> bool:
    """Return True if foreground pixels of an IR image exhibit chromatic palette saturation."""
    fg = img_rgb.sum(axis=-1) > fg_sum_thr
    if not fg.any():
        return False
    diff = img_rgb.max(axis=-1).astype(np.int16) - img_rgb.min(axis=-1).astype(np.int16)
    return bool(float(diff[fg].mean()) > sat_thr)


def build_lut_from_palette(palette_rgb: np.ndarray, lut_size: int = 32) -> np.ndarray:
    """Build a (lut_size^3) RGB -> temperature-rank uint8 lookup table via palette arc-length."""
    pal = np.asarray(palette_rgb, dtype=np.float32)
    step = 256 // lut_size
    centers = (np.arange(lut_size, dtype=np.float32) * step + step * 0.5)
    grid = np.stack(np.meshgrid(centers, centers, centers, indexing="ij"), axis=-1).reshape(-1, 3)

    # Smooth palette slightly before arc-length integration so high-temperature yellow->white isn't compressed
    k = np.ones(9, dtype=np.float32) / 9.0
    sm = np.stack([np.convolve(np.pad(pal[:, c], 4, mode="edge"), k, mode="valid") for c in range(3)], axis=1)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(sm, axis=0), axis=1))]
    arc = 1.0 + 254.0 * arc / max(float(arc[-1]), 1e-6)

    # Nearest palette color in RGB space (chunked for low peak RAM)
    out = np.empty(len(grid), dtype=np.uint8)
    for start in range(0, len(grid), 4096):
        chunk = grid[start : start + 4096]
        d2 = ((chunk[:, None, :] - pal[None, :, :]) ** 2).sum(axis=-1)
        out[start : start + 4096] = np.clip(np.round(arc[d2.argmin(axis=1)]), 1, 255).astype(np.uint8)
    return out.reshape(lut_size, lut_size, lut_size)


def extract_unsupervised_palette(
    image_paths: Sequence[Path],
    bins: int = 256,
    lut_size: int = 32,
    sat_thr: float = 12.0,
    fg_sum_thr: int = 30,
    seed: int = 2026,
    pixel_stride: int = 11,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Recover the thermal colormap purely from unlabeled colored IR foreground pixels.

    Returns (palette_rgb [bins, 3] float32, lut [lut_size, lut_size, lut_size] uint8, n_colored_frames).
    """
    rng = np.random.default_rng(seed)
    colored_pixels = []
    n_colored = 0
    for path in sorted(image_paths):
        im = read_rgb_image(path)
        if not is_colored_ir(im, sat_thr=sat_thr, fg_sum_thr=fg_sum_thr):
            continue
        n_colored += 1
        fg = im.sum(axis=-1) > fg_sum_thr
        px = im[fg][::pixel_stride]
        if len(px) > 0:
            colored_pixels.append(px)

    if not colored_pixels:
        # Fallback monotonic grayscale identity palette if no colored IR frames exist
        ramp = np.linspace(0.0, 255.0, bins, dtype=np.float32)
        pal = np.stack([ramp, ramp, ramp], axis=1)
        return pal, build_lut_from_palette(pal, lut_size=lut_size), 0

    all_px = np.concatenate(colored_pixels, axis=0).astype(np.float32)
    if len(all_px) > 600_000:
        idx = rng.choice(len(all_px), 600_000, replace=False)
        all_px = all_px[idx]

    lum = all_px @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    order = np.argsort(lum, kind="mergesort")
    chunks = np.array_split(order, bins)
    pal = np.stack([all_px[b].mean(axis=0) for b in chunks], axis=0).astype(np.float32)
    lut = build_lut_from_palette(pal, lut_size=lut_size)
    return pal, lut, n_colored


def ir_to_temperature_gray(
    img_rgb: np.ndarray,
    lut: np.ndarray,
    sat_thr: float = 12.0,
    fg_sum_thr: int = 30,
) -> Tuple[np.ndarray, bool]:
    """Convert an IR image to uint8 temperature-rank gray (palette-inverted if colored)."""
    colored = is_colored_ir(img_rgb, sat_thr=sat_thr, fg_sum_thr=fg_sum_thr)
    if not colored:
        return img_rgb[..., 0].copy(), False
    shift = 8 - int(round(np.log2(lut.shape[0])))
    q = (img_rgb >> shift).astype(np.intp)
    g = lut[q[..., 0], q[..., 1], q[..., 2]].copy()
    g[img_rgb.sum(axis=-1) <= fg_sum_thr] = 0
    return g, True


def colorize_gray_ir(
    gray_uint8: np.ndarray,
    palette_rgb: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    jitter: bool = True,
    fg_thr: int = 10,
) -> np.ndarray:
    """Synthesize a pseudo-color thermal RGB image from a grayscale IR image using the extracted palette.

    Preserves the black anonymized background (fg == 0 stays [0, 0, 0]).
    When jitter=True, applies mild exposure/gamma/unsharp-halo perturbations matching thermal camera ISP.
    """
    g = gray_uint8.astype(np.float32)
    fg = gray_uint8 > fg_thr
    if not fg.any():
        return np.zeros((*gray_uint8.shape, 3), dtype=np.uint8)

    if jitter and rng is not None:
        # Optional thermal ISP sharpening halo around hot peaks
        if rng.random() < 0.5:
            blur = cv2.GaussianBlur(g, (0, 0), float(rng.uniform(1.0, 2.2)))
            amount = float(rng.uniform(0.15, 0.65))
            g = g + amount * (g - blur)
        v = g[fg]
        lo, hi = np.percentile(v, [1.0, 99.5])
        span = max(float(hi - lo), 15.0)
        norm = np.clip((g - lo) / span, 0.0, 1.0)
        gamma = float(np.exp(rng.normal(0.0, 0.25)))
        scale = float(rng.uniform(0.85, 1.15))
        bias = float(rng.uniform(-0.08, 0.08))
        norm = np.clip((norm ** gamma) * scale + bias, 0.0, 1.0)
    else:
        v = g[fg]
        lo, hi = np.percentile(v, [1.0, 99.5])
        norm = np.clip((g - lo) / max(float(hi - lo), 15.0), 0.0, 1.0)

    n_bins = len(palette_rgb)
    idx = np.clip(np.round(norm * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)
    rgb = np.clip(np.round(palette_rgb[idx]), 0, 255).astype(np.uint8)
    rgb[~fg] = 0
    return rgb


def build_relative_temp_channels(
    frame_gray: np.ndarray,
    panel_crops: Sequence[np.ndarray],
    fg_thr: int = 8,
) -> List[np.ndarray]:
    """Construct 3-channel relative temperature crops: [frame-stretched gray, frame z-score, panel z-score].

    Cancels global exposure/gain differences across capture flights and cameras.
    """
    fg_frame = frame_gray > fg_thr
    vals = frame_gray[fg_frame].astype(np.float32) if fg_frame.any() else frame_gray.ravel().astype(np.float32)
    f_med = float(np.median(vals))
    f_mad = float(np.median(np.abs(vals - f_med))) * 1.4826 + 2.0
    p1, p99 = (float(x) for x in np.percentile(vals, [1.0, 99.0]))

    # Typical within-panel MAD across the frame
    panel_mads = []
    panel_meds = []
    for crop in panel_crops:
        m = crop > fg_thr
        if m.any():
            cv = crop[m].astype(np.float32)
            pm = float(np.median(cv))
            panel_meds.append(pm)
            panel_mads.append(float(np.median(np.abs(cv - pm))))
        else:
            panel_meds.append(f_med)
            panel_mads.append(0.0)
    sin = (float(np.median(panel_mads)) * 1.4826 + 1.5) if panel_mads else f_mad

    out = []
    for crop, pm in zip(panel_crops, panel_meds):
        g = crop.astype(np.float32)
        m = crop > fg_thr
        c0 = np.clip((g - p1) / max(p99 - p1, 8.0) * 200.0 + 25.0, 0.0, 255.0)
        z1 = np.clip(((g - f_med) / f_mad + 4.0) / 12.0 * 255.0, 0.0, 255.0)
        z2 = np.clip(((g - pm) / sin + 4.0) / 12.0 * 255.0, 0.0, 255.0)
        rgb = np.stack([c0, z1, z2], axis=-1)
        rgb[~m] = 0.0
        out.append(rgb.astype(np.uint8))
    return out
