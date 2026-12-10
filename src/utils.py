"""Core utilities: relative path resolution, deterministic seeding, safe I/O, and geometry helpers."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml
from shapely.geometry import Polygon, box as shapely_box

ANTIGRAVITY_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ANTIGRAVITY_DIR

VALID_LABELS = ("solar_panel", "hotspot", "crack")
ANOMALY_LABELS = ("hotspot", "crack")


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to REPO_ROOT (no hardcoded absolute paths)."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def resolve_label_by_myself_dir(train_root: Path, modality: str) -> Path:
    """Find fine-grained train-only annotations in train_root or bundled data_extra/."""
    p1 = train_root / modality / "label_by_myself"
    if p1.is_dir():
        return p1
    p2 = PROJECT_ROOT / "data_extra" / "label_by_myself" / modality
    if p2.is_dir():
        return p2
    return p1


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else (ANTIGRAVITY_DIR / "config.yaml")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Point TORCH_HOME to the local read-only cache so pretrained weights work offline.
    torch_cache = resolve_path(cfg["paths"]["torch_cache_dir"])
    if torch_cache.exists():
        os.environ.setdefault("TORCH_HOME", str(torch_cache))
    return cfg


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Lock Python, NumPy, and PyTorch RNGs for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = bool(deterministic)
        torch.backends.cudnn.benchmark = not bool(deterministic)
    except ImportError:
        pass


class WorkerInitFn:
    """Picklable top-level DataLoader worker seed initializer (Windows spawn safe)."""
    def __init__(self, base_seed: int):
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        s = (self.base_seed + worker_id * 10007) % (2**31 - 1)
        random.seed(s)
        np.random.seed(s)
        try:
            import torch

            torch.manual_seed(s)
        except ImportError:
            pass


def make_worker_init_fn(base_seed: int) -> WorkerInitFn:
    """Return a picklable deterministic DataLoader worker seed initializer."""
    return WorkerInitFn(base_seed)


def resolve_device(cfg: Dict[str, Any]):
    """Auto-select CUDA when available and requested; cleanly fall back to CPU."""
    import torch

    want = str(cfg.get("project", {}).get("device", "cuda:0"))
    if want.startswith("cuda") and torch.cuda.is_available():
        return torch.device(want)
    if want.startswith("cuda"):
        print(f"[INFO] Requested device '{want}' unavailable; running on CPU.", flush=True)
    return torch.device("cpu")


def autocast_ctx(device):
    """Return bfloat16/float16 autocast on CUDA, or a no-op context on CPU."""
    import torch

    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any, compact: bool = False) -> Path:
    """Atomic UTF-8 (no BOM) JSON write with allow_nan=False."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        if compact:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        else:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, target)
    return target


def read_rgb_image(path: str | Path) -> np.ndarray:
    """Read an image via OpenCV (UTF-8 path safe on Windows) and return RGB uint8."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_shapely_poly(points: Sequence[Sequence[float]]) -> Optional[Polygon]:
    """Convert submission/labelme points to a valid Shapely geometry using official Section 3.1 rules.

    - 2 points -> axis-aligned rectangle.
    - 3+ points -> polygon, repaired via buffer(0) if invalid.
    - Area == 0 -> returns None (invalid polygon).
    """
    if points is None or len(points) < 2:
        return None
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        return None
    if len(pts) == 2:
        x0, y0 = float(min(pts[0, 0], pts[1, 0])), float(min(pts[0, 1], pts[1, 1]))
        x1, y1 = float(max(pts[0, 0], pts[1, 0])), float(max(pts[0, 1], pts[1, 1]))
        if x1 <= x0 or y1 <= y0:
            return None
        poly = shapely_box(x0, y0, x1, y1)
    else:
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0.0:
        return None
    return poly


def order_quad_cw(quad: np.ndarray) -> np.ndarray:
    """Order 4x2 points clockwise (image coords) starting from top-leftmost vertex."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    tl_idx = int(np.argmin(q.sum(axis=1)))
    return np.roll(q, -tl_idx, axis=0)


def min_area_quad(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Return an ordered 4x2 quad from any 2+ point polygon (used for border-cut or arbitrary polygons)."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 4 and len(np.unique(pts, axis=0)) == 4:
        hull = cv2.convexHull(pts)
        if len(hull) == 4:
            return order_quad_cw(pts)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect).astype(np.float64)
    return order_quad_cw(box)


def quad_from_contour_lines(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Approximate a module contour/polygon by a 4-vertex quadrilateral."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 4 and len(np.unique(pts, axis=0)) == 4:
        p = to_shapely_poly(pts)
        if p is not None and p.area > 1.0 and len(cv2.convexHull(pts.astype(np.float32))) == 4:
            return order_quad_cw(pts)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    peri = cv2.arcLength(hull, True)
    for eps_frac in (0.015, 0.025, 0.04, 0.06, 0.08, 0.12):
        approx = cv2.approxPolyDP(hull, eps_frac * peri, True).reshape(-1, 2)
        if len(approx) == 4:
            return order_quad_cw(approx.astype(np.float64))
    return min_area_quad(pts)


def rectify_panel(
    img: np.ndarray,
    points: Sequence[Sequence[float]],
    out_h: int,
    out_w: int,
    context_scale: Tuple[float, float] = (1.0, 1.0),
    interpolation: int = cv2.INTER_LINEAR,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Perspective-rectify a module polygon so its long side is ALWAYS vertical (out_h >= out_w).

    context_scale=(sx, sy) expands the view around the module (>1 includes surrounding context).
    Returns (cropped_image, (short_side, long_side, cx, cy)).
    """
    q = min_area_quad(points).astype(np.float32)
    e = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    w_len = float((e[0] + e[2]) * 0.5)
    h_len = float((e[1] + e[3]) * 0.5)
    cx, cy = float(q[:, 0].mean()), float(q[:, 1].mean())

    # Rotate quad corners if horizontal so long side maps vertically.
    if w_len > h_len:
        q = np.roll(q, -1, axis=0)
        short_side, long_side = h_len, w_len
    else:
        short_side, long_side = w_len, h_len

    sx, sy = float(context_scale[0]), float(context_scale[1])
    mx = out_w * (1.0 - 1.0 / max(sx, 1.0)) * 0.5
    my = out_h * (1.0 - 1.0 / max(sy, 1.0)) * 0.5
    dst = np.float32([
        [mx, my],
        [out_w - 1.0 - mx, my],
        [out_w - 1.0 - mx, out_h - 1.0 - my],
        [mx, out_h - 1.0 - my],
    ])
    M = cv2.getPerspectiveTransform(q, dst)
    crop = cv2.warpPerspective(img, M, (out_w, out_h), flags=interpolation, borderValue=0)
    return crop, (short_side, long_side, cx, cy)


def pad_resize_panel(img: np.ndarray, points: Sequence[Sequence[float]], size: int = 320) -> np.ndarray:
    """Aspect-ratio-preserving rectified module crop padded to (size, size) (matches Stage 2 classifiers)."""
    pts = np.asarray(points, dtype=np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (w, h), _ = rect
    long_side = max(w, h, 4.0)
    short_side = max(min(w, h), 4.0)
    scale = size / long_side
    th = max(8, min(size, int(round(long_side * scale))))
    tw = max(8, min(size, int(round(short_side * scale))))
    crop, _ = rectify_panel(img, points, th, tw)
    if crop.ndim == 2:
        canvas = np.zeros((size, size), dtype=crop.dtype)
    else:
        canvas = np.zeros((size, size, crop.shape[2]), dtype=crop.dtype)
    y0 = (size - th) // 2
    x0 = (size - tw) // 2
    canvas[y0 : y0 + th, x0 : x0 + tw] = crop
    return canvas
