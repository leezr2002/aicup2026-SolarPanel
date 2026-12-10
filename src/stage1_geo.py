"""Stage 1: Self-contained solar module localization (ZERO dependency on J1 or external submissions).

Architecture:
1. Stage-1 Detector: Mask R-CNN ResNet-50 FPN v2 (class-agnostic single class 'module', COCO pretrained).
2. Multi-scale Interior Splitter: U-Net predicting shrunken module interiors (deterministic worker RNG).
3. Corner Refiner v2: Predicts 4-corner offsets + module quality score (trained on 4-pt AND border-cut 5+ pt GTs).
4. Post-processing: select / IR-area-guided select_ref -> foreground fill -> exact PIL mask rasterfit
   -> border_poly (clamped slicing, dynamic H/W) -> single-source-of-truth geo_{mode}_{mod}.json.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, box as shapely_box
from shapely.strtree import STRtree

from .metrics import evaluate_f1_tiou
from .palette import ir_to_temperature_gray
from .utils import (
    autocast_ctx,
    make_worker_init_fn,
    min_area_quad,
    order_quad_cw,
    quad_from_contour_lines,
    read_json,
    read_rgb_image,
    resolve_device,
    resolve_path,
    set_global_seed,
    sha256_file,
    to_shapely_poly,
    write_json,
)

SCALES_UNET = {"IR": (0.25, 0.5, 1.0, 2.0, 3.0), "EO": (0.09, 0.16, 0.28, 0.5, 0.9)}


# ---------------------------------------------------------------------------
# Image plane helper (unified fg threshold from config)
# ---------------------------------------------------------------------------
def image_planes(rgb: np.ndarray, mod: str, lut: np.ndarray, sat_thr: float = 12.0, fg_sum_thr: int = 30) -> np.ndarray:
    """Return uint8 (2, H, W): [gray (palette-inverted for colored IR), max RGB channel]."""
    if mod == "IR":
        g, _ = ir_to_temperature_gray(rgb, lut, sat_thr=sat_thr, fg_sum_thr=fg_sum_thr)
    else:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.stack([g, rgb.max(axis=-1)], axis=0)


# ---------------------------------------------------------------------------
# 1A. Stage-1 Detector: Mask R-CNN ResNet-50 FPN v2 (class-agnostic module)
# ---------------------------------------------------------------------------
def build_maskrcnn(pretrained_path: Optional[Path] = None) -> nn.Module:
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    if pretrained_path is not None and pretrained_path.is_file():
        model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
        sd = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
    elif pretrained_path is not None:
        model = maskrcnn_resnet50_fpn_v2(weights="DEFAULT")
    else:
        model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)  # background + module
    in_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_mask, 256, 2)
    return model


class ModuleMaskDataset(torch.utils.data.Dataset):
    def __init__(self, records: Sequence[Dict[str, Any]], max_side: int, augment: bool, seed: int):
        self.records = list(records)
        self.max_side = int(max_side)
        self.augment = bool(augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        rgb = read_rgb_image(resolve_path(rec["rel_image_path"]))
        h, w = rgb.shape[:2]
        scale = min(1.0, self.max_side / float(max(h, w)))
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        if scale < 1.0:
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)

        hflip = self.augment and (np.random.random() < 0.5)
        vflip = self.augment and (np.random.random() < 0.5)
        if hflip:
            rgb = rgb[:, ::-1].copy()
        if vflip:
            rgb = rgb[::-1, :].copy()

        boxes, masks = [], []
        for obj in rec["objects"]:
            pts = np.asarray(obj["points"], dtype=np.float32) * scale
            if hflip:
                pts[:, 0] = (nw - 1.0) - pts[:, 0]
            if vflip:
                pts[:, 1] = (nh - 1.0) - pts[:, 1]
            pts[:, 0] = np.clip(pts[:, 0], 0, nw - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, nh - 1)
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            if x1 - x0 < 2.0 or y1 - y0 < 2.0:
                continue
            m = np.zeros((nh, nw), dtype=np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
            if m.sum() < 4:
                continue
            boxes.append([x0, y0, x1, y1])
            masks.append(m)

        img_t = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        if boxes:
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.ones(len(boxes), dtype=torch.int64),
                "masks": torch.from_numpy(np.stack(masks, axis=0)),
            }
        else:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, nh, nw), dtype=torch.uint8),
            }
        return img_t, target


def _collate_tuple(batch):
    return tuple(zip(*batch))


def train_maskrcnn(
    records: Sequence[Dict[str, Any]],
    mod: str,
    cfg: Dict[str, Any],
    device: torch.device,
    out_path: Path,
) -> Path:
    if out_path.is_file():
        return out_path
    s1 = cfg["stage1_geo"]["detector"]
    seed = int(cfg["project"]["seed"]) + (11 if mod == "EO" else 22)
    set_global_seed(seed, cfg["project"]["deterministic"])

    ds = ModuleMaskDataset(records, max_side=int(s1["max_side"][mod]), augment=True, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=int(s1["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["project"]["num_workers"]),
        collate_fn=_collate_tuple,
        worker_init_fn=make_worker_init_fn(seed),
        generator=gen,
        drop_last=False,
    )
    model = build_maskrcnn(resolve_path(cfg["paths"]["pretrained_maskrcnn"])).to(device)
    epochs = int(s1["epochs"][mod])
    accum = max(1, int(s1.get("grad_accum_steps", 1)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(s1["lr"]), weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_steps = 0
        opt.zero_grad(set_to_none=True)
        for bi, (imgs, tgts) in enumerate(dl, 1):
            imgs = [im.to(device) for im in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            if not any(len(t["boxes"]) > 0 for t in tgts):
                continue
            with autocast_ctx(device):
                loss_dict = model(imgs, tgts)
                loss = sum(loss_dict.values()) / accum
            loss.backward()
            if bi % accum == 0 or bi == len(dl):
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            total_loss += float(loss.detach()) * accum
            n_steps += 1
        sch.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"[Stage 1a MaskRCNN {mod}] ep {ep}/{epochs} loss={total_loss/max(n_steps,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    del model, opt, sch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_path


@torch.no_grad()
def predict_maskrcnn_proposals(
    model: nn.Module,
    rgb: np.ndarray,
    mod: str,
    max_side: int,
    device: torch.device,
    score_thr: float = 0.35,
    mask_thr: float = 0.5,
) -> List[np.ndarray]:
    """Run full-frame (+ overlapping 2x3 tiles for large EO images) Mask R-CNN and return 4-corner quads."""
    model.eval()
    h, w = rgb.shape[:2]
    windows: List[Tuple[int, int, int, int]] = [(0, 0, w, h)]
    if mod == "EO" and max(h, w) > 1000:
        tw, th = w // 2 + 120, h // 2 + 100
        for y0 in (0, max(0, h - th)):
            for x0 in (0, max(0, (w - tw) // 2), max(0, w - tw)):
                windows.append((x0, y0, min(w, x0 + tw), min(h, y0 + th)))

    quads: List[np.ndarray] = []
    for x0, y0, x1, y1 in windows:
        crop = rgb[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        sc = min(1.0, max_side / float(max(ch, cw)))
        nh, nw = max(32, int(round(ch * sc))), max(32, int(round(cw * sc)))
        inp = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA) if sc < 1.0 else crop
        t = torch.from_numpy(inp.transpose(2, 0, 1)).float().to(device) / 255.0
        with autocast_ctx(device):
            out = model([t])[0]
        scores = out["scores"].float().cpu().numpy()
        masks = out["masks"].float().cpu().numpy()
        for sc_val, m in zip(scores, masks):
            if sc_val < score_thr:
                continue
            mb = (m[0] >= mask_thr).astype(np.uint8)
            if mb.sum() < 16:
                continue
            cs, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs:
                continue
            c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
            if len(c) < 3:
                continue
            c = c / sc + np.array([x0, y0], dtype=np.float64)
            quads.append(quad_from_contour_lines(c))
    return quads


# ---------------------------------------------------------------------------
# 1B. Multi-Scale U-Net Interior Splitter (deterministic RNG + unified fg_thr)
# ---------------------------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetSplitter(nn.Module):
    def __init__(self, channels: Tuple[int, ...] = (32, 64, 128, 192, 256)):
        super().__init__()
        self.downs = nn.ModuleList()
        in_c = 3
        for out_c in channels:
            self.downs.append(DoubleConv(in_c, out_c))
            in_c = out_c
        self.ups = nn.ModuleList(
            [DoubleConv(channels[i] + channels[i - 1], channels[i - 1]) for i in range(len(channels) - 1, 0, -1)]
        )
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.downs):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for i, block in enumerate(self.ups):
            skip = skips[-2 - i]
            x = block(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], dim=1))
        return self.head(x)[:, 0]


def make_unet_input(pl: np.ndarray, scale: float, fg_thr: int) -> np.ndarray:
    h0, w0 = pl.shape[1:]
    h, w = max(int(round(h0 * scale)), 8), max(int(round(w0 * scale)), 8)
    it = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    fg = (pl[1] > fg_thr).astype(np.float32)
    g = pl[0].astype(np.float32)
    v = pl[0][pl[1] > fg_thr]
    if len(v):
        mu = float(np.median(v))
        sd = max(1.4826 * float(np.median(np.abs(v - mu))), 5.0)
    else:
        mu, sd = 0.0, 20.0
    g = np.clip((g - mu) / sd, -4.0, 4.0) * fg
    mx = np.clip(pl[1].astype(np.float32) / 60.0, 0.0, 1.0)
    return np.stack([cv2.resize(ch, (w, h), interpolation=it) for ch in (g, fg, mx)], axis=0)


def _shrink_poly(pts: np.ndarray, dist: float) -> List[np.ndarray]:
    q = to_shapely_poly(pts)
    if q is None:
        return []
    q = q.buffer(-dist, join_style=2)
    if q.is_empty:
        return []
    geoms = list(q.geoms) if q.geom_type == "MultiPolygon" else [q]
    return [np.asarray(g.exterior.coords)[:-1] for g in geoms if g.area > 1.0]


class UNetSplitterDataset(torch.utils.data.Dataset):
    def __init__(self, items: Sequence[Tuple[Path, str, List[np.ndarray]]], n_samples: int, crop_size: int, shrink: float, fg_thr: Dict[str, int], lut: np.ndarray, seed: int):
        self.items = list(items)
        self.n_samples = int(n_samples)
        self.crop_size = int(crop_size)
        self.shrink = float(shrink)
        self.fg_thr = dict(fg_thr)
        self.lut = lut
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        cv2.setNumThreads(1)
        rng = np.random.default_rng(self.seed + idx * 97 + 13)
        path, mod, polys = self.items[int(rng.integers(len(self.items)))]
        rgb = read_rgb_image(path)
        pl = image_planes(rgb, mod, self.lut)
        if not polys:
            polys = [np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])]
        ss = [min(cv2.minAreaRect(p.astype(np.float32))[1]) for p in polys]
        med = max(float(np.median(ss)), 4.0)
        want = float(np.exp(rng.uniform(np.log(13.0), np.log(60.0))))
        sc = float(np.clip(want / med, 0.06, 3.5))
        x = make_unet_input(pl, sc, self.fg_thr[mod])
        h, w = x.shape[1:]
        t = np.zeros((h, w), dtype=np.uint8)
        for p, sh in zip(polys, ss):
            for q in _shrink_poly(p, self.shrink * sh):
                cv2.fillPoly(t, [np.round(((q + 0.5) * sc - 0.5) * 16.0).astype(np.int32)], 1, shift=4)
        S = self.crop_size
        if h < S or w < S:
            x = np.pad(x, ((0, 0), (0, max(0, S - h)), (0, max(0, S - w))))
            t = np.pad(t, ((0, max(0, S - h)), (0, max(0, S - w))))
            h, w = t.shape
        y0, x0 = 0, 0
        for _ in range(6):
            y0 = int(rng.integers(h - S + 1))
            x0 = int(rng.integers(w - S + 1))
            if t[y0 : y0 + S, x0 : x0 + S].mean() > 0.03:
                break
        x = x[:, y0 : y0 + S, x0 : x0 + S].copy()
        t = t[y0 : y0 + S, x0 : x0 + S].copy()
        k = int(rng.integers(4))
        x = np.rot90(x, k, (1, 2)).copy()
        t = np.rot90(t, k).copy()
        if rng.random() < 0.5:
            x = x[:, :, ::-1].copy()
            t = t[:, ::-1].copy()
        fg = x[1]
        if rng.random() < 0.5:
            a = float(rng.uniform(0.5, 1.6))
            x[0] = np.sign(x[0]) * (np.abs(x[0]) ** a)
        if rng.random() < 0.1:
            x[0] = -x[0]
        x[0] = x[0] * float(rng.uniform(0.4, 1.5)) + fg * float(rng.normal(0.0, 0.3))
        if rng.random() < 0.3:
            low = cv2.resize(rng.standard_normal((7, 7), dtype=np.float32), fg.shape[::-1], interpolation=cv2.INTER_CUBIC)
            x[0] += fg * low * np.float32(rng.uniform(0.1, 0.6))
        if rng.random() < 0.3:
            x[0] += rng.standard_normal(fg.shape, dtype=np.float32) * np.float32(rng.uniform(0.02, 0.25)) * fg
        if rng.random() < 0.25:
            sg = float(rng.uniform(0.4, 1.1))
            x = np.stack([cv2.GaussianBlur(c.astype(np.float32), (0, 0), sg) for c in x], axis=0)
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(t.astype(np.float32))


def train_unet_splitter(
    eo_records: Sequence[Dict[str, Any]],
    ir_records: Sequence[Dict[str, Any]],
    lut: np.ndarray,
    cfg: Dict[str, Any],
    device: torch.device,
    out_path: Path,
) -> Path:
    if out_path.is_file():
        return out_path
    ucfg = cfg["stage1_geo"]["unet_splitter"]
    seed = int(cfg["project"]["seed"]) + 33
    set_global_seed(seed, cfg["project"]["deterministic"])

    raw_items = []
    for mod, recs in (("IR", ir_records), ("EO", eo_records)):
        for rec in recs:
            polys = [np.asarray(o["points"], dtype=np.float64) for o in rec["objects"] if len(o["points"]) >= 3]
            raw_items.append((resolve_path(rec["rel_image_path"]), mod, polys, rec["group"]))

    grp_cnt: Dict[str, int] = {}
    for _, _, _, g in raw_items:
        grp_cnt[g] = grp_cnt.get(g, 0) + 1
    rng = np.random.default_rng(seed)
    w = np.array([grp_cnt[g] ** -0.6 for _, _, _, g in raw_items], dtype=np.float64)
    w /= w.sum()
    chosen = rng.choice(len(raw_items), size=max(len(raw_items) * 3, 6000), p=w)
    rebalanced = [(raw_items[i][0], raw_items[i][1], raw_items[i][2]) for i in chosen]

    steps = int(ucfg["steps"])
    bs = int(ucfg["batch_size"])
    ds = UNetSplitterDataset(
        rebalanced,
        n_samples=steps * bs,
        crop_size=int(ucfg["crop_size"]),
        shrink=float(ucfg["shrink_ratio"]),
        fg_thr=cfg["stage1_geo"]["fg_threshold"],
        lut=lut,
        seed=seed,
    )
    gen = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=bs,
        num_workers=int(cfg["project"]["num_workers"]),
        worker_init_fn=make_worker_init_fn(seed),
        generator=gen,
        drop_last=True,
    )
    net = UNetSplitter().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(ucfg["lr"]) * 0.67, weight_decay=0.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(ucfg["lr"]), total_steps=steps + 1, pct_start=0.08)

    ema = None
    ema_start = int(steps * float(ucfg["ema_start_frac"]))
    t0 = time.time()
    running = 0.0
    for st, (x, t) in enumerate(dl, 1):
        x, t = x.to(device), t.to(device)
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(device):
            o = net(x)
        o_f = o.float()
        fg = x[:, 1]
        weight = 0.15 + fg
        bce = (F.binary_cross_entropy_with_logits(o_f, t, reduction="none") * weight).sum() / weight.sum()
        p = o_f.sigmoid()
        dice = 1.0 - (2.0 * (p * t).sum(dim=(1, 2)) + 1.0) / ((p + t).sum(dim=(1, 2)) + 1.0)
        loss = bce + 0.5 * dice.mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sch.step()
        running = loss.item() if st == 1 else (0.98 * running + 0.02 * loss.item())
        if st >= ema_start:
            sd = net.state_dict()
            if ema is None:
                ema = {k: v.detach().clone() for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    ema[k] = ema[k].lerp(v.detach(), 0.004) if v.is_floating_point() else v.detach().clone()
        if st % 500 == 0 or st == steps:
            print(f"[Stage 1b UNet] step {st}/{steps} loss={running:.4f} ({time.time()-t0:.0f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ema if ema is not None else net.state_dict(), out_path)
    del net, opt, sch, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_path


# ---------------------------------------------------------------------------
# 1C. Corner Refiner v2 (guarded homography, includes 5+ pt border GTs)
# ---------------------------------------------------------------------------
def _homography(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    B = src.shape[0]
    x, y = src[..., 0], src[..., 1]
    u, v = dst[..., 0], dst[..., 1]
    o, z = torch.ones_like(x), torch.zeros_like(x)
    A = torch.cat(
        [
            torch.stack([x, y, o, z, z, z, -u * x, -u * y], dim=-1),
            torch.stack([z, z, z, x, y, o, -v * x, -v * y], dim=-1),
        ],
        dim=1,
    ).double()
    b = torch.cat([u, v], dim=1).double().unsqueeze(-1)
    # Regularize slightly to prevent singular matrix crashes on degenerate quads
    eye = torch.eye(8, device=A.device, dtype=A.dtype).unsqueeze(0) * 1e-8
    h = torch.linalg.solve(A.transpose(1, 2) @ A + eye, A.transpose(1, 2) @ b).squeeze(-1)
    return torch.cat([h, torch.ones(B, 1, device=h.device, dtype=h.dtype)], dim=1).view(B, 3, 3)


def _canon(S: int, CTX: float, dev: torch.device) -> torch.Tensor:
    a = (S - S / CTX) / 2.0
    b = S - a
    return torch.tensor([[a, a], [b, a], [b, b], [a, b]], device=dev, dtype=torch.float32)


def _warp_pts(H: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    p64 = p.double()
    q = torch.cat([p64, torch.ones_like(p64[..., :1])], dim=-1) @ H.transpose(1, 2)
    denom = q[..., 2:].clamp(min=1e-6)
    return q[..., :2] / denom


def sample_refiner_crops(
    img: torch.Tensor,
    idx: torch.Tensor,
    quad: torch.Tensor,
    S: int = 144,
    CTX: float = 1.32,
    fg_thr: int = 12,
    ss: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = quad.shape[0]
    dev = quad.device
    H = _homography(_canon(S, CTX, dev)[None].expand(B, -1, -1), quad)
    n = S * ss
    t = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / ss
    g = torch.stack(torch.meshgrid(t, t, indexing="xy"), dim=-1).view(1, -1, 2).expand(B, -1, -1)
    p = _warp_pts(H, g).float()
    x, y = p[..., 0], p[..., 1]
    Hh, Ww = img.shape[2:]
    x0, y0 = x.floor(), y.floor()
    fx, fy = x - x0, y - y0
    out = 0.0
    ii = idx[:, None]
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xx = (x0 + dx).long()
        yy = (y0 + dy).long()
        ok = (xx >= 0) & (xx < Ww) & (yy >= 0) & (yy < Hh)
        xx = xx.clamp(0, Ww - 1)
        yy = yy.clamp(0, Hh - 1)
        out = out + torch.stack([img[ii, 0, yy, xx], img[ii, 1, yy, xx]], dim=1).float() * (ok * w)[:, None]
    out = out.view(B, 2, n, n)
    inside = ((x > -0.5) & (x < Ww - 0.5) & (y > -0.5) & (y < Hh - 0.5)).float().view(B, 1, n, n)
    out = torch.cat([out, (out[:, 1:] > fg_thr).float(), inside], dim=1)
    if ss > 1:
        out = F.avg_pool2d(out, ss)
    gr, mx, fg, ins = out[:, :1], out[:, 1:2], out[:, 2:3], out[:, 3:]
    w = fg + 1e-3
    mu = (gr * w).sum(dim=(2, 3), keepdim=True) / w.sum(dim=(2, 3), keepdim=True)
    sd = (((gr - mu) ** 2 * w).sum(dim=(2, 3), keepdim=True) / w.sum(dim=(2, 3), keepdim=True)).sqrt() + 4.0
    return torch.cat([((gr - mu) / sd).clamp(-4, 4) * fg, (mx / 60.0).clamp(0, 1), fg, ins], dim=1), H


class ResBlock(nn.Module):
    def __init__(self, a: int, b: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv2d(a, b, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(b)
        self.c2 = nn.Conv2d(b, b, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(b)
        self.sk = (
            nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))
            if (stride != 1 or a != b)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sk(x))


class CornerRefinerNet(nn.Module):
    """Predicts 4 corner offsets in crop pixels + module quality logit."""
    def __init__(self, S: int = 144):
        super().__init__()
        self.S = S
        channels = [32, 64, 96, 128, 160]
        layers = []
        a, n = 32, S
        for b in channels:
            layers += [ResBlock(a, b, 2), ResBlock(b, b, 1)]
            a = b
            n = (n + 1) // 2
        self.stem = nn.Sequential(nn.Conv2d(4, 32, 5, 1, 2, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.body = nn.Sequential(*layers)
        self.feat_head = nn.Sequential(nn.Conv2d(a, 64, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * n * n, 256), nn.ReLU())
        self.delta = nn.Linear(256, 8)
        self.quality = nn.Linear(256, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.feat_head(self.body(self.stem(x)))
        return self.delta(f).view(-1, 4, 2) * 4.0, self.quality(f)[:, 0]


def _raster_iou(gt: torch.Tensor, S: int = 144, CTX: float = 1.32, n: int = 72) -> torch.Tensor:
    dev = gt.device
    lo, hi = -S * 0.8, S * 1.8
    t = (torch.arange(n * 2, device=dev) + 0.5) / (n * 2) * (hi - lo) + lo
    g = torch.stack(torch.meshgrid(t, t, indexing="xy"), dim=-1).view(1, -1, 2)
    a = gt[:, :, None]
    b = torch.roll(gt, -1, 1)[:, :, None]
    e = b - a
    d = g[:, None] - a
    cr = e[..., 0] * d[..., 1] - e[..., 1] * d[..., 0]
    ing = (cr >= 0).all(1) | (cr <= 0).all(1)
    c0 = (S - S / CTX) / 2.0
    inn = ((g > c0) & (g < S - c0)).all(-1)
    inter = (ing & inn).sum(1).float()
    union = (ing | inn).sum(1).float()
    return inter / union.clamp(min=1.0)


def _perturb_quads(q: torch.Tensor, negatives: bool = False) -> torch.Tensor:
    B = len(q)
    dev = q.device
    c = q.mean(1, keepdim=True)
    e1 = (q[:, 1] - q[:, 0] + q[:, 2] - q[:, 3]) * 0.5
    e2 = (q[:, 3] - q[:, 0] + q[:, 2] - q[:, 1]) * 0.5
    M = torch.stack([e1, e2], dim=1)
    eye = torch.eye(2, device=dev, dtype=torch.float64).unsqueeze(0) * 1e-6
    Minv = torch.linalg.inv(M.double() + eye)
    uv = ((q - c).double() @ Minv).float()
    if not negatives:
        L = torch.tensor([0.15, 0.5, 1.0, 1.8], device=dev)[torch.randint(0, 4, (B,), device=dev)].view(B, 1, 1)
        uv = uv * (1 + 0.04 * L * torch.randn(B, 1, 2, device=dev)) + 0.03 * L * torch.randn(B, 1, 2, device=dev) + 0.02 * L * torch.randn(B, 4, 2, device=dev)
        th = 0.02 * L[:, 0, 0] * torch.randn(B, device=dev)
        R = torch.stack([torch.stack([th.cos(), -th.sin()], -1), torch.stack([th.sin(), th.cos()], -1)], 1)
        return (uv @ M) @ R + c + 0.4 * torch.randn(B, 4, 2, device=dev)
    kind = torch.randint(0, 5, (B,), device=dev)
    ax = torch.randint(0, 2, (B,), device=dev)
    sc = torch.ones(B, 2, device=dev)
    sh = torch.zeros(B, 2, device=dev)
    sg = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    r = torch.arange(B, device=dev)
    m = kind == 0
    k = torch.randint(2, 4, (B,), device=dev).float()
    sc[r[m], ax[m]] = k[m]
    sh[r[m], ax[m]] = (sg * (k - 1) / 2)[m]
    m = kind == 1
    f = torch.where(torch.rand(B, device=dev) < 0.6, 0.5, 0.34)
    sc[r[m], ax[m]] = f[m]
    sh[r[m], ax[m]] = (sg * (1 - f) / 2)[m]
    m = kind == 2
    sh[r[m], ax[m]] = (sg * (0.25 + 0.25 * torch.rand(B, device=dev)))[m]
    m = kind == 3
    s2 = 0.08 + 0.35 * torch.rand(B, 2, device=dev)
    sc[m] = s2[m]
    sh[m] = ((torch.rand(B, 2, device=dev) - 0.5) * (1 - s2))[m]
    m = kind == 4
    sc[m] = (2 + torch.randint(0, 2, (B, 2), device=dev).float())[m]
    sh[m] = (torch.rand(B, 2, device=dev) - 0.5)[m]
    uv = uv * sc[:, None] * (1 + 0.04 * torch.randn(B, 1, 2, device=dev)) + sh[:, None] + 0.015 * torch.randn(B, 4, 2, device=dev)
    return uv @ M + c


def train_corner_refiner(
    records: Sequence[Dict[str, Any]],
    mod: str,
    lut: np.ndarray,
    cfg: Dict[str, Any],
    device: torch.device,
    out_path: Path,
) -> Path:
    if out_path.is_file():
        return out_path
    rcfg = cfg["stage1_geo"]["corner_refiner"]
    fg_thr = int(cfg["stage1_geo"]["fg_threshold"][mod])
    seed = int(cfg["project"]["seed"]) + (44 if mod == "EO" else 55)
    set_global_seed(seed, cfg["project"]["deterministic"])

    # Load all training images (2 channels uint8) onto device/RAM
    planes_list = []
    quads, img_idx, groups = [], [], []
    include_border = bool(rcfg.get("include_border_polygons", True))
    for k, rec in enumerate(records):
        rgb = read_rgb_image(resolve_path(rec["rel_image_path"]))
        planes_list.append(image_planes(rgb, mod, lut))
        for obj in rec["objects"]:
            pts = np.asarray(obj["points"], dtype=np.float64)
            if len(pts) < 3:
                continue
            if len(pts) != 4 and not include_border:
                continue
            q = min_area_quad(pts)
            p = to_shapely_poly(q)
            if p is not None and p.area > 30.0:
                quads.append(q)
                img_idx.append(k)
                groups.append(rec["group"])

    img_t = torch.from_numpy(np.stack(planes_list, axis=0)).to(device)
    Q = torch.tensor(np.array(quads), dtype=torch.float32, device=device)
    I = torch.tensor(img_idx, dtype=torch.long, device=device)
    G = np.array(groups)
    grp_cnt = {g: int((G == g).sum()) for g in set(G)}
    w = torch.tensor([grp_cnt[g] ** -0.5 for g in G], dtype=torch.float64)
    w /= w.sum()

    S = int(rcfg["crop_size"])
    CTX = float(rcfg["context_scale"])
    steps = int(rcfg["steps"])
    bs = int(rcfg["batch_size"])
    ss = 2 if mod == "EO" else 1
    cn = _canon(S, CTX, device)[None]

    net = CornerRefinerNet(S=S).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(rcfg["lr"]) * 0.67, weight_decay=0.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(rcfg["lr"]), total_steps=steps, pct_start=0.08)

    ema = None
    t0 = time.time()
    for st in range(1, steps + 1):
        b = torch.multinomial(w, bs, replacement=True).to(device)
        q = torch.roll(Q[b], int(torch.randint(0, 4, (1,)).item()), dims=1)
        if torch.rand(1).item() < 0.5:
            q = q[:, [1, 0, 3, 2]]
        z = _perturb_quads(q, negatives=False)
        n_neg = bs // 4
        z[:n_neg] = _perturb_quads(q[:n_neg], negatives=True)
        with torch.no_grad():
            x, H = sample_refiner_crops(img_t, I[b], z, S=S, CTX=CTX, fg_thr=fg_thr, ss=ss)
            tgt = _warp_pts(torch.linalg.inv(H), q).float()
            iou = _raster_iou(tgt, S=S, CTX=CTX)
            tgt = tgt - cn
            # Tone / contrast / noise augmentation
            r = lambda: torch.rand(bs, 1, 1, 1, device=device)
            g = x[:, :1]
            flat = 1.0 - 0.9 * (r() < 0.12).float()
            sign = torch.where(r() < 0.1, -1.0, 1.0)
            gam = torch.exp(0.4 * torch.randn(bs, 1, 1, 1, device=device))
            g = g.sign() * (g.abs() + 1e-4) ** gam * sign * flat + 0.15 * r() * torch.randn_like(g) * x[:, 2:3]
            x = torch.cat([g, (x[:, 1:2] * (0.6 + 0.8 * r())).clamp(0, 1), x[:, 2:]], dim=1)

        opt.zero_grad(set_to_none=True)
        with autocast_ctx(device):
            d, ql = net(x)
        ok = ((tgt.abs().amax(dim=(1, 2)) < 0.4 * S) & (iou > 0.55)).float()
        loss_box = (F.smooth_l1_loss(d.float(), tgt, beta=0.5, reduction="none").mean(dim=(1, 2)) * ok).mean()
        loss_q = F.binary_cross_entropy_with_logits(ql.float(), iou)
        (loss_box + 0.5 * loss_q).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sch.step()
        if st >= int(steps * 0.6):
            sd = net.state_dict()
            if ema is None:
                ema = {k: v.detach().clone() for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    ema[k] = ema[k].lerp(v.detach(), 0.003) if v.is_floating_point() else v.detach().clone()
        if st % 2000 == 0 or st == steps:
            print(f"[Stage 1c Refiner {mod}] step {st}/{steps} box={loss_box.item():.3f} q={loss_q.item():.3f} ({time.time()-t0:.0f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ema if ema is not None else net.state_dict(), out_path)
    del net, opt, sch, ema, img_t, Q, I
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_path


# ---------------------------------------------------------------------------
# 1D. Inference, Exact PIL Rasterfit, Border Poly (clamped), Single-Truth Geo
# ---------------------------------------------------------------------------
def _raster_pil(v: np.ndarray, w: int, h: int) -> np.ndarray:
    im = Image.new("1", (w, h))
    ImageDraw.Draw(im).polygon([tuple(x) for x in v.tolist()], fill=1, outline=1)
    return np.asarray(im, dtype=bool)


def _build_raster_moves() -> List[np.ndarray]:
    m = []
    for k in range(4):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    a = np.zeros((4, 2), dtype=int)
                    a[k] = (dx, dy)
                    m.append(a)
        for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            a = np.zeros((4, 2), dtype=int)
            a[k] = (dx, dy)
            m.append(a)
        for s in (1, -1, 2, -2):
            for d in ((s, 0), (0, s)):
                a = np.zeros((4, 2), dtype=int)
                a[k] = d
                a[(k + 1) % 4] = d
                m.append(a)
    for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
        m.append(np.tile(np.array(d, dtype=int), (4, 1)))
    return m


RASTER_MOVES = _build_raster_moves()


def rasterfit_quads(mask: np.ndarray, quads: Sequence[np.ndarray], mean_frac: float, lam: float, sweeps: int = 3, maxdev: float = 4.0) -> Tuple[np.ndarray, int, int]:
    H, W = mask.shape
    P = [np.asarray(q, dtype=np.float64) for q in quads]
    V = [np.floor(p - mean_frac + 0.5).astype(int) for p in P]
    cnt = np.zeros((H, W), dtype=np.int16)
    B, R = [], []
    for p, v in zip(P, V):
        x0 = max(0, min(W - 1, int(np.floor(p[:, 0].min())) - 7))
        y0 = max(0, min(H - 1, int(np.floor(p[:, 1].min())) - 7))
        x1 = max(x0 + 1, min(W, int(np.ceil(p[:, 0].max())) + 8))
        y1 = max(y0 + 1, min(H, int(np.ceil(p[:, 1].max())) + 8))
        B.append((x0, y0, x1, y1))
        r = _raster_pil(v - [x0, y0], x1 - x0, y1 - y0)
        R.append(r)
        cnt[y0:y1, x0:x1] += r

    e0 = int(((cnt > 0) != mask).sum())
    for _ in range(sweeps):
        changed = 0
        for i in range(len(P)):
            x0, y0, x1, y1 = B[i]
            w, h = x1 - x0, y1 - y0
            if w < 3 or h < 3:
                continue
            oth = (cnt[y0:y1, x0:x1] - R[i]) > 0
            M = mask[y0:y1, x0:x1]
            gain = np.where(oth, 0, np.where(M, -1, 1)).astype(np.int32)
            v = V[i]
            prior = lambda u: lam * float((np.clip(np.abs(u + mean_frac - P[i]) - 0.5, 0.0, None) ** 2).sum())
            cur = int(gain[R[i]].sum()) + prior(v)
            best_r = R[i]
            for _ in range(12):
                best = (cur, None, None)
                for mv in RASTER_MOVES:
                    u = v + mv
                    if np.abs(u + mean_frac - P[i]).max() > maxdev:
                        continue
                    r = _raster_pil(u - [x0, y0], w, h)
                    e = int(gain[r].sum()) + prior(u)
                    if e < best[0] - 1e-6:
                        best = (e, u, r)
                if best[1] is None:
                    break
                cur, v, best_r = best
            if v is not V[i]:
                cnt[y0:y1, x0:x1] += best_r.astype(np.int16) - R[i].astype(np.int16)
                V[i], R[i] = v, best_r
                changed += 1
        if not changed:
            break
    return np.array(V, dtype=int), e0, int(((cnt > 0) != mask).sum())


def _snap_border(s: np.ndarray, v: np.ndarray, W: int, H: int) -> np.ndarray:
    s = s.copy()
    s[:, 0] = np.where(v[:, 0] >= W - 1, W, np.where(v[:, 0] <= 0, 0, s[:, 0]))
    s[:, 1] = np.where(v[:, 1] >= H - 1, H, np.where(v[:, 1] <= 0, 0, s[:, 1]))
    return s


def _border_poly_clamped(i: int, V: np.ndarray, R: List[np.ndarray], B: List[Tuple[int, int, int, int]], cnt: np.ndarray, mask: np.ndarray, offset: float) -> Optional[np.ndarray]:
    """Border-cut polygon extractor with proper slice clamping (fixes build_geo2.py line 20 bug)."""
    H, W = mask.shape
    v = V[i]
    sz = int(max(v.max(0) - v.min(0))) * 35 // 100 + 6
    x0, y0 = int(max(0, v[:, 0].min() - sz)), int(max(0, v[:, 1].min() - sz))
    x1, y1 = int(min(W, v[:, 0].max() + sz)), int(min(H, v[:, 1].max() + sz))
    touches_v = v[:, 0].min() <= 2 or v[:, 1].min() <= 2 or v[:, 0].max() >= W - 3 or v[:, 1].max() >= H - 3
    if not touches_v or x1 - x0 < 4 or y1 - y0 < 4:
        return None
    full = np.zeros((H, W), dtype=bool)
    bx0, by0, bx1, by1 = B[i]
    cx1, cy1 = min(bx1, W), min(by1, H)
    if cx1 > bx0 and cy1 > by0:
        full[by0:cy1, bx0:cx1] = R[i][: cy1 - by0, : cx1 - bx0]
    own = full[y0:y1, x0:x1]
    oth = (cnt[y0:y1, x0:x1] - own) > 0
    m = mask[y0:y1, x0:x1]
    reg = cv2.morphologyEx((m & ~oth).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(reg, connectivity=4)
    if n < 2:
        return None
    k = np.bincount(lab[own], minlength=n)
    k[0] = 0
    if k.max() == 0:
        return None
    comp = lab == int(k.argmax())
    iou = float((comp & own).sum()) / max(int((comp | own).sum()), 1)
    ra = float(comp.sum()) / max(int(own.sum()), 1)
    ys, xs = np.nonzero(comp)
    touch = (xs.min() + x0 <= 1) or (ys.min() + y0 <= 1) or (xs.max() + x0 >= W - 2) or (ys.max() + y0 >= H - 2)
    if iou > 0.965 or iou < 0.5 or not (0.6 < ra < 1.7) or not touch:
        return None
    cs, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    if float(comp.sum()) / max(float(cv2.contourArea(hull)), 1.0) < 0.9:
        return None
    q = hull.reshape(-1, 2)
    for eps in (1.0, 1.5, 2.0, 3.0):
        cand = cv2.approxPolyDP(hull, eps, True).reshape(-1, 2)
        if len(cand) <= 8:
            q = cand
            break
    if len(q) < 3:
        return None
    q = q + np.array([x0, y0])
    return _snap_border(q.astype(np.float64) + offset, q, W, H)


def _nms_quads(quads: Sequence[np.ndarray], scores: np.ndarray, iou_thr: float = 0.25, cont_thr: float = 0.45) -> List[int]:
    polys = [to_shapely_poly(q) for q in quads]
    valid = [i for i, p in enumerate(polys) if p is not None and p.area >= 20.0]
    if not valid:
        return []
    tree = STRtree([polys[i] for i in valid])
    order = sorted(valid, key=lambda i: -float(scores[i]))
    dead = set()
    keep = []
    for i in order:
        if i in dead:
            continue
        keep.append(i)
        pi = polys[i]
        for loc_j in tree.query(pi):
            j = valid[int(loc_j)]
            if j == i or j in dead:
                continue
            pj = polys[j]
            inter = pi.intersection(pj).area
            if inter <= 0.0:
                continue
            if (inter / max(min(pi.area, pj.area), 1e-6) > cont_thr) or (inter / max(pi.area + pj.area - inter, 1e-6) > iou_thr):
                dead.add(j)
    return keep


@torch.no_grad()
def infer_image_polygons(
    rgb: np.ndarray,
    mod: str,
    lut: np.ndarray,
    det_model: nn.Module,
    unet_model: nn.Module,
    ref_model: CornerRefinerNet,
    cfg: Dict[str, Any],
    device: torch.device,
    ir_area_ref: Optional[float] = None,
) -> List[List[List[float]]]:
    """Generate final raster-exact module polygons for one image (EO or IR)."""
    H, W = rgb.shape[:2]
    fg_thr = int(cfg["stage1_geo"]["fg_threshold"][mod])
    pp = cfg["stage1_geo"]["postprocess"][mod]
    pl = image_planes(rgb, mod, lut)
    mask = rgb.max(axis=-1) > fg_thr

    # 1. Proposals from Mask R-CNN + multi-scale U-Net
    props = predict_maskrcnn_proposals(
        det_model, rgb, mod, max_side=int(cfg["stage1_geo"]["detector"]["max_side"][mod]), device=device
    )
    shrink = float(cfg["stage1_geo"]["unet_splitter"]["shrink_ratio"])
    unet_model.eval()
    for sc in SCALES_UNET[mod]:
        x = make_unet_input(pl, sc, fg_thr)
        uh, uw = x.shape[1:]
        if uh * uw > 1400 * 2100:
            continue
        pad_x = np.pad(x, ((0, 0), (0, -uh % 16), (0, -uw % 16)))
        with autocast_ctx(device):
            p = unet_model(torch.from_numpy(pad_x.astype(np.float32))[None].to(device))
        prob = p.float().sigmoid()[0, :uh, :uw].cpu().numpy()
        b = ((prob > 0.5) & (x[1] > 0.3)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=4)
        for k in range(1, n):
            x0, y0, ww, hh, area = stats[k]
            if area < 12:
                continue
            m = (lab[y0 : y0 + hh, x0 : x0 + ww] == k).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cs:
                continue
            c = (max(cs, key=len).reshape(-1, 2) + np.array([x0, y0], dtype=np.int32)).astype(np.float32)
            if len(c) < 4:
                continue
            s_short = min(cv2.minAreaRect(c)[1]) + 1.0
            if s_short < 4.2 or s_short > 76.8:
                continue
            q = quad_from_contour_lines(c)
            full_s = s_short / max(1.0 - 2.0 * shrink, 0.2)
            g = to_shapely_poly(q)
            if g is None or g.area < 4.0:
                continue
            e = g.buffer(shrink * full_s + 0.5, join_style=2, mitre_limit=3)
            if e.is_empty or e.geom_type != "Polygon":
                continue
            coords = np.asarray(e.exterior.coords)[:-1]
            if len(coords) != 4:
                coords = min_area_quad(coords)
            props.append(order_quad_cw((coords + 0.5) / sc - 0.5))

    valid_props = [q for q in props if (p := to_shapely_poly(q)) is not None and p.area > 25.0]
    if not valid_props:
        return []

    # 2. Corner refinement + quality scoring
    S = int(cfg["stage1_geo"]["corner_refiner"]["crop_size"])
    CTX = float(cfg["stage1_geo"]["corner_refiner"]["context_scale"])
    ss = 2 if mod == "EO" else 1
    cn = _canon(S, CTX, device)[None]
    img_t = torch.from_numpy(pl)[None].to(device)
    ref_model.eval()

    def _refine_pass(q_arr: np.ndarray, iters: int, rots: Tuple[int, ...], sub_ss: int) -> Tuple[np.ndarray, np.ndarray]:
        out = torch.tensor(q_arr, dtype=torch.float32, device=device)
        idx_z = torch.zeros(len(out), dtype=torch.long, device=device)
        Q_sc = torch.zeros(len(out), device=device)
        for it in range(iters + 1):
            for start in range(0, len(out), 256):
                q_b = out[start : start + 256]
                acc = torch.zeros_like(q_b)
                ql_acc = torch.zeros(len(q_b), device=device)
                for r in rots:
                    x_b, H_b = sample_refiner_crops(img_t, idx_z[: len(q_b)], torch.roll(q_b, r, 1), S=S, CTX=CTX, fg_thr=fg_thr, ss=sub_ss)
                    with autocast_ctx(device):
                        d_b, l_b = ref_model(x_b)
                    warped = torch.roll(_warp_pts(H_b, cn + d_b.float()).float(), -r, 1)
                    acc = acc + warped / len(rots)
                    ql_acc = ql_acc + l_b.float().sigmoid() / len(rots)
                if it < iters:
                    finite = torch.isfinite(acc).all(dim=(1, 2))
                    out[start : start + 256] = torch.where(finite[:, None, None], acc, q_b)
                else:
                    Q_sc[start : start + 256] = ql_acc
        return out.cpu().numpy(), Q_sc.cpu().numpy()

    rn, qn = _refine_pass(np.array(valid_props, dtype=np.float32), iters=1, rots=(0,), sub_ss=1)
    keep1 = [k for k in range(len(rn)) if (p := to_shapely_poly(rn[k])) is not None and p.area > 25.0 and qn[k] > 0.35]
    if not keep1:
        return []
    keep1 = [keep1[i] for i in _nms_quads([rn[k] for k in keep1], qn[keep1], iou_thr=0.80, cont_thr=2.0)]
    q4, ql = _refine_pass(rn[keep1], iters=2, rots=(0, 1, 2, 3), sub_ss=ss)

    # Foreground coverage filter
    covs = []
    for q in q4:
        lo = np.maximum(np.floor(q.min(0)).astype(int), 0)
        hi = np.minimum(np.ceil(q.max(0)).astype(int) + 1, [W, H])
        if (hi <= lo).any():
            covs.append(0.0)
            continue
        m = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), dtype=np.uint8)
        cv2.fillPoly(m, [np.round(q - lo).astype(np.int32)], 1)
        covs.append(float(mask[lo[1] : hi[1], lo[0] : hi[0]][m > 0].mean()) if m.sum() else 0.0)
    covs_arr = np.array(covs, dtype=np.float64)

    # 3. Quality + size-prior NMS selection
    qmin = float(pp["qmin"])
    ok_idx = np.flatnonzero((ql >= qmin) & (covs_arr >= 0.80))
    if len(ok_idx) == 0:
        sel_quads: List[np.ndarray] = []
    else:
        Qs, qvals = q4[ok_idx], ql[ok_idx]
        areas = np.array([abs(cv2.contourArea(q.astype(np.float32))) for q in Qs], dtype=np.float64)
        brd = (Qs.min((1, 2)) < 3) | (Qs[:, :, 0].max(1) > W - 4) | (Qs[:, :, 1].max(1) > H - 4)
        if mod == "EO" and ir_area_ref is not None and ir_area_ref > 10.0:
            ref = float(pp["ir_area_ratio"]) * ir_area_ref
            lr = np.log2(np.maximum(areas, 1.0) / ref)
            pen = 0.5 * np.clip(np.abs(lr) - 0.55, 0.0, 4.0)
            ok_b = brd & (lr < 0) & (areas > 0.04 * ref)
            pen[ok_b] = 0.03 * np.clip(-lr[ok_b] - 0.55, 0.0, 4.0)
            sc_v = qvals - pen
            g_idx = np.flatnonzero(sc_v >= 0.35)
            chosen = [g_idx[i] for i in _nms_quads(Qs[g_idx], sc_v[g_idx])] if len(g_idx) else []
        else:
            size_w = float(pp["size_w"])
            chosen = _nms_quads(Qs, qvals)
            for _ in range(2):
                inner_a = areas[[i for i in chosen if not brd[i]]]
                if len(inner_a) < 4 or size_w <= 0:
                    break
                med_a = float(np.median(inner_a))
                pen = size_w * np.clip(np.abs(np.log2(np.maximum(areas, 1.0) / med_a)) - 0.3, 0.0, 2.0)
                pen[brd & (areas < med_a)] = 0.0
                sc_v = qvals - pen
                chosen = _nms_quads(Qs, sc_v)
                if len(inner_a) >= 8:
                    chosen = [i for i in chosen if sc_v[i] >= qmin]
        sel_quads = [Qs[i] for i in chosen]

    # 4. Foreground fill step
    cov_map = np.zeros((H, W), dtype=np.uint8)
    for q in sel_quads:
        cv2.fillPoly(cov_map, [np.floor(q).astype(np.int32)], 1)
    if mod == "EO" and ir_area_ref is not None and ir_area_ref > 10.0:
        med_fill, sz_bounds = float(pp["ir_area_ratio"]) * ir_area_ref, (0.4, 2.2)
    elif len(sel_quads) >= 3:
        med_fill = float(np.median([abs(cv2.contourArea(q.astype(np.float32))) for q in sel_quads]))
        sz_bounds = (0.55, 1.6)
    else:
        med_fill, sz_bounds = None, (0.55, 1.6)

    for i in np.argsort(-ql):
        if ql[i] < 0.20:
            break
        q = q4[i]
        a = abs(cv2.contourArea(q.astype(np.float32)))
        if a < 25.0 or (med_fill is not None and not (sz_bounds[0] < a / med_fill < sz_bounds[1])):
            continue
        m = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(m, [np.floor(q).astype(np.int32)], 1)
        n_px = int(m.sum())
        if n_px == 0:
            continue
        unc = float(((m > 0) & mask & (cov_map == 0)).sum()) / n_px
        if unc >= 0.70:
            sel_quads.append(q)
            cov_map |= m

    if not sel_quads:
        return []

    # 5. Exact PIL mask rasterfit + border_poly + subpixel clipping
    V, _, _ = rasterfit_quads(mask, sel_quads, mean_frac=float(pp["mean_frac"]), lam=float(pp["raster_lam"]))
    cnt = np.zeros((H, W), dtype=np.int16)
    B_list, R_list = [], []
    for v in V:
        x0 = max(0, min(W - 1, int(v[:, 0].min()) - 2))
        y0 = max(0, min(H - 1, int(v[:, 1].min()) - 2))
        x1 = max(x0 + 1, min(W, int(v[:, 0].max()) + 3))
        y1 = max(y0 + 1, min(H, int(v[:, 1].max()) + 3))
        B_list.append((x0, y0, x1, y1))
        r = _raster_pil(v - [x0, y0], x1 - x0, y1 - y0)
        R_list.append(r)
        cnt[y0:y1, x0:x1] += r[: y1 - y0, : x1 - x0]

    lo_f, hi_f = float(pp["frac_clip"][0]), float(pp["frac_clip"][1])
    mid_f = 0.5 * (lo_f + hi_f)
    frame_box = shapely_box(0.0, 0.0, float(W), float(H))
    min_area = float(cfg["stage1_geo"]["postprocess"]["min_poly_area"])
    out_polys: List[List[List[float]]] = []
    for i, (p, v) in enumerate(zip(sel_quads, V)):
        s = _border_poly_clamped(i, V, R_list, B_list, cnt, mask, mid_f)
        if s is None:
            s = _snap_border(np.clip(p, v + lo_f, v + hi_f), v, W, H)
        P = to_shapely_poly(s)
        if P is None:
            P = to_shapely_poly(p)
        if P is None:
            continue
        P = P.intersection(frame_box)
        if P.geom_type == "Polygon" and P.area >= min_area:
            out_polys.append(np.round(np.asarray(P.exterior.coords)[:-1], 2).tolist())
    return out_polys


def _median_ir_module_area(polys: Sequence[Sequence[Sequence[float]]], W: int, H: int) -> Optional[float]:
    if not polys:
        return None
    areas = [abs(cv2.contourArea(np.asarray(p, dtype=np.float32))) for p in polys]
    inner = [
        a for a, p in zip(areas, polys)
        if np.min(p) > 2 and np.asarray(p)[:, 0].max() < W - 3 and np.asarray(p)[:, 1].max() < H - 3
    ]
    return float(np.median(inner)) if len(inner) >= 2 else float(np.percentile(areas, 80))


def run_stage1(cfg: Dict[str, Any], run_dir: Path, mode: str = "full") -> Dict[str, Any]:
    """Execute Stage 1: train detectors/splitter/refiners and produce single-source geo JSONs.

    Always runs IR first so EO can use paired IR module area as a size prior.
    """
    device = resolve_device(cfg)
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    lut = np.load(run_dir / "stage0_prep" / "palette.npz")["lut"]

    out_dir = run_dir / "stage1_geo"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    test_root = resolve_path(cfg["paths"]["test_root"])

    if mode == "dev":
        # Group-disjoint validation on fold_G01G02 (IR) and fold_G01 (EO)
        ir_val_groups = set(cfg["cv"]["ir_folds"]["fold_G01G02"])
        eo_val_groups = set(cfg["cv"]["eo_folds"]["fold_G01"])
        tr_ir = [r for r in manifest["train"]["IR"] if r["group"] not in ir_val_groups]
        va_ir = [r for r in manifest["train"]["IR"] if r["group"] in ir_val_groups]
        tr_eo = [r for r in manifest["train"]["EO"] if r["group"] not in eo_val_groups]
        va_eo = [r for r in manifest["train"]["EO"] if r["group"] in eo_val_groups]
        tag = "dev"
    else:
        tr_ir, va_ir = manifest["train"]["IR"], []
        tr_eo, va_eo = manifest["train"]["EO"], []
        tag = "full"

    # Train models
    unet_ckpt = train_unet_splitter(tr_eo, tr_ir, lut, cfg, device, ckpt_dir / f"unet_{tag}.pt")
    det_ckpts, ref_ckpts = {}, {}
    for mod, recs in (("IR", tr_ir), ("EO", tr_eo)):
        det_ckpts[mod] = train_maskrcnn(recs, mod, cfg, device, ckpt_dir / f"maskrcnn_{mod}_{tag}.pt")
        ref_ckpts[mod] = train_corner_refiner(recs, mod, lut, cfg, device, ckpt_dir / f"refiner_{mod}_{tag}.pt")

    # Inference helper (IR first, then EO with paired IR area ref)
    unet = UNetSplitter().to(device)
    unet.load_state_dict(torch.load(unet_ckpt, map_location=device, weights_only=True))
    unet.eval()

    ir_refs: Dict[str, float] = {}
    outputs: Dict[str, Path] = {}
    metrics_report: Dict[str, Any] = {}

    for mod in ("IR", "EO"):
        det = build_maskrcnn(None).to(device)
        det.load_state_dict(torch.load(det_ckpts[mod], map_location=device, weights_only=True))
        det.eval()
        ref = CornerRefinerNet(S=int(cfg["stage1_geo"]["corner_refiner"]["crop_size"])).to(device)
        ref.load_state_dict(torch.load(ref_ckpts[mod], map_location=device, weights_only=True))
        ref.eval()

        target_items = (
            [(r["image_id"], resolve_path(r["rel_image_path"])) for r in (va_ir if mod == "IR" else va_eo)]
            if mode == "dev"
            else [(k, test_root / k) for k in manifest["test"][mod]]
        )
        geo_path = out_dir / f"geo_{mode}_{mod}.json"
        partial_path = out_dir / f"geo_{mode}_{mod}.partial.json"
        if geo_path.is_file():
            geo_dict = read_json(geo_path)
            if mod == "IR":
                for k, objs in geo_dict.items():
                    rgb_h, rgb_w = read_rgb_image(test_root / k if mode == "full" else resolve_path(k)).shape[:2]
                    area_ref = _median_ir_module_area([o["points"] for o in objs], rgb_w, rgb_h)
                    if area_ref is not None:
                        ir_refs[k] = area_ref
        else:
            geo_dict: Dict[str, List[Dict[str, Any]]] = read_json(partial_path) if partial_path.is_file() else {}
            t_inf = time.time()
            for idx, (k, img_path) in enumerate(target_items, 1):
                if k in geo_dict:
                    if mod == "IR":
                        rgb = read_rgb_image(img_path)
                        H, W = rgb.shape[:2]
                        area_ref = _median_ir_module_area([o["points"] for o in geo_dict[k]], W, H)
                        if area_ref is not None:
                            ir_refs[k] = area_ref
                    continue
                rgb = read_rgb_image(img_path)
                H, W = rgb.shape[:2]
                ir_ref = ir_refs.get(k.replace("/EO/", "/IR/")) if mod == "EO" else None
                polys = infer_image_polygons(rgb, mod, lut, det, unet, ref, cfg, device, ir_area_ref=ir_ref)
                geo_dict[k] = [{"points": p} for p in polys]
                if mod == "IR":
                    area_ref = _median_ir_module_area(polys, W, H)
                    if area_ref is not None:
                        ir_refs[k] = area_ref
                if idx % 50 == 0 or idx == len(target_items):
                    write_json(partial_path, geo_dict, compact=True)
                    print(f"[Stage 1 {mode} {mod}] {idx}/{len(target_items)} frames ({time.time()-t_inf:.0f}s)", flush=True)
            write_json(geo_path, geo_dict, compact=True)
            if partial_path.is_file():
                partial_path.unlink()
        outputs[mod] = geo_path
        del det, ref
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if mode == "dev":
            va_recs = va_ir if mod == "IR" else va_eo
            gt_ag = {r["image_id"]: [{"label": "solar_panel", "points": o["points"]} for o in r["objects"]] for r in va_recs}
            pr_ag = {k: [{"label": "solar_panel", "points": o["points"]} for o in v] for k, v in geo_dict.items()}
            metrics_report[mod] = evaluate_f1_tiou(gt_ag, pr_ag)

    summary = {
        "stage": "stage1_geo",
        "mode": mode,
        "outputs": {k: str(v) for k, v in outputs.items()},
        "sha256": {k: sha256_file(v) for k, v in outputs.items()},
        "dev_metrics": metrics_report,
    }
    write_json(out_dir / f"stage1_{mode}_summary.json", summary)
    print(f"[Stage 1 {mode}] Done.", flush=True)
    return summary
