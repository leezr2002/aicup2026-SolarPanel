"""Clean v3 Unified Multi-View Consensus & Bonferroni-EV Fusion (100% identical on OOF and Test).

Applies the exact same zero-LB, zero-leakage post-scoring formula to BOTH Group-Disjoint OOF
(evaluated by eval_benchmark.py) and Test (fed into Stage 5 & Stage 6):
1. EO Consensus:
   - Log-odds ensemble: 0.45 * logit(EO v3 6ch) + 0.35 * logit(EO v2.1) + 0.20 * logit(EO v1)
   - Extreme-value Bonferroni frame Z-score (alpha=3.0, mad_floor=0.70) equalizing false-positive rate
     across small close-up frames (K~7) and dense wide-area frames (K~90).
   - Unsupervised Stage-2 affine multi-view track averaging across overlapping drone frames.
   - Threshold calibrated strictly on OOF maximizing exact official TIoU_crack (subject to all causes hit).
2. IR Consensus:
   - Log-odds ensemble: 0.65 * logit(IR v3 Sibling-Residual) + 0.35 * logit(IR v2)
   - Border-safe sibling-panel residual Z-score (zeroed on border-truncated partial panels to prevent
     warp-alignment false positives) with Bonferroni-EV correction (alpha=0.5, w_fz=0.50).
   - Unsupervised Stage-2 multi-view track averaging across overlapping drone frames.
   - Physical 1/3-strip bypass-diode routing (detect_bypass_strips) -> exact bypass canonical reason.
   - Threshold calibrated strictly on OOF maximizing exact official TIoU_hotspot (gray & colorized_sim).
"""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .metrics import evaluate_f1_tiou
from .palette import colorize_gray_ir, ir_to_temperature_gray
from .stage0_prep import EO_CATEGORIES, IR_CATEGORIES
from .stage3_eo_v3 import (
    _load_eo_v3_models,
    _logit,
    _predict_eo_v3_6ch,
    _sigmoid,
    compute_eo_sibling_frame_residuals,
)
from .stage4_ir_base import (
    RECT_H,
    RECT_W,
    _calibrate_ir_threshold,
    detect_bypass_strips,
    match_gray_heat_patterns,
)
from .utils import (
    pad_resize_panel,
    read_json,
    read_rgb_image,
    rectify_panel,
    resolve_device,
    resolve_path,
    sha256_file,
    write_json,
)


def compute_bonferroni_frame_z(
    logits: np.ndarray,
    frame_keys: Sequence[str],
    alpha: float = 4.25,
    mad_floor: float = 0.70,
) -> np.ndarray:
    """Centered Extreme-value Bonferroni in-frame Z-score: (v-med)/mad - alpha*(sqrt(2*log(K))-sqrt(2*log(20))) - 4.0."""
    by_img: Dict[str, List[int]] = collections.defaultdict(list)
    for pos, k in enumerate(frame_keys):
        by_img[str(k)].append(pos)
    ev_ref = float(np.sqrt(2.0 * np.log(20.0)))
    out = np.zeros(len(logits), dtype=np.float64)
    for idxs in by_img.values():
        K = len(idxs)
        v = logits[idxs]
        if K < 3:
            out[idxs] = v
            continue
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)) * 1.4826 + mad_floor)
        ev = float(np.sqrt(2.0 * np.log(max(K, 2)))) - ev_ref
        out[idxs] = (v - med) / mad - alpha * ev - 4.0
    return out


def average_by_track(values: np.ndarray, track_ids: np.ndarray) -> np.ndarray:
    """Average per-panel values across all views sharing the same non-negative physical track ID."""
    tids = np.asarray(track_ids, dtype=np.int64).copy()
    next_id = int(tids.max()) + 1 if (tids >= 0).any() else 0
    for i in range(len(tids)):
        if tids[i] < 0:
            tids[i] = next_id
            next_id += 1
    _, inv = np.unique(tids, return_inverse=True)
    cnt = np.bincount(inv)
    return (np.bincount(inv, weights=values) / np.maximum(cnt, 1))[inv]


def _calibrate_eo_consensus(
    records: Sequence[Dict[str, Any]],
    items: Sequence[Tuple[str, int, str]],
    probs: np.ndarray,
    min_hits_per_cause: int = 2,
) -> Dict[str, Any]:
    gt_by_img = {r["image_id"]: r["objects"] for r in records}
    by_img: Dict[str, List[Tuple[int, float]]] = collections.defaultdict(list)
    for pos, (img_id, obj_idx, _) in enumerate(items):
        by_img[img_id].append((obj_idx, float(probs[pos])))

    flat_p, flat_gt, flat_cat = [], [], []
    for r in records:
        pmap = dict(by_img[r["image_id"]])
        for o in r["objects"]:
            flat_p.append(pmap.get(int(o["object_index"]), 0.0))
            is_c = 1 if o["label"] == "crack" else 0
            flat_gt.append(is_c)
            flat_cat.append(o.get("reason_category") if is_c else None)
    fp = np.asarray(flat_p, dtype=np.float64)
    fg = np.asarray(flat_gt, dtype=np.int64)
    cat_masks = {c: np.array([x == c for x in flat_cat], dtype=bool) for c in EO_CATEGORIES}

    cands = sorted(set(np.r_[
        np.linspace(0.05, 0.98, 94),
        np.quantile(probs, np.linspace(0.975, 0.998, 60)),
    ].tolist()))

    ranked = []
    for thr in cands:
        pr = fp >= thr
        tp = int(np.sum(pr & (fg == 1)))
        fp_n = int(np.sum(pr & (fg == 0)))
        fn_n = int(np.sum((~pr) & (fg == 1)))
        f1 = (2.0 * tp) / max(2 * tp + fp_n + fn_n, 1)
        hits = [int(np.sum(pr & m)) for m in cat_masks.values() if m.any()]
        all_ok = int(all(h >= min_hits_per_cause for h in hits)) if hits else 1
        ranked.append(((all_ok, f1, thr), float(thr)))
    ranked.sort(reverse=True)
    verify_thrs = [t for _, t in ranked[:5]]

    best = None
    for thr in verify_thrs:
        pred_by_img: Dict[str, List[Dict[str, Any]]] = {}
        cause_hit: Dict[str, int] = collections.defaultdict(int)
        cause_tot: Dict[str, int] = collections.defaultdict(int)
        for r in records:
            pmap = dict(by_img[r["image_id"]])
            preds = []
            for o in r["objects"]:
                is_cr = pmap.get(int(o["object_index"]), 0.0) >= thr
                preds.append({"label": "crack" if is_cr else "solar_panel", "points": o["points"]})
                if o["label"] == "crack" and o.get("reason_category"):
                    cause_tot[o["reason_category"]] += 1
                    if is_cr:
                        cause_hit[o["reason_category"]] += 1
            pred_by_img[r["image_id"]] = preds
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


def ensure_test_eo_v3_raw_logits(
    cfg: Dict[str, Any],
    v3_dir: Path,
    archs: Sequence[str] = ("efficientnet_v2_s", "convnext_tiny"),
) -> Path:
    """Compute and cache exact raw test logits & cause_probs from the 4 full EO v3 6-ch checkpoints."""
    out_dir = v3_dir / "stage3_eo"
    cache_path = out_dir / "test_eo_v3_raw_logits.npz"
    if cache_path.is_file():
        return cache_path

    ckpt_dir = out_dir / "checkpoints"
    full_ckpts: List[Path] = []
    for arch in archs:
        for s in cfg["stage3_eo"]["seeds"]:
            p = ckpt_dir / f"eo_v3_{arch}_full_s{s}.pt"
            if not p.is_file():
                raise FileNotFoundError(f"Missing full EO v3 checkpoint: {p}")
            full_ckpts.append(p)

    device = resolve_device(cfg)
    geo_eo = read_json(v3_dir / "stage1_geo" / "geo_full_EO.json")
    test_root = resolve_path(cfg["paths"]["test_root"])
    img_sz = int(cfg["stage3_eo"]["image_size"])

    models = _load_eo_v3_models(full_ckpts, device)
    non_empty_keys = [k for k in sorted(geo_eo.keys()) if geo_eo[k]]

    def _prep_frame(k: str) -> Tuple[str, np.ndarray, np.ndarray]:
        objs = geo_eo[k]
        rgb = read_rgb_image(test_root / k)
        frame_crops = [pad_resize_panel(rgb, o["points"], size=img_sz) for o in objs]
        rgb_arr = np.stack(frame_crops, axis=0)
        res_arr = compute_eo_sibling_frame_residuals(frame_crops)
        return k, rgb_arr, res_arr

    keys_all: List[str] = []
    idxs_all: List[int] = []
    logits_all: List[np.ndarray] = []
    cprobs_all: List[np.ndarray] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for fi, (k, rgb_arr, res_arr) in enumerate(pool.map(_prep_frame, non_empty_keys), 1):
            l3, cp3 = _predict_eo_v3_6ch(models, rgb_arr, res_arr, device, batch_size=64)
            n_o = len(rgb_arr)
            keys_all.extend([k] * n_o)
            idxs_all.extend(range(n_o))
            logits_all.append(l3.astype(np.float64))
            cprobs_all.append(cp3.astype(np.float64))
            if fi % 100 == 0 or fi == len(non_empty_keys):
                print(f"[EO v3 Raw Test Logits] {fi}/{len(non_empty_keys)} frames ({len(keys_all)} panels, {time.time()-t0:.0f}s)", flush=True)
    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()

    np.savez(
        cache_path,
        key=np.array(keys_all),
        idx=np.array(idxs_all, dtype=np.int64),
        logit_v3=np.concatenate(logits_all, axis=0),
        cause_probs=np.concatenate(cprobs_all, axis=0),
    )
    print(f"[EO v3 Raw Test Logits] Saved {len(keys_all)} exact 6-ch logits -> {cache_path}", flush=True)
    return cache_path


def apply_eo_v3_consensus(
    cfg: Dict[str, Any],
    v1_dir: Path,
    v2_dir: Path,
    v3_dir: Path,
    alpha: float = 4.25,
    mad_floor: float = 0.70,
) -> Dict[str, Any]:
    """Apply unified EO v3+v2.1+v1 Bonferroni-EV + Multi-View Track Consensus to BOTH OOF and Test."""
    manifest = read_json(v3_dir / "stage0_prep" / "manifest.json")
    bank_eo = read_json(v3_dir / "stage0_prep" / "reason_bank.json")["full"]["EO"]
    eo_recs = manifest["train"]["EO"]

    out_dir = v3_dir / "stage3_eo"
    raw_oof_p = out_dir / "eo_oof_scores_raw_v3.npz"
    if not raw_oof_p.is_file():
        shutil.copy2(out_dir / "eo_oof_scores.npz", raw_oof_p)

    d1 = np.load(v1_dir / "stage3_eo" / "eo_oof_scores.npz")
    d21 = np.load(v2_dir / "stage3_eo_v21" / "eo_oof_scores.npz")
    d3 = np.load(raw_oof_p)
    items = read_json(out_dir / "eo_train_meta.json")["items"]
    tr_oof = np.load(out_dir / "eo_oof_tracks.npy")

    l1 = _logit(d1["probs"])
    l21 = _logit(d21["probs"])
    l3 = d3["logit_v3"]
    base_oof = 0.45 * l3 + 0.35 * l21 + 0.20 * l1
    z_oof = compute_bonferroni_frame_z(base_oof, [it[0] for it in items], alpha=alpha, mad_floor=mad_floor)
    tr_z_oof = average_by_track(z_oof, tr_oof)
    prob_oof = _sigmoid(tr_z_oof)
    cp_oof = 0.50 * d3["cause_probs"] + 0.35 * d21["cause_probs"] + 0.15 * d1["cause_probs"]

    calib = _calibrate_eo_consensus(eo_recs, items, prob_oof, min_hits_per_cause=2)
    thr = float(calib["threshold"])

    np.savez(
        out_dir / "eo_oof_scores.npz",
        probs=prob_oof,
        logit_v3=l3,
        logit_comb=tr_z_oof,
        cause_probs=cp_oof,
        labels=d1["labels"],
        cat_ids=d1["cat_ids"],
        groups=d1["groups"],
    )
    write_json(out_dir / "eo_cv_calibration.json", calib)

    # Apply EXACT SAME formula to Test EO using exact raw 6-ch logits!
    geo_eo = read_json(v3_dir / "stage1_geo" / "geo_full_EO.json")
    p1_t = read_json(v1_dir / "stage3_eo" / "pred_eo.json")
    p21_t = read_json(v2_dir / "stage3_eo_v21" / "pred_eo.json")
    raw_test_p = ensure_test_eo_v3_raw_logits(cfg, v3_dir)
    rt = np.load(raw_test_p)
    raw_l3_map = {(str(k), int(i)): float(v) for k, i, v in zip(rt["key"], rt["idx"], rt["logit_v3"])}
    raw_cp_map = {(str(k), int(i)): cp for k, i, cp in zip(rt["key"], rt["idx"], rt["cause_probs"])}

    tr_test = np.load(v3_dir / "stage2_track" / "tracks_full_eo.npz")
    tr_lookup = {(str(k), int(i)): int(t) for k, i, t in zip(tr_test["key"], tr_test["idx"], tr_test["T"])}

    t_keys, t_idxs, t_tids, t_l1, t_l21, t_l3 = [], [], [], [], [], []
    for k in sorted(geo_eo.keys()):
        objs = geo_eo[k]
        for i in range(len(objs)):
            t_keys.append(k)
            t_idxs.append(i)
            t_tids.append(tr_lookup.get((k, i), -1))
            t_l1.append(_logit(np.array([float(p1_t[k][i].get("_prob", 0.02))]))[0])
            t_l21.append(_logit(np.array([float(p21_t[k][i].get("_prob", 0.03))]))[0])
            t_l3.append(raw_l3_map[(k, i)])

    t_l1_a = np.asarray(t_l1, dtype=np.float64)
    t_l21_a = np.asarray(t_l21, dtype=np.float64)
    t_l3_a = np.asarray(t_l3, dtype=np.float64)
    base_t = 0.45 * t_l3_a + 0.35 * t_l21_a + 0.20 * t_l1_a
    z_t = compute_bonferroni_frame_z(base_t, t_keys, alpha=alpha, mad_floor=mad_floor)
    tr_z_t = average_by_track(z_t, np.asarray(t_tids, dtype=np.int64))
    prob_t = _sigmoid(tr_z_t)

    pred_eo: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_eo.keys())}
    n_crack = 0
    for pos, (k, i) in enumerate(zip(t_keys, t_idxs)):
        o = geo_eo[k][i]
        p = float(prob_t[pos])
        if p >= thr:
            cp = raw_cp_map[(k, i)]
            cat = EO_CATEGORIES[int(np.argmax(cp))]
            reason = bank_eo["categories"].get(cat, bank_eo["fallback"]["crack"])["canonical_reason"]
            pred_eo[k].append({"label": "crack", "points": o["points"], "reason": reason, "_prob": round(p, 5), "_cat": cat})
            n_crack += 1
        else:
            pred_eo[k].append({"label": "solar_panel", "points": o["points"], "_prob": round(p, 5)})

    pred_path = out_dir / "pred_eo.json"
    write_json(pred_path, pred_eo, compact=True)
    summary = {
        "stage": "stage3_eo_v3_consensus",
        "alpha": alpha,
        "mad_floor": mad_floor,
        "calibration": calib,
        "test_crack_count": n_crack,
        "pred_sha256": sha256_file(pred_path),
    }
    write_json(out_dir / "stage3_full_summary.json", summary)
    print(f"[EO v3 Consensus] thr={thr:.4f} OOF TIoU_crack={calib['oof_TIoU_crack']:.4f} recalls={calib['per_cause_recall']} | test cracks={n_crack}", flush=True)
    return summary


def _gate_ir_cause_probs_by_strip(cprobs: np.ndarray, is_strip: np.ndarray) -> np.ndarray:
    """Physically gate IR bypass-diode cause probability using 1/3-strip geometry (identical OOF & Test)."""
    byp_idx = IR_CATEGORIES.index("hotspot_bypass")
    other_idxs = [i for i in range(len(IR_CATEGORIES)) if i != byp_idx]
    out = np.asarray(cprobs, dtype=np.float64).copy()
    st = np.asarray(is_strip, dtype=bool)
    out[st, :] = 0.0
    out[st, byp_idx] = 1.0
    non_st = ~st
    out[non_st, byp_idx] = 0.0
    rem = out[non_st][:, other_idxs].sum(axis=1, keepdims=True)
    norm_other = np.where(rem > 1e-8, out[non_st][:, other_idxs] / np.maximum(rem, 1e-8), 1.0 / len(other_idxs))
    for j, oi in enumerate(other_idxs):
        out[non_st, oi] = norm_other[:, j]
    return out


def apply_ir_v3_consensus(
    cfg: Dict[str, Any],
    v1_dir: Path,
    v2_dir: Path,
    v3_dir: Path,
    alpha_gray: float = 0.5,
    alpha_col: float = 0.85,
    w_fz: float = 0.60,
    w_nn: float = 0.85,
) -> Dict[str, Any]:
    """Apply unified Border-Safe Sibling-Residual + Multi-View Track Consensus to BOTH IR OOF and Test."""
    device = resolve_device(cfg)
    manifest = read_json(v3_dir / "stage0_prep" / "manifest.json")
    bank_ir = read_json(v3_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    ir_recs = manifest["train"]["IR"]
    icfg = cfg["stage4_ir_base"]

    out_dir = v3_dir / "stage4_ir_base"
    raw_ir_oof_p = out_dir / "ir_oof_scores_raw_v3.npz"
    if not raw_ir_oof_p.is_file():
        shutil.copy2(out_dir / "ir_oof_scores.npz", raw_ir_oof_p)
    raw_base_p = out_dir / "base_ir_scores_raw_v3.npz"
    if not raw_base_p.is_file():
        shutil.copy2(out_dir / "base_ir_scores.npz", raw_base_p)

    d3 = np.load(raw_ir_oof_p)
    d2 = np.load(v2_dir / "stage4_ir_base" / "ir_oof_scores.npz")
    tr_ir = np.load(out_dir / "ir_oof_tracks.npy")
    items = read_json(out_dir / "ir_train_meta.json")["items"]

    pos_map = {(img, int(oi)): pos for pos, (img, oi, _) in enumerate(items)}
    is_trunc = np.zeros(len(items), dtype=bool)
    n_in_f = np.zeros(len(items), dtype=np.float64)
    for r in ir_recs:
        W, H = r.get("image_width", 640), r.get("image_height", 512)
        K = len(r["objects"])
        for o in r["objects"]:
            pos = pos_map[(r["image_id"], int(o["object_index"]))]
            n_in_f[pos] = K
            pts = np.asarray(o["points"], dtype=np.float32)
            if pts[:, 0].min() < 6 or pts[:, 1].min() < 6 or pts[:, 0].max() > W - 6 or pts[:, 1].max() > H - 6:
                is_trunc[pos] = True

    ev_i = np.sqrt(2.0 * np.log(np.maximum(n_in_f, 2.0)))
    v2_lg = 0.40 * d2["la_gray"] + 0.60 * d2["lb_gray"]
    v2_lc = 0.35 * d2["la_colsim"] + 0.65 * d2["lb_colsim"]

    fz_g_c = np.where(is_trunc, 0.0, np.clip(d3["fz_gray"] - alpha_gray * ev_i, -4.0, 10.0))
    fz_c_c = np.where(is_trunc, 0.0, np.clip(d3["fz_colsim"] - alpha_col * ev_i, -4.0, 10.0))

    sc_g_single = w_nn * (0.65 * d3["la_gray"] + 0.35 * v2_lg) + w_fz * fz_g_c
    sc_c_single = w_nn * (0.65 * d3["la_colsim"] + 0.35 * v2_lc) + w_fz * fz_c_c

    sc_g = average_by_track(sc_g_single, tr_ir)
    sc_c = average_by_track(sc_c_single, tr_ir)
    prob_g = _sigmoid(sc_g)
    prob_c = _sigmoid(sc_c)

    calib_g = _calibrate_ir_threshold(ir_recs, items, prob_g)
    calib_c = _calibrate_ir_threshold(ir_recs, items, prob_c)

    cp_g_gated = _gate_ir_cause_probs_by_strip(d3["cprobs_gray"], d3["tr_is_strip"])
    cp_c_gated = _gate_ir_cause_probs_by_strip(d3["cprobs_colsim"], d3["tr_is_strip"])

    np.savez(
        out_dir / "ir_oof_scores.npz",
        la_gray=d3["la_gray"],
        lb_gray=sc_g,
        la_colsim=d3["la_colsim"],
        lb_colsim=sc_c,
        prob_gray=prob_g,
        prob_colsim=prob_c,
        fz_gray=d3["fz_gray"],
        fz_colsim=d3["fz_colsim"],
        tr_is_strip=d3["tr_is_strip"],
        cprobs_gray=cp_g_gated,
        cprobs_colsim=cp_c_gated,
        labels=d3["labels"],
        cat_ids=d3["cat_ids"],
        groups=d3["groups"],
    )
    write_json(out_dir / "ir_cv_calibration.json", {"gray": calib_g, "colorized_sim": calib_c})

    # Apply EXACT SAME border-safe + Bonferroni-EV formula to Test IR base_ir_scores.npz & pred_ir_gray.json!
    geo_ir = read_json(v3_dir / "stage1_geo" / "geo_full_IR.json")
    b3 = np.load(raw_base_p)
    b2 = np.load(v2_dir / "stage4_ir_base" / "base_ir_scores.npz")
    b2_map = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(b2["key"], b2["idx"]))}

    keys_t = [str(k) for k in b3["key"]]
    idxs_t = b3["idx"].astype(np.int64)
    is_col_t = b3["is_colored"].astype(bool)
    l3_raw_t = b3["logit_v3_raw"].astype(np.float64)
    fz_raw_t = b3["fz_sib"].astype(np.float64)
    cp_t = b3["cause_probs"].astype(np.float64)

    is_trunc_t = np.zeros(len(keys_t), dtype=bool)
    n_f_t = np.zeros(len(keys_t), dtype=np.float64)
    v2_l_t = np.zeros(len(keys_t), dtype=np.float64)
    for pos, (k, i) in enumerate(zip(keys_t, idxs_t)):
        objs = geo_ir[k]
        n_f_t[pos] = len(objs)
        pts = np.asarray(objs[int(i)]["points"], dtype=np.float32)
        if pts[:, 0].min() < 6 or pts[:, 1].min() < 6 or pts[:, 0].max() > 634 or pts[:, 1].max() > 506:
            is_trunc_t[pos] = True
        p2 = b2_map[(k, int(i))]
        wa = 0.35 if is_col_t[pos] else 0.40
        v2_l_t[pos] = wa * float(b2["logit_a"][p2]) + (1.0 - wa) * float(b2["logit_b"][p2])

    ev_t = np.sqrt(2.0 * np.log(np.maximum(n_f_t, 2.0)))
    alpha_t = np.where(is_col_t, alpha_col, alpha_gray)
    fz_t_c = np.where(is_trunc_t, 0.0, np.clip(fz_raw_t - alpha_t * ev_t, -4.0, 10.0))
    sc_t_single = w_nn * (0.65 * l3_raw_t + 0.35 * v2_l_t) + w_fz * fz_t_c

    # Average gray tracks (colored modules are averaged inside Stage 5!)
    gt_npz = np.load(v3_dir / "stage2_track" / "tracks_full_gray.npz")
    tr_gray_map = {(str(k), int(i)): int(t) for k, i, t in zip(gt_npz["key"], gt_npz["idx"], gt_npz["T"])}
    gray_pos = np.flatnonzero(~is_col_t)
    g_tids = np.array([tr_gray_map.get((keys_t[p], int(idxs_t[p])), -1) for p in gray_pos], dtype=np.int64)
    sc_t_final = sc_t_single.copy()
    sc_t_final[gray_pos] = average_by_track(sc_t_single[gray_pos], g_tids)
    prob_t = _sigmoid(sc_t_final)

    np.savez(
        out_dir / "base_ir_scores.npz",
        key=b3["key"],
        idx=b3["idx"],
        is_colored=is_col_t,
        logit_a=sc_t_final,
        logit_b=sc_t_final,
        logit_v3_raw=l3_raw_t,
        fz_sib=fz_raw_t,
        prob=prob_t,
        cause_probs=cp_t,
    )

    # Rebuild pred_ir_gray.json with updated track-consensus scores + calibrated thr_gray + physical strip & heat lookup
    colored_set = set(manifest["test"]["IR_colored"])
    test_root = resolve_path(cfg["paths"]["test_root"])
    lut = np.load(v3_dir / "stage0_prep" / "palette.npz")["lut"]
    rect_gray_tr = np.load(v1_dir / "stage4_ir_base" / "ir_train_rect.npy", mmap_mode="r")
    gr_rules = icfg["gray_rules"]
    tol1, tol2 = float(gr_rules["strip_pos_thirds_tol"][0]), float(gr_rules["strip_pos_thirds_tol"][1])
    thr_gray = float(calib_g["threshold"])

    gray_rect_crops, gray_keys, gray_idxs, gray_scores, gray_cprobs = [], [], [], [], []
    score_map = {(keys_t[p], int(idxs_t[p])): p for p in range(len(keys_t))}
    for k in sorted(geo_ir.keys()):
        if k in colored_set or not geo_ir[k]:
            continue
        rgb = read_rgb_image(test_root / k)
        g_inv, _ = ir_to_temperature_gray(rgb, lut)
        for i, o in enumerate(geo_ir[k]):
            rg, _ = rectify_panel(g_inv, o["points"], RECT_H, RECT_W)
            gray_rect_crops.append(rg)
            gray_keys.append(k)
            gray_idxs.append(i)
            p_idx = score_map[(k, i)]
            gray_scores.append(float(prob_t[p_idx]))
            gray_cprobs.append(cp_t[p_idx])

    pred_gray: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_ir.keys()) if k not in colored_set}
    if gray_rect_crops:
        g_crops_arr = np.stack(gray_rect_crops, axis=0)
        g_tracks = np.array([tr_gray_map.get((k, i), -(pos + 1)) for pos, (k, i) in enumerate(zip(gray_keys, gray_idxs))], dtype=np.int64)
        next_tid = int(g_tracks.max()) + 1 if (g_tracks >= 0).any() else 0
        for pos in range(len(g_tracks)):
            if g_tracks[pos] < 0:
                g_tracks[pos] = next_tid
                next_tid += 1

        g_prob = np.asarray(gray_scores, dtype=np.float64)
        g_cprob = np.stack(gray_cprobs, axis=0)
        S_strip = detect_bypass_strips(g_crops_arr, device)
        is_strip = (
            (S_strip[:, 0] > float(gr_rules["strip_score_thr"]))
            & (S_strip[:, 3] >= float(gr_rules["strip_step_thr"]))
            & ((np.abs(S_strip[:, 2] - 1.0 / 3.0) < tol1) | (np.abs(S_strip[:, 2] - 2.0 / 3.0) < tol2))
        )
        hm = match_gray_heat_patterns(rect_gray_tr, d3["labels"], d3["groups"], g_crops_arr, g_tracks, device)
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
        keep_hot = is_strip | match_hot | (g_prob >= thr_gray)

        for pos, (k, i) in enumerate(zip(gray_keys, gray_idxs)):
            o = geo_ir[k][i]
            if keep_hot[pos]:
                if is_strip[pos]:
                    cat = "hotspot_bypass"
                elif is_g04_crack[pos]:
                    cat = "hotspot_module_crack"
                else:
                    # Non-strip panels physically cannot be 1/3-strip bypass diodes
                    byp_i = IR_CATEGORIES.index("hotspot_bypass")
                    other_i = [ii for ii in range(len(IR_CATEGORIES)) if ii != byp_i]
                    cat = IR_CATEGORIES[other_i[int(np.argmax(g_cprob[pos, other_i]))]]
                reason = bank_ir["categories"].get(cat, bank_ir["fallback"]["hotspot"])["canonical_reason"]
                pred_gray[k].append({
                    "label": "hotspot", "points": o["points"], "reason": reason,
                    "_track_id": int(g_tracks[pos]), "_cat": cat, "_prob": round(float(g_prob[pos]), 5),
                })
            else:
                pred_gray[k].append({
                    "label": "solar_panel", "points": o["points"],
                    "_track_id": int(g_tracks[pos]), "_prob": round(float(g_prob[pos]), 5),
                })

    pred_gray_path = out_dir / "pred_ir_gray.json"
    write_json(pred_gray_path, pred_gray, compact=True)
    n_gray_hot = sum(1 for v in pred_gray.values() for o in v if o["label"] == "hotspot")
    col_over_thr = int((prob_t[is_col_t] >= float(calib_c["threshold"])).sum())
    summary = {
        "stage": "stage4_ir_v3_consensus",
        "calib_gray": calib_g,
        "calib_colsim": calib_c,
        "gray_hot_count": n_gray_hot,
        "colored_base_over_thr": col_over_thr,
        "pred_gray_sha256": sha256_file(pred_gray_path),
    }
    write_json(out_dir / "stage4_full_summary.json", summary)
    print(
        f"[IR v3 Consensus] gray TIoU_hot={calib_g['oof_TIoU_hotspot']:.4f} (thr={thr_gray:.4f}) test_gray={n_gray_hot} "
        f"| colsim TIoU_hot={calib_c['oof_TIoU_hotspot']:.4f} (thr={calib_c['threshold']:.4f}) test_col_base={col_over_thr}",
        flush=True,
    )
    return summary


def apply_eo_v4_consensus(
    cfg: Dict[str, Any],
    v1_dir: Path,
    v2_dir: Path,
    v3_dir: Path,
    v4_models_dir: Path,
    dst_dir: Path,
    weights: Tuple[float, float, float, float] = (0.70, 0.20, 0.10, 0.0),
    alpha: float = 3.0,
    mad_floor: float = 0.70,
) -> Dict[str, Any]:
    """Apply unified EO v4+v3+v2.1+v1 Centered Bonferroni-EV + Multi-View Track Consensus (100% identical OOF & Test)."""
    w4, w3, w21, w1 = [float(x) for x in weights]
    manifest = read_json(dst_dir / "stage0_prep" / "manifest.json")
    bank_eo = read_json(dst_dir / "stage0_prep" / "reason_bank.json")["full"]["EO"]
    eo_recs = manifest["train"]["EO"]

    out_dir = dst_dir / "stage3_eo"
    out_dir.mkdir(parents=True, exist_ok=True)
    d1 = np.load(v1_dir / "stage3_eo" / "eo_oof_scores.npz")
    d21 = np.load(v2_dir / "stage3_eo_v21" / "eo_oof_scores.npz")
    d3 = np.load(v3_dir / "stage3_eo" / "eo_oof_scores_raw_v3.npz")
    d4 = np.load(v4_models_dir / "stage3_eo_v4" / "eo_v4_oof_raw.npz")
    items = read_json(out_dir / "eo_train_meta.json")["items"]
    tr_oof = np.load(out_dir / "eo_oof_tracks.npy")

    l1 = _logit(d1["probs"])
    l21 = _logit(d21["probs"])
    l3 = d3["logit_v3"]
    l4 = d4["logit_v4"]

    base_oof = w4 * l4 + w3 * l3 + w21 * l21 + w1 * l1
    z_oof = compute_bonferroni_frame_z(base_oof, [it[0] for it in items], alpha=alpha, mad_floor=mad_floor)
    tr_z_oof = average_by_track(z_oof, tr_oof)
    prob_oof = _sigmoid(tr_z_oof)
    cp_oof = w4 * d4["cause_probs"] + w3 * d3["cause_probs"] + w21 * d21["cause_probs"] + w1 * d1["cause_probs"]

    calib = _calibrate_eo_consensus(eo_recs, items, prob_oof, min_hits_per_cause=2)
    thr = float(calib["threshold"])

    np.savez(
        out_dir / "eo_oof_scores.npz",
        probs=prob_oof,
        logit_v4=l4,
        logit_v3=l3,
        logit_comb=tr_z_oof,
        cause_probs=cp_oof,
        labels=d1["labels"],
        cat_ids=d1["cat_ids"],
        groups=d1["groups"],
    )
    write_json(out_dir / "eo_cv_calibration.json", calib)

    # Apply EXACT SAME formula to Test EO using exact raw logits!
    geo_eo = read_json(dst_dir / "stage1_geo" / "geo_full_EO.json")
    p1_t = read_json(v1_dir / "stage3_eo" / "pred_eo.json")
    p21_t = read_json(v2_dir / "stage3_eo_v21" / "pred_eo.json")
    rt3 = np.load(v3_dir / "stage3_eo" / "test_eo_v3_raw_logits.npz")
    rt4 = np.load(v4_models_dir / "stage3_eo_v4" / "test_eo_v4_raw_logits.npz")
    l3_map = {(str(k), int(i)): float(v) for k, i, v in zip(rt3["key"], rt3["idx"], rt3["logit_v3"])}
    l4_map = {(str(k), int(i)): float(v) for k, i, v in zip(rt4["key"], rt4["idx"], rt4["logit_v4"])}
    cp4_map = {(str(k), int(i)): cp for k, i, cp in zip(rt4["key"], rt4["idx"], rt4["cause_probs"])}

    tr_test = np.load(dst_dir / "stage2_track" / "tracks_full_eo.npz")
    tr_lookup = {(str(k), int(i)): int(t) for k, i, t in zip(tr_test["key"], tr_test["idx"], tr_test["T"])}

    t_keys, t_idxs, t_tids, t_l1, t_l21, t_l3, t_l4 = [], [], [], [], [], [], []
    for k in sorted(geo_eo.keys()):
        objs = geo_eo[k]
        for i in range(len(objs)):
            t_keys.append(k)
            t_idxs.append(i)
            t_tids.append(tr_lookup.get((k, i), -1))
            t_l1.append(_logit(np.array([float(p1_t[k][i].get("_prob", 0.02))]))[0])
            t_l21.append(_logit(np.array([float(p21_t[k][i].get("_prob", 0.03))]))[0])
            t_l3.append(l3_map[(k, i)])
            t_l4.append(l4_map[(k, i)])

    base_t = (
        w4 * np.asarray(t_l4, dtype=np.float64)
        + w3 * np.asarray(t_l3, dtype=np.float64)
        + w21 * np.asarray(t_l21, dtype=np.float64)
        + w1 * np.asarray(t_l1, dtype=np.float64)
    )
    z_t = compute_bonferroni_frame_z(base_t, t_keys, alpha=alpha, mad_floor=mad_floor)
    tr_z_t = average_by_track(z_t, np.asarray(t_tids, dtype=np.int64))
    prob_t = _sigmoid(tr_z_t)

    pred_eo: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_eo.keys())}
    n_crack = 0
    for pos, (k, i) in enumerate(zip(t_keys, t_idxs)):
        o = geo_eo[k][i]
        p = float(prob_t[pos])
        if p >= thr:
            cp = cp4_map[(k, i)]
            cat = EO_CATEGORIES[int(np.argmax(cp))]
            reason = bank_eo["categories"].get(cat, bank_eo["fallback"]["crack"])["canonical_reason"]
            pred_eo[k].append({"label": "crack", "points": o["points"], "reason": reason, "_prob": round(p, 5), "_cat": cat})
            n_crack += 1
        else:
            pred_eo[k].append({"label": "solar_panel", "points": o["points"], "_prob": round(p, 5)})

    pred_path = out_dir / "pred_eo.json"
    write_json(pred_path, pred_eo, compact=True)
    summary = {
        "stage": "stage3_eo_v4_consensus",
        "weights": list(weights),
        "alpha": alpha,
        "mad_floor": mad_floor,
        "calibration": calib,
        "test_crack_count": n_crack,
        "pred_sha256": sha256_file(pred_path),
    }
    write_json(out_dir / "stage3_full_summary.json", summary)
    print(f"[EO v4 Consensus] w={weights} a={alpha} thr={thr:.4f} OOF TIoU_crack={calib['oof_TIoU_crack']:.4f} recalls={calib['per_cause_recall']} | test cracks={n_crack}", flush=True)
    return summary


def _compute_ir_frame_er_and_dp99(crops_u8_list: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dimensionless full-res edge_ratio and in-frame dp99 Z-score for all K rectified IR panels in ONE frame."""
    K = len(crops_u8_list)
    crops = np.stack([np.asarray(c, dtype=np.float32) for c in crops_u8_list], axis=0)
    H, W = crops.shape[1:]
    inter = crops[:, 6:-6, 4:-4]
    meds = np.median(inter.reshape(K, -1), axis=1)
    p99s = np.quantile(inter.reshape(K, -1), 0.99, axis=1)
    cz = crops - meds[:, None, None]
    if K >= 4:
        M0 = np.median(cz, axis=0)
        M180 = M0[::-1, ::-1]
        R0 = cz - M0[None]
        R180 = cz - M180[None]
        e0 = np.abs(R0[:, 12:-12, 8:-8]).mean(axis=(1, 2))
        e1 = np.abs(R180[:, 12:-12, 8:-8]).mean(axis=(1, 2))
        R = np.where((e0 <= e1)[:, None, None], R0, R180)
    else:
        R = cz

    bmask = np.ones((H, W), dtype=bool)
    bmask[16:-16, 10:-10] = False
    er = np.zeros(K, dtype=np.float32)
    for k in range(K):
        rk = R[k]
        core_mx = float(rk[16:-16, 10:-10].max())
        edge_mx = float(rk[bmask].max())
        er[k] = edge_mx / (max(core_mx, 0.0) + 8.0)

    dp99 = p99s - meds
    if K >= 3:
        fm = float(np.median(dp99))
        fmad = float(np.median(np.abs(dp99 - fm)) * 1.4826 + 3.0)
        fz_dp99 = (dp99 - fm) / fmad
    else:
        fz_dp99 = np.zeros(K, dtype=np.float32)
    return er, fz_dp99.astype(np.float32)


def apply_ir_v4_consensus(
    cfg: Dict[str, Any],
    v1_dir: Path,
    v2_dir: Path,
    dst_dir: Path,
    alpha_gray: float = 0.3,
    alpha_col: float = 0.8,
    w_fz: float = 0.55,
    w_nn: float = 0.85,
    w_dp: float = 0.30,
    pen_er_gray: float = 2.0,
    pen_er_col: float = 0.0,
    er_thr: float = 1.70,
) -> Dict[str, Any]:
    """Clean v4 IR Consensus adding dimensionless full-res edge_ratio + dp99 + physical strip gating (identical OOF & Test)."""
    device = resolve_device(cfg)
    manifest = read_json(dst_dir / "stage0_prep" / "manifest.json")
    bank_ir = read_json(dst_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    ir_recs = manifest["train"]["IR"]
    icfg = cfg["stage4_ir_base"]
    pal = np.load(dst_dir / "stage0_prep" / "palette.npz")
    palette_rgb, lut = pal["palette_rgb"], pal["lut"]

    out_dir = dst_dir / "stage4_ir_base"
    raw_ir_oof_p = out_dir / "ir_oof_scores_raw_v3.npz"
    raw_base_p = out_dir / "base_ir_scores_raw_v3.npz"
    d3 = np.load(raw_ir_oof_p)
    d2 = np.load(v2_dir / "stage4_ir_base" / "ir_oof_scores.npz")
    tr_ir = np.load(out_dir / "ir_oof_tracks.npy")
    items = read_json(out_dir / "ir_train_meta.json")["items"]
    rect_gray_tr = np.load(v1_dir / "stage4_ir_base" / "ir_train_rect.npy", mmap_mode="r")

    # Compute exact full-res er and fz_dp99 on OOF (gray + whole-frame colsim)
    rec_map = {r["image_id"]: r for r in ir_recs}
    by_img: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)
    for pos, (img_id, oi, _) in enumerate(items):
        by_img[img_id].append((pos, int(oi)))

    N = len(items)
    er_g = np.zeros(N, dtype=np.float64)
    dp_g = np.zeros(N, dtype=np.float64)
    er_c = np.zeros(N, dtype=np.float64)
    dp_c = np.zeros(N, dtype=np.float64)
    is_trunc = np.zeros(N, dtype=bool)
    n_in_f = np.zeros(N, dtype=np.float64)
    rng_c = np.random.default_rng(2026 + 777)

    for img_id, pairs in by_img.items():
        r = rec_map[img_id]
        W, H = r.get("image_width", 640), r.get("image_height", 512)
        omap = {int(o["object_index"]): o["points"] for o in r["objects"]}
        crops_g = [np.asarray(rect_gray_tr[pos]) for pos, _ in pairs]
        eg, dpg = _compute_ir_frame_er_and_dp99(crops_g)

        cat_fg = np.concatenate([c[6:-6, 4:-4].reshape(-1)[::4] for c in crops_g])
        p1, p99 = np.percentile(cat_fg, [1.0, 99.5])
        span = max(float(p99 - p1), 15.0)
        crops_c = []
        for c in crops_g:
            gn = np.clip((c.astype(np.float32) - p1) / span * 255.0, 0.0, 255.0).astype(np.uint8)
            rgb_sim = colorize_gray_ir(gn, palette_rgb, rng_c)
            g_rec, _ = ir_to_temperature_gray(rgb_sim, lut)
            crops_c.append(g_rec)
        ec, dpc = _compute_ir_frame_er_and_dp99(crops_c)

        K = len(pairs)
        for ki, (pos, oi) in enumerate(pairs):
            n_in_f[pos] = K
            pts = np.asarray(omap[oi], dtype=np.float32)
            if pts[:, 0].min() < 6 or pts[:, 1].min() < 6 or pts[:, 0].max() > W - 6 or pts[:, 1].max() > H - 6:
                is_trunc[pos] = True
            er_g[pos] = eg[ki]; dp_g[pos] = dpg[ki]
            er_c[pos] = ec[ki]; dp_c[pos] = dpc[ki]

    ev_i = np.sqrt(2.0 * np.log(np.maximum(n_in_f, 2.0)))
    v2_lg = 0.40 * d2["la_gray"] + 0.60 * d2["lb_gray"]
    v2_lc = 0.35 * d2["la_colsim"] + 0.65 * d2["lb_colsim"]

    fz_g_c = np.where(is_trunc, 0.0, np.clip(d3["fz_gray"] - alpha_gray * ev_i, -4.0, 10.0))
    fz_c_c = np.where(is_trunc, 0.0, np.clip(d3["fz_colsim"] - alpha_col * ev_i, -4.0, 10.0))
    dp_g_c = np.where(is_trunc, 0.0, np.clip(dp_g - alpha_gray * ev_i, -3.0, 10.0))
    dp_c_c = np.where(is_trunc, 0.0, np.clip(dp_c - alpha_col * ev_i, -3.0, 10.0))
    eg_pen = pen_er_gray * np.maximum(er_g - er_thr, 0.0)
    ec_pen = pen_er_col * np.maximum(er_c - er_thr, 0.0)

    sc_g_single = w_nn * (0.65 * d3["la_gray"] + 0.35 * v2_lg) + w_fz * fz_g_c + w_dp * dp_g_c - eg_pen
    sc_c_single = w_nn * (0.65 * d3["la_colsim"] + 0.35 * v2_lc) + w_fz * fz_c_c + w_dp * dp_c_c - ec_pen

    sc_g = average_by_track(sc_g_single, tr_ir)
    sc_c = average_by_track(sc_c_single, tr_ir)
    prob_g = _sigmoid(sc_g)
    prob_c = _sigmoid(sc_c)

    calib_g = _calibrate_ir_threshold(ir_recs, items, prob_g)
    calib_c = _calibrate_ir_threshold(ir_recs, items, prob_c)

    cp_g_gated = _gate_ir_cause_probs_by_strip(d3["cprobs_gray"], d3["tr_is_strip"])
    cp_c_gated = _gate_ir_cause_probs_by_strip(d3["cprobs_colsim"], d3["tr_is_strip"])

    np.savez(
        out_dir / "ir_oof_scores.npz",
        la_gray=d3["la_gray"],
        lb_gray=sc_g,
        la_colsim=d3["la_colsim"],
        lb_colsim=sc_c,
        prob_gray=prob_g,
        prob_colsim=prob_c,
        fz_gray=d3["fz_gray"],
        fz_colsim=d3["fz_colsim"],
        tr_is_strip=d3["tr_is_strip"],
        cprobs_gray=cp_g_gated,
        cprobs_colsim=cp_c_gated,
        labels=d3["labels"],
        cat_ids=d3["cat_ids"],
        groups=d3["groups"],
    )
    write_json(out_dir / "ir_cv_calibration.json", {"gray": calib_g, "colorized_sim": calib_c})

    # Apply EXACT SAME formula to Test IR!
    geo_ir = read_json(dst_dir / "stage1_geo" / "geo_full_IR.json")
    colored_set = set(manifest["test"]["IR_colored"])
    test_root = resolve_path(cfg["paths"]["test_root"])
    b3 = np.load(raw_base_p)
    b2 = np.load(v2_dir / "stage4_ir_base" / "base_ir_scores.npz")
    b2_map = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(b2["key"], b2["idx"]))}

    keys_t = [str(k) for k in b3["key"]]
    idxs_t = b3["idx"].astype(np.int64)
    is_col_t = b3["is_colored"].astype(bool)
    l3_raw_t = b3["logit_v3_raw"].astype(np.float64)
    fz_raw_t = b3["fz_sib"].astype(np.float64)
    cp_t = b3["cause_probs"].astype(np.float64)

    t_map = {(keys_t[p], int(idxs_t[p])): p for p in range(len(keys_t))}
    is_trunc_t = np.zeros(len(keys_t), dtype=bool)
    n_f_t = np.zeros(len(keys_t), dtype=np.float64)
    v2_l_t = np.zeros(len(keys_t), dtype=np.float64)
    er_t = np.zeros(len(keys_t), dtype=np.float64)
    dp_t = np.zeros(len(keys_t), dtype=np.float64)

    gray_rect_crops, gray_keys, gray_idxs = [], [], []
    for k in sorted(geo_ir.keys()):
        objs = geo_ir[k]
        if not objs:
            continue
        rgb = read_rgb_image(test_root / k)
        g_inv, _ = ir_to_temperature_gray(rgb, lut)
        crops = [rectify_panel(g_inv, o["points"], RECT_H, RECT_W)[0] for o in objs]
        et, dpt = _compute_ir_frame_er_and_dp99(crops)
        for i, o in enumerate(objs):
            pos = t_map[(k, i)]
            n_f_t[pos] = len(objs)
            pts = np.asarray(o["points"], dtype=np.float32)
            if pts[:, 0].min() < 6 or pts[:, 1].min() < 6 or pts[:, 0].max() > 634 or pts[:, 1].max() > 506:
                is_trunc_t[pos] = True
            p2 = b2_map[(k, i)]
            wa = 0.35 if is_col_t[pos] else 0.40
            v2_l_t[pos] = wa * float(b2["logit_a"][p2]) + (1.0 - wa) * float(b2["logit_b"][p2])
            er_t[pos] = et[i]
            dp_t[pos] = dpt[i]
            if k not in colored_set:
                gray_rect_crops.append(crops[i])
                gray_keys.append(k)
                gray_idxs.append(i)

    ev_t = np.sqrt(2.0 * np.log(np.maximum(n_f_t, 2.0)))
    alpha_t = np.where(is_col_t, alpha_col, alpha_gray)
    pen_t = np.where(is_col_t, pen_er_col, pen_er_gray)
    fz_t_c = np.where(is_trunc_t, 0.0, np.clip(fz_raw_t - alpha_t * ev_t, -4.0, 10.0))
    dp_t_c = np.where(is_trunc_t, 0.0, np.clip(dp_t - alpha_t * ev_t, -3.0, 10.0))
    et_pen = pen_t * np.maximum(er_t - er_thr, 0.0)
    sc_t_single = w_nn * (0.65 * l3_raw_t + 0.35 * v2_l_t) + w_fz * fz_t_c + w_dp * dp_t_c - et_pen

    gt_npz = np.load(dst_dir / "stage2_track" / "tracks_full_gray.npz")
    tr_gray_map = {(str(k), int(i)): int(t) for k, i, t in zip(gt_npz["key"], gt_npz["idx"], gt_npz["T"])}
    gray_pos = np.flatnonzero(~is_col_t)
    g_tids = np.array([tr_gray_map.get((keys_t[p], int(idxs_t[p])), -1) for p in gray_pos], dtype=np.int64)
    sc_t_final = sc_t_single.copy()
    sc_t_final[gray_pos] = average_by_track(sc_t_single[gray_pos], g_tids)
    prob_t = _sigmoid(sc_t_final)

    np.savez(
        out_dir / "base_ir_scores.npz",
        key=b3["key"],
        idx=b3["idx"],
        is_colored=is_col_t,
        logit_a=sc_t_final,
        logit_b=sc_t_final,
        logit_v3_raw=l3_raw_t,
        fz_sib=fz_raw_t,
        prob=prob_t,
        cause_probs=cp_t,
    )

    gr_rules = icfg["gray_rules"]
    tol1, tol2 = float(gr_rules["strip_pos_thirds_tol"][0]), float(gr_rules["strip_pos_thirds_tol"][1])
    thr_gray = float(calib_g["threshold"])
    pred_gray: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_ir.keys()) if k not in colored_set}
    if gray_rect_crops:
        g_crops_arr = np.stack(gray_rect_crops, axis=0)
        g_tracks = np.array([tr_gray_map.get((k, i), -(pos + 1)) for pos, (k, i) in enumerate(zip(gray_keys, gray_idxs))], dtype=np.int64)
        next_tid = int(g_tracks.max()) + 1 if (g_tracks >= 0).any() else 0
        for pos in range(len(g_tracks)):
            if g_tracks[pos] < 0:
                g_tracks[pos] = next_tid
                next_tid += 1
        g_prob = np.array([float(prob_t[t_map[(k, i)]]) for k, i in zip(gray_keys, gray_idxs)], dtype=np.float64)
        g_cprob = np.stack([cp_t[t_map[(k, i)]] for k, i in zip(gray_keys, gray_idxs)], axis=0)

        S_strip = detect_bypass_strips(g_crops_arr, device)
        is_strip = (
            (S_strip[:, 0] > float(gr_rules["strip_score_thr"]))
            & (S_strip[:, 3] >= float(gr_rules["strip_step_thr"]))
            & ((np.abs(S_strip[:, 2] - 1.0 / 3.0) < tol1) | (np.abs(S_strip[:, 2] - 2.0 / 3.0) < tol2))
        )
        hm = match_gray_heat_patterns(rect_gray_tr, d3["labels"], d3["groups"], g_crops_arr, g_tracks, device)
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
        keep_hot = is_strip | match_hot | (g_prob >= thr_gray)

        byp_i = IR_CATEGORIES.index("hotspot_bypass")
        other_i = [ii for ii in range(len(IR_CATEGORIES)) if ii != byp_i]
        for pos, (k, i) in enumerate(zip(gray_keys, gray_idxs)):
            o = geo_ir[k][i]
            if keep_hot[pos]:
                if is_strip[pos]:
                    cat = "hotspot_bypass"
                elif is_g04_crack[pos]:
                    cat = "hotspot_module_crack"
                else:
                    cat = IR_CATEGORIES[other_i[int(np.argmax(g_cprob[pos, other_i]))]]
                reason = bank_ir["categories"].get(cat, bank_ir["fallback"]["hotspot"])["canonical_reason"]
                pred_gray[k].append({
                    "label": "hotspot", "points": o["points"], "reason": reason,
                    "_track_id": int(g_tracks[pos]), "_cat": cat, "_prob": round(float(g_prob[pos]), 5),
                })
            else:
                pred_gray[k].append({
                    "label": "solar_panel", "points": o["points"],
                    "_track_id": int(g_tracks[pos]), "_prob": round(float(g_prob[pos]), 5),
                })

    pred_gray_path = out_dir / "pred_ir_gray.json"
    write_json(pred_gray_path, pred_gray, compact=True)
    n_gray_hot = sum(1 for v in pred_gray.values() for o in v if o["label"] == "hotspot")
    col_over_thr = int((prob_t[is_col_t] >= float(calib_c["threshold"])).sum())
    summary = {
        "stage": "stage4_ir_v4_consensus",
        "calib_gray": calib_g,
        "calib_colsim": calib_c,
        "gray_hot_count": n_gray_hot,
        "colored_base_over_thr": col_over_thr,
        "pred_gray_sha256": sha256_file(pred_gray_path),
    }
    write_json(out_dir / "stage4_full_summary.json", summary)
    print(
        f"[IR v4 Consensus] gray TIoU_hot={calib_g['oof_TIoU_hotspot']:.4f} (thr={thr_gray:.4f}) test_gray={n_gray_hot} "
        f"| colsim TIoU_hot={calib_c['oof_TIoU_hotspot']:.4f} (thr={calib_c['threshold']:.4f}) test_col_base={col_over_thr}",
        flush=True,
    )
    return summary
