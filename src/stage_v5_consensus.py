"""Clean v5 Unified Honest Consensus Fusion (100% identical on OOF and Test, ZERO Z-score EO override).

1. EO v5 Consensus (`apply_eo_v5_consensus`):
   - Pure absolute log-odds fusion of 100% REAL-ONLY models:
     * EO v5 (100% real positives + real & synthetic bird-poop/glare hard negatives, 6-ch Top-k Spatial-MIL)
     * EO v1 (100% real positives, 3-ch GAP)
   - ZERO synthetic white-blob crack pasting models (unless explicitly requested via w3 > 0).
   - ZERO `compute_bonferroni_frame_z` override (fixes both missed shattered cracks in dense frames and
     false positive promotion of clean unbroken panels in small frames!).
   - Unsupervised Stage-2 EO multi-view track averaging for BOTH probability and reason category.
   - Threshold calibrated strictly via Honest Nested Group-CV (median of inner-fold thresholds).

2. IR v5 Stage-4 Consensus (`apply_ir_v5_s4_consensus`):
   - Fuses Direct-RGB 6-ch Realistic-Saturation IR v5 + IR v3 + IR v2.
   - Gray IR: border-safe sibling residual + Stage-2 Gray track averaging + physical 1/3-strip bypass
     detection + heat pattern matching.
   - Colored IR (feeding Stage 5 2-round SSL): gives primary weight (0.70) to Direct-RGB IR v5 +
     gentle border-safe RGB sibling residual (alpha_col=0.50, w_fz=0.35), ZERO edge_ratio penalty.
   - Thresholds calibrated strictly via Honest Nested Group-CV (median of inner-fold thresholds).
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .eval_benchmark_v5 import evaluate_nested_eo, evaluate_nested_ir
from .palette import ir_to_temperature_gray
from .stage0_prep import EO_CATEGORIES, IR_CATEGORIES
from .stage3_eo_v3 import _logit, _sigmoid
from .stage4_ir_base import (
    RECT_H,
    RECT_W,
    detect_bypass_strips,
    match_gray_heat_patterns,
)
from .stage_v3_consensus import _gate_ir_cause_probs_by_strip, average_by_track
from .utils import (
    read_json,
    read_rgb_image,
    rectify_panel,
    resolve_device,
    resolve_path,
    sha256_file,
    write_json,
)


def average_matrix_by_track(mat: np.ndarray, track_ids: np.ndarray) -> np.ndarray:
    """Average per-panel [N, C] probability matrix across views sharing the same non-negative track ID."""
    out = np.zeros_like(mat, dtype=np.float64)
    for c in range(mat.shape[1]):
        out[:, c] = average_by_track(mat[:, c].astype(np.float64), track_ids)
    return out


def apply_eo_v5_consensus(
    cfg: Dict[str, Any],
    v1_dir: Path,
    v3_dir: Path,
    v5_dir: Path,
    weights: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    min_thr: float = 0.10,
    use_eo_tracks: bool = False,
) -> Dict[str, Any]:
    """Apply Pure Absolute Log-Odds Real-Only EO v5 Consensus (ZERO Z-score override, ZERO corrupted EO tracks!)."""
    w5, w1, w3 = [float(x) for x in weights]
    assert abs((w5 + w1 + w3) - 1.0) < 1e-6, f"Weights must sum to 1.0, got {weights}"

    manifest = read_json(v5_dir / "stage0_prep" / "manifest.json")
    bank_eo = read_json(v5_dir / "stage0_prep" / "reason_bank.json")["full"]["EO"]
    eo_recs = manifest["train"]["EO"]

    out_dir = v5_dir / "stage3_eo"
    out_dir.mkdir(parents=True, exist_ok=True)

    d5 = np.load(v5_dir / "stage3_eo_v5" / "eo_v5_oof_raw.npz")
    d1 = np.load(v1_dir / "stage3_eo" / "eo_oof_scores.npz") if w1 > 0 else None
    d3 = np.load(v3_dir / "stage3_eo" / "eo_oof_scores_raw_v3.npz") if w3 > 0 else None
    items = read_json(v5_dir / "stage3_eo_v5" / "eo_train_meta.json")["items"]
    write_json(out_dir / "eo_train_meta.json", {"items": items}, compact=True)
    tr_oof = np.load(v5_dir / "stage3_eo" / "eo_oof_tracks.npy") if use_eo_tracks else None

    l5 = d5["logit_v5"].astype(np.float64)
    l1 = _logit(d1["probs"]) if d1 is not None else np.zeros_like(l5)
    l3 = d3["logit_v3"].astype(np.float64) if d3 is not None else np.zeros_like(l5)
    raw_oof = w5 * l5 + w1 * l1 + w3 * l3
    tr_sc_oof = average_by_track(raw_oof, tr_oof) if use_eo_tracks else raw_oof
    prob_oof = _sigmoid(tr_sc_oof)

    cp_oof = w5 * d5["cause_probs"] + (w1 * d1["cause_probs"] if d1 is not None else 0.0)
    if d3 is not None:
        cp_oof = cp_oof + w3 * d3["cause_probs"]
    if use_eo_tracks:
        cp_oof = average_matrix_by_track(cp_oof, tr_oof)

    labels_arr = d5["labels"] if "labels" in d5 else d1["labels"]
    cat_ids_arr = d5["cat_ids"] if "cat_ids" in d5 else d1["cat_ids"]
    groups_arr = d5["groups"] if "groups" in d5 else d1["groups"]
    real_hn_mask = d5["real_hn_mask"].astype(bool) if "real_hn_mask" in d5 else None
    nested = evaluate_nested_eo(
        eo_recs, items, prob_oof, labels_arr, groups_arr,
        cfg["cv"]["eo_folds"], hard_neg_mask=real_hn_mask, min_thr=min_thr,
    )
    thr = float(nested["median_threshold"])
    nested_clean = {k: v for k, v in nested.items() if k != "nested_pred_mask"}

    np.savez(
        out_dir / "eo_oof_scores.npz",
        probs=prob_oof,
        logit_v5=l5,
        logit_v1=l1,
        logit_comb=tr_sc_oof,
        cause_probs=cp_oof,
        real_hn_mask=real_hn_mask if real_hn_mask is not None else np.zeros(len(items), dtype=bool),
        labels=labels_arr,
        cat_ids=cat_ids_arr,
        groups=groups_arr,
    )
    calib = {
        "threshold": thr,
        "oof_TIoU_crack": nested_clean["nested_TIoU_crack"],
        "oof_TIoU_solar_panel": nested_clean["nested_TIoU_solar_panel"],
        "nested_eval": nested_clean,
    }
    write_json(out_dir / "eo_cv_calibration.json", calib)

    # Apply EXACT SAME pure log-odds formula to Test EO!
    geo_eo = read_json(v5_dir / "stage1_geo" / "geo_full_EO.json")
    p1_t = read_json(v1_dir / "stage3_eo" / "pred_eo.json") if w1 > 0 else None
    rt5 = np.load(v5_dir / "stage3_eo_v5" / "test_eo_v5_raw_logits.npz")
    l5_map = {(str(k), int(i)): float(v) for k, i, v in zip(rt5["key"], rt5["idx"], rt5["logit_v5"])}
    cp5_map = {(str(k), int(i)): cp for k, i, cp in zip(rt5["key"], rt5["idx"], rt5["cause_probs"])}

    l3_map: Dict[Tuple[str, int], float] = {}
    if w3 > 0:
        rt3 = np.load(v3_dir / "stage3_eo" / "test_eo_v3_raw_logits.npz")
        l3_map = {(str(k), int(i)): float(v) for k, i, v in zip(rt3["key"], rt3["idx"], rt3["logit_v3"])}

    tr_lookup: Dict[Tuple[str, int], int] = {}
    if use_eo_tracks:
        tr_test = np.load(v5_dir / "stage2_track" / "tracks_full_eo.npz")
        tr_lookup = {(str(k), int(i)): int(t) for k, i, t in zip(tr_test["key"], tr_test["idx"], tr_test["T"])}

    t_keys, t_idxs, t_tids, t_l1, t_l5, t_l3, t_cp5 = [], [], [], [], [], [], []
    for k in sorted(geo_eo.keys()):
        for i in range(len(geo_eo[k])):
            t_keys.append(k)
            t_idxs.append(i)
            t_tids.append(tr_lookup.get((k, i), -1))
            t_l1.append(float(_logit(np.array([float(p1_t[k][i].get("_prob", 0.02))]))[0]) if p1_t is not None else 0.0)
            t_l5.append(l5_map[(k, i)])
            t_l3.append(l3_map.get((k, i), 0.0))
            t_cp5.append(cp5_map[(k, i)])

    t_tids_a = np.asarray(t_tids, dtype=np.int64)
    raw_t = (
        w5 * np.asarray(t_l5, dtype=np.float64)
        + w1 * np.asarray(t_l1, dtype=np.float64)
        + w3 * np.asarray(t_l3, dtype=np.float64)
    )
    tr_sc_t = average_by_track(raw_t, t_tids_a) if use_eo_tracks else raw_t
    prob_t = _sigmoid(tr_sc_t)
    cp_t_arr = np.stack(t_cp5, axis=0)
    cp_t_tr = average_matrix_by_track(cp_t_arr, t_tids_a) if use_eo_tracks else cp_t_arr

    pred_eo: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_eo.keys())}
    n_crack = 0
    for pos, (k, i) in enumerate(zip(t_keys, t_idxs)):
        o = geo_eo[k][i]
        p = float(prob_t[pos])
        if p >= thr:
            cat = EO_CATEGORIES[int(np.argmax(cp_t_tr[pos]))]
            reason = bank_eo["categories"].get(cat, bank_eo["fallback"]["crack"])["canonical_reason"]
            pred_eo[k].append({
                "label": "crack",
                "points": o["points"],
                "reason": reason,
                "_prob": round(p, 5),
                "_cat": cat,
                "_track_id": int(t_tids_a[pos]),
            })
            n_crack += 1
        else:
            pred_eo[k].append({
                "label": "solar_panel",
                "points": o["points"],
                "_prob": round(p, 5),
                "_track_id": int(t_tids_a[pos]),
            })

    pred_path = out_dir / "pred_eo.json"
    write_json(pred_path, pred_eo, compact=True)
    summary = {
        "stage": "stage3_eo_v5_real_only_consensus",
        "weights_v5_v1_v3": [w5, w1, w3],
        "uses_bonferroni_z": False,
        "calibration": calib,
        "test_crack_count": n_crack,
        "pred_sha256": sha256_file(pred_path),
    }
    write_json(out_dir / "stage3_full_summary.json", summary)
    print(
        f"[EO v5 Consensus] w=({w5:.2f},{w1:.2f},{w3:.2f}) thr={thr:.4f} | "
        f"nested_TIoU_crack={nested_clean['nested_TIoU_crack']:.4f} "
        f"neg9FP={nested_clean['neg_9farm_FP']} hnFP={nested_clean['hard_neg_FP']}/{nested_clean['hard_neg_total']} "
        f"macroR={nested_clean['macro_farm_recall']:.3f} {nested_clean['per_farm_recall']} | test_cracks={n_crack}",
        flush=True,
    )
    return summary


def apply_ir_v5_s4_consensus(
    cfg: Dict[str, Any],
    v1_dir: Path,
    v2_dir: Path,
    v3_dir: Path,
    v5_dir: Path,
    weights_gray: Tuple[float, float, float] = (0.25, 0.50, 0.25),
    weights_col: Tuple[float, float, float] = (0.50, 0.35, 0.15),
    alpha_gray: float = 0.50,
    alpha_col: float = 0.60,
    w_nn_g: float = 0.85,
    w_fz_g: float = 0.60,
    w_nn_c: float = 0.85,
    w_fz_c: float = 0.50,
) -> Dict[str, Any]:
    """Fuse Direct-RGB 6-ch IR v5 + IR v3 + IR v2 cleanly on OOF and Test (feeds Stage 5 2-round SSL!)."""
    w5g, w3g, w2g = [float(x) for x in weights_gray]
    w5c, w3c, w2c = [float(x) for x in weights_col]
    device = resolve_device(cfg)

    manifest = read_json(v5_dir / "stage0_prep" / "manifest.json")
    bank_ir = read_json(v5_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    ir_recs = manifest["train"]["IR"]
    icfg = cfg["stage4_ir_base"]

    out_dir = v5_dir / "stage4_ir_base"
    out_dir.mkdir(parents=True, exist_ok=True)

    d5 = np.load(v5_dir / "stage4_ir_v5" / "ir_v5_oof_raw.npz")
    d3 = np.load(v3_dir / "stage4_ir_base" / "ir_oof_scores_raw_v3.npz")
    d2 = np.load(v2_dir / "stage4_ir_base" / "ir_oof_scores.npz")
    items = read_json(v5_dir / "stage4_ir_v5" / "ir_train_meta.json")["items"]
    from .stage2_track import build_ir_oof_tracks
    tr_ir = build_ir_oof_tracks(cfg, manifest, items, out_dir / "ir_oof_tracks.npy")
    write_json(out_dir / "ir_train_meta.json", {"items": items}, compact=True)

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

    # Border-safe sibling residual Z-scores (pure thermal fz3 on gray; hybrid RGB+thermal fz53 on colored!)
    fz_g_raw = d3["fz_gray"].astype(np.float64)
    fz_c_raw = 0.50 * d5["fz_colsim"].astype(np.float64) + 0.50 * d3["fz_colsim"].astype(np.float64)
    fz_g_c = np.where(is_trunc, 0.0, np.clip(fz_g_raw - alpha_gray * ev_i, -4.0, 10.0))
    fz_c_c = np.where(is_trunc, 0.0, np.clip(fz_c_raw - alpha_col * ev_i, -4.0, 10.0))
    fz_cr_c = np.where(is_trunc, 0.0, np.clip(d5["fz_colreal"].astype(np.float64) - alpha_col * ev_i, -4.0, 10.0))

    sc_g_s = w_nn_g * (w5g * d5["logit_gray"] + w3g * d3["la_gray"] + w2g * v2_lg) + w_fz_g * fz_g_c
    sc_c_s = w_nn_c * (w5c * d5["logit_colsim"] + w3c * d3["la_colsim"] + w2c * v2_lc) + w_fz_c * fz_c_c
    sc_cr_s = w_nn_c * (w5c * d5["logit_colreal"] + w3c * d3["la_colsim"] + w2c * v2_lc) + w_fz_c * fz_cr_c

    sc_g = average_by_track(sc_g_s, tr_ir)
    sc_c = average_by_track(sc_c_s, tr_ir)
    sc_cr = average_by_track(sc_cr_s, tr_ir)
    prob_g = _sigmoid(sc_g)
    prob_c = _sigmoid(sc_c)
    prob_cr = _sigmoid(sc_cr)

    # Strict Honest Nested Group-CV Calibration (ZERO OOF overfitting!)
    nest_g = evaluate_nested_ir(ir_recs, items, prob_g, d3["labels"], d3["groups"], cfg["cv"]["ir_folds"], min_thr=0.05)
    nest_c = evaluate_nested_ir(ir_recs, items, prob_c, d3["labels"], d3["groups"], cfg["cv"]["ir_folds"], min_thr=0.05)
    nest_cr = evaluate_nested_ir(ir_recs, items, prob_cr, d3["labels"], d3["groups"], cfg["cv"]["ir_folds"], min_thr=0.05)
    thr_gray = float(nest_g["median_threshold"])
    thr_col = float(nest_c["median_threshold"])

    cp_g = _gate_ir_cause_probs_by_strip(0.60 * d5["cprobs_gray"] + 0.40 * d3["cprobs_gray"], d3["tr_is_strip"])
    cp_c = _gate_ir_cause_probs_by_strip(0.65 * d5["cprobs_colsim"] + 0.35 * d3["cprobs_colsim"], d3["tr_is_strip"])

    np.savez(
        out_dir / "ir_oof_scores.npz",
        la_gray=d5["logit_gray"],
        lb_gray=sc_g,
        la_colsim=d5["logit_colsim"],
        lb_colsim=sc_c,
        prob_gray=prob_g,
        prob_colsim=prob_c,
        prob_colreal=prob_cr,
        fz_gray=fz_g_raw,
        fz_colsim=d5["fz_colsim"],
        fz_colreal=d5["fz_colreal"],
        tr_is_strip=d3["tr_is_strip"],
        cprobs_gray=cp_g,
        cprobs_colsim=cp_c,
        labels=d3["labels"],
        cat_ids=d3["cat_ids"],
        groups=d3["groups"],
    )
    calib_g = {
        "threshold": thr_gray,
        "oof_TIoU_hotspot": nest_g["nested_TIoU_hotspot"],
        "oof_TIoU_solar_panel": nest_g["nested_TIoU_solar_panel"],
        "nested_eval": {k: v for k, v in nest_g.items() if k != "nested_pred_mask"},
    }
    calib_c = {
        "threshold": thr_col,
        "oof_TIoU_hotspot": nest_c["nested_TIoU_hotspot"],
        "oof_TIoU_solar_panel": nest_c["nested_TIoU_solar_panel"],
        "nested_eval": {k: v for k, v in nest_c.items() if k != "nested_pred_mask"},
    }
    calib_cr = {
        "threshold": float(nest_cr["median_threshold"]),
        "oof_TIoU_hotspot": nest_cr["nested_TIoU_hotspot"],
        "oof_TIoU_solar_panel": nest_cr["nested_TIoU_solar_panel"],
        "nested_eval": {k: v for k, v in nest_cr.items() if k != "nested_pred_mask"},
    }
    write_json(out_dir / "ir_cv_calibration.json", {"gray": calib_g, "colorized_sim": calib_c, "colorized_real": calib_cr})

    # Apply EXACT SAME formula to Test IR (base_ir_scores.npz for Stage 5 + pred_ir_gray.json for Stage 6!)
    geo_ir = read_json(v5_dir / "stage1_geo" / "geo_full_IR.json")
    b5 = np.load(v5_dir / "stage4_ir_v5" / "test_ir_v5_raw_logits.npz")
    b3 = np.load(v3_dir / "stage4_ir_base" / "base_ir_scores_raw_v3.npz")
    b2 = np.load(v2_dir / "stage4_ir_base" / "base_ir_scores.npz")

    b3_map = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(b3["key"], b3["idx"]))}
    b2_map = {(str(k), int(i)): pos for pos, (k, i) in enumerate(zip(b2["key"], b2["idx"]))}

    keys_t = [str(k) for k in b5["key"]]
    idxs_t = b5["idx"].astype(np.int64)
    is_col_t = b5["is_colored"].astype(bool)
    l5_t = b5["logit_v5"].astype(np.float64)
    fz5_t = b5["fz_sib"].astype(np.float64)
    cp5_t = b5["cause_probs"].astype(np.float64)

    N_t = len(keys_t)
    l3_t = np.zeros(N_t, dtype=np.float64)
    fz3_t = np.zeros(N_t, dtype=np.float64)
    cp3_t = np.zeros_like(cp5_t)
    v2_t = np.zeros(N_t, dtype=np.float64)
    is_trunc_t = np.zeros(N_t, dtype=bool)
    n_f_t = np.zeros(N_t, dtype=np.float64)

    for pos, (k, i) in enumerate(zip(keys_t, idxs_t)):
        objs = geo_ir[k]
        n_f_t[pos] = len(objs)
        pts = np.asarray(objs[int(i)]["points"], dtype=np.float32)
        if pts[:, 0].min() < 6 or pts[:, 1].min() < 6 or pts[:, 0].max() > 634 or pts[:, 1].max() > 506:
            is_trunc_t[pos] = True
        p3 = b3_map[(k, int(i))]
        l3_t[pos] = float(b3["logit_v3_raw"][p3])
        fz3_t[pos] = float(b3["fz_sib"][p3])
        cp3_t[pos] = b3["cause_probs"][p3]
        p2 = b2_map[(k, int(i))]
        wa = 0.35 if is_col_t[pos] else 0.40
        v2_t[pos] = wa * float(b2["logit_a"][p2]) + (1.0 - wa) * float(b2["logit_b"][p2])

    ev_t = np.sqrt(2.0 * np.log(np.maximum(n_f_t, 2.0)))
    fz_g_t = np.where(is_trunc_t, 0.0, np.clip(fz3_t - alpha_gray * ev_t, -4.0, 10.0))
    fz_c_t = np.where(is_trunc_t, 0.0, np.clip(0.50 * fz5_t + 0.50 * fz3_t - alpha_col * ev_t, -4.0, 10.0))

    sc_t_single = np.where(
        is_col_t,
        w_nn_c * (w5c * l5_t + w3c * l3_t + w2c * v2_t) + w_fz_c * fz_c_t,
        w_nn_g * (w5g * l5_t + w3g * l3_t + w2g * v2_t) + w_fz_g * fz_g_t,
    )
    cp_t = np.where(
        is_col_t[:, None],
        0.65 * cp5_t + 0.35 * cp3_t,
        0.60 * cp5_t + 0.40 * cp3_t,
    )

    # Average gray IR across Stage-2 gray tracks (colored modules aggregated inside Stage 5!)
    gt_npz = np.load(v5_dir / "stage2_track" / "tracks_full_gray.npz")
    tr_gray_map = {(str(k), int(i)): int(t) for k, i, t in zip(gt_npz["key"], gt_npz["idx"], gt_npz["T"])}
    gray_pos = np.flatnonzero(~is_col_t)
    g_tids = np.array([tr_gray_map.get((keys_t[p], int(idxs_t[p])), -1) for p in gray_pos], dtype=np.int64)
    sc_t_final = sc_t_single.copy()
    sc_t_final[gray_pos] = average_by_track(sc_t_single[gray_pos], g_tids)
    prob_t = _sigmoid(sc_t_final)

    np.savez(
        out_dir / "base_ir_scores.npz",
        key=b5["key"],
        idx=b5["idx"],
        is_colored=is_col_t,
        logit_a=sc_t_final,
        logit_b=sc_t_final,
        logit_v5_raw=l5_t,
        logit_v3_raw=l3_t,
        fz_sib=fz5_t,
        prob=prob_t,
        cause_probs=cp_t,
    )

    # Build pred_ir_gray.json with track-consensus scores + physical 1/3-strip & heat lookup
    colored_set = set(manifest["test"]["IR_colored"])
    test_root = resolve_path(cfg["paths"]["test_root"])
    lut = np.load(v5_dir / "stage0_prep" / "palette.npz")["lut"]
    rect_gray_tr = np.load(v1_dir / "stage4_ir_base" / "ir_train_rect.npy", mmap_mode="r")
    gr_rules = icfg["gray_rules"]
    tol1, tol2 = float(gr_rules["strip_pos_thirds_tol"][0]), float(gr_rules["strip_pos_thirds_tol"][1])

    gray_rect_crops, gray_keys, gray_idxs, gray_scores, gray_cprobs = [], [], [], [], []
    score_map = {(keys_t[p], int(idxs_t[p])): p for p in range(N_t)}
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
    col_over_thr = int((prob_t[is_col_t] >= thr_col).sum())
    summary = {
        "stage": "stage4_ir_v5_consensus",
        "weights_gray": [w5g, w3g, w2g],
        "weights_col": [w5c, w3c, w2c],
        "calib_gray": calib_g,
        "calib_colsim": calib_c,
        "calib_colreal": calib_cr,
        "gray_hot_count": n_gray_hot,
        "colored_base_over_thr": col_over_thr,
        "pred_gray_sha256": sha256_file(pred_gray_path),
    }
    write_json(out_dir / "stage4_full_summary.json", summary)
    print(
        f"[IR v5 S4 Consensus] gray nested={calib_g['oof_TIoU_hotspot']:.4f} (thr={thr_gray:.4f}) test_gray={n_gray_hot} "
        f"| colsim nested={calib_c['oof_TIoU_hotspot']:.4f} (thr={thr_col:.4f}) "
        f"| colreal nested={calib_cr['oof_TIoU_hotspot']:.4f} | test_col_base={col_over_thr}",
        flush=True,
    )
    return summary
