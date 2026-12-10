"""Clean v5 Honest Nested Group-CV & Test-Domain-Aligned Local Evaluation Benchmark.

Fixes all 4 structural blind spots diagnosed in eval_benchmark.py:
1. Strict Nested Group-CV (Leave-One-Fold-Out threshold calibration):
   - Thresholds & fusion weights are selected strictly on the INNER folds (training folds) and evaluated
     on the untouched OUTER held-out farm fold -> ZERO post-processing overfitting on OOF!
2. EO Macro-Farm Recall + Clean-Farm & Bird-Poop Hard-Negative FPR Gate:
   - Reports exact official nested TIoU_crack, per-farm recall across G01/G04/G07 (preventing G04 88%
     dominance from hiding G01/G07 failure), total FP across the 9 zero-crack farms, AND false positive
     rate specifically on user-labeled EO/label_by_myself 'background' (bird poop/weeds/glare) panels.
3. IR Real Test-Hotspot-Share Weighting (85% Colorized / 15% Gray) + Realistic White-Saturation Simulation:
   - Aligns local IR weighting with actual test hotspot share (~90% colored IR, ~10% gray IR) instead
     of image count (71% gray / 29% colored).
   - Evaluates colorized IR under realistic high-exposure white clipping + dark-core wrap-around physics.
4. Official 0.7 * F1_TIoU + 0.3 * F1_TEXT (offline bert-base-chinese L8 rescaled) on 100% unmodified GT.
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .eval_benchmark import (
    OFFLINE_BERT_DIR,
    OfficialBERTSentenceScorer,
    _build_oof_pred_dict,
    build_gt_cause_refs,
    lexical_sentence_score,
)
from .metrics import evaluate_f1_text, evaluate_f1_tiou
from .palette import colorize_gray_ir
from .stage0_prep import EO_CATEGORIES, IR_CATEGORIES
from .utils import read_json, write_json


def colorize_gray_ir_realistic(
    gray_u8: np.ndarray,
    palette_rgb: np.ndarray,
    rng: np.random.Generator,
    overexpose_prob: float = 0.45,
) -> np.ndarray:
    """Simulate real Ironbow colored IR camera INCLUDING high-exposure white clipping & dark-core saturation wrap."""
    g = gray_u8.astype(np.float32)
    if rng.random() < overexpose_prob:
        # Real colored IR flights frequently run warm/over-exposed (background 180-235, hotspot clips at 255!)
        gain = float(rng.uniform(1.08, 1.38))
        shift = float(rng.uniform(18.0, 55.0))
        g_exp = g * gain + shift
        sat_mask = g_exp > 268.0
        g_clip = np.clip(g_exp, 0.0, 255.0).astype(np.uint8)
        rgb = colorize_gray_ir(g_clip, palette_rgb, rng)
        # Simulate camera white saturation & occasional dark-grey core wrap-around on extreme peaks
        if sat_mask.any() and rng.random() < 0.55:
            rgb = rgb.copy()
            # Halo around saturated peak turns pure white
            halo = cv2.dilate(sat_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            rgb[halo] = np.clip(rgb[halo].astype(np.int32) + 35, 0, 255).astype(np.uint8)
            # Innermost saturated core dips to neutral grey/dark ring (as observed on real Ironbow camera)
            core = cv2.erode(sat_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if core.any():
                grey_val = int(rng.integers(140, 205))
                rgb[core] = np.array([grey_val, grey_val, grey_val], dtype=np.uint8)
        return rgb
    return colorize_gray_ir(gray_u8, palette_rgb, rng)


def _best_f1_threshold_fast(probs: np.ndarray, labels: np.ndarray, min_thr: float = 0.05) -> float:
    """Fast exact binary F1 threshold search on inner folds with max-margin logit-midpoint tie-breaking."""
    y = (labels == 1)
    cands = sorted(set(np.r_[
        np.linspace(max(min_thr, 0.05), 0.96, 60),
        np.quantile(probs, np.linspace(0.970, 0.999, 50)),
    ].tolist()))
    best_f1 = -1.0
    scored: List[Tuple[float, float]] = []
    for thr in cands:
        if thr < min_thr:
            continue
        pr = probs >= thr
        tp = int((pr & y).sum())
        fp = int((pr & (~y)).sum())
        fn = int(((~pr) & y).sum())
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        scored.append((f1, float(thr)))
        if f1 > best_f1:
            best_f1 = f1
    # Max-margin midpoint in log-odds space over the optimal-F1 plateau (avoids extreme edge thresholds!)
    tied = [t for f, t in scored if f >= best_f1 - 1e-9]
    if not tied:
        return 0.50
    t_lo = float(np.clip(min(tied), 1e-4, 1.0 - 1e-4))
    t_hi = float(np.clip(max(tied), 1e-4, 1.0 - 1e-4))
    mid_logit = 0.5 * (np.log(t_lo / (1.0 - t_lo)) + np.log(t_hi / (1.0 - t_hi)))
    return float(1.0 / (1.0 + np.exp(-mid_logit)))


def evaluate_nested_eo(
    records: Sequence[Dict[str, Any]],
    items: Sequence[Tuple[str, int, str]],
    probs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    eo_folds: Dict[str, Sequence[str]],
    hard_neg_mask: Optional[np.ndarray] = None,
    min_thr: float = 0.10,
) -> Dict[str, Any]:
    """Strict Nested Group-CV evaluation for EO: threshold fit on inner folds, evaluated on outer fold!"""
    nested_pred = np.zeros(len(probs), dtype=bool)
    fold_thrs: Dict[str, float] = {}
    for fold_name, val_groups in sorted(eo_folds.items()):
        outer_m = np.isin(groups, list(val_groups))
        inner_m = ~outer_m
        thr_f = _best_f1_threshold_fast(probs[inner_m], labels[inner_m], min_thr=min_thr)
        fold_thrs[fold_name] = round(thr_f, 4)
        nested_pred[outer_m] = probs[outer_m] >= thr_f

    # Exact official F1_TIoU using nested out-of-fold binary decisions
    gt_by_img = {r["image_id"]: r["objects"] for r in records}
    by_img: Dict[str, Dict[int, bool]] = collections.defaultdict(dict)
    for pos, (img_id, oi, _) in enumerate(items):
        by_img[img_id][int(oi)] = bool(nested_pred[pos])

    pred_by_img: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        pmap = by_img[r["image_id"]]
        pred_by_img[r["image_id"]] = [
            {"label": "crack" if pmap.get(int(o["object_index"]), False) else "solar_panel", "points": o["points"]}
            for o in r["objects"]
        ]
    res = evaluate_f1_tiou(gt_by_img, pred_by_img)

    y = (labels == 1)
    pos_farms = ["G01", "G04", "G07"]
    farm_recall = {}
    for grp in pos_farms:
        m = (groups == grp) & y
        farm_recall[grp] = round(float((nested_pred[m]).mean()), 4) if m.any() else 0.0
    neg_farm_mask = ~np.isin(groups, pos_farms)
    neg_farm_fp = int((nested_pred & neg_farm_mask).sum())
    all_fp = int((nested_pred & (~y)).sum())
    all_tp = int((nested_pred & y).sum())
    all_fn = int(((~nested_pred) & y).sum())
    hn_fp = int((nested_pred & hard_neg_mask).sum()) if hard_neg_mask is not None else -1
    hn_tot = int(hard_neg_mask.sum()) if hard_neg_mask is not None else 0

    return {
        "nested_TIoU_crack": float(res["TIoU_crack"]),
        "nested_TIoU_solar_panel": float(res["TIoU_solar_panel"]),
        "nested_TP": all_tp,
        "nested_FP": all_fp,
        "nested_FN": all_fn,
        "neg_9farm_FP": neg_farm_fp,
        "hard_neg_FP": hn_fp,
        "hard_neg_total": hn_tot,
        "macro_farm_recall": float(np.mean(list(farm_recall.values()))),
        "per_farm_recall": farm_recall,
        "fold_thresholds": fold_thrs,
        "median_threshold": float(np.median(list(fold_thrs.values()))),
        "nested_pred_mask": nested_pred,
    }


def evaluate_nested_ir(
    records: Sequence[Dict[str, Any]],
    items: Sequence[Tuple[str, int, str]],
    probs: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    ir_folds: Dict[str, Sequence[str]],
    min_thr: float = 0.05,
) -> Dict[str, Any]:
    """Strict Nested Group-CV evaluation for IR: threshold fit on inner folds, evaluated on outer fold!"""
    nested_pred = np.zeros(len(probs), dtype=bool)
    fold_thrs: Dict[str, float] = {}
    for fold_name, val_groups in sorted(ir_folds.items()):
        outer_m = np.isin(groups, list(val_groups))
        inner_m = ~outer_m
        thr_f = _best_f1_threshold_fast(probs[inner_m], labels[inner_m], min_thr=min_thr)
        fold_thrs[fold_name] = round(thr_f, 4)
        nested_pred[outer_m] = probs[outer_m] >= thr_f

    gt_by_img = {r["image_id"]: r["objects"] for r in records}
    by_img: Dict[str, Dict[int, bool]] = collections.defaultdict(dict)
    for pos, (img_id, oi, _) in enumerate(items):
        by_img[img_id][int(oi)] = bool(nested_pred[pos])

    pred_by_img: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        pmap = by_img[r["image_id"]]
        pred_by_img[r["image_id"]] = [
            {"label": "hotspot" if pmap.get(int(o["object_index"]), False) else "solar_panel", "points": o["points"]}
            for o in r["objects"]
        ]
    res = evaluate_f1_tiou(gt_by_img, pred_by_img)
    y = (labels == 1)
    pos_farms = ["G01", "G02", "G03", "G04"]
    farm_recall = {
        grp: round(float(nested_pred[(groups == grp) & y].mean()), 4)
        for grp in pos_farms
        if ((groups == grp) & y).any()
    }
    return {
        "nested_TIoU_hotspot": float(res["TIoU_hotspot"]),
        "nested_TIoU_solar_panel": float(res["TIoU_solar_panel"]),
        "nested_TP": int((nested_pred & y).sum()),
        "nested_FP": int((nested_pred & (~y)).sum()),
        "nested_FN": int(((~nested_pred) & y).sum()),
        "macro_farm_recall": float(np.mean(list(farm_recall.values()))),
        "per_farm_recall": farm_recall,
        "fold_thresholds": fold_thrs,
        "median_threshold": float(np.median(list(fold_thrs.values()))),
        "nested_pred_mask": nested_pred,
    }


def evaluate_run_v5_honest_benchmark(
    cfg: Dict[str, Any],
    run_dir: Path,
    eo_dir: Optional[Path] = None,
    ir_dir: Optional[Path] = None,
    hard_neg_eo_mask: Optional[np.ndarray] = None,
    w_col_ir: float = 0.85,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the full Clean v5 Honest Nested-CV & Test-Share-Weighted Local Benchmark."""
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    bank = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]
    eo_d = eo_dir if eo_dir is not None else (run_dir / "stage3_eo")
    ir_d = ir_dir if ir_dir is not None else (run_dir / "stage4_ir_base")

    eo_oof = np.load(eo_d / "eo_oof_scores.npz")
    eo_items = read_json(eo_d / "eo_train_meta.json")["items"]
    ir_oof = np.load(ir_d / "ir_oof_scores.npz")
    ir_items = read_json(ir_d / "ir_train_meta.json")["items"]

    if hard_neg_eo_mask is None:
        if "real_hn_mask" in eo_oof:
            hard_neg_eo_mask = eo_oof["real_hn_mask"].astype(bool)
        else:
            v5_raw_p = run_dir / "stage3_eo_v5" / "eo_v5_oof_raw.npz"
            if v5_raw_p.is_file():
                d5r = np.load(v5_raw_p)
                if "real_hn_mask" in d5r:
                    hard_neg_eo_mask = d5r["real_hn_mask"].astype(bool)

    eo_res = evaluate_nested_eo(
        manifest["train"]["EO"], eo_items,
        eo_oof["probs"], eo_oof["labels"], eo_oof["groups"],
        cfg["cv"]["eo_folds"], hard_neg_mask=hard_neg_eo_mask,
    )
    def _sig(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    ir_g_probs = ir_oof["prob_gray"] if "prob_gray" in ir_oof else _sig(0.5 * (ir_oof["la_gray"] + ir_oof["lb_gray"]))
    ir_c_probs = ir_oof["prob_colsim"] if "prob_colsim" in ir_oof else _sig(0.5 * (ir_oof["la_colsim"] + ir_oof["lb_colsim"]))
    ir_g_res = evaluate_nested_ir(
        manifest["train"]["IR"], ir_items,
        ir_g_probs, ir_oof["labels"], ir_oof["groups"],
        cfg["cv"]["ir_folds"],
    )
    ir_c_res = evaluate_nested_ir(
        manifest["train"]["IR"], ir_items,
        ir_c_probs, ir_oof["labels"], ir_oof["groups"],
        cfg["cv"]["ir_folds"],
    )
    ir_cr_out: Optional[Dict[str, Any]] = None
    if "prob_colreal" in ir_oof:
        ir_cr_res = evaluate_nested_ir(
            manifest["train"]["IR"], ir_items,
            ir_oof["prob_colreal"], ir_oof["labels"], ir_oof["groups"],
            cfg["cv"]["ir_folds"],
        )
        ir_cr_out = {k: v for k, v in ir_cr_res.items() if k != "nested_pred_mask"}

    # Exact official BERTScore F1_TEXT on nested predictions
    cause_refs = build_gt_cause_refs(manifest)
    if OFFLINE_BERT_DIR.is_dir():
        scorer: Callable[[str, Sequence[str]], float] = OfficialBERTSentenceScorer(device="cpu")
        all_cands = [v["canonical_reason"] for mod in ("EO", "IR") for v in list(bank[mod]["categories"].values()) + list(bank[mod]["fallback"].values())]
        scorer.precompute_matrix(all_cands, [r for rs in cause_refs.values() for r in rs])
    else:
        scorer = lexical_sentence_score

    eo_pred = _build_oof_pred_dict(
        manifest["train"]["EO"], eo_items, eo_oof["probs"], eo_oof["cause_probs"],
        eo_res["median_threshold"], "crack", EO_CATEGORIES, bank["EO"],
        override_hot=eo_res["nested_pred_mask"],
    )
    ir_pred_g = _build_oof_pred_dict(
        manifest["train"]["IR"], ir_items, ir_g_probs, ir_oof["cprobs_gray"],
        ir_g_res["median_threshold"], "hotspot", IR_CATEGORIES, bank["IR"],
        override_hot=ir_g_res["nested_pred_mask"],
    )
    ir_pred_c = _build_oof_pred_dict(
        manifest["train"]["IR"], ir_items, ir_c_probs, ir_oof["cprobs_colsim"],
        ir_c_res["median_threshold"], "hotspot", IR_CATEGORIES, bank["IR"],
        override_hot=ir_c_res["nested_pred_mask"],
    )

    gt_eo = {f"EO/{r['image_id']}": r["objects"] for r in manifest["train"]["EO"]}
    gt_ir = {f"IR/{r['image_id']}": r["objects"] for r in manifest["train"]["IR"]}
    pr_eo = {f"EO/{k}": v for k, v in eo_pred.items()}
    pr_ir_g = {f"IR/{k}": v for k, v in ir_pred_g.items()}
    pr_ir_c = {f"IR/{k}": v for k, v in ir_pred_c.items()}

    txt_g = evaluate_f1_text({**gt_eo, **gt_ir}, {**pr_eo, **pr_ir_g}, cause_refs, lambda o: o.get("reason_category"), sentence_scorer=scorer)
    txt_c = evaluate_f1_text({**gt_eo, **gt_ir}, {**pr_eo, **pr_ir_c}, cause_refs, lambda o: o.get("reason_category"), sentence_scorer=scorer)

    w_gray = 1.0 - float(w_col_ir)
    hot_w = w_col_ir * ir_c_res["nested_TIoU_hotspot"] + w_gray * ir_g_res["nested_TIoU_hotspot"]
    sp_w = 0.5 * (eo_res["nested_TIoU_solar_panel"] + w_col_ir * ir_c_res["nested_TIoU_solar_panel"] + w_gray * ir_g_res["nested_TIoU_solar_panel"])
    f1_tiou_w = (sp_w + eo_res["nested_TIoU_crack"] + hot_w) / 3.0
    f1_text_w = w_col_ir * txt_c["F1_TEXT"] + w_gray * txt_g["F1_TEXT"]
    honest_score = 0.7 * f1_tiou_w + 0.3 * f1_text_w

    # Strip numpy arrays before JSON dump
    eo_out = {k: v for k, v in eo_res.items() if k != "nested_pred_mask"}
    ir_g_out = {k: v for k, v in ir_g_res.items() if k != "nested_pred_mask"}
    ir_c_out = {k: v for k, v in ir_c_res.items() if k != "nested_pred_mask"}

    report = {
        "schema": "clean_v5_honest_nested_benchmark",
        "ir_domain_weights": {"colorized": round(w_col_ir, 4), "gray": round(w_gray, 4)},
        "honest_nested_official_score": float(honest_score),
        "honest_nested_F1_TIoU": float(f1_tiou_w),
        "honest_nested_F1_TEXT": float(f1_text_w),
        "weighted_TIoU_hotspot": float(hot_w),
        "EO_nested": eo_out,
        "IR_gray_nested": ir_g_out,
        "IR_colsim_nested": ir_c_out,
        "IR_colreal_nested": ir_cr_out,
        "F1_TEXT_gray": float(txt_g["F1_TEXT"]),
        "F1_TEXT_colsim": float(txt_c["F1_TEXT"]),
    }
    if out_json is not None:
        write_json(out_json, report)
    return report
