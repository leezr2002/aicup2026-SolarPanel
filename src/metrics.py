"""Exact local implementation of the official AI CUP 2026 evaluation protocol (author-kit_1012).

Implements:
- Section 5: F1_TIoU (per-class r(g), s(p) with same-class other-GT outlier penalty, duplicate suppression).
- Section 6: 1-to-1 greedy anomaly matching (same image, same anomaly class, IoU >= 0.5).
- Section 7: F1_TEXT (per-cause average -> harmonic mean raw -> linear clamp [0.30, 0.70] -> [0, 1]).
- Section 8: Total score = 0.7 * F1_TIoU + 0.3 * F1_TEXT.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from shapely.ops import unary_union
from shapely.strtree import STRtree

from .utils import ANOMALY_LABELS, VALID_LABELS, to_shapely_poly


def _poly_iou(a, b) -> Tuple[float, float]:
    """Return (intersection_area, iou) for two valid non-empty Shapely geometries."""
    inter = a.intersection(b).area
    if inter <= 0.0:
        return 0.0, 0.0
    union = a.area + b.area - inter
    if union <= 0.0:
        return 0.0, 0.0
    return float(inter), float(inter / union)


def score_image_class_tiou(
    gt_polys: Sequence[Any],
    pred_polys: Sequence[Any],
) -> Tuple[float, float]:
    """Compute (sum_r_g, sum_s_p) for a single image and single class per Section 5.

    gt_polys and pred_polys may contain None entries for invalid (zero-area) polygons;
    None predictions contribute 0 credit while still being counted in the denominator by the caller.
    """
    valid_gts = [(i, g) for i, g in enumerate(gt_polys) if g is not None and g.area > 0.0]
    valid_preds = [(j, p) for j, p in enumerate(pred_polys) if p is not None and p.area > 0.0]
    if not valid_gts or not valid_preds:
        return 0.0, 0.0

    gt_geoms = [g for _, g in valid_gts]
    pred_geoms = [p for _, p in valid_preds]
    gt_tree = STRtree(gt_geoms)
    pred_tree = STRtree(pred_geoms)

    # 1. Recall score r(g): match p with max intersection area (tie -> earlier pred index)
    sum_r = 0.0
    for _, g in valid_gts:
        best_inter = 0.0
        best_iou = 0.0
        best_pidx = None
        for local_j in pred_tree.query(g):
            pidx, p = valid_preds[int(local_j)]
            inter, iou = _poly_iou(g, p)
            if inter <= 0.0:
                continue
            if inter > best_inter or (inter == best_inter and (best_pidx is None or pidx < best_pidx)):
                best_inter = inter
                best_iou = iou
                best_pidx = pidx
        if best_inter > 0.0:
            sum_r += best_iou * (best_inter / g.area)

    # 2. Precision score s(p): match g with max intersection area (tie -> earlier GT index)
    # 3. Duplicate suppression: per matched GT, keep only highest s(p) (tie -> earlier pred index)
    best_s_per_gt: Dict[int, Tuple[float, int]] = {}
    for pidx, p in valid_preds:
        cand_locals = [int(k) for k in gt_tree.query(p)]
        if not cand_locals:
            continue
        overlaps: List[Tuple[int, Any, float, float]] = []
        best_inter = 0.0
        best_gidx = None
        best_iou = 0.0
        best_g = None
        for local_i in cand_locals:
            gidx, g = valid_gts[local_i]
            inter, iou = _poly_iou(p, g)
            if inter <= 0.0:
                continue
            overlaps.append((gidx, g, inter, iou))
            if inter > best_inter or (inter == best_inter and (best_gidx is None or gidx < best_gidx)):
                best_inter = inter
                best_gidx = gidx
                best_iou = iou
                best_g = g
        if best_gidx is None:
            continue

        # Outlier o = area of p inside OTHER same-class GTs (excluding best_g) / p.area
        other_parts = []
        for gidx, g, _, _ in overlaps:
            if gidx == best_gidx:
                continue
            part = p.intersection(g).difference(best_g)
            if not part.is_empty and part.area > 0.0:
                other_parts.append(part)
        o_area = unary_union(other_parts).area if other_parts else 0.0
        o = min(1.0, max(0.0, o_area / p.area))
        s_val = best_iou * (1.0 - o)

        prev = best_s_per_gt.get(best_gidx)
        if prev is None or s_val > prev[0] or (s_val == prev[0] and pidx < prev[1]):
            best_s_per_gt[best_gidx] = (s_val, pidx)

    sum_s = sum(v[0] for v in best_s_per_gt.values())
    return float(sum_r), float(sum_s)


def evaluate_f1_tiou(
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    pred_by_image: Dict[str, List[Dict[str, Any]]],
    image_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Compute exact official F1_TIoU across a subset of images."""
    keys = list(image_ids) if image_ids is not None else sorted(gt_by_image.keys())
    totals = {c: {"r": 0.0, "s": 0.0, "n_gt": 0, "n_pred": 0} for c in VALID_LABELS}

    for k in keys:
        gts = gt_by_image.get(k, [])
        preds = pred_by_image.get(k, [])
        for c in VALID_LABELS:
            g_list = [to_shapely_poly(o["points"]) for o in gts if o.get("label") == c]
            p_list = [to_shapely_poly(o["points"]) for o in preds if o.get("label") == c]
            totals[c]["n_gt"] += len(g_list)
            totals[c]["n_pred"] += len(p_list)
            if g_list and p_list:
                sr, ss = score_image_class_tiou(g_list, p_list)
                totals[c]["r"] += sr
                totals[c]["s"] += ss

    per_class: Dict[str, Dict[str, Any]] = {}
    included_f1s: List[float] = []
    for c in VALID_LABELS:
        ng = totals[c]["n_gt"]
        np_ = totals[c]["n_pred"]
        R = (totals[c]["r"] / ng) if ng > 0 else 0.0
        P = (totals[c]["s"] / np_) if np_ > 0 else 0.0
        F1 = (2.0 * R * P / (R + P)) if (R + P) > 0.0 else 0.0
        included = (ng > 0) or (np_ > 0)
        if included:
            included_f1s.append(F1)
        per_class[c] = {
            "R": R,
            "P": P,
            "F1": F1,
            "n_gt": ng,
            "n_pred": np_,
            "included": included,
        }

    f1_tiou = (sum(included_f1s) / len(included_f1s)) if included_f1s else 0.0
    return {
        "F1_TIoU": float(f1_tiou),
        "TIoU_solar_panel": float(per_class["solar_panel"]["F1"]),
        "TIoU_hotspot": float(per_class["hotspot"]["F1"]),
        "TIoU_crack": float(per_class["crack"]["F1"]),
        "per_class": per_class,
    }


def match_anomalies_greedy(
    gt_objs: Sequence[Dict[str, Any]],
    pred_objs: Sequence[Dict[str, Any]],
    iou_thr: float = 0.5,
) -> Dict[str, List[Tuple[int, int, float]]]:
    """Section 6: 1-to-1 greedy matching per anomaly class (IoU >= 0.5).

    Returns {label: [(gt_idx_in_class, pred_idx_in_class, iou), ...]}.
    """
    matches: Dict[str, List[Tuple[int, int, float]]] = {}
    for c in ANOMALY_LABELS:
        g_objs = [o for o in gt_objs if o.get("label") == c]
        p_objs = [o for o in pred_objs if o.get("label") == c]
        g_polys = [to_shapely_poly(o["points"]) for o in g_objs]
        p_polys = [to_shapely_poly(o["points"]) for o in p_objs]

        pairs: List[Tuple[float, int, int]] = []
        valid_preds = [(j, p) for j, p in enumerate(p_polys) if p is not None]
        if valid_preds:
            tree = STRtree([p for _, p in valid_preds])
            for i, g in enumerate(g_polys):
                if g is None:
                    continue
                for local_j in tree.query(g):
                    j, p = valid_preds[int(local_j)]
                    _, iou = _poly_iou(g, p)
                    if iou >= iou_thr:
                        pairs.append((iou, i, j))

        # Sort by IoU descending, then GT order ascending, then pred order ascending
        pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        used_g = set()
        used_p = set()
        cls_matches: List[Tuple[int, int, float]] = []
        for iou, i, j in pairs:
            if i not in used_g and j not in used_p:
                used_g.add(i)
                used_p.add(j)
                cls_matches.append((i, j, iou))
        matches[c] = cls_matches
    return matches


def lexical_sentence_score(reason: str, refs: Sequence[str]) -> float:
    """Fast deterministic fallback similarity (2-gram Jaccard mapped to [0, 1]) when BERTScore is unavailable."""
    if not isinstance(reason, str) or not reason.strip():
        return 0.0
    text = reason.strip()
    if text in refs:
        return 1.0

    def _ngrams(s: str) -> set:
        clean = "".join(ch for ch in s if ch.isalnum())
        return {clean[i : i + 2] for i in range(max(1, len(clean) - 1))} if clean else set()

    g1 = _ngrams(text)
    if not g1:
        return 0.0
    best = 0.0
    for r in refs:
        g2 = _ngrams(r)
        if not g2:
            continue
        j = len(g1 & g2) / max(1, len(g1 | g2))
        if j > best:
            best = j
    return float(best)


def evaluate_f1_text(
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    pred_by_image: Dict[str, List[Dict[str, Any]]],
    cause_refs: Dict[str, Sequence[str]],
    cause_of_gt_fn: Callable[[Dict[str, Any]], Optional[str]],
    sentence_scorer: Callable[[str, Sequence[str]], float] = lexical_sentence_score,
    image_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Section 7: Compute F1_TEXT from matched anomaly GTs."""
    keys = list(image_ids) if image_ids is not None else sorted(gt_by_image.keys())
    all_causes_present = set()
    scores_by_cause: Dict[str, List[float]] = defaultdict(list)

    for k in keys:
        gts = gt_by_image.get(k, [])
        preds = pred_by_image.get(k, [])
        matched = match_anomalies_greedy(gts, preds, iou_thr=0.5)
        for c in ANOMALY_LABELS:
            g_objs = [o for o in gts if o.get("label") == c]
            p_objs = [o for o in preds if o.get("label") == c]
            for g in g_objs:
                cat = cause_of_gt_fn(g)
                if cat is not None:
                    all_causes_present.add(cat)
            for gi, pi, _ in matched[c]:
                cat = cause_of_gt_fn(g_objs[gi])
                if cat is None:
                    continue
                reason = p_objs[pi].get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    s_val = 0.0
                else:
                    refs = cause_refs.get(cat, [g_objs[gi].get("reason", "")])
                    s_val = float(sentence_scorer(reason.strip(), refs))
                    if not math.isfinite(s_val):
                        s_val = 0.0
                scores_by_cause[cat].append(s_val)

    if not all_causes_present:
        return {"F1_TEXT": 0.0, "raw": 0.0, "per_cause": {}}

    per_cause = {}
    inv_sum = 0.0
    zero_raw = False
    for cat in sorted(all_causes_present):
        vals = scores_by_cause.get(cat, [])
        if not vals:
            per_cause[cat] = {"matched": 0, "mean_s": None}
            zero_raw = True
            continue
        m_k = sum(vals) / len(vals)
        per_cause[cat] = {"matched": len(vals), "mean_s": float(m_k)}
        if m_k <= 0.0:
            zero_raw = True
        else:
            inv_sum += 1.0 / m_k

    raw = 0.0 if (zero_raw or inv_sum <= 0.0) else (len(all_causes_present) / inv_sum)
    f1_text = min(max((raw - 0.30) / 0.40, 0.0), 1.0)
    return {"F1_TEXT": float(f1_text), "raw": float(raw), "per_cause": per_cause}


def evaluate_total(
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    pred_by_image: Dict[str, List[Dict[str, Any]]],
    cause_refs: Optional[Dict[str, Sequence[str]]] = None,
    cause_of_gt_fn: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
    sentence_scorer: Callable[[str, Sequence[str]], float] = lexical_sentence_score,
    image_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Section 8: Total score = 0.7 * F1_TIoU + 0.3 * F1_TEXT."""
    geo = evaluate_f1_tiou(gt_by_image, pred_by_image, image_ids=image_ids)
    if cause_refs is not None and cause_of_gt_fn is not None:
        txt = evaluate_f1_text(
            gt_by_image,
            pred_by_image,
            cause_refs=cause_refs,
            cause_of_gt_fn=cause_of_gt_fn,
            sentence_scorer=sentence_scorer,
            image_ids=image_ids,
        )
    else:
        txt = {"F1_TEXT": 0.0, "raw": 0.0, "per_cause": {}}
    total = 0.7 * geo["F1_TIoU"] + 0.3 * txt["F1_TEXT"]
    return {"score": float(total), **geo, **txt}
