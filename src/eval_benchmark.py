"""Extrapolatable Private-LB Local Validation Benchmark (Zero Public LB dependency).

Computes the EXACT official AI CUP 2026 competition composite metric:
    Score = 0.7 * F1_TIoU + 0.3 * F1_TEXT
using:
- Exact Section 5 F1_TIoU across {solar_panel, crack, hotspot}
- Exact Section 6 1-to-1 greedy matching (IoU >= 0.5)
- Exact Section 7 F1_TEXT using offline bert-base-chinese (num_layers=8, rescale_with_baseline=True)
- Strictly Group-Disjoint Cross-Farm OOF predictions across:
    1) EO Cross-Farm OOF (fold_G01 / fold_G04 / fold_G07, 1,046 frames)
    2) IR Grayscale Cross-Farm OOF (fold_G01G02 / fold_G03 / fold_G04, 1,046 frames)
    3) IR Pseudo-Color Domain-Shift Cross-Farm OOF (1,046 frames mapped through learned test palette)
- Test-mirrored domain blend:
    S_extrap = w_gray * S_official(EO + IR_gray) + w_col * S_official(EO + IR_colsim)
  where w_gray = 496/696 (0.7126) and w_col = 200/696 (0.2874), matching the real test split.
- Also reports an anti-gaming soft composite (no harmonic zero-cliff) and full per-cause / per-group
  diagnostics so improvements are verified genuine on every axis.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .metrics import evaluate_f1_text, evaluate_f1_tiou, lexical_sentence_score
from .stage0_prep import EO_CATEGORIES, IR_CATEGORIES
from .utils import PROJECT_ROOT, read_json, resolve_path, write_json

VENDOR_PY = PROJECT_ROOT / "cache" / "vendor_py"
OFFLINE_BERT_DIR = PROJECT_ROOT / "cache" / "bert-base-chinese"


class OfficialBERTSentenceScorer:
    """Cached exact official BERTScore F1 (bert-base-chinese, layer 8, rescaled with baseline)."""

    def __init__(self, device: str = "cpu", offline_bert_dir: Optional[Path] = None):
        if VENDOR_PY.is_dir() and str(VENDOR_PY) not in sys.path:
            sys.path.insert(0, str(VENDOR_PY))
        import bert_score
        from bert_score import BERTScorer

        baseline_tsv = Path(bert_score.__file__).parent / "rescale_baseline" / "zh" / "bert-base-chinese.tsv"
        bert_dir = offline_bert_dir if (offline_bert_dir is not None and offline_bert_dir.is_dir()) else OFFLINE_BERT_DIR
        model_id = str(bert_dir) if bert_dir.is_dir() else "bert-base-chinese"
        kw = dict(model_type=model_id, num_layers=8, lang="zh", rescale_with_baseline=baseline_tsv.is_file(), device=device)
        if baseline_tsv.is_file():
            kw["baseline_path"] = str(baseline_tsv)
        self.scorer = BERTScorer(**kw)
        self._pair_cache: Dict[Tuple[str, str], float] = {}

    def precompute_matrix(self, candidates: Sequence[str], references: Sequence[str]) -> None:
        uniq_c = sorted({c.strip() for c in candidates if isinstance(c, str) and c.strip()})
        uniq_r = sorted({r.strip() for r in references if isinstance(r, str) and r.strip()})
        missing_c, missing_r = [], []
        for c in uniq_c:
            for r in uniq_r:
                if (c, r) not in self._pair_cache:
                    missing_c.append(c)
                    missing_r.append(r)
        if not missing_c:
            return
        # Batch score all unique (candidate, reference) pairs in one fast pass
        for start in range(0, len(missing_c), 128):
            bc = missing_c[start : start + 128]
            br = missing_r[start : start + 128]
            _, _, f1 = self.scorer.score(bc, br)
            for c, r, v in zip(bc, br, f1.tolist()):
                self._pair_cache[(c, r)] = float(v) if np.isfinite(v) else 0.0

    def __call__(self, reason: str, refs: Sequence[str]) -> float:
        if not isinstance(reason, str) or not reason.strip():
            return 0.0
        c = reason.strip()
        clean_refs = [r.strip() for r in refs if isinstance(r, str) and r.strip()]
        if not clean_refs:
            return 0.0
        missing = [r for r in clean_refs if (c, r) not in self._pair_cache]
        if missing:
            self.precompute_matrix([c], missing)
        return max(self._pair_cache[(c, r)] for r in clean_refs)


def build_gt_cause_refs(manifest: Dict[str, Any]) -> Dict[str, List[str]]:
    """Collect all unique observed GT reference sentences per cause category from training data."""
    refs: Dict[str, set] = collections.defaultdict(set)
    for mod in ("EO", "IR"):
        for r in manifest["train"][mod]:
            for o in r["objects"]:
                cat = o.get("reason_category")
                txt = (o.get("reason") or "").strip()
                if cat and txt:
                    refs[cat].add(txt)
    return {k: sorted(v) for k, v in refs.items()}


def _build_oof_pred_dict(
    records: Sequence[Dict[str, Any]],
    items: Sequence[Tuple[str, int, str]],
    probs: np.ndarray,
    cause_probs: np.ndarray,
    thr: float,
    anom_label: str,
    categories: Sequence[str],
    bank_mod: Dict[str, Any],
    override_hot: Optional[np.ndarray] = None,
    override_cat: Optional[Sequence[Optional[str]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Assemble per-image OOF predictions matching manifest object order."""
    by_img: Dict[str, Dict[int, int]] = collections.defaultdict(dict)
    for pos, (img_id, obj_idx, _) in enumerate(items):
        by_img[img_id][int(obj_idx)] = pos

    preds_by_img: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        img_id = r["image_id"]
        pos_map = by_img[img_id]
        out = []
        for o in r["objects"]:
            pos = pos_map.get(int(o["object_index"]), -1)
            if pos < 0:
                out.append({"label": "solar_panel", "points": o["points"]})
                continue
            is_anom = bool(override_hot[pos]) if override_hot is not None else (float(probs[pos]) >= thr)
            if is_anom:
                if override_cat is not None and override_cat[pos]:
                    cat = str(override_cat[pos])
                else:
                    cat = categories[int(np.argmax(cause_probs[pos]))]
                reason = bank_mod["categories"].get(cat, bank_mod["fallback"][anom_label])["canonical_reason"]
                out.append({"label": anom_label, "points": o["points"], "reason": reason, "_cat": cat})
            else:
                out.append({"label": "solar_panel", "points": o["points"]})
        preds_by_img[img_id] = out
    return preds_by_img


def _compute_soft_text_score(
    gt_by_img: Dict[str, List[Dict[str, Any]]],
    pred_by_img: Dict[str, List[Dict[str, Any]]],
    cause_refs: Dict[str, Sequence[str]],
    scorer: Callable[[str, Sequence[str]], float],
) -> Dict[str, Any]:
    """Anti-gaming soft text metric: arithmetic mean across all 6 causes of (recall_c * rescaled_mean_s_c)."""
    cause_tot: Dict[str, int] = collections.defaultdict(int)
    cause_hit: Dict[str, int] = collections.defaultdict(int)
    cause_s: Dict[str, List[float]] = collections.defaultdict(list)
    for k, gts in gt_by_img.items():
        preds = pred_by_img.get(k, [])
        for g, p in zip(gts, preds):
            cat = g.get("reason_category")
            if not cat:
                continue
            cause_tot[cat] += 1
            if p.get("label") == g.get("label"):
                cause_hit[cat] += 1
                s = scorer(p.get("reason", ""), cause_refs.get(cat, []))
                cause_s[cat].append(float(s))

    per_cause = {}
    soft_vals = []
    for cat in sorted(cause_tot.keys()):
        tot = cause_tot[cat]
        hit = cause_hit[cat]
        rec = hit / max(tot, 1)
        mean_s = float(np.mean(cause_s[cat])) if cause_s[cat] else 0.0
        norm_s = float(np.clip((mean_s - 0.30) / 0.40, 0.0, 1.0)) if hit > 0 else 0.0
        # Soft per-cause credit requires BOTH recall AND text quality (no zero-cliff hiding recall)
        soft_c = rec * norm_s
        soft_vals.append(soft_c)
        per_cause[cat] = {
            "n_gt": tot,
            "n_hit": hit,
            "recall": rec,
            "mean_bert_s": mean_s,
            "soft_credit": soft_c,
        }
    return {
        "soft_F1_TEXT": float(np.mean(soft_vals)) if soft_vals else 0.0,
        "per_cause": per_cause,
    }


def evaluate_run_oof_benchmark(
    run_dir: Path,
    eo_dir: Optional[Path] = None,
    ir_dir: Optional[Path] = None,
    reason_bank_path: Optional[Path] = None,
    use_official_bert: bool = True,
    ir_gray_override_hot: Optional[np.ndarray] = None,
    ir_gray_override_cat: Optional[Sequence[Optional[str]]] = None,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate a pipeline run's Group-Disjoint OOF on the exact official composite metric."""
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    bank_p = reason_bank_path if reason_bank_path is not None else (run_dir / "stage0_prep" / "reason_bank.json")
    bank = read_json(bank_p)["full"]

    eo_d = eo_dir if eo_dir is not None else (run_dir / "stage3_eo")
    ir_d = ir_dir if ir_dir is not None else (run_dir / "stage4_ir_base")

    eo_oof = np.load(eo_d / "eo_oof_scores.npz")
    eo_items = read_json(eo_d / "eo_train_meta.json")["items"]
    eo_calib = read_json(eo_d / "eo_cv_calibration.json")

    ir_oof = np.load(ir_d / "ir_oof_scores.npz")
    ir_items = read_json(ir_d / "ir_train_meta.json")["items"]
    ir_calib = read_json(ir_d / "ir_cv_calibration.json")

    eo_recs = manifest["train"]["EO"]
    ir_recs = manifest["train"]["IR"]
    cause_refs = build_gt_cause_refs(manifest)

    # Pre-warm exact official BERTScore cache on all canonical reasons vs all unique GT reasons
    if use_official_bert and OFFLINE_BERT_DIR.is_dir():
        scorer: Callable[[str, Sequence[str]], float] = OfficialBERTSentenceScorer(device="cpu")
        all_cands = []
        for mod in ("EO", "IR"):
            for v in bank[mod]["categories"].values():
                all_cands.append(v["canonical_reason"])
            for v in bank[mod]["fallback"].values():
                all_cands.append(v["canonical_reason"])
        all_refs = [r for rs in cause_refs.values() for r in rs]
        scorer.precompute_matrix(all_cands, all_refs)
        scorer_name = "official_bert_base_chinese_L8_rescaled"
    else:
        scorer = lexical_sentence_score
        scorer_name = "lexical_2gram_fallback"

    eo_pred = _build_oof_pred_dict(
        eo_recs, eo_items, eo_oof["probs"], eo_oof["cause_probs"],
        float(eo_calib["threshold"]), "crack", EO_CATEGORIES, bank["EO"],
    )

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    ir_prob_gray = _sigmoid(0.5 * (ir_oof["la_gray"] + ir_oof["lb_gray"])) if "prob_gray" not in ir_oof else ir_oof["prob_gray"]
    ir_prob_colsim = _sigmoid(0.5 * (ir_oof["la_colsim"] + ir_oof["lb_colsim"])) if "prob_colsim" not in ir_oof else ir_oof["prob_colsim"]

    ir_pred_gray = _build_oof_pred_dict(
        ir_recs, ir_items, ir_prob_gray, ir_oof["cprobs_gray"],
        float(ir_calib["gray"]["threshold"]), "hotspot", IR_CATEGORIES, bank["IR"],
        override_hot=ir_gray_override_hot, override_cat=ir_gray_override_cat,
    )
    ir_pred_colsim = _build_oof_pred_dict(
        ir_recs, ir_items, ir_prob_colsim, ir_oof["cprobs_colsim"],
        float(ir_calib["colorized_sim"]["threshold"]), "hotspot", IR_CATEGORIES, bank["IR"],
    )

    # Prefix keys by modality so EO and IR train_XXXX don't collide (matches official test/EO vs test/IR)
    gt_eo = {f"EO/{r['image_id']}": r["objects"] for r in eo_recs}
    gt_ir = {f"IR/{r['image_id']}": r["objects"] for r in ir_recs}
    pr_eo = {f"EO/{k}": v for k, v in eo_pred.items()}
    pr_ir_g = {f"IR/{k}": v for k, v in ir_pred_gray.items()}
    pr_ir_c = {f"IR/{k}": v for k, v in ir_pred_colsim.items()}

    def _eval_combined(pr_ir: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        gt_all = {**gt_eo, **gt_ir}
        pr_all = {**pr_eo, **pr_ir}
        tiou = evaluate_f1_tiou(gt_all, pr_all)
        text = evaluate_f1_text(
            gt_all,
            pr_all,
            cause_refs=cause_refs,
            cause_of_gt_fn=lambda o: o.get("reason_category"),
            sentence_scorer=scorer,
        )
        soft = _compute_soft_text_score(gt_all, pr_all, cause_refs, scorer)
        official_score = 0.7 * tiou["F1_TIoU"] + 0.3 * text["F1_TEXT"]
        soft_score = 0.7 * tiou["F1_TIoU"] + 0.3 * soft["soft_F1_TEXT"]
        return {
            "official_score": float(official_score),
            "soft_score": float(soft_score),
            "F1_TIoU": float(tiou["F1_TIoU"]),
            "TIoU_solar_panel": float(tiou["TIoU_solar_panel"]),
            "TIoU_crack": float(tiou["TIoU_crack"]),
            "TIoU_hotspot": float(tiou["TIoU_hotspot"]),
            "F1_TEXT": float(text["F1_TEXT"]),
            "F1_TEXT_raw": float(text["raw"]),
            "soft_F1_TEXT": float(soft["soft_F1_TEXT"]),
            "per_cause": soft["per_cause"],
        }

    res_gray = _eval_combined(pr_ir_g)
    res_col = _eval_combined(pr_ir_c)

    # Test-set mirrored IR domain proportions (496 gray / 696, 200 colored / 696)
    n_col = len(manifest["test"]["IR_colored"])
    n_gray = len(manifest["test"]["IR_gray"])
    w_gray = n_gray / max(n_gray + n_col, 1)
    w_col = n_col / max(n_gray + n_col, 1)

    extrap_official = w_gray * res_gray["official_score"] + w_col * res_col["official_score"]
    extrap_soft = w_gray * res_gray["soft_score"] + w_col * res_col["soft_score"]
    extrap_tiou = w_gray * res_gray["F1_TIoU"] + w_col * res_col["F1_TIoU"]

    report = {
        "scorer": scorer_name,
        "domain_weights": {"gray": round(w_gray, 4), "colorized": round(w_col, 4)},
        "extrap_official_score": float(extrap_official),
        "extrap_soft_score": float(extrap_soft),
        "extrap_F1_TIoU": float(extrap_tiou),
        "eo_threshold": float(eo_calib["threshold"]),
        "ir_gray_threshold": float(ir_calib["gray"]["threshold"]),
        "ir_colsim_threshold": float(ir_calib["colorized_sim"]["threshold"]),
        "gray_domain": res_gray,
        "colorized_domain": res_col,
    }
    if out_json is not None:
        write_json(out_json, report)
    return report
