"""Stage 6: Final assembly, physical-module label/reason unification, official checker, and provenance manifest.

Guarantees:
- Exact key coverage matching data/evaluation_kit/author-kit_1012/test_images.csv (1,392 frames).
- Every physical module/track has ONE unified label and ONE unified reason across all views (fixes G10's 18 mixed-reason modules).
- Unmapped panels (track_id / module_id < 0) are handled explicitly and never aliased to module 0.
- Strips all internal debug fields so output strictly contains label, points, and (for anomalies) reason.
- Enforces official make_submission.py --check exit code 0.
- Writes provenance_manifest.json with SHA-256 hashes of all code, config, inputs, and outputs for 12/09 audit.
"""
from __future__ import annotations

import collections
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .stage0_prep import EO_CATEGORIES, IR_CATEGORIES, classify_reason_category
from .utils import (
    ANTIGRAVITY_DIR,
    read_json,
    resolve_path,
    sha256_file,
    write_json,
)

REASON_PRIORITY = {
    "hotspot_bypass": 3,
    "hotspot_module_crack": 2,
    "hotspot_electrical": 1,
}


def unify_group_labels_and_reasons(
    preds_by_frame: Dict[str, List[Dict[str, Any]]],
    group_key: str,
    reason_bank_ir: Dict[str, Any],
    unify_label: bool = True,
    unify_reason: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """Unify label and reason across all views sharing the same non-negative physical module / track ID."""
    if not unify_label and not unify_reason:
        return preds_by_frame

    by_gid: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for objs in preds_by_frame.values():
        for o in objs:
            gid = int(o.get(group_key, -1))
            if gid >= 0:
                by_gid[gid].append(o)

    for gid, group_objs in by_gid.items():
        hot_objs = [o for o in group_objs if o["label"] == "hotspot"]
        if not hot_objs:
            continue
        if unify_label and len(hot_objs) < len(group_objs):
            # Majority vote if mixed; ties keep hotspot when >= 50% views agree
            make_hot = (len(hot_objs) / len(group_objs)) >= 0.5
            for o in group_objs:
                o["label"] = "hotspot" if make_hot else "solar_panel"
                if not make_hot:
                    o.pop("reason", None)
            if not make_hot:
                continue
            hot_objs = group_objs

        if unify_reason:
            # Choose unified category: bypass > G04 crack > highest voted category
            cat_votes = collections.Counter(o.get("_cat", "hotspot_electrical") for o in hot_objs if o.get("_cat"))
            if "hotspot_bypass" in cat_votes:
                best_cat = "hotspot_bypass"
            elif "hotspot_module_crack" in cat_votes and cat_votes["hotspot_module_crack"] >= len(hot_objs) * 0.35:
                best_cat = "hotspot_module_crack"
            elif cat_votes:
                best_cat = max(cat_votes.keys(), key=lambda c: (cat_votes[c], REASON_PRIORITY.get(c, 0)))
            else:
                best_cat = "hotspot_electrical"
            canon = reason_bank_ir["categories"].get(best_cat, reason_bank_ir["fallback"]["hotspot"])["canonical_reason"]
            for o in hot_objs:
                o["reason"] = canon
                o["_cat"] = best_cat
    return preds_by_frame


def strip_internal_fields(objs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip debug metadata and ensure strict official submission schema."""
    cleaned = []
    for o in objs:
        lbl = o["label"]
        pts = [[round(float(x), 2), round(float(y), 2)] for x, y in o["points"]]
        entry: Dict[str, Any] = {"label": lbl, "points": pts}
        if lbl in ("hotspot", "crack"):
            entry["reason"] = str(o.get("reason") or "").strip()
        cleaned.append(entry)
    return cleaned


def run_official_check(submission_path: Path, checker_path: Path) -> Tuple[int, str]:
    env = dict(os.environ, PYTHONUTF8="1")
    proc = subprocess.run(
        [sys.executable, str(checker_path), "--check", str(submission_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, out.strip()


def select_eo_paired_canonical_reasons(
    manifest: Dict[str, Any],
    offline_bert_dir: Optional[Path] = None,
    fallback_eo_bank: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Select training-only EO canonical reasons for hot-paired (conductive) vs cold-paired (surface/impact) cracks.

    Strictly derived from manifest['train']['EO'] observed training sentences using official layer-8 rescaled
    bert-base-chinese BERTScore (with deterministic 2-gram Jaccard fallback when offline BERT is unavailable).
    Zero Public LB readings, zero hand-crafted text.
    """
    eo_refs: Dict[str, List[str]] = collections.defaultdict(list)
    for rec in manifest.get("train", {}).get("EO", []):
        for obj in rec.get("objects", []):
            if obj.get("label") != "crack":
                continue
            rsn = str(obj.get("reason") or "").strip()
            cat = obj.get("reason_category") or classify_reason_category("crack", rsn)
            if cat in EO_CATEGORIES and rsn:
                eo_refs[cat].append(rsn)

    if not all(eo_refs.get(c) for c in EO_CATEGORIES):
        fb = (fallback_eo_bank or {}).get("fallback", {}).get("crack", {}).get("canonical_reason", "模組面板局部破裂，損傷位於表面。")
        return {"hot_conductive_reason": fb, "cold_nonconductive_reason": fb, "method": "fallback"}

    uniq_refs = {c: sorted(set(eo_refs[c])) for c in EO_CATEGORIES}
    cnt_refs = {c: collections.Counter(eo_refs[c]) for c in EO_CATEGORIES}
    all_obs = sorted({s for v in uniq_refs.values() for s in v})

    scorer = None
    if offline_bert_dir is not None and offline_bert_dir.is_dir():
        try:
            import bert_score
            from bert_score import BERTScorer

            base_tsv = Path(bert_score.__file__).parent / "rescale_baseline" / "zh" / "bert-base-chinese.tsv"
            model_id = str(offline_bert_dir) if (offline_bert_dir is not None and offline_bert_dir.is_dir()) else "bert-base-chinese"
            kw: Dict[str, Any] = {
                "model_type": model_id,
                "num_layers": 8,
                "lang": "zh",
                "rescale_with_baseline": base_tsv.is_file(),
                "device": "cpu",
            }
            if base_tsv.is_file():
                kw["baseline_path"] = str(base_tsv)
            scorer = BERTScorer(**kw)
        except Exception:
            scorer = None

    def _score_against(cand: str, refs: List[str]) -> np.ndarray:
        if scorer is not None:
            _, _, f1 = scorer.score([cand] * len(refs), refs)
            return f1.numpy().astype(np.float64)
        # Deterministic 2-gram Jaccard fallback for offline unit tests
        def _ng(s: str) -> set:
            cl = "".join(ch for ch in s if ch.isalnum())
            return {cl[i : i + 2] for i in range(max(1, len(cl) - 1))} if cl else set()

        g1 = _ng(cand)
        return np.array([len(g1 & _ng(r)) / max(1, len(g1 | _ng(r))) for r in refs], dtype=np.float64)

    rows_cond = []
    rows_cold = []
    for cand in all_obs:
        mx, loo, mn = {}, {}, {}
        for c in EO_CATEGORIES:
            us = uniq_refs[c]
            ws = np.array([cnt_refs[c][u] for u in us], dtype=np.float64)
            arr = _score_against(cand, us)
            mx[c] = float(arr.max())
            non_self = [float(arr[i]) for i, u in enumerate(us) if u != cand]
            loo[c] = max(non_self) if non_self else float(arr.max())
            mn[c] = float((arr * ws).sum() / ws.sum())
        hm_si_max = 2.0 / (1.0 / max(mx["crack_surface"], 1e-6) + 1.0 / max(mx["crack_impact"], 1e-6))
        hm_si_loo = 2.0 / (1.0 / max(loo["crack_surface"], 1e-6) + 1.0 / max(loo["crack_impact"], 1e-6))
        hm_si_mn = 2.0 / (1.0 / max(mn["crack_surface"], 1e-6) + 1.0 / max(mn["crack_impact"], 1e-6))
        if cand in uniq_refs["crack_conductive"]:
            rows_cond.append((round(mx["crack_conductive"], 6), round(mn["crack_conductive"], 6), round(loo["crack_conductive"], 6), cand))
        rows_cold.append((round(hm_si_max, 6), round(hm_si_loo, 6), round(hm_si_mn, 6), mx["crack_surface"], mx["crack_impact"], cand))

    rows_cond.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    rows_cold.sort(key=lambda x: (x[0], x[1], x[2], x[5]), reverse=True)
    best_hot = rows_cond[0]
    best_cold = rows_cold[0]
    eo_hm3 = 3.0 / (1.0 / max(best_cold[3], 1e-6) + 1.0 / max(best_cold[4], 1e-6) + 1.0 / max(best_hot[0], 1e-6))
    return {
        "hot_conductive_reason": best_hot[3],
        "cold_nonconductive_reason": best_cold[5],
        "method": "training_only_eo_ir_paired_bert_medoid" if scorer is not None else "training_only_eo_ir_paired_lexical_medoid",
        "metrics": {
            "hot_conductive_max": best_hot[0],
            "hot_conductive_mean": best_hot[1],
            "hot_conductive_loo_max": best_hot[2],
            "cold_surface_max": round(best_cold[3], 5),
            "cold_impact_max": round(best_cold[4], 5),
            "cold_si_max_hm": best_cold[0],
            "cold_si_loo_hm": best_cold[1],
            "routed_eo_3cause_max_hm": round(eo_hm3, 5),
        },
    }


def route_eo_reasons_by_paired_ir(
    pred_eo: Dict[str, List[Dict[str, Any]]],
    pred_ir_gray: Dict[str, List[Dict[str, Any]]],
    pred_ir_col: Dict[str, List[Dict[str, Any]]],
    hot_conductive_reason: str,
    cold_nonconductive_reason: str,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Route EO crack reasons purely by paired same-scene IR hotspot physics (ZERO changes to polygons or labels!).

    In training data, G04 conductive cracks co-occur with same-frame IR hotspots in 308/310 (99.4%) instances,
    while G01 surface (0/34) and G07 impact (0/8) cracks show 0% IR hotspots.
    """
    hot_ir_stems = set()
    for ir_map in (pred_ir_gray, pred_ir_col):
        for k, objs in ir_map.items():
            if any(o.get("label") == "hotspot" for o in objs):
                hot_ir_stems.add(Path(k).name)

    n_hot_routed = 0
    n_cold_routed = 0
    for k, objs in pred_eo.items():
        has_ir_hot = Path(k).name in hot_ir_stems
        for o in objs:
            if o.get("label") != "crack":
                continue
            if has_ir_hot:
                o["reason"] = hot_conductive_reason
                o["_cat"] = "crack_conductive"
                o["_eo_ir_hot_paired"] = True
                n_hot_routed += 1
            else:
                o["reason"] = cold_nonconductive_reason
                o["_cat"] = "crack_surface"
                o["_eo_ir_hot_paired"] = False
                n_cold_routed += 1
    return pred_eo, {"eo_hot_paired_cracks": n_hot_routed, "eo_cold_paired_cracks": n_cold_routed}


def run_stage6(cfg: Dict[str, Any], run_dir: Path, mode: str = "full") -> Dict[str, Any]:
    """Execute Stage 6: assemble final submission.json, run official check, and emit provenance manifest."""
    out_dir = run_dir / "stage6_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "dev":
        summary = {"stage": "stage6_assemble", "mode": "dev", "note": "No test submission generated in dev mode."}
        write_json(out_dir / "stage6_dev_summary.json", summary)
        return summary

    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    reason_bank_full = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]
    bank_ir = reason_bank_full["IR"]
    bank_eo = reason_bank_full["EO"]
    pred_eo = read_json(run_dir / "stage3_eo" / "pred_eo.json")
    pred_ir_gray = read_json(run_dir / "stage4_ir_base" / "pred_ir_gray.json")
    pred_ir_col = read_json(run_dir / "stage5_ir_colored" / "pred_ir_colored.json")

    acfg = cfg["stage6_assemble"]
    pred_ir_gray = unify_group_labels_and_reasons(
        pred_ir_gray,
        group_key="_track_id",
        reason_bank_ir=bank_ir,
        unify_label=bool(acfg["unify_module_label"]),
        unify_reason=bool(acfg["unify_module_reason"]),
    )
    pred_ir_col = unify_group_labels_and_reasons(
        pred_ir_col,
        group_key="_module_id",
        reason_bank_ir=bank_ir,
        unify_label=bool(acfg["unify_module_label"]),
        unify_reason=bool(acfg["unify_module_reason"]),
    )

    # Optional EO-IR paired physical reason routing (disabled by default; unified training medoid S0 guarantees 6-cause HM >= 0.70)
    eo_routing_info: Dict[str, Any] = {"enabled": bool(acfg.get("enable_eo_ir_reason_routing", False))}
    if eo_routing_info["enabled"]:
        bert_dir = resolve_path(cfg["paths"]["offline_bert_dir"])
        eo_pair_bank = select_eo_paired_canonical_reasons(manifest, offline_bert_dir=bert_dir, fallback_eo_bank=bank_eo)
        pred_eo, route_stats = route_eo_reasons_by_paired_ir(
            pred_eo,
            pred_ir_gray,
            pred_ir_col,
            hot_conductive_reason=eo_pair_bank["hot_conductive_reason"],
            cold_nonconductive_reason=eo_pair_bank["cold_nonconductive_reason"],
        )
        eo_routing_info.update(eo_pair_bank)
        eo_routing_info.update(route_stats)
        print(
            f"[Stage 6 EO-IR Routing] hot_paired={route_stats['eo_hot_paired_cracks']} "
            f"| cold_paired={route_stats['eo_cold_paired_cracks']} "
            f"| routed_EO_HM3={eo_pair_bank.get('metrics', {}).get('routed_eo_3cause_max_hm')}",
            flush=True,
        )

    all_test_keys = list(manifest["test"]["EO"]) + list(manifest["test"]["IR"])
    submission: Dict[str, List[Dict[str, Any]]] = {}
    for k in all_test_keys:
        if k in pred_eo:
            submission[k] = strip_internal_fields(pred_eo[k])
        elif k in pred_ir_gray:
            submission[k] = strip_internal_fields(pred_ir_gray[k])
        elif k in pred_ir_col:
            submission[k] = strip_internal_fields(pred_ir_col[k])
        else:
            submission[k] = []

    sub_path = out_dir / str(acfg["output_filename"])
    write_json(sub_path, submission, compact=True)

    # Official format verification
    check_rc, check_log = 0, "skipped"
    if bool(acfg["run_official_check"]):
        checker = resolve_path(cfg["paths"]["official_checker"])
        check_rc, check_log = run_official_check(sub_path, checker)
        if check_rc != 0:
            raise RuntimeError(f"Official submission check FAILED (rc={check_rc}):\n{check_log}")

    # Statistics & audit provenance
    counts = collections.Counter(
        ("EO:" if "/EO/" in k else "IR:") + o["label"] for k, objs in submission.items() for o in objs
    )
    reason_counts = collections.Counter(
        (o["label"], (o.get("reason") or "")[:24]) for objs in submission.values() for o in objs if o["label"] != "solar_panel"
    )
    src_hashes = {
        p.name: sha256_file(p)
        for p in sorted((ANTIGRAVITY_DIR / "src").glob("*.py"))
    }
    src_hashes["run_pipeline.py"] = sha256_file(ANTIGRAVITY_DIR / "run_pipeline.py") if (ANTIGRAVITY_DIR / "run_pipeline.py").is_file() else ""
    src_hashes["config.yaml"] = sha256_file(ANTIGRAVITY_DIR / "config.yaml")

    provenance = {
        "schema": "clean_zero_lb_provenance_v1",
        "uses_public_lb_readings": False,
        "uses_historical_submissions": False,
        "uses_spatial_mosaic_coords_as_features": False,
        "seed": int(cfg["project"]["seed"]),
        "submission_path": str(sub_path),
        "submission_sha256": sha256_file(sub_path),
        "submission_bytes": sub_path.stat().st_size,
        "official_check_returncode": check_rc,
        "official_check_log": check_log,
        "counts": dict(counts),
        "anomaly_reasons": {f"{lbl}:{r}": n for (lbl, r), n in reason_counts.most_common()},
        "eo_ir_reason_routing": eo_routing_info,
        "code_sha256": src_hashes,
    }
    write_json(out_dir / "provenance_manifest.json", provenance)
    print(f"[Stage 6 Final] {dict(counts)} | size={sub_path.stat().st_size/1e6:.2f} MB | official_check={check_rc}", flush=True)
    return provenance
