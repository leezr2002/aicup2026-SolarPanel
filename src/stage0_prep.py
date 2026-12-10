"""Stage 0: Data manifest, group-disjoint CV splits, training-only reason bank, and unsupervised IR palette.

Zero Public LB readings. Zero historical submissions.
"""
from __future__ import annotations

import csv
import glob
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .palette import extract_unsupervised_palette, is_colored_ir
from .utils import (
    read_json,
    read_rgb_image,
    resolve_path,
    set_global_seed,
    sha256_file,
    sha256_json,
    write_json,
)

EO_CATEGORIES = ("crack_surface", "crack_conductive", "crack_impact")
IR_CATEGORIES = ("hotspot_electrical", "hotspot_bypass", "hotspot_module_crack")


def classify_reason_category(label: str, reason: Optional[str]) -> Optional[str]:
    """Deterministic training-only semantic taxonomy derived strictly from training prose."""
    if label == "solar_panel" or not isinstance(reason, str) or not reason.strip():
        return None
    text = reason.strip()
    if label == "crack":
        if any(tok in text for tok in ("衝擊", "撞擊")):
            return "crack_impact"
        if any(tok in text for tok in ("導電", "電流", "電性", "內部", "不僅止於表面", "並非單純表層")):
            return "crack_conductive"
        return "crack_surface"
    if label == "hotspot":
        if "二極體" in text or "旁路" in text or "條狀" in text:
            return "hotspot_bypass"
        if any(tok in text for tok in ("隱裂", "微裂", "電性異常", "接觸不良")):
            return "hotspot_electrical"
        if any(tok in text for tok in ("破裂", "破損", "龜裂", "碎裂", "裂損")):
            return "hotspot_module_crack"
        return "hotspot_electrical"
    return None


def _ngrams2(text: str) -> set:
    clean = "".join(ch for ch in text if ch.isalnum())
    return {clean[i : i + 2] for i in range(max(1, len(clean) - 1))} if clean else set()


def select_canonical_reason(
    weighted_sentences: Sequence[Tuple[str, float]],
    offline_bert_dir: Optional[Path] = None,
    use_bert: bool = True,
) -> Tuple[str, str]:
    """Choose the observed training sentence that is the semantic medoid of its category.

    Uses offline bert-base-chinese (layer 8, rescaled) if available, else deterministic 2-gram Jaccard medoid.
    Returns (canonical_sentence, selection_method).
    """
    counts: Counter = Counter()
    for text, weight in weighted_sentences:
        if isinstance(text, str) and text.strip() and float(weight) > 0:
            val = text.strip()
            if len(val) <= 500:
                counts[val] += float(weight)
    if not counts:
        raise ValueError("Cannot build canonical reason from empty sentence list")

    unique_sents = sorted(counts.keys())
    weights = np.array([counts[s] for s in unique_sents], dtype=np.float64)
    if len(unique_sents) == 1:
        return unique_sents[0], "single_observed_sentence"

    if use_bert and offline_bert_dir is not None and offline_bert_dir.exists():
        try:
            from bert_score import BERTScorer

            scorer = BERTScorer(
                model_type=str(offline_bert_dir),
                num_layers=8,
                lang="zh",
                rescale_with_baseline=False,
                device="cpu",
            )
            best_score = -1e9
            best_sent = unique_sents[0]
            for cand in unique_sents:
                _, _, f1 = scorer.score([cand] * len(unique_sents), unique_sents)
                s = float((f1.numpy() * weights).sum() / weights.sum())
                if s > best_score:
                    best_score = s
                    best_sent = cand
            return best_sent, "training_only_offline_bert_medoid"
        except Exception:
            pass

    # Deterministic 2-gram Jaccard medoid fallback
    grams = {s: _ngrams2(s) for s in unique_sents}
    best_sent = min(
        unique_sents,
        key=lambda a: (
            -sum(
                counts[b] * (len(grams[a] & grams[b]) / max(1, len(grams[a] | grams[b])))
                for b in unique_sents
            ),
            -counts[a],
            len(a),
            a,
        ),
    )
    return best_sent, "training_only_lexical_medoid"


def build_reason_bank(
    records: Sequence[Dict[str, Any]],
    allowed_groups: Optional[Iterable[str]] = None,
    offline_bert_dir: Optional[Path] = None,
    use_bert: bool = True,
) -> Dict[str, Any]:
    """Build a training-only, group-equal-weighted reason bank with canonical medoids."""
    allowed = set(allowed_groups) if allowed_groups is not None else None
    by_cat_group: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    by_label: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

    for rec in records:
        grp = rec["group"]
        if allowed is not None and grp not in allowed:
            continue
        for obj in rec["objects"]:
            lbl = obj["label"]
            if lbl not in ("crack", "hotspot"):
                continue
            reason = (obj.get("reason") or "").strip()
            if not reason:
                continue
            cat = obj.get("reason_category") or classify_reason_category(lbl, reason)
            if cat is None:
                continue
            by_cat_group[cat][grp].append(reason)

    categories: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(by_cat_group.keys()):
        grp_map = by_cat_group[cat]
        weighted: List[Tuple[str, float]] = []
        all_refs = set()
        for grp, sents in sorted(grp_map.items()):
            w = 1.0 / max(len(sents), 1)
            for s in sents:
                weighted.append((s, w))
                all_refs.add(s)
        canon, method = select_canonical_reason(weighted, offline_bert_dir=offline_bert_dir, use_bert=use_bert)
        lbl = "crack" if cat.startswith("crack_") else "hotspot"
        by_label[lbl].extend(weighted)
        categories[cat] = {
            "label": lbl,
            "canonical_reason": canon,
            "selection_method": method,
            "references": sorted(all_refs),
            "source_groups": sorted(grp_map.keys()),
            "instance_count": sum(len(v) for v in grp_map.values()),
        }

    fallback = {}
    for lbl, weighted in sorted(by_label.items()):
        canon, method = select_canonical_reason(weighted, offline_bert_dir=offline_bert_dir, use_bert=use_bert)
        fallback[lbl] = {"canonical_reason": canon, "selection_method": method}

    return {
        "schema": "clean_training_only_reason_bank_v1",
        "allowed_groups": sorted(allowed) if allowed is not None else "all_training_groups",
        "categories": categories,
        "fallback": fallback,
    }


def run_stage0(cfg: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    """Execute Stage 0: build manifest.json, reason_bank.json, and unsupervised palette.npz."""
    set_global_seed(cfg["project"]["seed"], cfg["project"]["deterministic"])
    out_dir = run_dir / "stage0_prep"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_root = resolve_path(cfg["paths"]["train_root"])
    test_root = resolve_path(cfg["paths"]["test_root"])
    groups_csv = resolve_path(cfg["paths"]["train_groups_csv"])
    test_csv = resolve_path(cfg["paths"]["test_images_csv"])
    bert_dir = resolve_path(cfg["paths"]["offline_bert_dir"])

    # 1. Load official group assignments
    group_map: Dict[str, str] = {}
    with groups_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            group_map[row["frame_id"].strip()] = row["group"].strip()

    # 2. Index training images & annotations
    train_records: Dict[str, List[Dict[str, Any]]] = {"EO": [], "IR": []}
    for mod in ("EO", "IR"):
        label_files = sorted(glob.glob(str(train_root / mod / "label" / "*.json")))
        for lf in label_files:
            lf_path = Path(lf)
            fid = lf_path.stem
            if fid not in group_map:
                raise KeyError(f"Training frame '{fid}' missing from train_groups.csv")
            img_path = train_root / mod / "image" / f"{fid}.jpg"
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing training image: {img_path}")
            raw_ann = read_json(lf_path)
            objects = []
            for idx, s in enumerate(raw_ann.get("shapes", [])):
                lbl = s["label"]
                reason = s.get("reason")
                objects.append({
                    "object_index": idx,
                    "label": lbl,
                    "points": [[float(x), float(y)] for x, y in s["points"]],
                    "reason": reason if lbl != "solar_panel" else None,
                    "reason_category": classify_reason_category(lbl, reason),
                })
            train_records[mod].append({
                "image_id": f"train/{mod}/image/{fid}.jpg",
                "frame_id": fid,
                "modality": mod,
                "group": group_map[fid],
                "rel_image_path": f"{cfg['paths']['train_root']}/{mod}/image/{fid}.jpg",
                "rel_label_path": f"{cfg['paths']['train_root']}/{mod}/label/{fid}.json",
                "annotation_sha256": sha256_file(lf_path),
                "image_height": int(raw_ann.get("imageHeight", 0)),
                "image_width": int(raw_ann.get("imageWidth", 0)),
                "objects": objects,
            })

    # 3. Index official test image list & detect colored vs grayscale IR frames
    test_keys: Dict[str, List[str]] = {"EO": [], "IR": []}
    with test_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fn = row["filename"].strip()
            if "/EO/" in fn:
                test_keys["EO"].append(fn)
            elif "/IR/" in fn:
                test_keys["IR"].append(fn)
            else:
                raise ValueError(f"Unrecognized modality in test_images.csv: {fn}")

    s0_cfg = cfg["stage0_prep"]
    ir_test_paths = [test_root / k for k in test_keys["IR"]]
    colored_ir_keys: List[str] = []
    gray_ir_keys: List[str] = []
    for k, p in zip(test_keys["IR"], ir_test_paths):
        im = read_rgb_image(p)
        if is_colored_ir(im, sat_thr=s0_cfg["colored_sat_threshold"], fg_sum_thr=s0_cfg["fg_sum_threshold"]):
            colored_ir_keys.append(k)
        else:
            gray_ir_keys.append(k)

    # 4. Extract unsupervised thermal palette purely from unlabeled colored IR foreground pixels
    pal_rgb, lut, n_col = extract_unsupervised_palette(
        [test_root / k for k in colored_ir_keys],
        bins=int(s0_cfg["palette_bins"]),
        lut_size=int(s0_cfg["palette_lut_size"]),
        sat_thr=float(s0_cfg["colored_sat_threshold"]),
        fg_sum_thr=int(s0_cfg["fg_sum_threshold"]),
        seed=int(cfg["project"]["seed"]),
    )
    palette_path = out_dir / "palette.npz"
    np.savez(
        palette_path,
        palette_rgb=pal_rgb,
        lut=lut,
        colored_keys=np.array(colored_ir_keys),
        gray_keys=np.array(gray_ir_keys),
    )

    # 5. Build training-only reason banks (full + per-fold for strict leakage-free dev CV)
    use_bert = bool(s0_cfg.get("reason_bank_use_bert_if_available", True))
    full_bank = {
        "EO": build_reason_bank(train_records["EO"], offline_bert_dir=bert_dir, use_bert=use_bert),
        "IR": build_reason_bank(train_records["IR"], offline_bert_dir=bert_dir, use_bert=use_bert),
    }
    all_groups = sorted(set(group_map.values()))
    cv_banks: Dict[str, Dict[str, Any]] = {"EO": {}, "IR": {}}
    for mod, fold_key in (("EO", "eo_folds"), ("IR", "ir_folds")):
        for fold_name, val_groups in cfg["cv"][fold_key].items():
            tr_groups = [g for g in all_groups if g not in set(val_groups)]
            cv_banks[mod][fold_name] = build_reason_bank(
                train_records[mod],
                allowed_groups=tr_groups,
                offline_bert_dir=bert_dir,
                use_bert=use_bert,
            )

    reason_bank_path = out_dir / "reason_bank.json"
    write_json(reason_bank_path, {"full": full_bank, "cv": cv_banks})

    # 6. Write manifest
    manifest = {
        "schema": "clean_pipeline_manifest_v1",
        "seed": int(cfg["project"]["seed"]),
        "train_groups_sha256": sha256_file(groups_csv),
        "test_images_csv_sha256": sha256_file(test_csv),
        "palette_sha256": sha256_file(palette_path),
        "reason_bank_sha256": sha256_file(reason_bank_path),
        "counts": {
            "train_EO": len(train_records["EO"]),
            "train_IR": len(train_records["IR"]),
            "test_EO": len(test_keys["EO"]),
            "test_IR": len(test_keys["IR"]),
            "test_IR_colored": len(colored_ir_keys),
            "test_IR_gray": len(gray_ir_keys),
        },
        "cv": cfg["cv"],
        "train": train_records,
        "test": {
            "EO": test_keys["EO"],
            "IR": test_keys["IR"],
            "IR_colored": colored_ir_keys,
            "IR_gray": gray_ir_keys,
        },
    }
    manifest_path = out_dir / "manifest.json"
    write_json(manifest_path, manifest, compact=True)
    summary = {
        "stage": "stage0_prep",
        "counts": manifest["counts"],
        "colored_palette_frames": int(n_col),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "reason_bank_sha256": sha256_file(reason_bank_path),
        "palette_sha256": sha256_file(palette_path),
    }
    write_json(out_dir / "stage0_summary.json", summary)
    print(f"[Stage 0] Done: {manifest['counts']} | palette frames={n_col}", flush=True)
    return summary
