"""AI CUP 2026 Solar Panel Defect Detection & Root-Cause Analysis (TEAM_10967 — Clean v5.2).

Single-entry reproducible CLI supporting 4 modes:
  1. --mode test         : Run offline unit & compliance tests (CPU-only, <5s).
  2. --mode quick-verify : Reproduce exact Private LB submission.json (SHA-256 verified)
                           from released Stage 5/6 score bundle (CPU-only, ~10s).
  3. --mode infer        : Full inference-only reproduction from raw test images using
                           released trained checkpoints in weights/ (GPU recommended, ~2.95h).
  4. --mode train        : Full end-to-end retraining from raw official data/ +
                           data_extra/label_by_myself/ across Stages 0..6 (GPU required).

Strict zero-leakage guarantees:
  - Zero Public LB readings or target-count calibration.
  - Zero test-set manual annotations or manual module IDs.
  - Zero spatial mosaic coordinates (gx, gy) as classifier features.
"""
from __future__ import annotations

import argparse
import collections
import shutil
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.utils import (
    ANTIGRAVITY_DIR,
    load_config,
    read_json,
    resolve_device,
    resolve_path,
    sha256_file,
    write_json,
)

EXPECTED_PRIVATE_LB_SHA256 = "81655d90995c66b6b6e280490585e38753cea9a0033d9a9d94b9dd9fbca1e14d"


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)
    return True


def _build_cross_cause_robust_reason_bank(
    manifest: Dict[str, Any],
    out_path: Path,
    offline_bert_dir: Path | None = None,
) -> Path:
    """Build training-only cross-cause robust canonical reason bank (BERTScore L8 rescaled with lexical fallback)."""
    if out_path.is_file():
        return out_path
    from src.eval_benchmark import build_gt_cause_refs
    from src.metrics import lexical_sentence_score
    from src.stage0_prep import EO_CATEGORIES

    cause_refs = build_gt_cause_refs(manifest)
    all_refs = sorted({r for rs in cause_refs.values() for r in rs})

    pair_score: Dict[Tuple[str, str], float] = {}
    used_bert = False
    try:
        from src.eval_benchmark import OfficialBERTSentenceScorer

        scorer = OfficialBERTSentenceScorer(device="cpu", offline_bert_dir=offline_bert_dir)
        scorer.precompute_matrix(all_refs, all_refs)
        pair_score = dict(scorer._pair_cache)
        used_bert = True
    except Exception as exc:
        print(f"[Reason Bank] Offline/HF BERTScore unavailable ({exc}); using deterministic 2-gram Jaccard fallback.", flush=True)
        for c in all_refs:
            for r in all_refs:
                pair_score[(c, r)] = lexical_sentence_score(c, [r])

    def _best_hm(target_cats: List[str]) -> Tuple[str, float, Dict[str, float]]:
        pool = sorted({r for c in target_cats for r in cause_refs.get(c, [])})
        best_s, best_hm, best_vec = pool[0], -1.0, {}
        for cand in pool:
            vec = {c: max(pair_score[(cand, r)] for r in cause_refs[c]) for c in target_cats}
            vals = list(vec.values())
            hm = len(vals) / sum(1.0 / max(v, 1e-6) for v in vals) if all(v > 0 for v in vals) else 0.0
            if hm > best_hm:
                best_hm, best_s, best_vec = hm, cand, vec
        return best_s, best_hm, best_vec

    eo_canon, eo_hm, eo_vec = _best_hm(list(EO_CATEGORIES))
    ir_byp_canon, ir_byp_hm, _ = _best_hm(["hotspot_bypass"])
    ir_ec_canon, ir_ec_hm, ir_ec_vec = _best_hm(["hotspot_electrical", "hotspot_module_crack"])
    tag = "official_bert_cross_cause_robust_training_medoid" if used_bert else "lexical_cross_cause_robust_training_medoid"

    bank = {
        "full": {
            "EO": {
                "categories": {
                    cat: {
                        "canonical_reason": eo_canon,
                        "method": tag,
                        "cross_cause_hm": round(eo_hm, 5),
                        "per_cause_bert": {k: round(v, 5) for k, v in eo_vec.items()},
                    }
                    for cat in EO_CATEGORIES
                },
                "fallback": {"crack": {"canonical_reason": eo_canon, "cross_cause_hm": round(eo_hm, 5)}},
            },
            "IR": {
                "categories": {
                    "hotspot_bypass": {"canonical_reason": ir_byp_canon, "method": tag, "cross_cause_hm": round(ir_byp_hm, 5)},
                    "hotspot_electrical": {
                        "canonical_reason": ir_ec_canon,
                        "method": tag,
                        "cross_cause_hm": round(ir_ec_hm, 5),
                        "per_cause_bert": {k: round(v, 5) for k, v in ir_ec_vec.items()},
                    },
                    "hotspot_module_crack": {
                        "canonical_reason": ir_ec_canon,
                        "method": tag,
                        "cross_cause_hm": round(ir_ec_hm, 5),
                        "per_cause_bert": {k: round(v, 5) for k, v in ir_ec_vec.items()},
                    },
                },
                "fallback": {"hotspot": {"canonical_reason": ir_ec_canon, "cross_cause_hm": round(ir_ec_hm, 5)}},
            },
        }
    }
    write_json(out_path, bank)
    print(f"[Reason Bank] Built training-only medoid bank ({tag}): EO_HM={eo_hm:.4f}, IR_ec_HM={ir_ec_hm:.4f}", flush=True)
    return out_path


def run_mode_test() -> int:
    print("=== [Mode: test] Verifying self-made training annotations & running unit tests ===", flush=True)
    for mod, expected_n in (("EO", 38), ("IR", 50)):
        d = ANTIGRAVITY_DIR / "data_extra" / "label_by_myself" / mod
        cnt = len(list(d.glob("*.json"))) if d.is_dir() else 0
        assert cnt == expected_n, f"Expected {expected_n} JSON files in {d}, found {cnt}"
        print(f"  [OK] data_extra/label_by_myself/{mod}: {cnt} train-only JSON files", flush=True)

    loader = unittest.TestLoader()
    suite = loader.discover(str(ANTIGRAVITY_DIR / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    return 0 if res.wasSuccessful() else 1


def run_mode_quick_verify(cfg: Dict[str, Any], weights_dir: Path, run_dir: Path) -> int:
    """Fast CPU-only reproduction from released v5.2 score bundle -> bit-exact Private LB submission.json."""
    from src.stage5_ir_v52 import reemit_stage5_v52_from_saved_scores
    from src.stage6_assemble import run_stage6

    bundle = weights_dir / "v52_scores_bundle"
    if not bundle.is_dir():
        raise FileNotFoundError(
            f"Missing {bundle}. Run `python download_weights.py --bundle quick-verify` first."
        )
    print(f"=== [Mode: quick-verify] Re-emitting Stage 5 v5.2 + Stage 6 -> {run_dir} ===", flush=True)
    for sub in ("stage0_prep", "stage1_geo", "stage2_track", "stage3_eo", "stage4_ir_base", "stage5_ir_colored"):
        _copy_if_exists(bundle / sub, run_dir / sub)

    s5 = reemit_stage5_v52_from_saved_scores(cfg, run_dir)
    s6 = run_stage6(cfg, run_dir, mode="full")
    sub_path = Path(s6["submission_path"])
    got_sha = sha256_file(sub_path)
    print(f"[Quick Verify] Output: {sub_path}", flush=True)
    print(f"[Quick Verify] SHA-256:  {got_sha}", flush=True)
    print(f"[Quick Verify] Expected: {EXPECTED_PRIVATE_LB_SHA256}", flush=True)
    print(f"[Quick Verify] Bit-exact match: {got_sha == EXPECTED_PRIVATE_LB_SHA256}", flush=True)
    print(f"[Quick Verify] Stage 5: {s5['selected_hot_modules']} colored modules ({s5['colored_hot_panels']} panels)", flush=True)
    print(f"[Quick Verify] Counts:  {s6['counts']}", flush=True)
    return 0 if int(s6["official_check_returncode"]) == 0 else 1


def _build_ir_train_rect_cache(manifest: Dict[str, Any], out_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build rectified training IR crops (for gray heat-pattern matching in Stage 4) strictly from train/IR."""
    from src.stage4_ir_base import RECT_H, RECT_W
    from src.utils import read_rgb_image, rectify_panel
    import cv2

    meta_p = out_path.parent / "ir_train_rect_labels.npz"
    if out_path.is_file() and meta_p.is_file():
        m = np.load(meta_p)
        return np.load(out_path, mmap_mode="r"), m["labels"], m["groups"]

    crops, labels, groups = [], [], []
    for rec in manifest["train"]["IR"]:
        rgb = read_rgb_image(resolve_path(rec["rel_image_path"]))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        for o in rec["objects"]:
            rc, _ = rectify_panel(gray, o["points"], RECT_H, RECT_W)
            crops.append(rc)
            labels.append(1 if o["label"] == "hotspot" else 0)
            groups.append(rec["group"])
    arr = np.stack(crops, axis=0)
    lbl_arr = np.asarray(labels, dtype=np.int64)
    grp_arr = np.asarray(groups)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, arr)
    np.savez(meta_p, labels=lbl_arr, groups=grp_arr)
    return arr, lbl_arr, grp_arr


def _infer_eo_v5_from_weights(cfg: Dict[str, Any], weights_dir: Path, run_dir: Path, device) -> None:
    """Run Stage 3 EO v5 test inference using released full checkpoints + calibrated Nested-CV threshold."""
    from src.stage0_prep import EO_CATEGORIES
    from src.stage3_eo_v3 import compute_eo_sibling_frame_residuals
    from src.stage3_eo_v5 import _load_eo_v5_models, _predict_eo_v5_6ch
    from src.utils import pad_resize_panel, read_rgb_image

    eo_ckpt_dir = weights_dir / "stage3_eo_v5"
    full_ckpts = sorted(eo_ckpt_dir.glob("eo_v5_*_full_*.pt"))
    if len(full_ckpts) < 4:
        raise FileNotFoundError(f"Expected 4 EO v5 full checkpoints in {eo_ckpt_dir}, found {len(full_ckpts)}")

    geo_eo = read_json(run_dir / "stage1_geo" / "geo_full_EO.json")
    bank_eo = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]["EO"]
    test_root = resolve_path(cfg["paths"]["test_root"])
    img_sz = int(cfg["stage3_eo"]["image_size"])
    thr = float(cfg["stage3_eo"].get("calibrated_threshold", 0.7438))

    out_raw = run_dir / "stage3_eo_v5" / "test_eo_v5_raw_logits.npz"
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    if not out_raw.is_file():
        models = _load_eo_v5_models(full_ckpts, device)
        non_empty = [k for k in sorted(geo_eo.keys()) if geo_eo[k]]

        def _prep(k: str):
            objs = geo_eo[k]
            rgb = read_rgb_image(test_root / k)
            crops = [pad_resize_panel(rgb, o["points"], size=img_sz) for o in objs]
            return k, np.stack(crops, axis=0), compute_eo_sibling_frame_residuals(crops)

        keys_all, idxs_all, logits_all, cprobs_all = [], [], [], []
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs: collections.deque = collections.deque()
            it = iter(non_empty)
            for _ in range(min(6, len(non_empty))):
                futs.append(pool.submit(_prep, next(it)))
            fi = 0
            while futs:
                k, rgb_arr, res_arr = futs.popleft().result()
                try:
                    futs.append(pool.submit(_prep, next(it)))
                except StopIteration:
                    pass
                fi += 1
                l5, cp5 = _predict_eo_v5_6ch(models, rgb_arr, res_arr, device, batch_size=64)
                keys_all.extend([k] * len(l5))
                idxs_all.extend(range(len(l5)))
                logits_all.append(l5.astype(np.float64))
                cprobs_all.append(cp5.astype(np.float64))
                if fi % 100 == 0 or fi == len(non_empty):
                    print(f"[Infer EO v5] {fi}/{len(non_empty)} frames ({len(keys_all)} panels, {time.time()-t0:.0f}s)", flush=True)
        np.savez(
            out_raw,
            key=np.array(keys_all),
            idx=np.array(idxs_all, dtype=np.int64),
            logit_v5=np.concatenate(logits_all),
            cause_probs=np.concatenate(cprobs_all),
        )

    rt5 = np.load(out_raw)
    l5_map = {(str(k), int(i)): float(v) for k, i, v in zip(rt5["key"], rt5["idx"], rt5["logit_v5"])}
    cp5_map = {(str(k), int(i)): cp for k, i, cp in zip(rt5["key"], rt5["idx"], rt5["cause_probs"])}
    pred_eo: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_eo.keys())}
    n_crack = 0
    for k in sorted(geo_eo.keys()):
        for i, o in enumerate(geo_eo[k]):
            p = float(1.0 / (1.0 + np.exp(-np.clip(l5_map[(k, i)], -30.0, 30.0))))
            if p >= thr:
                cat = EO_CATEGORIES[int(np.argmax(cp5_map[(k, i)]))]
                canon = bank_eo["categories"].get(cat, bank_eo["fallback"]["crack"])["canonical_reason"]
                pred_eo[k].append({"label": "crack", "points": o["points"], "reason": canon, "_cat": cat, "_prob": round(p, 5)})
                n_crack += 1
            else:
                pred_eo[k].append({"label": "solar_panel", "points": o["points"], "_prob": round(p, 5)})
    out_eo = run_dir / "stage3_eo" / "pred_eo.json"
    write_json(out_eo, pred_eo, compact=True)
    print(f"[Infer EO v5] Wrote {out_eo} (cracks={n_crack}, thr={thr:.4f})", flush=True)


def _infer_ir_s4_from_weights(cfg: Dict[str, Any], weights_dir: Path, run_dir: Path, device) -> None:
    """Run Stage 4 IR v5 + v3 + v2 test inference from released full checkpoints + consensus + gray rules."""
    import cv2
    from src.palette import ir_to_temperature_gray
    from src.stage0_prep import IR_CATEGORIES
    from src.stage4_ir_base import RECT_H, RECT_W, build_relative_temp_channels, detect_bypass_strips, match_gray_heat_patterns
    from src.stage4_ir_v2 import _load_ir_v2_models, _predict_ir_v2_models
    from src.stage4_ir_v3 import compute_ir_sibling_frame_channels
    from src.stage4_ir_v5 import _load_ir_v5_models, _predict_ir_v5_6ch, compute_ir_v5_frame_6ch_rgb
    from src.stage_v3_consensus import average_by_track
    from src.utils import pad_resize_panel, read_rgb_image, rectify_panel

    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    bank_ir = read_json(run_dir / "stage0_prep" / "reason_bank.json")["full"]["IR"]
    geo_ir = read_json(run_dir / "stage1_geo" / "geo_full_IR.json")
    lut = np.load(run_dir / "stage0_prep" / "palette.npz")["lut"]
    colored_set = set(manifest["test"]["IR_colored"])
    test_root = resolve_path(cfg["paths"]["test_root"])
    icfg = cfg["stage4_ir_base"]
    size = int(icfg["image_size"])

    out_s4 = run_dir / "stage4_ir_base"
    out_s4.mkdir(parents=True, exist_ok=True)
    base_scores_p = out_s4 / "base_ir_scores.npz"
    pred_gray_p = out_s4 / "pred_ir_gray.json"

    # Stage 5 v5.2 expects IR v5 full checkpoints under run_dir/stage4_ir_v5/checkpoints/
    _copy_if_exists(weights_dir / "stage4_ir_v5", run_dir / "stage4_ir_v5" / "checkpoints")

    ck_v5 = sorted((weights_dir / "stage4_ir_v5").glob("ir_v5_*_full_*.pt"))
    ck_v3 = sorted((weights_dir / "stage4_ir_v3").glob("ir_v3_*_full_*.pt"))
    ck_v2_a = sorted((weights_dir / "stage4_ir_v2").glob("ir_v2_eff_rgb2gray_full_*.pt"))
    ck_v2_b = sorted((weights_dir / "stage4_ir_v2").glob("ir_v2_*_palrel_full_*.pt"))
    if len(ck_v5) < 4 or len(ck_v3) < 4 or len(ck_v2_a) < 2 or len(ck_v2_b) < 4:
        raise FileNotFoundError(
            f"Incomplete Stage 4 IR checkpoints in {weights_dir}: "
            f"v5={len(ck_v5)}, v3={len(ck_v3)}, v2_a={len(ck_v2_a)}, v2_b={len(ck_v2_b)}"
        )

    if not base_scores_p.is_file() or not pred_gray_p.is_file():
        m_v5 = _load_ir_v5_models(ck_v5, device)
        m_v3 = _load_ir_v2_models(ck_v3, device)
        m_v2a = _load_ir_v2_models(ck_v2_a, device)
        m_v2b = _load_ir_v2_models(ck_v2_b, device)

        keys_t, idxs_t, is_col_t, is_trunc_t, n_f_t = [], [], [], [], []
        l5_list, fz5_list, cp5_list = [], [], []
        l3_list, fz3_list, cp3_list = [], [], []
        v2_list = []
        gray_rect_crops, gray_keys, gray_idxs = [], [], []

        t0 = time.time()
        fkeys = [k for k in sorted(geo_ir.keys()) if geo_ir[k]]
        for fi, k in enumerate(fkeys, 1):
            objs = geo_ir[k]
            is_col = k in colored_set
            rgb = read_rgb_image(test_root / k)
            g_cv = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            g_inv, _ = ir_to_temperature_gray(rgb, lut)

            # v5 Direct-RGB 6-ch
            crops_rgb = [rectify_panel(rgb, o["points"], RECT_H, RECT_W)[0] for o in objs]
            ch6_v5, fz5_i = compute_ir_v5_frame_6ch_rgb(crops_rgb)
            l5_i, cp5_i = _predict_ir_v5_6ch(m_v5, ch6_v5, device)

            # v3 LUT-gray sibling residual + v2 dual-rep
            pad_a, pad_inv = [], []
            for i, o in enumerate(objs):
                pts = np.asarray(o["points"], dtype=np.float32)
                is_trunc_t.append(bool(pts[:, 0].min() < 6 or pts[:, 1].min() < 6 or pts[:, 0].max() > 634 or pts[:, 1].max() > 506))
                n_f_t.append(float(len(objs)))
                keys_t.append(k)
                idxs_t.append(i)
                is_col_t.append(is_col)
                p_a = pad_resize_panel(g_cv, o["points"], size=size)
                pad_a.append(np.repeat(p_a[..., None], 3, axis=-1))
                pad_inv.append(pad_resize_panel(g_inv, o["points"], size=size))
                if not is_col:
                    rg, _ = rectify_panel(g_inv, o["points"], RECT_H, RECT_W)
                    gray_rect_crops.append(rg)
                    gray_keys.append(k)
                    gray_idxs.append(i)

            sib_v3, fz3_i = compute_ir_sibling_frame_channels(pad_inv)
            l3_i, cp3_i = _predict_ir_v2_models(m_v3, sib_v3, device)
            la2, ca2 = _predict_ir_v2_models(m_v2a, np.stack(pad_a, axis=0), device)
            lb2, cb2 = _predict_ir_v2_models(m_v2b, np.stack(build_relative_temp_channels(g_inv, pad_inv), axis=0), device)
            wa = 0.35 if is_col else 0.40
            v2_i = wa * la2 + (1.0 - wa) * lb2
            cp2_i = 0.4 * ca2 + 0.6 * cb2
            cp3_blend_i = 0.60 * cp3_i + 0.40 * cp2_i

            l5_list.append(l5_i); fz5_list.append(fz5_i); cp5_list.append(cp5_i)
            l3_list.append(l3_i); fz3_list.append(fz3_i); cp3_list.append(cp3_blend_i)
            v2_list.append(v2_i)
            if fi % 100 == 0 or fi == len(fkeys):
                print(f"[Infer IR S4] {fi}/{len(fkeys)} frames ({len(keys_t)} panels, {time.time()-t0:.0f}s)", flush=True)

        del m_v5, m_v3, m_v2a, m_v2b
        l5_a = np.concatenate(l5_list); fz5_a = np.concatenate(fz5_list); cp5_a = np.concatenate(cp5_list)
        l3_a = np.concatenate(l3_list); fz3_a = np.concatenate(fz3_list); cp3_a = np.concatenate(cp3_list)
        v2_a = np.concatenate(v2_list)
        is_col_a = np.asarray(is_col_t, dtype=bool)
        is_trunc_a = np.asarray(is_trunc_t, dtype=bool)
        ev_t = np.sqrt(2.0 * np.log(np.maximum(np.asarray(n_f_t, dtype=np.float64), 2.0)))

        fz_g_t = np.where(is_trunc_a, 0.0, np.clip(fz3_a - 0.50 * ev_t, -4.0, 10.0))
        fz_c_t = np.where(is_trunc_a, 0.0, np.clip(0.50 * fz5_a + 0.50 * fz3_a - 0.60 * ev_t, -4.0, 10.0))
        sc_single = np.where(
            is_col_a,
            0.85 * (0.50 * l5_a + 0.35 * l3_a + 0.15 * v2_a) + 0.50 * fz_c_t,
            0.85 * (0.25 * l5_a + 0.50 * l3_a + 0.25 * v2_a) + 0.60 * fz_g_t,
        )
        cp_t = np.where(is_col_a[:, None], 0.65 * cp5_a + 0.35 * cp3_a, 0.60 * cp5_a + 0.40 * cp3_a)

        gt_npz = np.load(run_dir / "stage2_track" / "tracks_full_gray.npz")
        tr_gray_map = {(str(k), int(i)): int(t) for k, i, t in zip(gt_npz["key"], gt_npz["idx"], gt_npz["T"])}
        gray_pos = np.flatnonzero(~is_col_a)
        g_tids = np.array([tr_gray_map.get((keys_t[p], int(idxs_t[p])), -1) for p in gray_pos], dtype=np.int64)
        sc_final = sc_single.copy()
        sc_final[gray_pos] = average_by_track(sc_single[gray_pos], g_tids)
        prob_t = 1.0 / (1.0 + np.exp(-np.clip(sc_final, -30.0, 30.0)))

        np.savez(
            base_scores_p,
            key=np.array(keys_t),
            idx=np.array(idxs_t, dtype=np.int64),
            is_colored=is_col_a,
            logit_a=sc_final,
            logit_b=sc_final,
            logit_v5_raw=l5_a,
            logit_v3_raw=l3_a,
            fz_sib=fz5_a,
            prob=prob_t,
            cause_probs=cp_t,
        )

        thr_gray = float(icfg.get("calibrated_threshold_gray", 0.2211))
        thr_col = float(icfg.get("calibrated_threshold_colsim", 0.1734))
        write_json(out_s4 / "ir_cv_calibration.json", {"gray": {"threshold": thr_gray}, "colorized_sim": {"threshold": thr_col}})

        # Apply gray physical 1/3-strip & heat-pattern rules
        rect_tr, lbl_tr, grp_tr = _build_ir_train_rect_cache(manifest, out_s4 / "ir_train_rect.npy")
        gr_rules = icfg["gray_rules"]
        tol1, tol2 = float(gr_rules["strip_pos_thirds_tol"][0]), float(gr_rules["strip_pos_thirds_tol"][1])
        score_map = {(keys_t[p], int(idxs_t[p])): p for p in range(len(keys_t))}
        pred_gray: Dict[str, List[Dict[str, Any]]] = {k: [] for k in sorted(geo_ir.keys()) if k not in colored_set}
        if gray_rect_crops:
            g_crops_arr = np.stack(gray_rect_crops, axis=0)
            g_tracks = np.array([tr_gray_map.get((k, i), -(pos + 1)) for pos, (k, i) in enumerate(zip(gray_keys, gray_idxs))], dtype=np.int64)
            next_tid = int(g_tracks.max()) + 1 if (g_tracks >= 0).any() else 0
            for pos in range(len(g_tracks)):
                if g_tracks[pos] < 0:
                    g_tracks[pos] = next_tid
                    next_tid += 1
            g_prob = np.array([float(prob_t[score_map[(k, i)]]) for k, i in zip(gray_keys, gray_idxs)], dtype=np.float64)
            g_cprob = np.stack([cp_t[score_map[(k, i)]] for k, i in zip(gray_keys, gray_idxs)], axis=0)
            S_strip = detect_bypass_strips(g_crops_arr, device)
            is_strip = (
                (S_strip[:, 0] > float(gr_rules["strip_score_thr"]))
                & (S_strip[:, 3] >= float(gr_rules["strip_step_thr"]))
                & ((np.abs(S_strip[:, 2] - 1.0 / 3.0) < tol1) | (np.abs(S_strip[:, 2] - 2.0 / 3.0) < tol2))
            )
            hm = match_gray_heat_patterns(rect_tr, lbl_tr, grp_tr, g_crops_arr, g_tracks, device)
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
                tid = int(g_tracks[pos])
                if bool(keep_hot[pos]):
                    if bool(is_strip[pos]):
                        cat = "hotspot_bypass"
                    elif bool(is_g04_crack[pos]):
                        cat = "hotspot_module_crack"
                    else:
                        cat = IR_CATEGORIES[other_i[int(np.argmax(g_cprob[pos, other_i]))]]
                    canon = bank_ir["categories"].get(cat, bank_ir["fallback"]["hotspot"])["canonical_reason"]
                    pred_gray[k].append({
                        "label": "hotspot", "points": o["points"], "reason": canon,
                        "_cat": cat, "_prob": round(float(g_prob[pos]), 5), "_track_id": tid,
                    })
                else:
                    pred_gray[k].append({"label": "solar_panel", "points": o["points"], "_prob": round(float(g_prob[pos]), 5), "_track_id": tid})
        write_json(pred_gray_p, pred_gray, compact=True)
        n_gh = sum(1 for objs in pred_gray.values() for o in objs if o["label"] == "hotspot")
        print(f"[Infer IR S4] Wrote {pred_gray_p} (gray_hotspots={n_gh})", flush=True)


def run_mode_infer(cfg: Dict[str, Any], weights_dir: Path, run_dir: Path) -> int:
    """Full end-to-end test inference using released trained checkpoints (Stage 0..6)."""
    from src.stage0_prep import run_stage0
    from src.stage1_geo import run_stage1
    from src.stage2_track import run_stage2
    from src.stage5_ir_v52 import run_stage5_v52
    from src.stage6_assemble import run_stage6

    device = resolve_device(cfg)
    print(f"=== [Mode: infer] Full inference from trained weights ({weights_dir}) -> {run_dir} (device={device}) ===", flush=True)

    # Stage 0: manifest, unsupervised Ironbow palette, cross-cause robust training-only reason bank
    run_stage0(cfg, run_dir)
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    rb_p = run_dir / "stage0_prep" / "reason_bank.json"
    if rb_p.is_file():
        rb_p.unlink()
    _build_cross_cause_robust_reason_bank(manifest, rb_p, offline_bert_dir=resolve_path(cfg["paths"]["offline_bert_dir"]))

    # Stage 1: copy released geometry weights -> run_stage1 automatically skips training and runs full test inference!
    s1_w = weights_dir / "stage1_geo"
    if not (s1_w / "maskrcnn_EO_full.pt").is_file():
        raise FileNotFoundError(f"Missing Stage 1 weights in {s1_w}. Run `python download_weights.py --bundle infer` first.")
    _copy_if_exists(s1_w, run_dir / "stage1_geo" / "checkpoints")
    run_stage1(cfg, run_dir, mode="full")

    # Stage 2: Colored Pose-Graph IRLS + Gray PCA-40 Tracking
    run_stage2(cfg, run_dir, mode="full")

    # Stage 3: EO v5 test inference from released full checkpoints
    _infer_eo_v5_from_weights(cfg, weights_dir, run_dir, device)

    # Stage 4: IR v5 + v3 + v2 test inference + consensus + gray rules
    _infer_ir_s4_from_weights(cfg, weights_dir, run_dir, device)

    # Stage 5 v5.2: Super-saturated dark-core k-NN S4 + 2-round 3-arch OOF SSL on colored IR
    s5 = run_stage5_v52(cfg, run_dir)

    # Stage 6: Physical module unification, EO-IR routing OFF, official --check, provenance manifest
    s6 = run_stage6(cfg, run_dir, mode="full")
    print(f"\n[Mode: infer DONE] submission={s6['submission_path']} | check={s6['official_check_returncode']} | counts={s6['counts']}", flush=True)
    return 0 if int(s6["official_check_returncode"]) == 0 else 1


def run_mode_train(cfg: Dict[str, Any], run_dir: Path) -> int:
    """Complete end-to-end training from raw official data/ + data_extra/label_by_myself/ across Stages 0..6."""
    from src.stage0_prep import run_stage0
    from src.stage1_geo import run_stage1
    from src.stage2_track import run_stage2
    from src.stage3_eo import _extract_eo_train_crops
    from src.stage3_eo_v5 import run_stage3_v5
    from src.stage4_ir_base import _extract_ir_train_caches
    from src.stage4_ir_v2 import run_stage4_v2
    from src.stage4_ir_v3 import run_stage4_v3
    from src.stage4_ir_v5 import run_stage4_v5
    from src.stage_v5_consensus import apply_eo_v5_consensus, apply_ir_v5_s4_consensus
    from src.stage5_ir_v52 import run_stage5_v52
    from src.stage6_assemble import run_stage6

    print(f"=== [Mode: train] Full from-scratch training -> {run_dir} ===", flush=True)
    # Stage 0
    run_stage0(cfg, run_dir)
    manifest = read_json(run_dir / "stage0_prep" / "manifest.json")
    rb_p = run_dir / "stage0_prep" / "reason_bank.json"
    if rb_p.is_file():
        rb_p.unlink()
    _build_cross_cause_robust_reason_bank(manifest, rb_p, offline_bert_dir=resolve_path(cfg["paths"]["offline_bert_dir"]))

    # Stage 1 & Stage 2
    run_stage1(cfg, run_dir, mode="full")
    run_stage2(cfg, run_dir, mode="full")

    # Stage 3 EO v5 (100% Real Positives + Bird-Poop HN)
    _extract_eo_train_crops(manifest["train"]["EO"], int(cfg["stage3_eo"]["image_size"]), run_dir / "stage3_eo")
    run_stage3_v5(cfg, base_run_dir=run_dir, v3_run_dir=run_dir, v5_run_dir=run_dir, epochs=int(cfg["stage3_eo"]["epochs"]))
    apply_eo_v5_consensus(cfg, v1_dir=run_dir, v3_dir=run_dir, v5_dir=run_dir, weights=(1.0, 0.0, 0.0), use_eo_tracks=False)

    # Stage 4 IR v2 + v3 + v5 ensemble
    pal = np.load(run_dir / "stage0_prep" / "palette.npz")
    _extract_ir_train_caches(manifest["train"]["IR"], int(cfg["stage4_ir_base"]["image_size"]), pal["lut"], run_dir / "stage4_ir_base")
    v2_dir = run_dir / "stage4_v2_sub"
    v3_dir = run_dir / "stage4_v3_sub"
    for d in (v2_dir, v3_dir):
        for sub in ("stage0_prep", "stage1_geo", "stage2_track"):
            _copy_if_exists(run_dir / sub, d / sub)
    run_stage4_v2(cfg, base_run_dir=run_dir, v2_run_dir=v2_dir, epochs=int(cfg["stage4_ir_base"]["epochs"]), run_test_inference=True)
    run_stage4_v3(cfg, base_run_dir=run_dir, v3_run_dir=v3_dir, v2_run_dir=v2_dir, epochs=int(cfg["stage4_ir_base"]["epochs"]), run_test_inference=True)
    shutil.copy2(v3_dir / "stage4_ir_base" / "ir_oof_scores.npz", v3_dir / "stage4_ir_base" / "ir_oof_scores_raw_v3.npz")
    shutil.copy2(v3_dir / "stage4_ir_base" / "base_ir_scores.npz", v3_dir / "stage4_ir_base" / "base_ir_scores_raw_v3.npz")
    run_stage4_v5(cfg, base_run_dir=run_dir, v3_run_dir=v3_dir, v5_run_dir=run_dir, epochs=int(cfg["stage4_ir_base"]["epochs"]))
    apply_ir_v5_s4_consensus(cfg, v1_dir=run_dir, v2_dir=v2_dir, v3_dir=v3_dir, v5_dir=run_dir)

    # Stage 5 v5.2 & Stage 6
    run_stage5_v52(cfg, run_dir)
    s6 = run_stage6(cfg, run_dir, mode="full")
    print(f"\n[Mode: train DONE] submission={s6['submission_path']} | check={s6['official_check_returncode']} | counts={s6['counts']}", flush=True)
    return 0 if int(s6["official_check_returncode"]) == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="AI CUP 2026 Solar Panel TEAM_10967 Reproducible Pipeline")
    ap.add_argument("--mode", choices=("test", "quick-verify", "infer", "train"), required=True)
    ap.add_argument("--config", type=str, default=str(ANTIGRAVITY_DIR / "config.yaml"))
    ap.add_argument("--weights-dir", type=str, default=str(ANTIGRAVITY_DIR / "weights"))
    ap.add_argument("--run-name", type=str, default="repro_v52_submit")
    ap.add_argument("--device", type=str, default=None, help="Override device (e.g. cuda:0 or cpu)")
    args = ap.parse_args()

    t0 = time.time()
    if args.mode == "test":
        rc = run_mode_test()
    else:
        cfg = load_config(args.config)
        if args.device:
            cfg["project"]["device"] = args.device
        run_dir = resolve_path(cfg["paths"]["output_root"]) / args.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        weights_dir = Path(args.weights_dir)
        if not weights_dir.is_absolute():
            weights_dir = (ANTIGRAVITY_DIR / weights_dir).resolve()

        if args.mode == "quick-verify":
            rc = run_mode_quick_verify(cfg, weights_dir, run_dir)
        elif args.mode == "infer":
            rc = run_mode_infer(cfg, weights_dir, run_dir)
        else:
            rc = run_mode_train(cfg, run_dir)

    print(f"=== Elapsed: {time.time() - t0:.1f}s (exit={rc}) ===", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
