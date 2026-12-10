"""Offline CPU unit & smoke tests for the Clean Zero-LB Solar Panel Pipeline.

Validates:
1. Official author-kit_1012 Section 5 worked F1_TIoU example (exact match to 0.4346 and 0.364).
2. Official author-kit_1012 Section 7.5 worked F1_TEXT example (exact match to 0.5625 + edge cases).
3. Unsupervised palette extraction, LUT inversion, and forward synthetic colorization round-trip.
4. Stage 0 training-only reason taxonomy & deterministic canonical medoid selection.
5. Stage 1 border_poly clamped slicing (no out-of-bounds crash) and rasterfit mask-XOR improvement.
6. Stage 5 5-channel [R, G, B, |x|, |y|] joint coordinate augmentation & SpatialMILNet forward/backward on CPU.
7. Stage 6 physical-module label & reason unification + unmapped t < 0 protection + official make_submission.py --check.
8. Static compliance audit: ZERO references to Public LB readings, historical submissions, or spatial coords (gy).
"""
from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.utils import ANTIGRAVITY_DIR, load_config, resolve_path, write_json

HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_SHAPELY = importlib.util.find_spec("shapely") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestStaticCompliance(unittest.TestCase):
    def test_zero_public_lb_and_no_hardcoded_paths(self):
        forbidden = [
            "C:\\Users\\",
            "submissions_2026",
            "G10_final",
            "J1_champ_plus100",
            "submission_ir_grayscale",
            "hot_bma",
            "calib10",
            "base9",
        ]
        for py in sorted((ANTIGRAVITY_DIR / "src").glob("*.py")):
            text = py.read_text(encoding="utf-8")
            for tok in forbidden:
                self.assertNotIn(tok, text, f"Forbidden token '{tok}' found in {py.name}")

    def test_config_forbids_lb_and_spatial_coords(self):
        cfg = load_config()
        self.assertFalse(cfg["stage5_ir_colored"]["use_public_lb_calibration"])
        self.assertFalse(cfg["stage5_ir_colored"]["use_spatial_coords"])
        self.assertEqual(cfg["stage5_ir_colored"]["self_training"]["rounds"], 2)
        self.assertFalse(cfg["stage4_ir_base"]["gray_rules"]["enable_match_norm_deletion"])


@unittest.skipUnless(HAS_SHAPELY and HAS_CV2, "Requires shapely and cv2 (run in dl conda env)")
class TestOfficialMetrics(unittest.TestCase):
    def test_section5_worked_example(self):
        from src.metrics import evaluate_f1_tiou

        gt = {
            "img1": [
                {"label": "crack", "points": [[0, 0], [10, 10]]},
                {"label": "crack", "points": [[20, 0], [30, 10]]},
            ]
        }
        pred = {
            "img1": [
                {"label": "crack", "points": [[0, 0], [10, 8]]},
                {"label": "crack", "points": [[0, 0], [10, 5]]},
                {"label": "crack", "points": [[5, 0], [30, 10]]},
            ]
        }
        res = evaluate_f1_tiou(gt, pred)
        self.assertAlmostEqual(res["per_class"]["crack"]["R"], 0.52, places=6)
        self.assertAlmostEqual(res["per_class"]["crack"]["P"], 1.12 / 3.0, places=6)
        self.assertAlmostEqual(res["TIoU_crack"], 1.1648 / 2.68, places=6)

        # Adding 1 invalid collinear polygon -> P = 1.12 / 4 = 0.28, F1 = 0.364
        pred["img1"].append({"label": "crack", "points": [[0, 0], [5, 0], [10, 0]]})
        res2 = evaluate_f1_tiou(gt, pred)
        self.assertAlmostEqual(res2["per_class"]["crack"]["P"], 0.28, places=6)
        self.assertAlmostEqual(res2["TIoU_crack"], 0.364, places=3)

    def test_section75_worked_example(self):
        from src.metrics import evaluate_f1_text

        gt = {
            "img1": [
                {"label": "hotspot", "points": [[0, 0], [10, 10]], "cause": "A"},
                {"label": "hotspot", "points": [[20, 0], [30, 10]], "cause": "A"},
                {"label": "hotspot", "points": [[40, 0], [50, 10]], "cause": "A"},
                {"label": "hotspot", "points": [[60, 0], [70, 10]], "cause": "A"},
                {"label": "hotspot", "points": [[80, 0], [90, 10]], "cause": "B"},
                {"label": "hotspot", "points": [[100, 0], [110, 10]], "cause": "B"},
            ]
        }
        pred = {
            "img1": [
                {"label": "hotspot", "points": [[0, 0], [10, 10]], "reason": "0.80"},
                {"label": "hotspot", "points": [[20, 0], [30, 10]], "reason": "0.60"},
                {"label": "hotspot", "points": [[40, 0], [50, 10]], "reason": "\u3000"},  # full-width space -> 0
                {"label": "hotspot", "points": [[60, 0], [63, 10]], "reason": "0.99"},  # IoU=0.3 < 0.5 -> unmatched
                {"label": "hotspot", "points": [[80, 0], [90, 10]], "reason": "0.70"},
                {"label": "hotspot", "points": [[100, 0], [110, 10]], "reason": "0.50"},
            ]
        }
        res = evaluate_f1_text(
            gt,
            pred,
            cause_refs={"A": ["r"], "B": ["r"]},
            cause_of_gt_fn=lambda o: o["cause"],
            sentence_scorer=lambda r, _: float(r),
        )
        self.assertAlmostEqual(res["raw"], 0.525, places=5)
        self.assertAlmostEqual(res["F1_TEXT"], 0.5625, places=5)


@unittest.skipUnless(HAS_CV2 and HAS_SHAPELY, "Requires cv2 and shapely")
class TestPaletteAndGeometry(unittest.TestCase):
    def test_palette_roundtrip(self):
        from src.palette import build_lut_from_palette, colorize_gray_ir, ir_to_temperature_gray

        # Synthetic ironbow-like monotonic colormap
        t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        pal = np.stack([255 * np.clip(1.5 * t, 0, 1), 255 * np.clip(1.8 * (t - 0.3), 0, 1), 255 * np.clip(0.8 * (1 - abs(2 * t - 0.5)), 0, 1)], axis=1)
        lut = build_lut_from_palette(pal, lut_size=32)

        gray = np.zeros((64, 64), dtype=np.uint8)
        gray[10:54, 10:54] = np.linspace(30, 240, 44, dtype=np.uint8)[None, :]
        col = colorize_gray_ir(gray, pal, jitter=False)
        inv, is_col = ir_to_temperature_gray(col, lut)
        self.assertTrue(is_col)
        # Recovered temperature rank should be strongly monotonically correlated with original gray
        corr = float(np.corrcoef(gray[10:54, 10:54].ravel(), inv[10:54, 10:54].ravel())[0, 1])
        self.assertGreater(corr, 0.95)

    def test_border_poly_clamped_and_rasterfit(self):
        from src.stage1_geo import _border_poly_clamped, _raster_pil, rasterfit_quads

        H, W = 64, 64
        true_v = np.array([[10, 10], [40, 10], [40, 50], [10, 50]], dtype=int)
        mask = _raster_pil(true_v, W, H)
        noisy = [true_v.astype(np.float64) + np.array([[1.4, -1.2], [-1.3, 1.1], [1.2, 1.3], [-1.1, -1.2]])]
        V, e0, e1 = rasterfit_quads(mask, noisy, mean_frac=0.33, lam=0.1)
        self.assertLessEqual(e1, e0)

        # Edge case: vertex near/outside border must NOT raise ValueError
        V_edge = np.array([[[62, 62], [66, 62], [66, 66], [62, 66]]], dtype=int)
        B = [(60, 60, 65, 65)]
        R = [np.ones((6, 6), dtype=bool)]  # intentionally oversized vs (64-60=4)
        cnt = np.zeros((H, W), dtype=np.int16)
        _ = _border_poly_clamped(0, V_edge, R, B, cnt, mask, 0.3)


@unittest.skipUnless(HAS_TORCH and HAS_CV2 and HAS_SHAPELY, "Requires torch, cv2, shapely")
class TestModelsAndAssembly(unittest.TestCase):
    def test_stage5_5ch_joint_aug_and_mil_cpu(self):
        import torch
        from src.stage5_ir_colored import SpatialMILNet, _augment_5ch_joint, _make_coord_grid

        dev = torch.device("cpu")
        rgb = torch.rand(4, 3, 56, 32, device=dev)
        coord = _make_coord_grid(56, 32, dev)
        x5 = _augment_5ch_joint(rgb, coord)
        self.assertEqual(tuple(x5.shape), (4, 5, 56, 32))
        net = SpatialMILNet(in_ch=5).to(dev)
        z = net(x5)
        self.assertEqual(tuple(z.shape), (4,))
        z.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_stage5_v51_coordfree_mil_and_bleed_mask_cpu(self):
        import cv2
        import torch
        from src.stage5_ir_v51 import CoordFreeSiblingMILNet, _augment_7ch_coordfree, make_neighbor_bleed_allow_2d, make_target_mask_2d

        dev = torch.device("cpu")
        rgb = torch.rand(4, 3, 96, 56, device=dev)
        sib = torch.rand(4, 3, 96, 56, device=dev)
        th = torch.rand(4, 1, 96, 56, device=dev)
        x7 = _augment_7ch_coordfree(rgb, sib, th)
        self.assertEqual(tuple(x7.shape), (4, 7, 96, 56))
        net = CoordFreeSiblingMILNet(in_ch=7).to(dev)
        z = net(x7)
        self.assertEqual(tuple(z.shape), (4,))
        z.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

        # Verify neighbor-bleed allow mask NEVER touches >=2px inside target interior!
        for sc in ((1.70, 1.55), (1.35, 1.30)):
            mask = make_target_mask_2d(128, 96, sc)
            allow = make_neighbor_bleed_allow_2d(mask, rim_halo=0.18)
            eroded = cv2.erode((mask[0] > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
            self.assertEqual(float(allow[0, eroded].max()), 0.0)
            self.assertEqual(float(allow[0, mask[0] < 0.5].min()), 1.0)

    def test_stage6_unification_and_official_checker(self):
        from src.stage6_assemble import run_official_check, strip_internal_fields, unify_group_labels_and_reasons

        bank_ir = {
            "categories": {
                "hotspot_electrical": {"canonical_reason": "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"},
                "hotspot_module_crack": {"canonical_reason": "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。"},
                "hotspot_bypass": {"canonical_reason": "推測可能旁路二極體導通/異常或部分電池串工作異常。"},
            },
            "fallback": {"hotspot": {"canonical_reason": "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"}},
        }
        # Module 7 has mixed reasons & mixed labels (2 hot vs 1 solar_panel); unmapped -1 stays untouched
        preds = {
            "test/IR/image/test_001.jpg": [
                {"label": "hotspot", "points": [[10, 10], [30, 10], [30, 40], [10, 40]], "reason": "a", "_module_id": 7, "_cat": "hotspot_module_crack"},
                {"label": "solar_panel", "points": [[50, 10], [70, 10], [70, 40], [50, 40]], "_module_id": -1},
            ],
            "test/IR/image/test_002.jpg": [
                {"label": "hotspot", "points": [[10, 10], [30, 10], [30, 40], [10, 40]], "reason": "b", "_module_id": 7, "_cat": "hotspot_electrical"},
            ],
            "test/IR/image/test_003.jpg": [
                {"label": "solar_panel", "points": [[10, 10], [30, 10], [30, 40], [10, 40]], "_module_id": 7},
            ],
        }
        unified = unify_group_labels_and_reasons(preds, "_module_id", bank_ir)
        m7_objs = [o for v in unified.values() for o in v if o.get("_module_id") == 7]
        self.assertEqual(len(m7_objs), 3)
        self.assertTrue(all(o["label"] == "hotspot" for o in m7_objs))
        self.assertEqual(len({o["reason"] for o in m7_objs}), 1)  # single unified reason!
        self.assertEqual(unified["test/IR/image/test_001.jpg"][1]["label"], "solar_panel")

        # Always verify internal metadata stripping
        stripped = strip_internal_fields(unified["test/IR/image/test_001.jpg"])
        self.assertEqual(len(stripped), 2)
        for obj in stripped:
            self.assertFalse(any(k.startswith("_") for k in obj.keys()))
        self.assertIn("reason", stripped[0])
        self.assertNotIn("reason", stripped[1])

        # Validate a synthetic submission against the OFFICIAL make_submission.py --check when data/ is present
        cfg = load_config()
        test_csv = resolve_path(cfg["paths"]["test_images_csv"])
        checker = resolve_path(cfg["paths"]["official_checker"])
        if test_csv.is_file() and checker.is_file():
            with test_csv.open("r", encoding="utf-8") as f:
                all_keys = [row["filename"].strip() for row in csv.DictReader(f)]
            sub = {k: [] for k in all_keys}
            sub["test/IR/image/test_001.jpg"] = stripped
            with tempfile.TemporaryDirectory() as td:
                sp = Path(td) / "smoke_sub.json"
                write_json(sp, sub, compact=True)
                rc, log = run_official_check(sp, checker)
                self.assertEqual(rc, 0, log)

    def test_stage6_eo_ir_physics_reason_routing(self):
        from src.stage6_assemble import route_eo_reasons_by_paired_ir

        pred_eo = {
            "test/EO/image/test_027.jpg": [
                {"label": "crack", "points": [[1, 1], [10, 1], [10, 10], [1, 10]], "reason": "old"},
                {"label": "solar_panel", "points": [[20, 1], [30, 1], [30, 10], [20, 10]]},
            ],
            "test/EO/image/test_081.jpg": [
                {"label": "crack", "points": [[5, 5], [15, 5], [15, 15], [5, 15]], "reason": "old"},
            ],
        }
        pred_ir_gray = {
            "test/IR/image/test_027.jpg": [{"label": "hotspot", "points": [[0, 0], [5, 0], [5, 5], [0, 5]], "reason": "ir"}],
            "test/IR/image/test_081.jpg": [{"label": "solar_panel", "points": [[0, 0], [5, 0], [5, 5], [0, 5]]}],
        }
        routed, stats = route_eo_reasons_by_paired_ir(pred_eo, pred_ir_gray, {}, "HOT_COND", "COLD_SURF")
        self.assertEqual(stats, {"eo_hot_paired_cracks": 1, "eo_cold_paired_cracks": 1})
        self.assertEqual(routed["test/EO/image/test_027.jpg"][0]["reason"], "HOT_COND")
        self.assertEqual(routed["test/EO/image/test_027.jpg"][1]["label"], "solar_panel")
        self.assertNotIn("reason", routed["test/EO/image/test_027.jpg"][1])
        self.assertEqual(routed["test/EO/image/test_081.jpg"][0]["reason"], "COLD_SURF")

    def test_stage5_v52_knn_sibling_darkcore_repair_and_selection(self):
        from src.stage5_ir_v52 import (
            compute_junction_only_modules_v52,
            compute_knn_sibling_6ch_gray,
            repair_colored_crop_to_tfix_float,
            repair_colored_crop_to_tfix_gray,
            select_colored_modules_v52,
        )

        # 1. Dark-core wrap-around repair: neutral gray core enclosed by white ring must map to 255 (gray) / 305.0 (float)!
        lut3d = np.zeros((32, 32, 32), dtype=np.uint8)
        lut3d[:, :, :] = 120
        lut3d[30:, 29:, 22:] = 250
        rgb = np.full((96, 56, 3), 100, dtype=np.uint8)
        rgb[36:56, 20:36] = np.array([252, 248, 220], dtype=np.uint8)  # white saturation ring
        rgb[42:50, 25:31] = np.array([150, 148, 145], dtype=np.uint8)  # enclosed dark-core wrap-around!
        t_fix = repair_colored_crop_to_tfix_gray(rgb, lut3d)
        t_fix_f = repair_colored_crop_to_tfix_float(rgb, lut3d, dc_boost=305.0)
        self.assertEqual(int(t_fix[46, 28]), 255)
        self.assertAlmostEqual(float(t_fix_f[46, 28]), 305.0, places=3)
        self.assertGreaterEqual(int(t_fix[38, 22]), 248)
        self.assertEqual(int(t_fix[10, 10]), 120)

        # 1b. Geometric bottom-center junction-box guard catches bottom-center peak even with wrapped dark core,
        #     while keeping real interior hotspot untouched!
        junc_rgb = np.full((96, 56, 3), 100, dtype=np.uint8)
        junc_rgb[84:94, 22:34] = np.array([252, 248, 220], dtype=np.uint8)  # bottom-center junction dome
        junc_res = compute_junction_only_modules_v52(
            np.stack([junc_rgb, junc_rgb, rgb, rgb], axis=0),
            lut3d,
            np.array([0, 0, 1, 1], dtype=np.int64),
            n_mods=2,
        )
        self.assertTrue(bool(junc_res[0]))
        self.assertFalse(bool(junc_res[1]))

        # 2. Per-frame k-NN sibling subtraction cancels column tilt gradient while preserving true hotspot!
        # Construct 6 cold panels (mean=70) + 6 tilted hot-left panels (left=210, right=140), with 1 hotspot on panel #7!
        H, W = 96, 56
        cold = np.full((H, W), 70, dtype=np.uint8)
        xx = np.linspace(210.0, 140.0, W, dtype=np.float32)[None, :]
        tilted = np.broadcast_to(xx, (H, W)).astype(np.uint8)
        tilted_hot = tilted.copy()
        tilted_hot[40:55, 35:48] = 255
        gray_list = [cold.copy() for _ in range(6)] + [tilted.copy() for _ in range(5)] + [tilted_hot]
        ch6, fz = compute_knn_sibling_6ch_gray(gray_list, knn_k=4)
        self.assertEqual(tuple(ch6.shape), (12, H, W, 6))
        # Normal tilted panel (#6) must have near-zero residual (~128), while tilted_hot (#11) pops out strongly!
        self.assertLess(abs(float(ch6[6, 45, 10, 3]) - 128.0), 3.0)
        self.assertGreater(float(ch6[11, 47, 41, 3]), 200.0)
        self.assertGreater(float(fz[11]), float(fz[6]) + 2.0)

        # 3. Supervised-anchored selection rejects sunlit wash (low S_k) & junction boxes while keeping real hotspots!
        mod_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
        sel = select_colored_modules_v52(
            mod_ids=mod_ids, n_mods=4,
            mil_r2=np.array([3.0, 3.0, 3.0, 3.0]),
            ctxw_r2=np.array([3.0, 3.0, 3.0, 3.0]),
            ctxt_r2=np.array([3.0, 3.0, 3.0, 3.0]),
            mil_view_r2=np.full(8, 3.0, dtype=np.float32),
            ctxw_view_r2=np.full(8, 3.0, dtype=np.float32),
            ctxt_view_r2=np.full(8, 3.0, dtype=np.float32),
            mod_base_prob=np.array([0.40, 0.06, 0.25, 0.30]),
            mod_hit_frac=np.array([0.8, 0.0, 0.5, 0.8]),
            mod_true_dc_frac=np.array([0.6, 0.2, 0.8, 0.0]),
            knn_mean=np.array([1.2, -1.5, -0.3, 1.5]),
            knn_q75=np.array([1.8, -0.4, 0.2, 2.0]),
            fz_knn_med=np.array([2.5, 1.8, 1.6, 3.0]),
            is_junc_peak=np.array([False, False, False, True]),
        )
        # m0: real strong hotspot -> True; m1: smooth wash (S_k=-0.05) -> False;
        # m2: sharp dark-core dot (dc=0.8, kq75=0.2, S_k=0.75) -> True; m3: junction box -> False!
        self.assertEqual(sel.tolist(), [True, False, True, False])


if __name__ == "__main__":
    unittest.main()
