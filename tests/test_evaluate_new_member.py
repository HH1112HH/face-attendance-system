"""Kiểm thử các hàm thuần của scripts/evaluate_new_member.py (không cần model/ảnh thật)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import evaluate_new_member as ev  # noqa: E402


class TestClassifyOutcome(unittest.TestCase):
    def test_own_above_threshold_is_ca(self):
        self.assertEqual(ev.classify_outcome("ME01", "ME01", 0.90, 0.40), "CA")

    def test_own_below_threshold_is_fr(self):
        self.assertEqual(ev.classify_outcome("ME01", "ME01", 0.39, 0.40), "FR")

    def test_other_person_top1_is_mi(self):
        self.assertEqual(ev.classify_outcome("E02", "ME01", 0.95, 0.40), "MI")

    def test_no_face_is_mi(self):
        self.assertEqual(ev.classify_outcome(None, "ME01", float("nan"), 0.40), "MI")


class TestSummarizeAttempts(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"condition": "chuan", "outcome": "CA", "top1": "ME01", "sim_person": 0.90,
             "sim_lfw_max": 0.10, "face_px": 100.0, "brightness": 120.0},
            {"condition": "chuan", "outcome": "CA", "top1": "ME01", "sim_person": 0.70,
             "sim_lfw_max": 0.05, "face_px": 80.0, "brightness": 130.0},
            {"condition": "chuan", "outcome": "FR", "top1": "ME01", "sim_person": 0.30,
             "sim_lfw_max": 0.20, "face_px": 60.0, "brightness": 100.0},
            {"condition": "chuan", "outcome": "MI", "top1": None, "sim_person": None,
             "sim_lfw_max": None, "face_px": None, "brightness": 90.0},
            {"condition": "mo", "outcome": "MI", "top1": "E02", "sim_person": 0.10,
             "sim_lfw_max": 0.50, "face_px": 50.0, "brightness": 80.0},
        ]

    def test_summary_counts_and_means(self):
        out = ev.summarize_attempts(self.rows, ["chuan", "mo"], 0.40)
        self.assertEqual([s["condition"] for s in out], ["chuan", "mo"])
        s = out[0]
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["det_rate"], 0.75)
        self.assertEqual((s["CA"], s["FR"], s["MI"]), (2, 1, 1))
        self.assertAlmostEqual(s["sim_person_mean"], (0.90 + 0.70 + 0.30) / 3, places=4)
        self.assertEqual((s["sim_person_min"], s["sim_person_max"]), (0.30, 0.90))
        self.assertEqual(s["max_sim_lfw"], 0.20)
        self.assertAlmostEqual(s["face_px_mean"], (100 + 80 + 60) / 3, places=1)
        self.assertAlmostEqual(s["brightness_mean"], (120 + 130 + 100 + 90) / 4, places=1)

    def test_condition_with_only_wrong_top1(self):
        out = ev.summarize_attempts(self.rows, None, 0.40)
        self.assertEqual([s["condition"] for s in out], ["chuan", "mo"])  # giữ thứ tự xuất hiện
        mo = out[1]
        self.assertEqual((mo["n"], mo["CA"], mo["FR"], mo["MI"]), (1, 0, 0, 1))
        self.assertAlmostEqual(mo["det_rate"], 1.0)
        self.assertAlmostEqual(mo["sim_person_mean"], 0.10)
        self.assertAlmostEqual(mo["max_sim_lfw"], 0.50)

    def test_default_threshold_is_040(self):
        out = ev.summarize_attempts(self.rows, ["chuan"])
        self.assertEqual(out[0]["CA"], 2)
        self.assertEqual(out[0]["FR"], 1)


class TestThresholdSweep(unittest.TestCase):
    def test_sweep_values(self):
        rows = [
            {"top1": "ME01", "sim_person": 0.90},
            {"top1": "ME01", "sim_person": 0.50},
            {"top1": "ME01", "sim_person": 0.30},
            {"top1": "E02", "sim_person": 0.80},   # top1 sai -> không tính là chấp nhận
            {"top1": None, "sim_person": None},     # không có mặt
        ]
        impostor = [0.10, 0.35, 0.60]
        sw = ev.threshold_sweep(rows, "ME01", impostor, thresholds=[0.30, 0.40, 0.70])
        self.assertEqual([r["threshold"] for r in sw], [0.30, 0.40, 0.70])
        self.assertAlmostEqual(sw[0]["tpr"], 3 / 5)
        self.assertAlmostEqual(sw[0]["fpr"], 2 / 3, places=4)
        self.assertAlmostEqual(sw[1]["tpr"], 2 / 5)
        self.assertAlmostEqual(sw[1]["frr"], 3 / 5)
        self.assertAlmostEqual(sw[1]["fpr"], 1 / 3, places=4)
        self.assertAlmostEqual(sw[2]["tpr"], 1 / 5)
        self.assertEqual(sw[2]["fpr"], 0.0)
        self.assertEqual((sw[0]["n_genuine"], sw[0]["n_impostor"]), (5, 3))

    def test_sweep_empty_inputs(self):
        sw = ev.threshold_sweep([], "ME01", [], thresholds=[0.4])
        self.assertEqual(sw[0]["tpr"], 0.0)
        self.assertEqual(sw[0]["fpr"], 0.0)


class TestMakeFarVariant(unittest.TestCase):
    def test_variant_is_640_canvas_and_face_shrinks(self):
        img = np.full((480, 640, 3), 25, dtype=np.uint8)       # nền tối như ảnh LFW
        img[100:260, 200:320] = 255                             # "khuôn mặt" sáng 120x160
        orig_bright = int((img.mean(axis=2) > 128).sum())
        var = ev.make_far_variant(img, (200, 100, 320, 260), 1.05)
        self.assertEqual(var.shape, (640, 640, 3))
        bright = int((var.mean(axis=2) > 128).sum())
        self.assertGreater(bright, 200)                         # mặt vẫn còn trong khung
        self.assertLess(bright, orig_bright * 0.3)              # nhưng nhỏ đi rất nhiều
        # tâm khung là vùng mặt (sáng)
        self.assertGreater(float(var[320, 320].mean()), 128)

    def test_variant_with_out_of_bounds_bbox(self):
        img = np.full((480, 640, 3), 200, dtype=np.uint8)
        var = ev.make_far_variant(img, (-50, -50, 80, 90), 1.05)
        self.assertEqual(var.shape, (640, 640, 3))

    def test_make_condition_images(self):
        rng = np.random.default_rng(0)
        img = np.full((480, 640, 3), 150, dtype=np.uint8)
        img[100:260, 200:320] = rng.integers(0, 255, (160, 120, 3), dtype=np.uint8)
        base_bbox = (200, 100, 320, 260)

        same = ev.make_condition_image(img, "chuan", 0, base_bbox)
        np.testing.assert_array_equal(same, img)
        self.assertIsNot(same, img)

        dark = ev.make_condition_image(img, "khoang_cach", 0, base_bbox)
        self.assertEqual(dark.shape, (640, 640, 3))

        dark = ev.make_condition_image(img, "thieu_sang", 0, base_bbox)
        self.assertLess(float(dark.mean()), float(img.mean()))

        tilted = ev.make_condition_image(img, "goc_nghieng", 0, base_bbox)
        self.assertEqual(tilted.shape, img.shape)

        blurred = ev.make_condition_image(img, "mo", 0, base_bbox)
        self.assertEqual(blurred.shape, img.shape)

        for cond in ("khoang_cach_vua", "khoang_cach_lfw"):
            far = ev.make_condition_image(img, cond, 0, base_bbox)
            self.assertEqual(far.shape, (640, 640, 3))


class TestRenderMarkdown(unittest.TestCase):
    def _meta(self):
        return {"person_id": "ME01", "name": "Nguyen Van Test", "date": "2026-12-29",
                "db": "outputs/db/lfw_plus_me_db.npz", "db_size": 31, "n_test_images": 2,
                "photos": "data/nhom_photos/ME01/test/chuan", "threshold": 0.40,
                "det_size": 640, "tmpl_mean": -0.01}

    def test_renders_sections_and_tables(self):
        rows = [
            {"condition": "chuan", "outcome": "CA", "top1": "ME01", "sim_person": 0.9,
             "sim_lfw_max": 0.1, "face_px": 100.0, "brightness": 120.0},
            {"condition": "chuan", "outcome": "FR", "top1": "ME01", "sim_person": 0.3,
             "sim_lfw_max": 0.2, "face_px": 80.0, "brightness": 110.0},
            {"condition": "mo", "outcome": "CA", "top1": "ME01", "sim_person": 0.7,
             "sim_lfw_max": 0.1, "face_px": 90.0, "brightness": 100.0},
            {"condition": "khoang_cach_lfw", "outcome": "CA", "top1": "ME01", "sim_person": 0.8,
             "sim_lfw_max": 0.1, "face_px": 43.0, "brightness": 100.0},
        ]
        summary = ev.summarize_attempts(rows, ["chuan", "mo", "khoang_cach_lfw"], 0.40)
        sweep = ev.threshold_sweep(rows, "ME01", [0.1, 0.2], thresholds=[0.40])
        tmpl_rows = [{"lfw_id": "E01", "cosine": 0.05}, {"lfw_id": "E02", "cosine": 0.12}]
        lfw_rows = [
            {"subject_id": "E01", "condition": "chuan", "detected": True, "top1": "E01",
             "sim_person": 0.05, "correct_top1": True},
            {"subject_id": "E02", "condition": "chuan", "detected": True, "top1": "E02",
             "sim_person": 0.12, "correct_top1": True},
        ]
        lfw_summary = [{"condition": "chuan", "gen_sim_mean": "0.766", "frr": "0.0167"},
                       {"condition": "mo", "gen_sim_mean": "0.542", "frr": "0.0875"}]
        md = ev.render_markdown(self._meta(), summary, sweep, tmpl_rows, lfw_rows, lfw_summary)
        self.assertIn("# Kết quả đánh giá khuôn mặt mới ME01 (Nguyen Van Test) trên bộ dữ liệu LFW", md)
        self.assertIn("## 1. Tóm tắt", md)
        self.assertIn("## 2. Kết quả genuine theo điều kiện", md)
        self.assertIn("## 3. Quét ngưỡng cosine", md)
        self.assertIn("## 4. So sánh với 30 người LFW", md)
        self.assertIn("| Điều kiện | n | Det | CA | FR | MI |", md)
        self.assertIn("**3/4**", md)                    # 3 CA / 4 lượt
        self.assertIn("0.12", md)                       # tmpl max
        self.assertIn("0.766", md)                      # LFW comparison
        self.assertIn("khoang_cach_lfw", md)            # dòng far công bằng vẫn có trong bảng

    def test_without_lfw_data_prints_note(self):
        summary = ev.summarize_attempts(
            [{"condition": "chuan", "outcome": "CA", "top1": "ME01", "sim_person": 0.9,
              "sim_lfw_max": 0.1, "face_px": 100.0, "brightness": 120.0}], ["chuan"], 0.40)
        sweep = ev.threshold_sweep([], "ME01", [], thresholds=[0.40])
        md = ev.render_markdown(self._meta(), summary, sweep, [], [], [])
        self.assertIn("Không tìm thấy `outputs/results/lfw_test_summary.csv`", md)
        self.assertNotIn("| Điều kiện | Genuine sim TB", md)   # không có bảng so sánh


if __name__ == "__main__":
    unittest.main(verbosity=2)
