"""Kiểm thử logic đăng ký khuôn mặt (src/enrollment.py) — không cần model/camera."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.enrollment import (DEFAULT_ENROLLMENT, REASON_LABELS,  # noqa: E402
                            assess_enroll_frame, assess_frame_bgr,
                            get_enrollment_cfg, pick_template, warn_duplicates)


def unit(idx: int = 0) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    v[idx] = 1.0
    return v


def near(idx: int = 0, eps: float = 0.01, seed: int = 0) -> np.ndarray:
    """Vector gần với unit(idx) (nhiễu nhỏ, đã chuẩn hóa) — giả lập các ảnh cùng một người."""
    rng = np.random.default_rng(seed)
    v = unit(idx) + eps * rng.normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def face_like(det: float = 0.9, px: float = 180.0):
    return SimpleNamespace(det_score=det, face_px=px)


class TestAssessEnrollFrame(unittest.TestCase):
    def test_all_ok(self):
        rep = assess_enroll_frame(face_like(0.9, 180.0), 150.0, 120.0)
        self.assertTrue(rep.ok)
        self.assertEqual(rep.reasons, [])
        self.assertEqual(rep.messages, [])
        self.assertTrue(all(rep.checks.values()))
        self.assertEqual((rep.det_score, rep.face_px, rep.sharpness, rep.brightness),
                         (0.9, 180.0, 150.0, 120.0))

    def test_no_face(self):
        rep = assess_enroll_frame(None, 150.0, 120.0)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.reasons, ["no_face"])
        self.assertEqual(rep.messages, ["Không thấy khuôn mặt"])
        self.assertFalse(rep.checks["no_face"])
        self.assertFalse(rep.checks["det_score"])
        self.assertFalse(rep.checks["face_px"])

    def test_each_failure_reason(self):
        rep = assess_enroll_frame(face_like(0.5, 180.0), 150.0, 120.0)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.reasons, ["det_score"])
        self.assertEqual(rep.messages, ["Độ tin cậy phát hiện thấp"])
        self.assertFalse(rep.checks["det_score"])

        rep = assess_enroll_frame(face_like(0.9, 100.0), 150.0, 120.0)
        self.assertEqual(rep.reasons, ["face_px"])
        self.assertEqual(rep.messages, ["Khuôn mặt quá nhỏ / ở xa"])

        rep = assess_enroll_frame(face_like(0.9, 180.0), 10.0, 120.0)
        self.assertEqual(rep.reasons, ["sharpness"])
        self.assertEqual(rep.messages, ["Ảnh bị mờ / rung"])

        rep = assess_enroll_frame(face_like(0.9, 180.0), 150.0, 20.0)
        self.assertEqual(rep.reasons, ["brightness"])
        self.assertEqual(rep.messages, ["Ảnh quá tối"])

    def test_multiple_reasons_in_order(self):
        rep = assess_enroll_frame(face_like(0.5, 100.0), 10.0, 20.0)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.reasons, ["det_score", "face_px", "sharpness", "brightness"])
        self.assertEqual(rep.messages, [REASON_LABELS[r] for r in rep.reasons])

    def test_custom_cfg_overrides(self):
        self.assertTrue(assess_enroll_frame(face_like(0.9, 130.0), 150.0, 120.0).ok)
        rep = assess_enroll_frame(face_like(0.9, 130.0), 150.0, 120.0, {"min_face_px": 160})
        self.assertFalse(rep.ok)
        self.assertEqual(rep.reasons, ["face_px"])
        rep = assess_enroll_frame(face_like(0.9, 180.0), 25.0, 90.0, {"min_sharpness": 20.0})
        self.assertTrue(rep.ok)

    def test_assess_frame_bgr(self):
        dark = np.zeros((480, 640, 3), dtype=np.uint8)
        rep = assess_frame_bgr(dark, face_like(0.9, 180.0))
        self.assertFalse(rep.ok)
        self.assertIn("brightness", rep.reasons)
        self.assertIn("sharpness", rep.reasons)
        noisy = np.random.default_rng(0).integers(120, 200, (480, 640, 3), dtype=np.uint8)
        rep2 = assess_frame_bgr(noisy, face_like(0.9, 180.0))
        self.assertTrue(rep2.ok, rep2.messages)
        rep3 = assess_frame_bgr(None, face_like(0.9, 180.0))
        self.assertFalse(rep3.ok)
        self.assertIn("no_face", rep3.reasons)


class TestPickTemplate(unittest.TestCase):
    def test_all_consistent_keeps_all(self):
        embs = [near(0, 0.01, seed=i) for i in range(5)]
        pick = pick_template(embs, outlier_cosine=0.15, min_count=3)
        self.assertEqual(pick.kept, [0, 1, 2, 3, 4])
        self.assertEqual(pick.dropped, [])
        self.assertAlmostEqual(float(np.linalg.norm(pick.template)), 1.0, places=5)
        self.assertGreater(float(pick.template @ unit(0)), 0.99)
        self.assertGreater(pick.pairwise_mean, 0.94)
        self.assertGreater(pick.pairwise_min, 0.9)
        self.assertGreater(pick.mean_cosine_kept, 0.98)

    def test_drops_single_outlier(self):
        outlier = unit(1) * 0.99 + 0.01 * unit(2)       # gần như trực giao với nhóm còn lại
        embs = [near(0, 0.01, seed=i) for i in range(4)] + [outlier]
        pick = pick_template(embs, outlier_cosine=0.15, min_count=3)
        self.assertEqual(pick.dropped, [4])
        self.assertEqual(pick.kept, [0, 1, 2, 3])
        self.assertGreater(float(pick.template @ unit(0)), 0.99)
        self.assertGreater(pick.pairwise_min, 0.9)
        self.assertGreater(pick.mean_cosine_kept, 0.98)

    def test_keeps_min_count_even_with_outlier(self):
        embs = [near(0, 0.01, seed=0), near(0, 0.01, seed=1), unit(1)]
        pick = pick_template(embs, outlier_cosine=0.15, min_count=3)   # n == min_count -> không loại
        self.assertEqual(pick.dropped, [])
        self.assertEqual(pick.kept, [0, 1, 2])
        self.assertAlmostEqual(float(np.linalg.norm(pick.template)), 1.0, places=5)

    def test_large_outlier_cosine_keeps_all(self):
        embs = [near(0, 0.01, seed=i) for i in range(4)] + [unit(1)]
        pick = pick_template(embs, outlier_cosine=1.5, min_count=3)
        self.assertEqual(pick.dropped, [])
        self.assertEqual(pick.kept, [0, 1, 2, 3, 4])

    def test_min_count_four_drops_only_while_enough_remain(self):
        embs = [near(0, 0.01, seed=i) for i in range(4)] + [unit(1)]
        pick = pick_template(embs, outlier_cosine=0.15, min_count=4)   # 5 > 4 -> được phép loại 1, còn 4
        self.assertEqual(pick.dropped, [4])
        self.assertEqual(pick.kept, [0, 1, 2, 3])

    def test_too_few_raises(self):
        with self.assertRaises(ValueError) as ctx:
            pick_template([unit(0), unit(1)], min_count=3)
        self.assertIn("ít nhất 3", str(ctx.exception))
        with self.assertRaises(ValueError):
            pick_template([], min_count=3)

    def test_single_embedding_when_min_count_one(self):
        pick = pick_template([unit(0)], min_count=1)
        self.assertEqual((pick.kept, pick.dropped), ([0], []))
        np.testing.assert_allclose(pick.template, unit(0), atol=1e-6)
        self.assertEqual((pick.pairwise_mean, pick.pairwise_min, pick.mean_cosine_kept), (1.0, 1.0, 1.0))

    def test_inputs_not_mutated(self):
        embs = [near(0, 0.01, seed=i) for i in range(5)]
        backup = [e.copy() for e in embs]
        pick_template(embs)
        for a, b in zip(embs, backup):
            np.testing.assert_array_equal(a, b)


class TestWarnDuplicates(unittest.TestCase):
    def setUp(self):
        self.db = FaceDatabase()
        self.db.add_person("A", "An", [unit(0)])
        self.db.add_person("B", "Bình", [unit(1)])
        self.db.add_person("C", "Chi", [near(2, 0.01)])

    def test_matches_sorted_descending(self):
        q = unit(0) + unit(1)
        q = q / np.linalg.norm(q)
        out = warn_duplicates(q, self.db, threshold=0.40)
        self.assertEqual([d["person_id"] for d in out], ["A", "B"])
        self.assertAlmostEqual(out[0]["similarity"], 0.7071, places=3)
        self.assertEqual(out[0]["name"], "An")

    def test_exact_match_and_threshold(self):
        out = warn_duplicates(unit(0), self.db, threshold=0.40)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["person_id"], "A")
        self.assertAlmostEqual(out[0]["similarity"], 1.0, places=4)
        self.assertEqual(warn_duplicates(unit(0), self.db, threshold=1.01), [])

    def test_exclude_id_and_empty_cases(self):
        self.assertEqual(warn_duplicates(unit(0), self.db, 0.40, exclude_id="A"), [])
        self.assertEqual(warn_duplicates(unit(9), self.db, 0.40), [])
        self.assertEqual(warn_duplicates(unit(0), FaceDatabase(), 0.40), [])


class TestEnrollmentConfig(unittest.TestCase):
    def test_config_matches_defaults(self):
        cfg = load_config()
        e = get_enrollment_cfg(cfg)
        self.assertEqual(e, DEFAULT_ENROLLMENT)
        self.assertEqual((e["target_count"], e["min_count"]), (5, 3))
        self.assertEqual((e["min_det_score"], e["min_face_px"]), (0.60, 120))
        self.assertEqual((e["min_sharpness"], e["min_brightness"]), (40.0, 55.0))
        self.assertEqual((e["outlier_cosine"], e["duplicate_warn_cosine"]), (0.15, 0.40))

    def test_get_enrollment_cfg_partial_override(self):
        e = get_enrollment_cfg({"enrollment": {"min_count": 4, "unknown_key": 1}})
        self.assertEqual(e["min_count"], 4)
        self.assertEqual(e["target_count"], 5)
        self.assertNotIn("unknown_key", e)
        self.assertEqual(get_enrollment_cfg(None), DEFAULT_ENROLLMENT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
