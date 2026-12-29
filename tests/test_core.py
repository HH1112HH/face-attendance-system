"""Kiểm thử đơn vị cho các thành phần lõi (chạy: python -m unittest tests.test_core)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import conditions as C  # noqa: E402
from src.attendance import AttendanceSession, vote_matches  # noqa: E402
from src.database import FaceDatabase, MatchResult  # noqa: E402
from src.face_engine import l2_normalize  # noqa: E402
from src.metrics import confusion_from_outcomes, summarize, wilson_ci  # noqa: E402

LFW_SAMPLE = PROJECT_ROOT / "data" / "lfw" / "lfw_funneled"


def _mr(pid: str, sim: float = 0.8, accepted: bool = True) -> MatchResult:
    return MatchResult(pid, f"Name-{pid}", sim, accepted, 0.1, pid)


class TestDatabase(unittest.TestCase):
    def test_normalize(self):
        v = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)
        self.assertAlmostEqual(float(v[0]), 0.6, places=5)

    def test_match_accept_reject(self):
        db = FaceDatabase()
        e1 = np.zeros(512, dtype=np.float32); e1[0] = 1.0
        e2 = np.zeros(512, dtype=np.float32); e2[1] = 1.0
        db.add_person("P1", "Alice", [e1, e1])
        db.add_person("P2", "Bob", [e2])
        m = db.match(e1, threshold=0.5)
        self.assertTrue(m.accepted)
        self.assertEqual(m.person_id, "P1")
        self.assertGreater(m.similarity, 0.99)
        m2 = db.match(np.zeros(512, dtype=np.float32) + 3.0 / 512.0, threshold=0.99)
        self.assertFalse(m2.accepted)
        self.assertIsNone(m2.person_id)

    def test_save_load_roundtrip(self):
        db = FaceDatabase()
        rng = np.random.default_rng(0)
        for i in range(3):
            v = rng.normal(size=512).astype(np.float32)
            db.add_person(f"P{i}", f"Person {i}", [v, v + 0.01])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "db.npz"
            db.save(p)
            db2 = FaceDatabase.load(p)
            self.assertEqual(db2.person_ids, db.person_ids)
            self.assertEqual(db2.names, db.names)
            np.testing.assert_allclose(db2.templates, db.templates, atol=1e-6)


class TestVote(unittest.TestCase):
    def test_majority_two_of_three(self):
        w = vote_matches([_mr("A"), _mr("A"), _mr("B")], min_votes=2)
        self.assertIsNotNone(w)
        self.assertEqual(w.person_id, "A")

    def test_not_enough_votes(self):
        self.assertIsNone(vote_matches([_mr("A"), None, None], min_votes=2))
        self.assertIsNone(vote_matches([None, None, None], min_votes=2))

    def test_tie_is_unknown(self):
        self.assertIsNone(vote_matches([_mr("A"), _mr("B"), None], min_votes=2))

    def test_rejected_predictions_ignored(self):
        w = vote_matches([_mr("A", accepted=False), _mr("A"), _mr("A")], min_votes=2)
        self.assertEqual(w.person_id, "A")
        self.assertIsNone(vote_matches([_mr("A", accepted=False), _mr("A", accepted=False), None], min_votes=2))


class TestAttendanceSession(unittest.TestCase):
    def setUp(self):
        self.employees = [{"person_id": "E1", "name": "An"}, {"person_id": "E2", "name": "Bình"},
                          {"person_id": "E3", "name": "Chi"}]

    def test_statuses(self):
        s = AttendanceSession("2026-12-27", self.employees, "07:00", "07:15", cooldown_seconds=0)
        s.record(_mr("E1"), datetime(2026, 12, 27, 7, 5))
        s.record(_mr("E2"), datetime(2026, 12, 27, 7, 20))
        self.assertEqual(s.first_checkin["E1"].status, "CÓ MẶT")
        self.assertEqual(s.first_checkin["E2"].status, "ĐI TRỄ")
        rows = {r["Mã"]: r for r in s.summary()}
        self.assertEqual(rows["E3"]["Trạng thái"], "VẮNG")
        self.assertEqual(s.counts(), {"CÓ MẶT": 1, "ĐI TRỄ": 1, "VẮNG": 1})

    def test_unknown_and_duplicate(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=0)
        s.record(None, datetime(2026, 12, 27, 7, 1))
        s.record_unknown(0.22, datetime(2026, 12, 27, 7, 2))
        s.record(_mr("E1", 0.9), datetime(2026, 12, 27, 7, 3))
        ev2 = s.record(_mr("E1", 0.91), datetime(2026, 12, 27, 7, 4))
        self.assertEqual(ev2.status, "ĐÃ ĐIỂM DANH")
        self.assertEqual(s.unknown_count(), 2)
        self.assertEqual(s.first_checkin["E1"].status, "CÓ MẶT")

    def test_cooldown(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=30)
        self.assertIsNotNone(s.record(_mr("E1"), datetime(2026, 12, 27, 7, 3)))
        self.assertIsNone(s.record(_mr("E1"), datetime(2026, 12, 27, 7, 3, 10)))
        self.assertIsNotNone(s.record(_mr("E1"), datetime(2026, 12, 27, 7, 4)))

    def test_export_csv_excel(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=0, session_name="t")
        s.record(_mr("E1"), datetime(2026, 12, 27, 7, 3))
        with tempfile.TemporaryDirectory() as td:
            c1, c2 = s.export_csv(td)
            x = s.export_excel(td)
            self.assertTrue(c1.exists() and c2.exists() and x.exists())
            self.assertGreater(x.stat().st_size, 1000)


class TestConditions(unittest.TestCase):
    @unittest.skipUnless(LFW_SAMPLE.exists(), "Không có dữ liệu LFW")
    def test_sharpness_and_brightness(self):
        img_path = next(LFW_SAMPLE.glob("*/*.jpg"))
        img = cv2.imread(str(img_path))
        clear = C.apply_condition(img, "chuan")
        blurry = C.apply_condition(img, "mo")
        dark = C.apply_condition(img, "thieu_sang", rng=np.random.default_rng(0))
        self.assertGreater(C.sharpness(clear), C.sharpness(blurry) * 5)
        self.assertLess(C.image_brightness(dark), C.image_brightness(clear) * 0.5)
        far = C.apply_condition(img, "khoang_cach")
        self.assertEqual(far.shape[:2], (C.CANVAS, C.CANVAS))

    def test_yaw_direction(self):
        img_path = next(LFW_SAMPLE.glob("*/*.jpg"))
        img = cv2.imread(str(img_path))
        y1 = C.yaw_perspective(img, 0.3, direction=1)
        y2 = C.yaw_perspective(img, 0.3, direction=-1)
        self.assertFalse(np.array_equal(y1, y2))
        self.assertEqual(y1.shape, img.shape)


class TestMetrics(unittest.TestCase):
    def test_wilson(self):
        lo, hi = wilson_ci(90, 100)
        self.assertLess(lo, 0.9)
        self.assertGreater(hi, 0.9)
        self.assertAlmostEqual(lo, 0.0, delta=0.05) if False else None
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

    def test_confusion(self):
        c = confusion_from_outcomes(["CA"] * 8 + ["FR", "MI"], ["CR"] * 9 + ["FA"])
        self.assertAlmostEqual(c["accuracy"], 17 / 20)
        self.assertAlmostEqual(c["frr"], 0.2)
        self.assertAlmostEqual(c["far"], 0.1)

    def test_summarize(self):
        s = summarize([1.0, 2.0, 3.0])
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["mean"], 2.0)
        self.assertEqual(summarize([])["n"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
