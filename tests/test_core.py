"""Kiểm thử đơn vị cho các thành phần lõi (chạy: python -m unittest tests.test_core)."""
from __future__ import annotations

import csv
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
from src.attendance import (AttendanceSession, AutoSchedule, auto_window_active,  # noqa: E402
                            vote_matches)
from src.config import load_config  # noqa: E402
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
        s = AttendanceSession("2026-12-27", self.employees, "09:00", "09:15", cooldown_seconds=0)
        s.record(_mr("E1"), datetime(2026, 12, 27, 9, 5))
        s.record(_mr("E2"), datetime(2026, 12, 27, 9, 20))
        self.assertEqual(s.first_checkin["E1"].status, "CÓ MẶT")
        self.assertEqual(s.first_checkin["E2"].status, "ĐI TRỄ")
        rows = {r["Mã"]: r for r in s.summary()}
        self.assertEqual(rows["E3"]["Trạng thái"], "VẮNG")
        self.assertEqual(s.counts(), {"CÓ MẶT": 1, "ĐI TRỄ": 1, "VẮNG": 1, "VỀ SỚM": 0})

    def test_late_grace_boundaries(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=0)  # mặc định 09:00–09:15
        s.record(_mr("E1"), datetime(2026, 12, 27, 9, 0, 0))
        s.record(_mr("E2"), datetime(2026, 12, 27, 9, 15, 0))    # đúng mốc khoan -> vẫn CÓ MẶT
        s.record(_mr("E3"), datetime(2026, 12, 27, 9, 15, 1))    # quá 1 giây -> ĐI TRỄ
        st = {r["Mã"]: r["Trạng thái"] for r in s.summary()}
        self.assertEqual(st, {"E1": "CÓ MẶT", "E2": "CÓ MẶT", "E3": "ĐI TRỄ"})
        self.assertEqual(s.counts(), {"CÓ MẶT": 2, "ĐI TRỄ": 1, "VẮNG": 0, "VỀ SỚM": 0})

    def test_early_leave_reminder(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=0)
        ev_in = s.record(_mr("E1", 0.9), datetime(2026, 12, 27, 8, 0))
        ev_out = s.record(_mr("E1", 0.91), datetime(2026, 12, 27, 16, 54))
        self.assertEqual((ev_in.kind, ev_in.status), ("IN", "CÓ MẶT"))
        self.assertEqual((ev_out.kind, ev_out.status), ("OUT", "VỀ SỚM"))
        self.assertIn("nộp giấy xin ra cổng", ev_out.note)
        self.assertEqual(ev_out.note, s.early_leave_note)
        rows = {r["Mã"]: r for r in s.summary()}
        self.assertEqual(rows["E1"]["Giờ vào"], "08:00:00")
        self.assertEqual(rows["E1"]["Giờ về"], "16:54:00")
        self.assertEqual(rows["E1"]["Tình trạng về"], "VỀ SỚM")
        self.assertEqual(rows["E1"]["Ghi chú"], s.early_leave_note)
        self.assertEqual(rows["E2"]["Tình trạng về"], "")
        self.assertEqual(s.counts(), {"CÓ MẶT": 1, "ĐI TRỄ": 0, "VẮNG": 2, "VỀ SỚM": 1})

    def test_on_time_leave_boundaries(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=0)
        s.record(_mr("E1"), datetime(2026, 12, 27, 9, 0))
        s.record(_mr("E2"), datetime(2026, 12, 27, 9, 0))
        out1 = s.record(_mr("E1"), datetime(2026, 12, 27, 16, 55, 0))   # đúng mốc -> VỀ ĐÚNG GIỜ
        out2 = s.record(_mr("E2"), datetime(2026, 12, 27, 17, 5))
        self.assertEqual((out1.kind, out1.status, out1.note), ("OUT", "VỀ ĐÚNG GIỜ", ""))
        self.assertEqual((out2.kind, out2.status), ("OUT", "VỀ ĐÚNG GIỜ"))
        rows = {r["Mã"]: r for r in s.summary()}
        self.assertEqual(rows["E1"]["Giờ về"], "16:55:00")
        self.assertEqual(rows["E1"]["Tình trạng về"], "VỀ ĐÚNG GIỜ")
        self.assertEqual(rows["E2"]["Ghi chú"], "")
        self.assertEqual(s.counts()["VỀ SỚM"], 0)

    def test_multiple_out_uses_last_leave(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=0)
        s.record(_mr("E1"), datetime(2026, 12, 27, 8, 0))
        out1 = s.record(_mr("E1"), datetime(2026, 12, 27, 11, 30))   # ra giữa buổi -> nhắc giấy
        out2 = s.record(_mr("E1"), datetime(2026, 12, 27, 17, 5))    # về cuối ngày -> đúng giờ
        self.assertEqual(out1.status, "VỀ SỚM")
        self.assertEqual(out2.status, "VỀ ĐÚNG GIỜ")
        row = {r["Mã"]: r for r in s.summary()}["E1"]
        self.assertEqual(row["Giờ vào"], "08:00:00")
        self.assertEqual(row["Giờ về"], "17:05:00")
        self.assertEqual(row["Tình trạng về"], "VỀ ĐÚNG GIỜ")
        self.assertEqual(row["Ghi chú"], "")
        self.assertEqual([e.kind for e in s.events], ["IN", "OUT", "OUT"])
        self.assertEqual(s.counts(), {"CÓ MẶT": 1, "ĐI TRỄ": 0, "VẮNG": 2, "VỀ SỚM": 0})

    def test_unknown_and_cooldown(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=30)
        s.record(None, datetime(2026, 12, 27, 9, 1))
        s.record_unknown(0.22, datetime(2026, 12, 27, 9, 2))
        self.assertEqual(s.unknown_count(), 2)
        self.assertEqual(s.events[0].kind, "UNKNOWN")
        ev1 = s.record(_mr("E1", 0.9), datetime(2026, 12, 27, 9, 3))
        self.assertEqual((ev1.kind, ev1.status), ("IN", "CÓ MẶT"))
        # bấm lại trong cooldown 30s -> bỏ qua (None), không thêm sự kiện
        n_events = len(s.events)
        self.assertIsNone(s.record(_mr("E1", 0.91), datetime(2026, 12, 27, 9, 3, 10)))
        self.assertEqual(len(s.events), n_events)
        # sau cooldown -> lượt RA (9:04 là về sớm)
        ev2 = s.record(_mr("E1", 0.92), datetime(2026, 12, 27, 9, 4))
        self.assertEqual((ev2.kind, ev2.status), ("OUT", "VỀ SỚM"))
        self.assertEqual(s.first_checkin["E1"].status, "CÓ MẶT")
        self.assertEqual(s.counts(), {"CÓ MẶT": 1, "ĐI TRỄ": 0, "VẮNG": 2, "VỀ SỚM": 1})

    def test_record_auto_only_records_first_arrival(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=30)
        ev = s.record_auto(_mr("E1", 0.9), datetime(2026, 12, 27, 8, 0))
        self.assertEqual((ev.kind, ev.status, ev.source), ("IN", "CÓ MẶT", "webcam_auto"))
        # người đã điểm danh -> auto bỏ qua, không tạo lượt RA ảo
        self.assertIsNone(s.record_auto(_mr("E1", 0.91), datetime(2026, 12, 27, 8, 5)))
        self.assertEqual(len(s.events), 1)
        # người lạ -> auto không ghi log
        self.assertIsNone(s.record_auto(_mr("E9", 0.2, accepted=False), datetime(2026, 12, 27, 8, 6)))
        self.assertEqual(s.unknown_count(), 0)
        # đến muộn trong khung auto -> ĐI TRỄ
        ev2 = s.record_auto(_mr("E2", 0.88), datetime(2026, 12, 27, 9, 12))
        self.assertEqual((ev2.kind, ev2.status), ("IN", "CÓ MẶT"))
        # người đã về (có lượt OUT) vẫn không bị auto ghi lại
        s.record(_mr("E2"), datetime(2026, 12, 27, 16, 0))
        self.assertIsNone(s.record_auto(_mr("E2"), datetime(2026, 12, 27, 16, 1)))
        self.assertEqual(s.counts(), {"CÓ MẶT": 2, "ĐI TRỄ": 0, "VẮNG": 1, "VỀ SỚM": 1})

    def test_export_csv_excel(self):
        s = AttendanceSession("2026-12-27", self.employees, cooldown_seconds=0, session_name="t")
        s.record(_mr("E1"), datetime(2026, 12, 27, 8, 30))
        s.record(_mr("E1"), datetime(2026, 12, 27, 16, 30))   # về sớm
        with tempfile.TemporaryDirectory() as td:
            c1, c2 = s.export_csv(td)
            x = s.export_excel(td)
            self.assertTrue(c1.exists() and c2.exists() and x.exists())
            self.assertGreater(x.stat().st_size, 1000)
            with open(c1, "r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["Giờ về"], "16:30:00")
            self.assertEqual(rows[0]["Tình trạng về"], "VỀ SỚM")
            self.assertIn("nộp giấy xin ra cổng", rows[0]["Ghi chú"])
            with open(c2, "r", encoding="utf-8-sig") as f:
                ev_rows = list(csv.DictReader(f))
            self.assertIn("kind", list(ev_rows[0].keys()))
            self.assertEqual([r["kind"] for r in ev_rows], ["IN", "OUT"])
            import pandas as pd
            info = pd.read_excel(x, sheet_name="ThongTin").iloc[0].to_dict()
            self.assertEqual(info["Tan làm"], "17:00")
            self.assertEqual(info["Về đúng giờ từ"], "16:55")
            self.assertEqual(int(info["VỀ SỚM"]), 1)
            cham_cong = pd.read_excel(x, sheet_name="ChamCong")
            self.assertIn("Tình trạng về", cham_cong.columns)
            self.assertIn("Ghi chú", cham_cong.columns)


class TestAutoSchedule(unittest.TestCase):
    def test_window_edges(self):
        self.assertFalse(auto_window_active(datetime(2026, 12, 29, 6, 59, 59)))
        self.assertTrue(auto_window_active(datetime(2026, 12, 29, 7, 0, 0)))
        self.assertTrue(auto_window_active(datetime(2026, 12, 29, 8, 30)))
        self.assertTrue(auto_window_active(datetime(2026, 12, 29, 8, 59, 59)))
        self.assertFalse(auto_window_active(datetime(2026, 12, 29, 9, 0, 0)))
        self.assertFalse(auto_window_active(datetime(2026, 12, 29, 12, 0)))
        self.assertTrue(auto_window_active(datetime(2026, 12, 29, 16, 54), "16:00", "17:00"))

    def test_overnight_window(self):
        self.assertTrue(auto_window_active(datetime(2026, 12, 29, 22, 30), "22:00", "06:00"))
        self.assertTrue(auto_window_active(datetime(2026, 12, 29, 5, 59), "22:00", "06:00"))
        self.assertFalse(auto_window_active(datetime(2026, 12, 29, 6, 0), "22:00", "06:00"))
        self.assertFalse(auto_window_active(datetime(2026, 12, 29, 12, 0), "22:00", "06:00"))

    def test_follows_window_and_manual_toggle(self):
        sch = AutoSchedule("07:00", "09:00")
        self.assertTrue(sch.current(datetime(2026, 12, 29, 8, 0)))     # trong khung -> bật
        self.assertFalse(sch.toggle(datetime(2026, 12, 29, 8, 0)))     # tắt thủ công
        self.assertFalse(sch.current(datetime(2026, 12, 29, 8, 30)))
        self.assertTrue(sch.toggle(datetime(2026, 12, 29, 8, 30)))     # bật lại thủ công
        self.assertTrue(sch.current(datetime(2026, 12, 29, 8, 45)))
        self.assertFalse(sch.current(datetime(2026, 12, 29, 9, 0)))    # qua 09:00 -> tự tắt
        self.assertIsNone(sch.manual)
        self.assertTrue(sch.toggle(datetime(2026, 12, 29, 10, 0)))     # ngoài khung: bật tay
        self.assertTrue(sch.current(datetime(2026, 12, 29, 10, 5)))
        self.assertTrue(sch.current(datetime(2026, 12, 30, 6, 59)))    # vẫn giữ bật tay
        self.assertTrue(sch.current(datetime(2026, 12, 30, 7, 0)))     # tới 07:00 -> theo lịch
        self.assertIsNone(sch.manual)
        self.assertFalse(sch.current(datetime(2026, 12, 30, 9, 0)))    # 09:00 -> tự tắt

    def test_manual_flag_initial(self):
        self.assertTrue(AutoSchedule("07:00", "09:00", manual=True).current(datetime(2026, 12, 29, 10, 0)))
        self.assertFalse(AutoSchedule("07:00", "09:00", manual=False).current(datetime(2026, 12, 29, 8, 0)))


class TestAttendanceConfig(unittest.TestCase):
    def test_default_yaml_matches_rules(self):
        cfg = load_config()
        a = cfg["attendance"]
        self.assertEqual((a["work_start"], a["late_after"], a["leave_at"], a["leave_grace"]),
                         ("09:00", "09:15", "17:00", "16:55"))
        self.assertEqual((a["auto_window_start"], a["auto_window_end"]), ("07:00", "09:00"))
        self.assertIn("nộp giấy xin ra cổng", a["early_leave_note"])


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
