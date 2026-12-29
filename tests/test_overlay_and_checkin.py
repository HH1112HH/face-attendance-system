"""Kiểm thử overlay, build_realtime* và perform_checkin (phần dùng chung giữa cửa sổ & GUI)."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.attendance import AttendanceSession, FaceMatch, FrameRecognition  # noqa: E402
from src.database import MatchResult  # noqa: E402
from src.face_engine import FaceResult  # noqa: E402
from src.overlay import draw_overlay, to_ascii  # noqa: E402
from src.realtime import build_realtime, build_realtime_params, perform_checkin  # noqa: E402
from tests.test_realtime import (FRAME, FakeEngine, face, make_rt,  # noqa: E402
                                 make_system, seq_embed, unit)

WWHEN_EARLY = datetime(2026, 12, 29, 7, 5)
WWHEN_LATE = datetime(2026, 12, 29, 7, 20)


def make_session(cooldown: int = 0, name: str = "t"):
    return AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "Nguyen Van A"}],
                             work_start="07:00", late_after="07:15",
                             cooldown_seconds=cooldown, session_name=name)


class TestBuildRealtime(unittest.TestCase):
    def test_defaults(self):
        p = build_realtime_params()
        self.assertEqual((p["det_size"], p["det_interval"], p["rec_interval"],
                          p["max_embeds_per_frame"], p["vote_frames"], p["use_gates"]),
                         (320, 2, 6, 1, 3, True))

    def test_config_overrides_and_unknown_keys_ignored(self):
        p = build_realtime_params({"det_size": 256, "det_interval": 3, "rec_interval": None,
                                   "onnx_threads": 4, "cv_threads": 2})
        self.assertEqual((p["det_size"], p["det_interval"], p["rec_interval"]), (256, 3, 6))
        self.assertNotIn("onnx_threads", p)
        self.assertNotIn("cv_threads", p)

    def test_cli_overrides_win_and_unknown_kwarg_ignored(self):
        p = build_realtime_params({"det_interval": 3}, det_interval=5, vote_frames=1, foo=123)
        self.assertEqual((p["det_interval"], p["vote_frames"]), (5, 1))
        self.assertNotIn("foo", p)

    def test_build_realtime_creates_instance(self):
        rt = build_realtime(make_system(FakeEngine([])), None, det_size=480)
        self.assertEqual((rt.det_size, rt.rec_interval, rt.max_embeds_per_frame), (480, 6, 1))


class TestPerformCheckin(unittest.TestCase):
    def test_accepted_records_present_status(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]])
        rt = make_rt(engine, det_interval=10, rec_interval=10, vote_frames=3)
        rt.process(FRAME)                                   # stream trước -> 1 phiếu trong lịch sử
        session = make_session()
        msg = perform_checkin(rt, session, FRAME, WWHEN_EARLY)
        self.assertEqual(msg, "CÓ MẶT: Nguyen Van A (1.00)")
        self.assertEqual(session.counts(), {"CÓ MẶT": 1, "ĐI TRỄ": 0, "VẮNG": 0, "VỀ SỚM": 0})
        self.assertEqual(len(session.events), 1)

    def test_late_status(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]])
        rt = make_rt(engine, det_interval=10, rec_interval=10, vote_frames=3)
        rt.process(FRAME)
        session = make_session()
        msg = perform_checkin(rt, session, FRAME, WWHEN_LATE)
        self.assertEqual(msg, "ĐI TRỄ: Nguyen Van A (1.00)")
        self.assertEqual(session.counts()["ĐI TRỄ"], 1)

    def test_unknown_face_logged_not_recorded(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]], embed_fn=seq_embed([unit(1), unit(1)]))
        rt = make_rt(engine, det_interval=10, rec_interval=10, vote_frames=3)
        rt.process(FRAME)
        session = make_session()
        msg = perform_checkin(rt, session, FRAME, WWHEN_EARLY)
        self.assertEqual(msg, "Nguoi la (0.00) - da ghi log")
        self.assertEqual(session.unknown_count(), 1)
        self.assertEqual(session.events[0].status, "NGƯỜI LẠ")

    def test_quality_gate_blocks_unless_ignored(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]])
        rt = make_rt(engine, system_kw=dict(blur_threshold=10.0), det_interval=10, rec_interval=10)
        rt.process(FRAME)                                   # khung đen -> sharpness 0 < 10
        session = make_session()
        msg = perform_checkin(rt, session, FRAME, WWHEN_EARLY, ignore_quality=False)
        self.assertEqual(msg, "Khong dat chat luong: blur -> chup lai")
        self.assertEqual(len(session.events), 0)
        msg2 = perform_checkin(rt, session, FRAME, WWHEN_EARLY, ignore_quality=True)
        self.assertEqual(msg2, "CÓ MẶT: Nguyen Van A (1.00)")
        self.assertEqual(len(session.events), 1)

    def test_cooldown_blocks_duplicate(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]])
        rt = make_rt(engine, det_interval=10, rec_interval=10, vote_frames=3)
        rt.process(FRAME)
        session = make_session(cooldown=30)
        first = perform_checkin(rt, session, FRAME, WWHEN_EARLY)
        second = perform_checkin(rt, session, FRAME, WWHEN_EARLY)
        self.assertEqual(first, "CÓ MẶT: Nguyen Van A (1.00)")
        self.assertEqual(second, "Bo qua (cooldown)")

    def test_second_checkin_early_leave_reminder_then_on_time(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]])
        rt = make_rt(engine, det_interval=10, rec_interval=10, vote_frames=3)
        rt.process(FRAME)
        # phiên mặc định theo quy tắc mới: làm 09:00, khoan 09:15, về 17:00, đúng giờ từ 16:55
        session = AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "Nguyen Van A"}],
                                    cooldown_seconds=0, session_name="t")
        msg_in = perform_checkin(rt, session, FRAME, datetime(2026, 12, 29, 8, 45))
        self.assertEqual(msg_in, "CÓ MẶT: Nguyen Van A (1.00)")
        msg_early = perform_checkin(rt, session, FRAME, datetime(2026, 12, 29, 16, 54))
        self.assertEqual(msg_early,
                         "VỀ SỚM: Nguyen Van A (1.00) — Về sớm — nộp giấy xin ra cổng để về")
        self.assertEqual(session.counts(), {"CÓ MẶT": 1, "ĐI TRỄ": 0, "VẮNG": 0, "VỀ SỚM": 1})
        row = session.summary()[0]
        self.assertEqual((row["Giờ vào"], row["Giờ về"], row["Tình trạng về"]),
                         ("08:45:00", "16:54:00", "VỀ SỚM"))
        self.assertIn("nộp giấy xin ra cổng", row["Ghi chú"])
        # bấm về lần cuối sau 16:55 -> tổng hợp cập nhật thành VỀ ĐÚNG GIỜ (không bị phạt oan)
        msg_on_time = perform_checkin(rt, session, FRAME, datetime(2026, 12, 29, 17, 2))
        self.assertEqual(msg_on_time, "VỀ ĐÚNG GIỜ: Nguyen Van A (1.00)")
        row = session.summary()[0]
        self.assertEqual((row["Giờ về"], row["Tình trạng về"], row["Ghi chú"]),
                         ("17:02:00", "VỀ ĐÚNG GIỜ", ""))
        self.assertEqual(session.counts()["VỀ SỚM"], 0)
        self.assertEqual([e.kind for e in session.events], ["IN", "OUT", "OUT"])

    def test_late_checkin_uses_new_grace(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]])
        rt = make_rt(engine, det_interval=10, rec_interval=10, vote_frames=3)
        rt.process(FRAME)
        session = AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "Nguyen Van A"}],
                                    cooldown_seconds=0, session_name="t")
        self.assertEqual(perform_checkin(rt, session, FRAME, datetime(2026, 12, 29, 9, 15, 0)),
                         "CÓ MẶT: Nguyen Van A (1.00)")      # đúng mốc khoan
        session2 = AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "Nguyen Van A"}],
                                     cooldown_seconds=0, session_name="t")
        self.assertEqual(perform_checkin(rt, session2, FRAME, datetime(2026, 12, 29, 9, 16)),
                         "ĐI TRỄ: Nguyen Van A (1.00)")


class TestOverlay(unittest.TestCase):
    def _session(self):
        return AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "An"}], session_name="t")

    def test_empty_frame_still_draws_status(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameRecognition(faces=[], best=None, sharpness=0.0, brightness=0.0,
                              quality_flags=[], latency_ms=12.0)
        out = draw_overlay(frame, fr, self._session(), 0.4, "msg", False, None, fps=15.0)
        self.assertEqual(out.shape, frame.shape)
        self.assertIsNot(out, frame)
        self.assertFalse(np.array_equal(out, frame))        # có text vẽ lên

    def test_face_box_and_labels_drawn(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        m = MatchResult("E1", "An", 0.88, True, 0.1, "E1")
        ff = FaceResult((100, 80, 220, 240), 0.9, np.zeros(512, dtype=np.float32))
        fr = FrameRecognition(faces=[FaceMatch(face=ff, match=m)], best=m, sharpness=0.0,
                              brightness=0.0, quality_flags=["blur"], latency_ms=8.0)
        out = draw_overlay(frame, fr, self._session(), 0.4, "", False, None, fps=20.0)
        self.assertEqual(out.shape, frame.shape)
        # cạnh trên của khung màu xanh lá (0,200,0) phải xuất hiện quanh bbox
        self.assertGreater(int(out[80:200, 100:220].max()), 0)

    def test_rejected_face_drawn_red(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        m = MatchResult(None, None, 0.20, False, 0.1, "E1")
        ff = FaceResult((100, 80, 220, 240), 0.9, np.zeros(512, dtype=np.float32))
        fr = FrameRecognition(faces=[FaceMatch(face=ff, match=m)], best=m, sharpness=0.0,
                              brightness=0.0, quality_flags=[], latency_ms=8.0)
        out = draw_overlay(frame, fr, self._session(), 0.4, "", False, None)
        # khung đỏ (BGR: (0,0,255)) tồn tại gần bbox
        region = out[80:200, 100:220]
        self.assertTrue((region[..., 2] > 200).any())      # kênh đỏ sáng
        self.assertFalse((region[..., 1] > 200).any())     # không phải xanh lá

    def test_to_ascii_vietnamese(self):
        self.assertEqual(to_ascii("Hồ Văn Thiên Hoàng — VỀ SỚM"), "Ho Van Thien Hoang - VE SOM")
        self.assertEqual(to_ascii("ĐI TRỄ: 09:16"), "DI TRE: 09:16")
        self.assertEqual(to_ascii("Nguoi la 0.20"), "Nguoi la 0.20")
        self.assertEqual(to_ascii("nộp giấy xin ra cổng để về"), "nop giay xin ra cong de ve")

    def test_early_leave_overlay_vietnamese_name_and_long_banner(self):
        m = MatchResult("E1", "Hồ Văn Thiên Hoàng", 0.90, True, 0.1, "E1")
        session = AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "Hồ Văn Thiên Hoàng"}],
                                    cooldown_seconds=0, session_name="t")
        session.record(m, datetime(2026, 12, 29, 8, 30))
        session.record(m, datetime(2026, 12, 29, 16, 0))     # về sớm -> đếm Về sớm = 1
        self.assertEqual(session.counts()["VỀ SỚM"], 1)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        ff = FaceResult((100, 80, 220, 240), 0.9, np.zeros(512, dtype=np.float32))
        fr = FrameRecognition(faces=[FaceMatch(face=ff, match=m)], best=m, sharpness=0.0,
                              brightness=0.0, quality_flags=[], latency_ms=8.0)
        out = draw_overlay(frame, fr, session, 0.40,
                           "VỀ SỚM: Hồ Văn Thiên Hoàng (0.90) — Về sớm — nộp giấy xin ra cổng để về",
                           False, None, fps=20.0)
        self.assertEqual(out.shape, frame.shape)
        self.assertFalse(np.array_equal(out, frame))


if __name__ == "__main__":
    unittest.main(verbosity=2)
