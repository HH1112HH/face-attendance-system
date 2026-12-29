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
from src.overlay import draw_overlay  # noqa: E402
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
        self.assertEqual(session.counts(), {"CÓ MẶT": 1, "ĐI TRỄ": 0, "VẮNG": 0})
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
