"""Kiểm thử khung hướng dẫn (ROI), câu hướng dẫn trạng thái và luồng điểm danh khi trống khung.

Bao gồm:
  - Hình học ROI: compute_roi, expand_rect, roi_inside_ratio, face_in_roi.
  - RealtimeAttendance khi bật ROI: chỉ cắt/ nhận diện trong khung; khuôn mặt ngoài khung bị
    bỏ qua hoàn toàn (không embed, không track); khuôn mặt rời khung bị ẩn ngay.
  - frame_guidance: thứ tự ưu tiên câu hướng dẫn (không có mặt -> mời đưa mặt vào khung, …).
  - perform_checkin: không có ai trong khung -> nhắc đưa mặt vào khung, KHÔNG ghi người lạ;
    khuôn mặt vừa vào khung chưa đủ phiếu -> nhắc giữ yên, KHÔNG ghi người lạ.
  - Overlay vẽ khung ROI + câu hướng dẫn; GUI cập nhật dòng hướng dẫn.
"""
from __future__ import annotations

import argparse
import sys
import types
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import attendance_gui as ag  # noqa: E402
from src import guidance as G  # noqa: E402
from src.attendance import AttendanceSession, FaceMatch, FrameRecognition  # noqa: E402
from src.config import DEFAULTS, load_config  # noqa: E402
from src.database import MatchResult  # noqa: E402
from src.face_engine import FaceResult  # noqa: E402
from src.guidance import frame_guidance  # noqa: E402
from src.overlay import draw_overlay  # noqa: E402
from src.realtime import (NO_FACE_MESSAGE, PENDING_MESSAGE, build_realtime,  # noqa: E402
                          perform_checkin)
from src.roi import (DEFAULT_ROI, compute_roi, expand_rect, face_in_roi,  # noqa: E402
                     roi_inside_ratio, roi_params)
from tests.test_overlay_and_checkin import WWHEN_EARLY, make_session  # noqa: E402
from tests.test_realtime import (FRAME, FakeEngine, face, make_rt, make_system,  # noqa: E402
                                 seq_embed, unit)

# Cấu hình ROI cho test trên khung 640x480:
#   ROI = (160, 120, 480, 360); viền nới 25% -> vùng cắt (80, 60, 560, 420) = 480x360
ROI_CFG = {"enabled": True, "width_ratio": 0.5, "height_ratio": 0.5, "center_x": 0.5,
           "center_y": 0.5, "min_inside": 0.85, "pad_ratio": 0.25}
INSIDE_ROI = (160, 120, 480, 360)
CROP_OFFSET = (80, 60)
CROP_SHAPE = (360, 480)          # (cao, rộng) ảnh truyền vào detect()/embed()
# Detection trả về theo toạ độ vùng cắt (như SCRFD chạy trên ảnh đã cắt)
INSIDE_LOCAL = face(120, 100, 240, 260)     # -> khung đầy đủ (200, 160, 320, 320)
OUTSIDE_LOCAL = face(5, 5, 65, 95)          # -> (85, 65, 145, 155): ngoài ROI
STRADDLE_LOCAL = face(10, 100, 100, 260)    # -> (90, 160, 180, 320): chỉ 22% nằm trong ROI


class RecordingEngine(FakeEngine):
    """FakeEngine ghi lại kích thước ảnh truyền vào detect()/embed() và bbox embed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.detect_shapes = []
        self.embed_log = []

    def detect(self, image_bgr, det_size=None, max_num=0):
        self.detect_shapes.append(tuple(image_bgr.shape[:2]))
        return super().detect(image_bgr, det_size, max_num)

    def embed(self, image_bgr, detection):
        self.embed_log.append((tuple(image_bgr.shape[:2]),
                               tuple(float(v) for v in detection.bbox)))
        return super().embed(image_bgr, detection)


# ---------------------------------------------------------------------------
# 1. Hình học ROI
# ---------------------------------------------------------------------------
class TestRoiHelpers(unittest.TestCase):
    def test_roi_params_fills_defaults(self):
        p = roi_params({"enabled": True, "width_ratio": 0.5})
        self.assertEqual(p["width_ratio"], 0.5)
        for k, v in DEFAULT_ROI.items():
            if k != "width_ratio":
                self.assertEqual(p[k], v, k)

    def test_compute_roi_default_centered_and_inside_frame(self):
        x1, y1, x2, y2 = compute_roi((480, 640, 3), None)
        self.assertEqual((x1, y1, x2, y2), (186, 53, 454, 379))
        self.assertAlmostEqual((x1 + x2) / 2, 320, delta=1)
        self.assertAlmostEqual((x2 - x1) / 640, 0.42, places=2)
        self.assertAlmostEqual((y2 - y1) / 480, 0.68, places=2)
        self.assertTrue(0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480)

    def test_compute_roi_test_config(self):
        self.assertEqual(compute_roi((480, 640, 3), ROI_CFG), INSIDE_ROI)

    def test_expand_rect_and_clip(self):
        self.assertEqual(expand_rect(INSIDE_ROI, 0.25, (480, 640, 3)), (80, 60, 560, 420))
        self.assertEqual(expand_rect(INSIDE_ROI, 0.0, (480, 640, 3)), INSIDE_ROI)
        self.assertEqual(expand_rect(INSIDE_ROI, 1.0, (480, 640, 3)), (0, 0, 640, 480))

    def test_roi_inside_ratio_and_face_in_roi(self):
        self.assertAlmostEqual(roi_inside_ratio((200, 160, 320, 320), INSIDE_ROI), 1.0)
        self.assertEqual(roi_inside_ratio((85, 65, 145, 155), INSIDE_ROI), 0.0)
        self.assertAlmostEqual(roi_inside_ratio((120, 160, 280, 320), INSIDE_ROI), 0.75)
        self.assertTrue(face_in_roi((200, 160, 320, 320), INSIDE_ROI, 0.85))
        self.assertFalse(face_in_roi((85, 65, 145, 155), INSIDE_ROI, 0.85))
        # tâm nằm trong ROI nhưng chỉ 75% diện tích nằm trong -> không đạt 0.85
        self.assertFalse(face_in_roi((120, 160, 280, 320), INSIDE_ROI, 0.85))
        self.assertTrue(face_in_roi((120, 160, 280, 320), INSIDE_ROI, 0.70))
        # tâm ngoài ROI dù diện tích nằm trong > 0 -> False
        self.assertFalse(face_in_roi((100, 160, 200, 300), INSIDE_ROI, 0.0))


# ---------------------------------------------------------------------------
# 2. RealtimeAttendance khi bật ROI
# ---------------------------------------------------------------------------
class TestRoiRealtime(unittest.TestCase):
    def test_only_roi_crop_passed_to_detect_and_embed(self):
        engine = RecordingEngine([[INSIDE_LOCAL]])
        rt = make_rt(engine, det_interval=1, rec_interval=1, vote_frames=3, roi=ROI_CFG)
        out1 = rt.process(FRAME)
        self.assertEqual(out1.roi, INSIDE_ROI)
        self.assertTrue(out1.in_frame)
        self.assertEqual(len(out1.faces), 1)
        # bbox được dịch về toạ độ khung hình đầy đủ
        self.assertEqual(tuple(out1.faces[0].face.bbox), (200.0, 160.0, 320.0, 320.0))
        np.testing.assert_allclose(rt.tracks[0].raw_bbox, [200, 160, 320, 320])
        # detect chỉ nhận ảnh đã cắt (480x360 = vùng ROI + viền nới)
        self.assertEqual(engine.detect_shapes, [CROP_SHAPE])
        # embed nhận đúng vùng cắt + bbox ở toạ độ vùng cắt
        self.assertEqual(engine.embed_log, [(CROP_SHAPE, (120.0, 100.0, 240.0, 260.0))])

        out2 = rt.process(FRAME)
        self.assertEqual(engine.detect_shapes, [CROP_SHAPE, CROP_SHAPE])
        self.assertTrue(out2.best is not None and out2.best.accepted)
        self.assertEqual(out2.best.person_id, "E1")
        self.assertEqual(engine.embed_calls, 2)

    def test_face_outside_roi_ignored_entirely(self):
        engine = FakeEngine([[OUTSIDE_LOCAL]])
        rt = make_rt(engine, det_interval=1, rec_interval=1, roi=ROI_CFG)
        outs = [rt.process(FRAME) for _ in range(3)]
        self.assertEqual(rt.tracks, [])
        self.assertEqual(engine.embed_calls, 0)
        for out in outs:
            self.assertFalse(out.in_frame)
            self.assertEqual(out.faces, [])
            self.assertIsNone(out.best)
            self.assertEqual(out.roi, INSIDE_ROI)
            self.assertFalse(out.has_face)

    def test_straddling_face_not_enough_inside_is_ignored(self):
        engine = FakeEngine([[STRADDLE_LOCAL]])
        rt = make_rt(engine, det_interval=1, rec_interval=1, roi=ROI_CFG)
        out = rt.process(FRAME)
        self.assertEqual(rt.tracks, [])
        self.assertEqual(engine.embed_calls, 0)
        self.assertFalse(out.in_frame)
        self.assertEqual(out.faces, [])

    def test_two_faces_only_inside_one_embedded_and_best(self):
        engine = FakeEngine([[INSIDE_LOCAL, OUTSIDE_LOCAL]],
                            embed_fn=lambda d: unit(0) if (d.bbox[0] + d.bbox[2]) / 2 > 100 else unit(1))
        rt = make_rt(engine, det_interval=1, rec_interval=1, vote_frames=3, roi=ROI_CFG)
        rt.process(FRAME)
        out2 = rt.process(FRAME)
        self.assertEqual(len(rt.tracks), 1)
        np.testing.assert_allclose(rt.tracks[0].raw_bbox, [200, 160, 320, 320])
        self.assertEqual(engine.embed_calls, 2)              # chỉ embed khuôn mặt trong khung
        self.assertEqual(engine.embed_boxes, [(120.0, 100.0, 240.0, 260.0)] * 2)
        self.assertEqual(len(out2.faces), 1)
        self.assertTrue(out2.best.accepted)
        self.assertEqual(out2.best.person_id, "E1")
        self.assertEqual((out2.roi, out2.in_frame), (INSIDE_ROI, True))

    def test_face_returns_to_roi_must_vote_again(self):
        # 2 khung trong khung -> đủ 2 phiếu (accepted); 1 khung trống -> ẩn; quay lại -> bình chọn lại
        engine = FakeEngine([[INSIDE_LOCAL], [INSIDE_LOCAL], [], [INSIDE_LOCAL], [INSIDE_LOCAL]])
        rt = make_rt(engine, det_interval=1, rec_interval=1, vote_frames=3, max_miss=5,
                     max_embeds_per_frame=2, roi=ROI_CFG)
        self.assertTrue(rt.process(FRAME).best is not None)
        out2 = rt.process(FRAME)
        self.assertTrue(out2.best.accepted)                  # 2 phiếu -> nhận diện được
        out3 = rt.process(FRAME)
        self.assertFalse(out3.in_frame)                      # rời khung -> ẩn ngay
        out4 = rt.process(FRAME)                             # quay lại: phiếu cũ bị xóa
        self.assertTrue(out4.in_frame)
        self.assertEqual(len(out4.faces), 1)
        self.assertFalse(out4.best.accepted)                 # mới 1 phiếu mới -> chưa chấp nhận
        out5 = rt.process(FRAME)
        self.assertTrue(out5.best.accepted)                  # đủ 2 phiếu mới
        self.assertEqual(len(rt.tracks), 1)                  # tái sử dụng track cũ, không tạo track mới

    def test_track_hidden_immediately_when_face_leaves_roi(self):
        engine = FakeEngine([[INSIDE_LOCAL], []])
        rt = make_rt(engine, det_interval=1, rec_interval=1, vote_frames=1, max_miss=5,
                     roi=ROI_CFG)
        out1 = rt.process(FRAME)
        self.assertTrue(out1.in_frame)
        self.assertTrue(out1.best.accepted)                  # vote_frames=1 -> 1 phiếu đủ
        out2 = rt.process(FRAME)
        self.assertFalse(out2.in_frame)
        self.assertEqual(out2.faces, [])
        self.assertIsNone(out2.best)
        self.assertFalse(out2.has_face)
        # track vẫn được giữ tạm (chưa quá max_miss) nhưng đã bị ẩn khỏi kết quả
        self.assertEqual(len(rt.tracks), 1)
        self.assertEqual(rt.tracks[0].misses, 1)

    def test_roi_disabled_or_missing_uses_full_frame(self):
        for roi in (None, {"enabled": False}):
            engine = RecordingEngine([[face(100, 80, 220, 240)]])
            rt = make_rt(engine, roi=roi, det_interval=10, rec_interval=10)
            out = rt.process(FRAME)
            self.assertIsNone(rt.roi_cfg)
            self.assertIsNone(out.roi)
            self.assertEqual(engine.detect_shapes, [(480, 640)])
            self.assertEqual(tuple(out.faces[0].face.bbox), (100.0, 80.0, 220.0, 240.0))
            self.assertTrue(out.in_frame)

    def test_quality_flags_measured_on_roi_crop_only(self):
        # Bên ngoài ROI tối (20), bên trong ROI sáng + nhiễu (180..255)
        frame = np.full((480, 640, 3), 20, dtype=np.uint8)
        rng = np.random.default_rng(0)
        frame[120:360, 160:480] = rng.integers(180, 255, (240, 320, 3), dtype=np.uint8)
        roi_cfg = dict(ROI_CFG, pad_ratio=0.0)               # vùng cắt = đúng ROI
        local_face = face(20, 20, 140, 180)                  # -> khung đầy đủ (180, 140, 300, 300)
        rt = make_rt(FakeEngine([[local_face]]), roi=roi_cfg, det_interval=10, rec_interval=10,
                     system_kw=dict(dark_threshold=150.0, auto_brighten=False))
        out = rt.process(frame)
        self.assertEqual(out.quality_flags, [])              # vùng ROI đủ sáng
        self.assertTrue(out.in_frame)
        # Cùng khung hình nhưng tắt ROI: đo trên toàn ảnh -> bị tối
        rt2 = make_rt(FakeEngine([[face(100, 80, 220, 240)]]), roi=None, det_interval=10,
                      rec_interval=10, system_kw=dict(dark_threshold=150.0, auto_brighten=False))
        out2 = rt2.process(frame)
        self.assertIn("dark", out2.quality_flags)


# ---------------------------------------------------------------------------
# 3. Câu hướng dẫn theo trạng thái
# ---------------------------------------------------------------------------
ACCEPTED = MatchResult("E1", "Nguyen Van A", 0.90, True, 0.10, "E1")
PENDING_HIGH = MatchResult(None, None, 0.80, False, 0.10, "E1")   # khớp DB nhưng chưa đủ phiếu
UNKNOWN_LOW = MatchResult(None, None, 0.20, False, 0.05, None)


def _fr(faces=(), best=None, flags=(), in_frame=None, roi=None):
    return FrameRecognition(faces=list(faces), best=best, quality_flags=list(flags),
                            in_frame=bool(faces) if in_frame is None else in_frame, roi=roi)


class TestGuidance(unittest.TestCase):
    def test_no_face_prompts_to_enter_frame(self):
        g = frame_guidance(_fr(), make_session(), auto=True, threshold=0.4)
        self.assertEqual(g.code, G.GUIDE_NO_FACE)
        self.assertEqual(g.text, G.MSG_NO_FACE)
        self.assertIn("đưa khuôn mặt vào khung", g.text)
        self.assertEqual(g.level, G.LEVEL_INFO)
        # fr None (chưa có khung) cũng nhắc đưa mặt vào khung
        self.assertEqual(frame_guidance(None).code, G.GUIDE_NO_FACE)

    def test_quality_flags_priority(self):
        g = frame_guidance(_fr(faces=[1], flags=["blur"]), threshold=0.4)
        self.assertEqual((g.code, g.level), (G.GUIDE_QUALITY, G.LEVEL_WARN))
        self.assertIn("mờ", g.text)
        g = frame_guidance(_fr(faces=[1], flags=["blur", "too_far"]), threshold=0.4)
        self.assertIn("gần camera hơn", g.text)
        g = frame_guidance(_fr(faces=[1], flags=["dark"]), threshold=0.4)
        self.assertIn("sáng hơn", g.text)
        g = frame_guidance(_fr(faces=[1], flags=["other_flag"]), threshold=0.4)
        self.assertEqual(g.code, G.GUIDE_QUALITY)
        self.assertIn("other_flag", g.text)

    def test_pending_vs_unknown_by_threshold(self):
        g = frame_guidance(_fr(faces=[1], best=PENDING_HIGH), threshold=0.4)
        self.assertEqual(g.code, G.GUIDE_RECOGNIZING)
        self.assertEqual(g.text, G.MSG_RECOGNIZING)
        g = frame_guidance(_fr(faces=[1], best=UNKNOWN_LOW), threshold=0.4)
        self.assertEqual((g.code, g.level), (G.GUIDE_UNKNOWN, G.LEVEL_WARN))
        self.assertEqual(g.text, G.MSG_UNKNOWN)
        # in_frame nhưng chưa có faces/best -> vẫn đang nhận diện
        g = frame_guidance(_fr(in_frame=True), threshold=0.4)
        self.assertEqual(g.code, G.GUIDE_RECOGNIZING)

    def test_recognized_and_checked_in_in_auto_mode(self):
        session = make_session()
        g = frame_guidance(_fr(faces=[1], best=ACCEPTED), session, auto=True, threshold=0.4)
        self.assertEqual((g.code, g.level), (G.GUIDE_RECOGNIZED, G.LEVEL_OK))
        self.assertIn("Nguyen Van A", g.text)
        session.record(ACCEPTED, datetime(2026, 12, 29, 8, 30))
        g = frame_guidance(_fr(faces=[1], best=ACCEPTED), session, auto=True, threshold=0.4)
        self.assertEqual(g.code, G.GUIDE_CHECKED_IN)
        self.assertEqual(g.text, "Đã chấm công lúc 08:30")
        # kể cả khi ảnh hơi mờ, người đã chấm công vẫn được báo đã chấm công
        g = frame_guidance(_fr(faces=[1], best=ACCEPTED, flags=["blur"]), session, auto=True,
                           threshold=0.4)
        self.assertEqual(g.code, G.GUIDE_CHECKED_IN)
        # thủ công (auto=False): lần bấm sau là lượt VỀ -> vẫn báo đã nhận diện
        g = frame_guidance(_fr(faces=[1], best=ACCEPTED), session, auto=False, threshold=0.4)
        self.assertEqual(g.code, G.GUIDE_RECOGNIZED)

    def test_recognized_but_quality_flag_warns_first(self):
        g = frame_guidance(_fr(faces=[1], best=ACCEPTED, flags=["too_far"]), make_session(),
                           auto=True, threshold=0.4)
        self.assertEqual(g.code, G.GUIDE_QUALITY)


# ---------------------------------------------------------------------------
# 4. perform_checkin khi bật ROI
# ---------------------------------------------------------------------------
class TestPerformCheckinRoi(unittest.TestCase):
    def _rt(self, engine, **kw):
        params = dict(det_interval=10, rec_interval=10, vote_frames=3, roi=ROI_CFG)
        params.update(kw)
        return make_rt(engine, **params)

    def test_no_face_prompts_and_logs_nothing(self):
        rt = self._rt(FakeEngine([]))
        session = make_session()
        msg = perform_checkin(rt, session, FRAME, WWHEN_EARLY)
        self.assertEqual(msg, NO_FACE_MESSAGE)
        self.assertIn("đưa khuôn mặt vào khung", msg)
        self.assertEqual(session.events, [])
        self.assertEqual(session.unknown_count(), 0)

    def test_face_outside_roi_prompts_and_logs_nothing(self):
        rt = self._rt(FakeEngine([[OUTSIDE_LOCAL]]))
        session = make_session()
        msg = perform_checkin(rt, session, FRAME, WWHEN_EARLY)
        self.assertEqual(msg, NO_FACE_MESSAGE)
        self.assertEqual(session.events, [])
        self.assertEqual(session.unknown_count(), 0)

    def test_face_inside_roi_recorded(self):
        rt = self._rt(FakeEngine([[INSIDE_LOCAL]]))
        rt.process(FRAME)                                    # 1 phiếu trước đó
        session = make_session()
        msg = perform_checkin(rt, session, FRAME, WWHEN_EARLY)
        self.assertEqual(msg, "CÓ MẶT: Nguyen Van A (1.00)")
        self.assertEqual(session.counts(), {"CÓ MẶT": 1, "ĐI TRỄ": 0, "VẮNG": 0, "VỀ SỚM": 0})
        self.assertEqual(session.events[0].source, "webcam")

    def test_face_just_appeared_pending_not_logged_as_unknown(self):
        rt = self._rt(FakeEngine([[INSIDE_LOCAL]]))
        session = make_session()
        msg = perform_checkin(rt, session, FRAME, WWHEN_EARLY)      # mới 1 phiếu
        self.assertEqual(msg, PENDING_MESSAGE)
        self.assertIn("giữ yên", msg)
        self.assertEqual(session.events, [])
        self.assertEqual(session.unknown_count(), 0)
        # bấm lại ngay sau đó (đã đủ 2 phiếu bình chọn) -> ghi CÓ MẶT
        msg2 = perform_checkin(rt, session, FRAME, WWHEN_EARLY)
        self.assertEqual(msg2, "CÓ MẶT: Nguyen Van A (1.00)")
        self.assertEqual(len(session.events), 1)

    def test_unknown_face_inside_roi_still_logged(self):
        engine = FakeEngine([[INSIDE_LOCAL]], embed_fn=seq_embed([unit(1), unit(1)]))
        rt = self._rt(engine)
        rt.process(FRAME)
        session = make_session()
        msg = perform_checkin(rt, session, FRAME, WWHEN_EARLY)
        self.assertEqual(msg, "Nguoi la (0.00) - da ghi log")
        self.assertEqual(session.unknown_count(), 1)
        self.assertEqual(session.events[0].status, "NGƯỜI LẠ")


# ---------------------------------------------------------------------------
# 5. Overlay: vẽ khung ROI + câu hướng dẫn
# ---------------------------------------------------------------------------
class TestOverlayRoi(unittest.TestCase):
    def _session(self):
        return AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "An"}], session_name="t")

    def test_roi_drawn_and_outside_dimmed(self):
        frame = np.full((480, 640, 3), 200, dtype=np.uint8)
        roi = (200, 100, 440, 380)
        fr = FrameRecognition(faces=[], best=None, roi=roi, in_frame=False)
        out = draw_overlay(frame, fr, self._session(), 0.4)
        self.assertEqual(out.shape, frame.shape)
        # vùng ngoài khung bị làm tối (200 * 0.55 = 110), vùng trong khung giữ nguyên 200
        self.assertEqual(int(out[10, 10, 0]), 110)
        self.assertEqual(int(out[200, 300, 0]), 200)
        # viền khung ROI màu vàng (BGR 0,215,255) xuất hiện đúng cạnh trên
        self.assertEqual(tuple(int(v) for v in out[100, 300]), (0, 215, 255))

    def test_roi_color_green_when_recognized(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        roi = (200, 100, 440, 380)
        ff = FaceResult((250, 160, 350, 320), 0.9, np.zeros(512, dtype=np.float32))
        fr = FrameRecognition(faces=[FaceMatch(face=ff, match=ACCEPTED)], best=ACCEPTED,
                              roi=roi, in_frame=True)
        out = draw_overlay(frame, fr, self._session(), 0.4)
        self.assertEqual(tuple(int(v) for v in out[100, 300]), (0, 200, 0))
        # khuôn mặt ngoài ROI không xuất hiện trong faces -> không có khung đỏ vẽ ngoài ROI
        self.assertEqual(int(out[50:90, 500:620].max()), 0)

    def test_pending_face_drawn_orange_not_stranger(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        roi = (200, 100, 440, 380)
        ff = FaceResult((250, 160, 350, 320), 0.9, np.zeros(512, dtype=np.float32))
        raw = MatchResult("E1", "An", 0.60, True, 0.1, "E1")        # khớp DB ở khung này…
        pending = MatchResult(None, None, 0.60, False, 0.1, "E1")   # …nhưng chưa đủ phiếu
        fr = FrameRecognition(faces=[FaceMatch(face=ff, match=raw)], best=pending,
                              roi=roi, in_frame=True)
        out = draw_overlay(frame, fr, self._session(), 0.4)
        region = out[160:320, 250:350]
        self.assertTrue((region[..., 2] > 200).any())       # cam (BGR 0,165,255) có kênh đỏ cao
        self.assertFalse((region[..., 1] > 200).any())     # không phải xanh lá
        self.assertEqual(tuple(int(v) for v in out[100, 300]), (0, 165, 255))   # khung ROI màu cam

    def test_no_face_guidance_banner_drawn_without_roi(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameRecognition(faces=[], best=None)
        out = draw_overlay(frame, fr, self._session(), 0.4)
        self.assertGreater(int(out[380:470].max()), 0)       # có câu hướng dẫn vẽ ở đáy khung


# ---------------------------------------------------------------------------
# 6. Cấu hình ROI + nối vào build_realtime + GUI
# ---------------------------------------------------------------------------
class TestRoiConfigAndWiring(unittest.TestCase):
    def test_default_yaml_and_code_defaults_match(self):
        cfg_file = PROJECT_ROOT / "configs" / "default.yaml"
        with open(cfg_file, "r", encoding="utf-8") as f:
            yaml_roi = yaml.safe_load(f)["roi"]
        self.assertEqual(set(yaml_roi), set(DEFAULT_ROI))
        for k, v in DEFAULT_ROI.items():
            self.assertEqual(yaml_roi[k], v, k)
            self.assertEqual(DEFAULTS["roi"][k], v, k)
        cfg = load_config()
        self.assertTrue(cfg["roi"]["enabled"])
        self.assertEqual(cfg["roi"]["center_y"], 0.45)

    def test_build_realtime_passes_roi(self):
        system = make_system(FakeEngine([]))
        rt = build_realtime(system, None, roi={"enabled": True, "width_ratio": 0.5})
        self.assertIsNotNone(rt.roi_cfg)
        self.assertEqual(rt.roi_cfg["width_ratio"], 0.5)
        self.assertEqual(rt.roi_cfg["min_inside"], DEFAULT_ROI["min_inside"])
        self.assertIsNone(build_realtime(system, None, roi={"enabled": False}).roi_cfg)
        self.assertIsNone(build_realtime(system, None).roi_cfg)

    def test_gui_refresh_status_updates_guide_label(self):
        session = AttendanceSession("2026-12-29", [{"person_id": "E1", "name": "An"}],
                                    session_name="t")
        calls = {"guide": []}
        fake = types.SimpleNamespace(
            session=session, fps_ema=0.0, fr=None, threshold=0.4, auto=True, _guide_text=None,
            _frames=0,
            lbl_stats=types.SimpleNamespace(configure=lambda **kw: None),
            lbl_counts=types.SimpleNamespace(configure=lambda **kw: None),
            lbl_guide=types.SimpleNamespace(configure=lambda **kw: calls["guide"].append(kw)),
        )
        ag.AttendanceApp._refresh_status(fake)
        self.assertEqual(len(calls["guide"]), 1)
        self.assertEqual(calls["guide"][-1]["text"], G.MSG_NO_FACE)
        self.assertEqual(fake._guide_text, G.MSG_NO_FACE)
        # cùng nội dung -> không configure lại liên tục
        ag.AttendanceApp._refresh_status(fake)
        self.assertEqual(len(calls["guide"]), 1)
        # đã nhận diện + đã chấm công (auto) -> báo đã chấm công lúc mấy giờ
        session.record(ACCEPTED, datetime(2026, 12, 29, 8, 30))
        fake.fr = _fr(faces=[1], best=ACCEPTED, in_frame=True)
        ag.AttendanceApp._refresh_status(fake)
        self.assertEqual(calls["guide"][-1]["text"], "Đã chấm công lúc 08:30")
        # khuôn mặt ra khỏi khung -> quay lại nhắc đưa mặt vào khung
        fake.fr = _fr(in_frame=False)
        ag.AttendanceApp._refresh_status(fake)
        self.assertEqual(calls["guide"][-1]["text"], G.MSG_NO_FACE)

    def test_cli_has_no_roi_flag(self):
        from scripts.attendance_webcam import add_common_args
        ap = argparse.ArgumentParser()
        add_common_args(ap, "t")
        args = ap.parse_args(["--no-roi"])
        self.assertTrue(args.no_roi)
        self.assertFalse(ap.parse_args([]).no_roi)

    def test_camera_mirror_on_by_default_and_cli_can_disable(self):
        from scripts.attendance_webcam import add_common_args, resolve_mirror
        cfg = load_config()
        self.assertIs(cfg["realtime"]["mirror"], True)
        self.assertIs(DEFAULTS["realtime"]["mirror"], True)
        ap = argparse.ArgumentParser()
        add_common_args(ap, "t")
        self.assertIsNone(ap.parse_args([]).flip)                   # mặc định: theo config (BẬT)
        self.assertTrue(resolve_mirror(ap.parse_args([]), cfg))
        self.assertFalse(resolve_mirror(ap.parse_args(["--no-flip"]), cfg))
        self.assertTrue(resolve_mirror(ap.parse_args(["--flip"]),
                                       {"realtime": {"mirror": False}}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
