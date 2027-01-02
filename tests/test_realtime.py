"""Kiểm thử luồng realtime: IoU tracking, cache embedding, vote đa khung, camera thread.

Dùng engine giả + camera giả nên không cần model hay webcam thật (chạy nhanh, tất định).
Chạy: python -X utf8 -m unittest tests.test_realtime -v
"""
from __future__ import annotations

import sys
import threading
import time
import types
import unittest
from collections import deque
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.attendance import AttendanceSystem  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.face_engine import FaceDetection  # noqa: E402
from src.realtime import (LatestFrameCamera, RecognitionWorker, RealtimeAttendance,  # noqa: E402
                          Track, associate_tracks, bbox_iou)

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Tiện ích giả lập
# ---------------------------------------------------------------------------
def unit(idx: int = 0) -> np.ndarray:
    """Vector one-hot 512 chiều (embedding giả)."""
    v = np.zeros(512, dtype=np.float32)
    v[idx] = 1.0
    return v


def face(x1: float = 100, y1: float = 80, x2: float = 220, y2: float = 240,
         score: float = 0.9, kps: Optional[np.ndarray] = None) -> FaceDetection:
    if kps is None:
        kps = np.array([[x1 + 30, y1 + 40], [x2 - 30, y1 + 40], [(x1 + x2) / 2, (y1 + y2) / 2],
                        [x1 + 30, y2 - 30], [x2 - 30, y2 - 30]], dtype=np.float32)
    return FaceDetection(bbox=(float(x1), float(y1), float(x2), float(y2)),
                         det_score=float(score), kps=kps)


class FakeEngine:
    """Engine giả: `detect()` trả kịch bản theo từng lần gọi, `embed()` gọi hàm giả."""

    def __init__(self, detections: Sequence[Sequence[FaceDetection]] = (),
                 embed_fn: Optional[Callable[[FaceDetection], np.ndarray]] = None):
        self._detections = [list(d) for d in detections]
        self._embed_fn = embed_fn or (lambda d: unit(0))
        self.detect_calls = 0
        self.embed_calls = 0
        self.detect_sizes: List[Optional[tuple]] = []
        self.embed_boxes: List[tuple] = []
        self.embedding_dim = 512

    def detect(self, image_bgr, det_size=None, max_num=0) -> List[FaceDetection]:
        idx = self.detect_calls
        self.detect_calls += 1
        self.detect_sizes.append(tuple(det_size) if det_size is not None else None)
        if not self._detections:
            return []
        src = self._detections[idx] if idx < len(self._detections) else self._detections[-1]
        return [face(d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3], d.det_score, d.kps) for d in src]

    def embed(self, image_bgr, detection: FaceDetection) -> np.ndarray:
        self.embed_calls += 1
        self.embed_boxes.append(tuple(float(v) for v in detection.bbox))
        return np.asarray(self._embed_fn(detection), dtype=np.float32)


def seq_embed(vectors: Sequence[np.ndarray]) -> Callable[[FaceDetection], np.ndarray]:
    """embed_fn trả lần lượt các vector trong `vectors` theo từng lần gọi embed."""
    it = iter(vectors)

    def fn(_det: FaceDetection) -> np.ndarray:
        return np.array(next(it), dtype=np.float32)

    return fn


def default_db() -> FaceDatabase:
    db = FaceDatabase()
    db.add_person("E1", "Nguyen Van A", [unit(0)])
    return db


def make_system(engine, db: Optional[FaceDatabase] = None, **kwargs) -> AttendanceSystem:
    db = default_db() if db is None else db
    params = dict(threshold=0.5, min_det_score=0.5)
    params.update(kwargs)
    return AttendanceSystem(engine, db, **params)


def make_rt(engine, db: Optional[FaceDatabase] = None, system_kw: Optional[dict] = None,
            **rt_kw) -> RealtimeAttendance:
    system = make_system(engine, db, **(system_kw or {}))
    params = dict(det_size=320, det_size_far=320, far_face_px=100.0, det_interval=2,
                  rec_interval=4, track_iou=0.35, max_miss=6, vote_frames=3,
                  smooth_bbox=0.5, max_embeds_per_frame=2, use_gates=True)
    params.update(rt_kw)
    return RealtimeAttendance(system, **params)


class FakeCap:
    """Camera giả: `push()` bơm khung, `close()` làm read() trả (False, None)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._queue = deque()
        self._closed = False
        self.reads = 0

    def push(self, frame: np.ndarray) -> None:
        with self._cond:
            self._queue.append(frame)
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def read(self):
        with self._cond:
            while not self._queue and not self._closed:
                self._cond.wait()
            self.reads += 1
            if self._queue:
                return True, self._queue.popleft()
            return False, None


# ---------------------------------------------------------------------------
# 1. IoU & ghép track
# ---------------------------------------------------------------------------
class TestIoUAndAssociate(unittest.TestCase):
    def test_iou_disjoint_and_partial(self):
        self.assertAlmostEqual(bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        # giao 5x10 = 50, hợp 100 + 100 - 50 = 150 -> 1/3
        self.assertAlmostEqual(bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1.0 / 3.0, places=5)

    def test_associate_matches_shifted_face_and_smooths(self):
        tr = Track(track_id=7, raw_bbox=[100, 80, 220, 240], det_score=0.9)
        d = face(106, 84, 226, 244, score=0.95)
        alive, lost, unmatched = associate_tracks([tr], [d], iou_thr=0.35, max_miss=6, smooth=0.5)
        self.assertEqual(alive, [tr])
        self.assertEqual(lost, [])
        self.assertEqual(unmatched, [])
        self.assertEqual(tr.track_id, 7)
        self.assertEqual(tr.hits, 2)
        self.assertEqual(tr.misses, 0)
        self.assertEqual(tr.det_score, 0.95)
        np.testing.assert_allclose(tr.raw_bbox, [106, 84, 226, 244])
        # bbox làm mượt = 0.5 cũ + 0.5 mới
        np.testing.assert_allclose(tr.bbox, [103, 82, 223, 242])

    def test_associate_new_box_is_unmatched_and_miss_increments(self):
        tr = Track(track_id=1, raw_bbox=[100, 80, 220, 240], det_score=0.9)
        old_raw = tr.raw_bbox.copy()
        d = face(400, 80, 520, 240)
        alive, lost, unmatched = associate_tracks([tr], [d], iou_thr=0.35, max_miss=6, smooth=0.5)
        self.assertEqual(alive, [tr])
        self.assertEqual(lost, [])
        self.assertEqual(unmatched, [d])
        self.assertEqual(tr.misses, 1)
        self.assertEqual(tr.hits, 1)
        np.testing.assert_allclose(tr.raw_bbox, old_raw)  # track cũ không bị dịch chuyển

    def test_track_lost_after_max_miss(self):
        tr = Track(track_id=1, raw_bbox=[100, 80, 220, 240], det_score=0.9)
        d_far = face(400, 80, 520, 240)
        alive, lost, _ = associate_tracks([tr], [d_far], 0.35, max_miss=2)
        self.assertEqual((len(alive), len(lost), tr.misses), (1, 0, 1))
        alive, lost, _ = associate_tracks([tr], [d_far], 0.35, max_miss=2)
        self.assertEqual((len(alive), len(lost), tr.misses), (1, 0, 2))
        alive, lost, _ = associate_tracks([tr], [d_far], 0.35, max_miss=2)
        self.assertEqual((len(alive), len(lost), tr.misses), (0, 1, 3))
        self.assertEqual(lost, [tr])

    def test_greedy_assignment_is_one_to_one(self):
        tr1 = Track(track_id=1, raw_bbox=[100, 80, 220, 240], det_score=0.9)
        tr2 = Track(track_id=2, raw_bbox=[108, 84, 228, 244], det_score=0.9)
        d = face(100, 80, 220, 240)  # trùng khít tr1, chồng lấn ít hơn với tr2
        alive, lost, unmatched = associate_tracks([tr1, tr2], [d], 0.35, max_miss=6)
        self.assertEqual((len(alive), len(lost), len(unmatched)), (2, 0, 0))
        self.assertEqual((tr1.hits, tr1.misses), (2, 0))
        self.assertEqual((tr2.hits, tr2.misses), (1, 1))


# ---------------------------------------------------------------------------
# 2. Lịch detect / embed + cache
# ---------------------------------------------------------------------------
class TestRealtimeSchedule(unittest.TestCase):
    def test_no_face_detects_each_frame_at_base_size_without_retry(self):
        engine = FakeEngine([])
        rt = make_rt(engine, det_interval=2, det_size_far=640)
        outs = [rt.process(FRAME) for _ in range(4)]
        # Khi chưa có track nào: detect mọi khung ở kích thước cơ sở (320) để phát hiện mặt nhanh;
        # KHÔNG thử lại 640 vì trước đó không có track nào bị mất dấu.
        self.assertEqual(engine.detect_calls, 4)
        self.assertEqual(engine.embed_calls, 0)
        self.assertEqual(engine.detect_sizes, [(320, 320)] * 4)
        self.assertTrue(all(o.faces == [] and o.best is None for o in outs))
        s = rt.stats_summary()
        self.assertEqual((s["frames"], s["detect_calls"], s["embed_calls"]), (4, 4, 0))

    def test_detection_and_embedding_schedule_8_frames(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]])
        rt = make_rt(engine, det_interval=2, rec_interval=4)
        outs = [rt.process(FRAME) for _ in range(8)]
        # detect các khung 1,2,4,6,8 = 5 lần; embed khung 1,5 = 2 lần (thay vì 8 lần)
        self.assertEqual(engine.detect_calls, 5)
        self.assertEqual(engine.embed_calls, 2)
        self.assertEqual(len(rt.tracks), 1)
        tr = rt.tracks[0]
        self.assertEqual((tr.track_id, tr.hits, tr.misses), (1, 5, 0))
        self.assertTrue(all(len(o.faces) == 1 for o in outs))
        # vote cần 2/3 phiếu: khung 1-4 chưa đủ (mới 1 lần embed), từ khung 5 đủ 2 phiếu
        self.assertEqual([o.best is not None and o.best.accepted for o in outs],
                         [False, False, False, False, True, True, True, True])
        self.assertEqual(outs[-1].best.person_id, "E1")
        s = rt.stats_summary()
        self.assertEqual((s["frames"], s["detect_calls"], s["embed_calls"]), (8, 5, 2))

    def test_embedding_is_staggered_across_frames_for_multiple_faces(self):
        engine = FakeEngine([[face(40, 80, 160, 240), face(420, 80, 540, 240)]])
        rt = make_rt(engine, det_interval=1, rec_interval=6, vote_frames=3,
                     max_embeds_per_frame=1)
        per_frame = []
        outs = []
        for _ in range(8):
            before = engine.embed_calls
            outs.append(rt.process(FRAME))
            per_frame.append(engine.embed_calls - before)
        # f1: track mới A; f2: track mới B (chưa embed ở f1); f7: A đến hạn (7-1=6);
        # f8: B đến hạn (8-2=6) -> mỗi khung tối đa 1 embedding, không dồn 2 mặt cùng lúc.
        self.assertEqual(per_frame, [1, 1, 0, 0, 0, 0, 1, 1])
        self.assertEqual(engine.detect_calls, 8)
        self.assertEqual([(t.track_id, t.last_embed_frame) for t in rt.tracks], [(1, 7), (2, 8)])
        self.assertEqual(len(outs[0].faces), 1)   # f1: B chưa có embedding -> chưa hiện
        self.assertEqual(len(outs[1].faces), 2)   # f2: B được embed -> đủ 2 mặt
        self.assertEqual(engine.embed_calls, 4)
        self.assertEqual(rt.stats_summary()["embed_calls"], 4)

    def test_force_embed_embeds_all_tracks_despite_stagger_limit(self):
        engine = FakeEngine([[face(40, 80, 160, 240), face(420, 80, 540, 240)]])
        rt = make_rt(engine, det_interval=10, rec_interval=10, max_embeds_per_frame=1)
        rt.process(FRAME)                              # f1: chỉ embed track đầu
        self.assertEqual((engine.embed_calls, len(rt.tracks)), (1, 2))
        out = rt.process(FRAME, force_embed=True)      # f2: force -> embed cả 2 track
        self.assertEqual(engine.embed_calls, 3)
        self.assertEqual(len(out.faces), 2)
        self.assertEqual([t.last_embed_frame for t in rt.tracks], [2, 2])

    def test_min_det_score_filters_low_confidence(self):
        dets = [[face(100, 80, 220, 240, score=0.3), face(300, 80, 420, 240, score=0.9)]]
        engine = FakeEngine(dets)
        rt = make_rt(engine, system_kw=dict(min_det_score=0.5), det_interval=10, rec_interval=10)
        out = rt.process(FRAME)
        self.assertEqual(len(rt.tracks), 1)
        self.assertEqual(rt.tracks[0].det_score, 0.9)
        self.assertEqual(engine.embed_calls, 1)
        self.assertEqual(len(out.faces), 1)

    def test_force_embed_runs_immediately_and_votes(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]])
        rt = make_rt(engine, det_interval=2, rec_interval=10, vote_frames=3)
        out1 = rt.process(FRAME)
        self.assertEqual((engine.detect_calls, engine.embed_calls), (1, 1))
        self.assertFalse(out1.best.accepted)  # mới 1 phiếu, cần 2/3
        out2 = rt.process(FRAME)              # khung detect (2%2==0) nhưng chưa đến hạn embed
        self.assertEqual((engine.detect_calls, engine.embed_calls), (2, 1))
        self.assertFalse(out2.best.accepted)
        out3 = rt.process(FRAME, force_embed=True)
        self.assertEqual((engine.detect_calls, engine.embed_calls), (3, 2))
        self.assertTrue(out3.best.accepted)
        self.assertEqual(out3.best.person_id, "E1")
        self.assertAlmostEqual(out3.best.similarity, 1.0, places=5)
        out4 = rt.process(FRAME, force_embed=True)
        self.assertEqual((engine.detect_calls, engine.embed_calls), (4, 3))
        self.assertTrue(out4.best.accepted)

    def test_force_embed_replaces_newest_vote_when_history_full(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]],
                            embed_fn=seq_embed([unit(0), unit(1), unit(1), unit(0)]))
        rt = make_rt(engine, det_interval=10, rec_interval=10, vote_frames=3)
        outs = [rt.process(FRAME)]                       # A      -> [A]
        outs.append(rt.process(FRAME, force_embed=True))  # U      -> [A, U]
        outs.append(rt.process(FRAME, force_embed=True))  # U      -> [A, U, U] (đầy)
        self.assertEqual([o.best is not None and o.best.accepted for o in outs],
                         [False, False, False])
        tr = rt.tracks[0]
        self.assertEqual([None if m is None else m.person_id for m in tr.history],
                         ["E1", None, None])
        out4 = rt.process(FRAME, force_embed=True)        # A thay vào vị trí mới nhất -> [A, U, A]
        self.assertTrue(out4.best.accepted)
        self.assertEqual(out4.best.person_id, "E1")
        self.assertEqual(len(tr.history), 3)             # lịch sử luôn tối đa vote_frames
        self.assertEqual((engine.detect_calls, engine.embed_calls), (4, 4))


# ---------------------------------------------------------------------------
# 3. Bình chọn đa khung
# ---------------------------------------------------------------------------
class TestRealtimeVoting(unittest.TestCase):
    def test_two_of_three_votes_accepted(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]],
                            embed_fn=seq_embed([unit(0), unit(1), unit(0)]))
        rt = make_rt(engine, det_interval=1, rec_interval=1, vote_frames=3)
        outs = [rt.process(FRAME) for _ in range(3)]
        self.assertEqual([o.best is not None and o.best.accepted for o in outs],
                         [False, False, True])
        self.assertEqual(outs[2].best.person_id, "E1")
        self.assertAlmostEqual(outs[2].best.similarity, 1.0, places=5)
        self.assertEqual([None if m is None else m.person_id for m in rt.tracks[0].history],
                         ["E1", None, "E1"])

    def test_only_one_of_three_votes_is_unknown(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]],
                            embed_fn=seq_embed([unit(0), unit(1), unit(1)]))
        rt = make_rt(engine, det_interval=1, rec_interval=1, vote_frames=3)
        outs = [rt.process(FRAME) for _ in range(3)]
        self.assertEqual([o.best is not None and o.best.accepted for o in outs],
                         [False, False, False])
        self.assertFalse(outs[-1].best.accepted)
        self.assertAlmostEqual(outs[-1].best.similarity, 0.0, places=5)
        self.assertFalse(outs[-1].faces[0].match.accepted)

    def test_tie_between_two_people_is_unknown(self):
        db = FaceDatabase()
        db.add_person("E1", "Nguyen Van A", [unit(0)])
        db.add_person("E2", "Tran Thi B", [unit(1)])
        engine = FakeEngine([[face(100, 80, 220, 240)]],
                            embed_fn=seq_embed([unit(0), unit(1), unit(2)]))
        rt = make_rt(engine, db=db, det_interval=1, rec_interval=1, vote_frames=3)
        outs = [rt.process(FRAME) for _ in range(3)]
        self.assertEqual([o.best is not None and o.best.accepted for o in outs],
                         [False, False, False])
        self.assertEqual([None if m is None else m.person_id for m in rt.tracks[0].history],
                         ["E1", "E2", None])

    def test_two_faces_known_and_stranger(self):
        engine = FakeEngine([[face(40, 80, 160, 240), face(420, 80, 540, 240)]],
                            embed_fn=lambda d: unit(0) if (d.bbox[0] + d.bbox[2]) / 2 < 320 else unit(1))
        rt = make_rt(engine, det_interval=1, rec_interval=1, vote_frames=3)
        out1 = rt.process(FRAME)
        self.assertEqual(len(out1.faces), 2)
        self.assertEqual([t.track_id for t in rt.tracks], [1, 2])
        self.assertFalse(out1.best.accepted)          # mỗi track mới có 1 phiếu
        out2 = rt.process(FRAME)
        self.assertEqual(len(out2.faces), 2)
        self.assertTrue(out2.best.accepted)           # track bên trái đủ 2 phiếu
        self.assertEqual(out2.best.person_id, "E1")
        self.assertAlmostEqual(out2.best.similarity, 1.0, places=5)
        self.assertEqual(engine.embed_calls, 4)       # 2 mặt x 2 khung
        self.assertEqual([(t.track_id, t.hits) for t in rt.tracks], [(1, 2), (2, 2)])
        # bbox đã làm mượt (cùng toạ độ nên giữ nguyên)
        np.testing.assert_allclose(rt.tracks[0].raw_bbox, [40, 80, 160, 240])


# ---------------------------------------------------------------------------
# 4. Track mất / tạo lại, kích thước detect thích ứng
# ---------------------------------------------------------------------------
class TestRealtimeTrackingLifecycle(unittest.TestCase):
    def test_track_lost_and_recreated_resets_history(self):
        engine = FakeEngine([[face(100, 80, 220, 240)], [], [], [face(100, 80, 220, 240)]])
        rt = make_rt(engine, det_interval=1, rec_interval=10, max_miss=1)
        out1 = rt.process(FRAME)
        self.assertEqual((len(rt.tracks), rt.tracks[0].track_id), (1, 1))
        self.assertEqual(engine.embed_calls, 1)
        self.assertFalse(out1.best.accepted)

        rt.process(FRAME)                              # không thấy mặt lần 1 -> misses = 1, còn sống
        self.assertEqual(len(rt.tracks), 1)
        self.assertEqual(rt.tracks[0].misses, 1)

        out3 = rt.process(FRAME)                       # không thấy lần 2 -> misses = 2 > max_miss -> xóa
        self.assertEqual(rt.tracks, [])
        self.assertEqual(out3.faces, [])
        self.assertIsNone(out3.best)

        out4 = rt.process(FRAME)                       # xuất hiện lại -> track mới, lịch sử vote reset
        self.assertEqual(len(rt.tracks), 1)
        self.assertEqual(rt.tracks[0].track_id, 2)
        self.assertEqual(len(rt.tracks[0].history), 1)
        self.assertFalse(out4.best.accepted)           # cần 2 phiếu mới, không kế thừa track cũ
        self.assertEqual(engine.detect_calls, 4)
        self.assertEqual(engine.embed_calls, 2)

    def test_small_face_switches_to_far_det_size(self):
        small = face(100, 80, 180, 180)               # cạnh ngắn 80 px < far_face_px 100
        engine = FakeEngine([[small], [small]])
        rt = make_rt(engine, det_size=320, det_size_far=640, far_face_px=100.0,
                     det_interval=1, rec_interval=10)
        rt.process(FRAME)
        self.assertEqual(engine.detect_sizes, [(320, 320)])
        self.assertTrue(rt._last_face_small)
        rt.process(FRAME)
        self.assertEqual(engine.detect_sizes, [(320, 320), (640, 640)])

    def test_big_face_keeps_base_det_size(self):
        big = face(50, 50, 250, 250)                  # cạnh ngắn 200 px >= 100
        engine = FakeEngine([[big], [big]])
        rt = make_rt(engine, det_size=320, det_size_far=640, far_face_px=100.0,
                     det_interval=1, rec_interval=10)
        rt.process(FRAME)
        rt.process(FRAME)
        self.assertEqual(engine.detect_sizes, [(320, 320), (320, 320)])
        self.assertFalse(rt._last_face_small)

    def test_retry_far_size_when_track_temporarily_lost(self):
        big = face(50, 50, 250, 250)
        # call1: thấy mặt; call2 (320): không thấy -> thử lại; call3 (640): không thấy;
        # call4 (320, khung sau): thấy lại
        engine = FakeEngine([[big], [], [], [big]])
        rt = make_rt(engine, det_size=320, det_size_far=640, far_face_px=100.0,
                     det_interval=1, rec_interval=10)
        rt.process(FRAME)
        out2 = rt.process(FRAME)
        self.assertEqual(engine.detect_sizes, [(320, 320), (320, 320), (640, 640)])
        self.assertEqual(len(rt.tracks), 1)
        self.assertEqual(rt.tracks[0].misses, 1)
        self.assertEqual(rt.tracks[0].hits, 1)
        rt.process(FRAME)                              # thấy lại -> nối vào track cũ
        self.assertEqual(engine.detect_sizes[-1], (320, 320))
        self.assertEqual((rt.tracks[0].track_id, rt.tracks[0].hits, rt.tracks[0].misses), (1, 2, 0))
        self.assertEqual(engine.embed_calls, 1)        # cache: chưa đến hạn embed lại
        self.assertIsNotNone(out2.faces)

    def test_retry_far_size_recovers_face(self):
        big = face(50, 50, 250, 250)
        engine = FakeEngine([[big], [], [big]])        # 320 trượt, 640 thấy lại
        rt = make_rt(engine, det_size=320, det_size_far=640, far_face_px=100.0,
                     det_interval=1, rec_interval=10)
        rt.process(FRAME)
        rt.process(FRAME)
        self.assertEqual(engine.detect_sizes, [(320, 320), (320, 320), (640, 640)])
        self.assertEqual((len(rt.tracks), rt.tracks[0].track_id, rt.tracks[0].hits,
                          rt.tracks[0].misses), (1, 1, 2, 0))
        self.assertFalse(rt._last_face_small)          # mặt lớn -> khung sau quay lại 320

    def test_too_far_quality_flag(self):
        small = face(100, 80, 180, 180)               # face_px = 80 < min_face_px 120
        engine = FakeEngine([[small]])
        rt = make_rt(engine, system_kw=dict(min_face_px=120), det_interval=10, rec_interval=10)
        out = rt.process(FRAME)
        self.assertIn("too_far", out.quality_flags)
        self.assertFalse(out.quality_ok)

        big = face(100, 60, 250, 230)                 # face_px = 150 >= 120
        rt2 = make_rt(FakeEngine([[big]]), system_kw=dict(min_face_px=120),
                      det_interval=10, rec_interval=10)
        out2 = rt2.process(FRAME)
        self.assertEqual(out2.quality_flags, [])
        self.assertTrue(out2.quality_ok)

    def test_reset_clears_tracks_and_counters(self):
        engine = FakeEngine([[face(100, 80, 220, 240)]])
        rt = make_rt(engine)
        rt.process(FRAME)
        rt.process(FRAME)
        rt.reset()
        self.assertEqual((rt.tracks, rt.frame_idx, rt._last_face_small), ([], 0, False))
        rt.process(FRAME)                              # lại là khung 1, track id tiếp tục tăng
        self.assertEqual(rt.frame_idx, 1)
        self.assertEqual(rt.tracks[0].track_id, 2)


# ---------------------------------------------------------------------------
# 5. Chất lượng ảnh trong AttendanceSystem (đã tách hàm)
# ---------------------------------------------------------------------------
class TestAttendanceQuality(unittest.TestCase):
    def test_assess_quality_blur_flag(self):
        system = make_system(FakeEngine([]), blur_threshold=5.0, dark_threshold=0.0)
        _, sharp, _, flags = system.assess_quality(FRAME)
        self.assertEqual(sharp, 0.0)
        self.assertIn("blur", flags)
        noisy = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        _, sharp2, _, flags2 = system.assess_quality(noisy)
        self.assertGreater(sharp2, 5.0)
        self.assertNotIn("blur", flags2)

    def test_assess_quality_dark_and_auto_brighten(self):
        dark = np.full((480, 640, 3), 20, dtype=np.uint8)
        # không bật auto_brighten -> giữ cờ "dark", ảnh giữ nguyên
        sys_off = make_system(FakeEngine([]), blur_threshold=0.0, dark_threshold=40.0,
                              auto_brighten=False)
        work, _, bright, flags = sys_off.assess_quality(dark)
        self.assertIs(work, dark)
        self.assertIn("dark", flags)
        self.assertAlmostEqual(bright, 20.0, places=3)
        # bật auto_brighten -> làm sáng bằng gamma, bỏ cờ "dark"
        sys_on = make_system(FakeEngine([]), blur_threshold=0.0, dark_threshold=40.0,
                             auto_brighten=True, enhance_gamma=2.2)
        work2, _, bright2, flags2 = sys_on.assess_quality(dark)
        self.assertNotIn("dark", flags2)
        self.assertGreater(bright2, 50.0)
        self.assertNotEqual(work2.mean(), dark.mean())

    def test_match_embedding_uses_system_threshold(self):
        system = make_system(FakeEngine([]))
        m = system.match_embedding(unit(0))
        self.assertTrue(m.accepted)
        self.assertEqual(m.person_id, "E1")
        m2 = system.match_embedding(unit(0), threshold=1.01)
        self.assertFalse(m2.accepted)


# ---------------------------------------------------------------------------
# 7. Đối chiếu config mặc định với constructor
# ---------------------------------------------------------------------------
class TestConfigConsistency(unittest.TestCase):
    def test_default_yaml_realtime_block_matches_constructor(self):
        import yaml
        cfg_path = PROJECT_ROOT / "configs" / "default.yaml"
        with open(cfg_path, "r", encoding="utf-8") as f:
            rt_cfg = yaml.safe_load(f)["realtime"]
        rt_keys = ("det_size", "det_size_far", "far_face_px", "det_interval", "rec_interval",
                   "track_iou", "max_miss", "vote_frames", "smooth_bbox", "max_embeds_per_frame")
        rt = RealtimeAttendance(make_system(FakeEngine([])), **{k: rt_cfg[k] for k in rt_keys})
        for k in rt_keys:
            self.assertEqual(getattr(rt, k), rt_cfg[k], k)
        self.assertEqual(rt.min_votes, rt_cfg["vote_frames"] // 2 + 1)
        self.assertEqual(rt.min_votes, 2)


# ---------------------------------------------------------------------------
# 6. Camera thread: luôn giữ khung mới nhất
# ---------------------------------------------------------------------------
class TestLatestFrameCamera(unittest.TestCase):
    def test_latest_returns_newest_and_skips_old_frames(self):
        cap = FakeCap()
        cam = LatestFrameCamera(cap)
        cam.start()
        try:
            f1, f2, f3, f4 = [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(1, 5)]
            cap.push(f1)
            it1 = cam.latest(after_seq=-1, timeout=2.0)
            self.assertIsNotNone(it1)
            seq1, frame1, _ = it1
            self.assertEqual(seq1, 1)
            np.testing.assert_array_equal(frame1, f1)

            cap.push(f2)
            cap.push(f3)
            cap.push(f4)
            deadline = time.time() + 2.0
            while cam.frames_read < 4 and time.time() < deadline:
                time.sleep(0.005)
            self.assertEqual(cam.frames_read, 4)

            it2 = cam.latest(after_seq=seq1, timeout=1.0)
            self.assertIsNotNone(it2)
            self.assertEqual(it2[0], 4)
            np.testing.assert_array_equal(it2[1], f4)   # f2, f3 bị bỏ qua
            self.assertIsNone(cam.latest(after_seq=it2[0], timeout=0.1))  # không có khung mới
        finally:
            cam.stop()
            cap.close()
            cam.join(timeout=2.0)
        self.assertFalse(cam.is_alive())

    def test_closed_camera_returns_none(self):
        cap = FakeCap()
        cam = LatestFrameCamera(cap)
        cam.start()
        try:
            cap.close()
            self.assertIsNone(cam.latest(after_seq=-1, timeout=1.0))
            self.assertTrue(cam._failed)
        finally:
            cam.stop()
            cam.join(timeout=2.0)

    def test_last_frame_still_delivered_after_camera_fails(self):
        cap = FakeCap()
        cam = LatestFrameCamera(cap)
        cam.start()
        try:
            f1 = np.full((4, 4, 3), 9, dtype=np.uint8)
            cap.push(f1)
            cap.close()
            it = cam.latest(after_seq=-1, timeout=2.0)
            self.assertIsNotNone(it)
            np.testing.assert_array_equal(it[1], f1)
            self.assertIsNone(cam.latest(after_seq=it[0], timeout=1.0))
        finally:
            cam.stop()
            cam.join(timeout=2.0)

    def test_mirror_flips_frame_and_can_toggle_live(self):
        cap = FakeCap()
        cam = LatestFrameCamera(cap, mirror=True)
        cam.start()
        try:
            raw = np.zeros((2, 3, 3), dtype=np.uint8)
            raw[:, 0], raw[:, 1], raw[:, 2] = 10, 20, 30
            cap.push(raw)
            it = cam.latest(after_seq=-1, timeout=2.0)
            self.assertIsNotNone(it)
            np.testing.assert_array_equal(it[1], raw[:, ::-1])   # lật ngang như soi gương

            cam.mirror = False                                  # tắt gương khi đang chạy (phím M)
            cap.push(raw)
            it2 = cam.latest(after_seq=it[0], timeout=2.0)
            self.assertIsNotNone(it2)
            np.testing.assert_array_equal(it2[1], raw)
        finally:
            cap.close()
            cam.stop()
            cam.join(timeout=2.0)

    def test_mirror_off_by_default(self):
        cap = FakeCap()
        cam = LatestFrameCamera(cap)
        cam.start()
        try:
            raw = np.full((2, 3, 3), 5, dtype=np.uint8)
            raw[:, 0] = 1
            cap.push(raw)
            it = cam.latest(after_seq=-1, timeout=2.0)
            np.testing.assert_array_equal(it[1], raw)
        finally:
            cap.close()
            cam.stop()
            cam.join(timeout=2.0)


class TestRecognitionWorker(unittest.TestCase):
    """Nhận diện chạy ở luồng riêng: công bố kết quả mới nhất, bỏ qua khung cũ khi đang bận."""

    def test_worker_publishes_latest_result_and_stops_with_camera(self):
        cap = FakeCap()
        cam = LatestFrameCamera(cap)
        cam.start()
        worker = RecognitionWorker(types.SimpleNamespace(process=lambda f: f), cam)
        worker.start()
        try:
            f1 = np.full((4, 4, 3), 7, dtype=np.uint8)
            cap.push(f1)
            res = worker.wait_result(after_seq=-1, timeout=2.0)
            self.assertIsNotNone(res)
            seq, _frame, _ts, out = res
            np.testing.assert_array_equal(out, f1)
            self.assertEqual(worker.latest_result()[0], seq)
            self.assertGreaterEqual(worker.processed, 1)

            cap.close()
            worker.join(timeout=2.0)
            self.assertFalse(worker.is_alive())
            self.assertIsNone(worker.error)
        finally:
            worker.stop()
            cam.stop()
            worker.join(timeout=2.0)
            cam.join(timeout=2.0)

    def test_worker_pacing_interval_from_max_fps(self):
        rt = types.SimpleNamespace(process=lambda f: f)
        cap = FakeCap()
        cam = LatestFrameCamera(cap)
        self.assertEqual(RecognitionWorker(rt, cam).min_interval, 0.0)
        self.assertAlmostEqual(RecognitionWorker(rt, cam, max_fps=20).min_interval, 0.05)
        self.assertEqual(RecognitionWorker(rt, cam, max_fps=0).min_interval, 0.0)

    def test_worker_skips_stale_frames_after_slow_process(self):
        cap = FakeCap()
        cam = LatestFrameCamera(cap)
        cam.start()
        started = threading.Event()
        release = threading.Event()
        seen = []

        def slow_process(frame):
            seen.append(int(frame[0, 0, 0]))
            if len(seen) == 1:               # giả lập ArcFace đang trích embedding ~0.3 s
                started.set()
                release.wait(2.0)
            return frame

        worker = RecognitionWorker(types.SimpleNamespace(process=slow_process), cam)
        worker.start()
        try:
            cap.push(np.full((4, 4, 3), 1, dtype=np.uint8))
            self.assertTrue(started.wait(2.0))
            for v in (2, 3, 4):              # các khung mới đến trong lúc model còn bận
                cap.push(np.full((4, 4, 3), v, dtype=np.uint8))
            deadline = time.time() + 2.0
            while cam.frames_read < 4 and time.time() < deadline:
                time.sleep(0.005)
            self.assertEqual(cam.frames_read, 4)
            release.set()
            res = worker.wait_result(after_seq=1, timeout=2.0)
            self.assertIsNotNone(res)
            self.assertEqual(res[0], 4)      # khung 2, 3 bị bỏ qua -> luôn xử lý khung mới nhất
            self.assertEqual(int(res[3][0, 0, 0]), 4)
            self.assertEqual(seen, [1, 4])
        finally:
            release.set()
            worker.stop()
            cap.close()
            cam.stop()
            worker.join(timeout=2.0)
            cam.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
