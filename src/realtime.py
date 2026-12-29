"""Luồng nhận diện realtime: camera thread + IoU tracking + cache embedding + bình chọn đa khung.

Ý tưởng chính (giảm mạnh thời gian xử lý mỗi khung so với detect + embed mọi khung):
  1. `LatestFrameCamera`: đọc webcam ở thread riêng, chỉ giữ khung MỚI NHẤT — vòng lặp
     nhận diện không bao giờ xử lý khung cũ (không bị trễ tích lũy / khựng).
  2. `RealtimeAttendance`: SCRFD chỉ chạy mỗi `det_interval` khung; giữa các khung tái sử
     dụng bbox/landmark của track cũ (gán theo IoU). ArcFace chỉ chạy khi track mới,
     sau `rec_interval` khung, hoặc khi được yêu cầu chốt điểm danh (`force_embed=True`).
  3. Kết quả chốt điểm danh (`best`) là kết quả BÌNH CHỌN trên `vote_frames` khung gần
     nhất của track (dùng `attendance.vote_matches`) để tránh nhận nhầm 1 khung nhiễu.

Module thuần Python (không phụ thuộc cv2/webcam) để test được bằng engine giả.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

from .attendance import (AttendanceSession, AttendanceSystem, FaceMatch,  # noqa: E402
                         FrameRecognition, vote_matches)
from .database import MatchResult
from .face_engine import FaceDetection, FaceResult


# ---------------------------------------------------------------------------
# IoU & tracking
# ---------------------------------------------------------------------------
def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU giữa hai bbox (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _bbox_area(b: Sequence[float]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def _bbox_face_px(b: Sequence[float]) -> float:
    return min(max(0.0, float(b[2]) - float(b[0])), max(0.0, float(b[3]) - float(b[1])))


@dataclass
class Track:
    """Một khuôn mặt đang được theo dõi qua nhiều khung hình."""
    track_id: int
    raw_bbox: np.ndarray                          # bbox mới nhất từ detector (x1, y1, x2, y2)
    kps: Optional[np.ndarray] = None              # (5, 2) landmark mới nhất
    det_score: float = 1.0
    bbox: Optional[np.ndarray] = None             # bbox đã làm mượt (dùng để vẽ)
    hits: int = 1                                 # số lần detect khớp track này
    misses: int = 0                               # số lần detect liên tiếp không thấy
    embedding: Optional[np.ndarray] = None
    match: Optional[MatchResult] = None
    last_embed_frame: int = -10**9
    last_det_frame: int = 0
    history: Deque[Optional[MatchResult]] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.raw_bbox = np.asarray(self.raw_bbox, dtype=np.float32).reshape(4)
        if self.bbox is None:
            self.bbox = self.raw_bbox.copy()
        else:
            self.bbox = np.asarray(self.bbox, dtype=np.float32).reshape(4)
        if self.kps is not None:
            self.kps = np.asarray(self.kps, dtype=np.float32)
        self.det_score = float(self.det_score)

    @property
    def face_px(self) -> float:
        return _bbox_face_px(self.raw_bbox)


def associate_tracks(tracks: Sequence[Track], detections: Sequence[FaceDetection],
                     iou_thr: float = 0.35, max_miss: int = 6,
                     smooth: float = 0.0) -> Tuple[List[Track], List[Track], List[FaceDetection]]:
    """Ghép detection vào track cũ theo IoU (greedy, ưu tiên IoU lớn nhất).

    - Track khớp: cập nhật raw_bbox/kps/det_score, `misses = 0`, `hits += 1`,
      làm mượt `bbox` theo hệ số `smooth` (0 = lấy bbox mới, 1 = giữ nguyên).
    - Track không khớp detection nào: `misses += 1`; bị loại khi `misses > max_miss`.

    Trả về (tracks_còn_sống, tracks_bị_loại, detections_chưa_ghép).
    """
    pairs: List[Tuple[float, int, int]] = []
    for ti, tr in enumerate(tracks):
        for di, det in enumerate(detections):
            v = bbox_iou(tr.raw_bbox, det.bbox)
            if v >= iou_thr and v > 0.0:
                pairs.append((v, ti, di))
    pairs.sort(key=lambda x: x[0], reverse=True)

    used_t: set[int] = set()
    used_d: set[int] = set()
    for _, ti, di in pairs:
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti)
        used_d.add(di)
        tr = tracks[ti]
        det = detections[di]
        new_bbox = np.asarray(det.bbox, dtype=np.float32).reshape(4)
        a = float(np.clip(smooth, 0.0, 1.0))
        if a > 0.0 and tr.bbox is not None:
            tr.bbox = ((1.0 - a) * tr.bbox + a * new_bbox).astype(np.float32)
        else:
            tr.bbox = new_bbox.copy()
        tr.raw_bbox = new_bbox
        tr.kps = None if det.kps is None else np.asarray(det.kps, dtype=np.float32)
        tr.det_score = float(det.det_score)
        tr.misses = 0
        tr.hits += 1

    alive: List[Track] = []
    lost: List[Track] = []
    for ti, tr in enumerate(tracks):
        if ti not in used_t:
            tr.misses += 1
        if tr.misses > max_miss:
            lost.append(tr)
        else:
            alive.append(tr)
    unmatched = [det for di, det in enumerate(detections) if di not in used_d]
    return alive, lost, unmatched


# ---------------------------------------------------------------------------
# Luồng nhận diện realtime
# ---------------------------------------------------------------------------
# Tham số mặc định của luồng realtime (phải khớp configs/default.yaml -> mục realtime)
REALTIME_DEFAULTS = {
    "det_size": 320, "det_size_far": 640, "far_face_px": 100.0,
    "det_interval": 2, "rec_interval": 6, "track_iou": 0.35, "max_miss": 6,
    "vote_frames": 3, "smooth_bbox": 0.5, "max_embeds_per_frame": 1, "use_gates": True,
}


def build_realtime_params(rt_cfg: Optional[dict] = None, **overrides) -> dict:
    """Gộp tham số realtime: default < khối `realtime` trong cấu hình < `overrides` (CLI).

    Các khóa không thuộc RealtimeAttendance (vd onnx_threads, cv_threads) bị bỏ qua.
    """
    params = dict(REALTIME_DEFAULTS)
    rt_cfg = rt_cfg or {}
    for k in REALTIME_DEFAULTS:
        if rt_cfg.get(k) is not None:
            params[k] = rt_cfg[k]
    params.update({k: v for k, v in overrides.items() if v is not None and k in REALTIME_DEFAULTS})
    return params


def build_realtime(system: AttendanceSystem, rt_cfg: Optional[dict] = None,
                   **overrides) -> "RealtimeAttendance":
    """Tạo RealtimeAttendance từ cấu hình + override (cú pháp như build_realtime_params)."""
    return RealtimeAttendance(system, **build_realtime_params(rt_cfg, **overrides))


def perform_checkin(rt: "RealtimeAttendance", session: AttendanceSession, frame_bgr,
                    when, ignore_quality: bool = False, source: str = "webcam") -> str:
    """Chốt 1 lượt chấm công thủ công trên khung hiện tại (nút bấm / SPACE).

    Buộc detect + trích embedding mới (`force_embed=True`) rồi dùng kết quả bình chọn
    đa khung của `rt`; ghi vào `session` và trả về chuỗi thông báo để hiển thị:
      - Lần đầu trong ngày: "CÓ MẶT: ..." hoặc "ĐI TRỄ: ...".
      - Các lần sau: "VỀ SỚM: ... — Về sớm — nộp giấy xin ra cổng để về" hoặc "VỀ ĐÚNG GIỜ: ...".
      - Không đạt chất lượng / cooldown / người lạ: thông báo tương ứng như trước.
    """
    fr = rt.process(frame_bgr, force_embed=True)
    if fr.quality_flags and not ignore_quality:
        return "Khong dat chat luong: " + ", ".join(fr.quality_flags) + " -> chup lai"
    if fr.best is not None and fr.best.accepted and fr.best.person_id:
        ev = session.record(fr.best, when, source=source)
        if ev is None:
            return "Bo qua (cooldown)"
        msg = f"{ev.status}: {ev.name} ({ev.similarity:.2f})"
        if ev.note:
            msg += f" — {ev.note}"
        return msg
    sim = float(fr.best.similarity) if fr.best is not None else 0.0
    session.record_unknown(sim, when, source=source)
    return f"Nguoi la ({sim:.2f}) - da ghi log"


class RealtimeAttendance:
    """Nhận diện realtime có tracking + cache embedding + bình chọn đa khung."""

    def __init__(self, system: AttendanceSystem,
                 det_size: int = 320, det_size_far: int = 640, far_face_px: float = 100.0,
                 det_interval: int = 2, rec_interval: int = 6,
                 track_iou: float = 0.35, max_miss: int = 6,
                 vote_frames: int = 3, smooth_bbox: float = 0.5,
                 max_embeds_per_frame: int = 1,
                 use_gates: bool = True):
        self.system = system
        self.det_size = max(32, int(det_size))
        self.det_size_far = max(self.det_size, int(det_size_far))
        self.far_face_px = float(far_face_px)
        self.det_interval = max(1, int(det_interval))
        self.rec_interval = max(1, int(rec_interval))
        self.track_iou = float(track_iou)
        self.max_miss = max(0, int(max_miss))
        self.vote_frames = max(1, int(vote_frames))
        self.smooth_bbox = float(smooth_bbox)
        # Giãn embedding: mỗi khung chỉ chạy ArcFace cho tối đa chừng này track (xoay vòng)
        # để không dồn nhiều phép nhận diện nặng vào cùng một khung (gây khựng).
        self.max_embeds_per_frame = max(1, int(max_embeds_per_frame))
        self.use_gates = bool(use_gates)

        self.tracks: List[Track] = []
        self.frame_idx = 0
        self._next_id = 1
        self._last_face_small = False
        self.stats = {"frames": 0, "detect_calls": 0, "embed_calls": 0,
                      "detect_ms": 0.0, "embed_ms": 0.0, "total_ms": 0.0}

    @property
    def min_votes(self) -> int:
        """Số phiếu tối thiểu để chấp nhận (K=3 -> cần 2 khung)."""
        return self.vote_frames // 2 + 1

    def reset(self) -> None:
        """Xóa toàn bộ track và bộ đếm khung (giữ nguyên tham số cấu hình)."""
        self.tracks.clear()
        self.frame_idx = 0
        self._last_face_small = False

    # -- nội bộ ------------------------------------------------------------
    def _should_detect(self, force_embed: bool) -> bool:
        return force_embed or (not self.tracks) or (self.frame_idx % self.det_interval == 0)

    def _detect_filtered(self, work: np.ndarray, size: int) -> List[FaceDetection]:
        t0 = time.perf_counter()
        dets = self.system.engine.detect(work, det_size=(size, size))
        self.stats["detect_calls"] += 1
        self.stats["detect_ms"] += (time.perf_counter() - t0) * 1000.0
        min_score = float(self.system.min_det_score)
        return [d for d in dets if float(d.det_score) >= min_score]

    def _new_track(self, det: FaceDetection) -> Track:
        tr = Track(track_id=self._next_id,
                   raw_bbox=np.asarray(det.bbox, dtype=np.float32),
                   kps=det.kps, det_score=float(det.det_score),
                   last_det_frame=self.frame_idx)
        tr.history = deque(maxlen=self.vote_frames)
        self._next_id += 1
        return tr

    def _detect_and_update(self, work: np.ndarray) -> None:
        had_tracks = bool(self.tracks)
        use_far = self._last_face_small and self.det_size_far > self.det_size
        size = self.det_size_far if use_far else self.det_size
        dets = self._detect_filtered(work, size)
        used_far = size == self.det_size_far
        if not dets and had_tracks and not used_far:
            # Có thể khuôn mặt vừa đi xa / thu nhỏ -> thử lại 1 lần ở kích thước lớn hơn.
            dets = self._detect_filtered(work, self.det_size_far)

        alive, _lost, unmatched = associate_tracks(
            self.tracks, dets, iou_thr=self.track_iou, max_miss=self.max_miss,
            smooth=self.smooth_bbox)
        self.tracks = alive
        for tr in self.tracks:
            if tr.misses == 0:
                tr.last_det_frame = self.frame_idx
        for det in unmatched:
            self.tracks.append(self._new_track(det))

        if dets:
            largest = max(dets, key=lambda d: d.area)
            self._last_face_small = largest.face_px < self.far_face_px
        elif not had_tracks:
            self._last_face_small = False

    # -- API chính -----------------------------------------------------------
    def process(self, frame_bgr: np.ndarray, force_embed: bool = False) -> FrameRecognition:
        """Xử lý 1 khung hình → FrameRecognition (giống kiểu trả về của `AttendanceSystem.recognize`).

        `force_embed=True`: dùng khi chốt điểm danh — buộc detect + trích embedding mới
        và cập nhật kết quả mới nhất vào lịch sử bình chọn của từng track.
        """
        t0 = time.perf_counter()
        self.frame_idx += 1
        self.stats["frames"] += 1
        system = self.system

        work, sharp, bright, flags = system.assess_quality(frame_bgr, use_gates=self.use_gates)

        if self._should_detect(force_embed):
            self._detect_and_update(work)

        # Cache embedding: chỉ chạy ArcFace khi cần, và GIÃN ra tối đa `max_embeds_per_frame`
        # track mỗi khung (ưu tiên track chưa có embedding, rồi track lâu chưa embed nhất).
        # Khi force_embed=True (chốt điểm danh thủ công) thì embed tất cả track cần.
        candidates: List[Track] = []
        for tr in self.tracks:
            need = (tr.embedding is None or force_embed
                    or (self.frame_idx - tr.last_embed_frame) >= self.rec_interval)
            if need:
                candidates.append(tr)
        candidates.sort(key=lambda t: (t.embedding is not None, t.last_embed_frame))
        if not force_embed:
            candidates = candidates[:self.max_embeds_per_frame]
        for tr in candidates:
            det = FaceDetection(bbox=tuple(float(v) for v in tr.raw_bbox),
                                det_score=float(tr.det_score), kps=tr.kps)
            e0 = time.perf_counter()
            emb = system.engine.embed(work, det)
            self.stats["embed_calls"] += 1
            self.stats["embed_ms"] += (time.perf_counter() - e0) * 1000.0
            tr.embedding = emb
            tr.last_embed_frame = self.frame_idx
            m = system.match_embedding(emb)
            tr.match = m
            if force_embed and len(tr.history) == tr.history.maxlen and len(tr.history) > 0:
                # thay kết quả mới nhất vào lịch sử để vote phản ánh khung hiện tại
                tr.history[-1] = m
            else:
                tr.history.append(m)

        # Bình chọn đa khung cho từng track
        best_voted: Optional[MatchResult] = None
        for tr in self.tracks:
            voted = vote_matches(list(tr.history), self.min_votes)
            if voted is not None and voted.accepted:
                if best_voted is None or voted.similarity > best_voted.similarity:
                    best_voted = voted

        faces: List[FaceMatch] = []
        best_rejected: Optional[MatchResult] = None
        for tr in self.tracks:
            if tr.match is None:
                continue
            face = FaceResult(
                bbox=tuple(float(v) for v in tr.raw_bbox),  # type: ignore[arg-type]
                det_score=float(tr.det_score),
                embedding=(tr.embedding if tr.embedding is not None
                           else np.zeros(system.engine.embedding_dim, dtype=np.float32)))
            faces.append(FaceMatch(face=face, match=tr.match))
            # Ứng viên hiển thị "người lạ": match hiện tại nhưng KHÔNG được coi là accepted
            # (đã/chưa vote) để không ghi nhầm điểm danh từ 1 khung nhiễu.
            m = tr.match
            if m.accepted:
                m = MatchResult(None, None, float(m.similarity), False,
                                float(m.second_best), m.candidate_id)
            if best_rejected is None or m.similarity > best_rejected.similarity:
                best_rejected = m
        best = best_voted if best_voted is not None else best_rejected

        if self.use_gates and self.tracks and system.min_face_px > 0:
            largest_tr = max(self.tracks, key=lambda t: _bbox_area(t.raw_bbox))
            if _bbox_face_px(largest_tr.raw_bbox) < float(system.min_face_px):
                if "too_far" not in flags:
                    flags.append("too_far")

        elapsed = (time.perf_counter() - t0) * 1000.0
        self.stats["total_ms"] += elapsed
        return FrameRecognition(faces=faces, best=best, sharpness=sharp, brightness=bright,
                                quality_flags=flags, latency_ms=elapsed)

    def stats_summary(self) -> dict:
        """Thống kê tốc độ trung bình cho tới hiện tại."""
        s = self.stats
        n = max(1, s["frames"])
        return {
            "frames": s["frames"],
            "detect_calls": s["detect_calls"],
            "embed_calls": s["embed_calls"],
            "avg_total_ms": s["total_ms"] / n,
            "avg_detect_ms": s["detect_ms"] / max(1, s["detect_calls"]),
            "avg_embed_ms": s["embed_ms"] / max(1, s["embed_calls"]),
            "avg_fps": (1000.0 * n / s["total_ms"]) if s["total_ms"] > 0 else 0.0,
        }


# ---------------------------------------------------------------------------
# Camera thread: luôn giữ khung mới nhất
# ---------------------------------------------------------------------------
class LatestFrameCamera(threading.Thread):
    """Thread đọc camera liên tục, chỉ giữ khung MỚI NHẤT (single-slot).

    `cap` chỉ cần có phương thức `read() -> (ok, frame)` (giống cv2.VideoCapture),
    nên có thể test bằng camera giả.
    """

    def __init__(self, cap, name: str = "LatestFrameCamera"):
        super().__init__(name=name, daemon=True)
        self.cap = cap
        self._cond = threading.Condition()
        self._latest: Optional[Tuple[int, np.ndarray, float]] = None
        self._seq = 0
        self._stop_event = threading.Event()
        self._failed = False
        self.frames_read = 0

    def run(self) -> None:  # pragma: no cover - luồng, được test gián tiếp
        while not self._stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                with self._cond:
                    self._failed = True
                    self._cond.notify_all()
                break
            with self._cond:
                self._seq += 1
                self._latest = (self._seq, frame, time.time())
                self.frames_read += 1
                self._cond.notify_all()

    @property
    def failed(self) -> bool:
        """True khi đọc camera thất bại/đã đóng."""
        return self._failed

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def latest(self, after_seq: int = -1,
               timeout: Optional[float] = None) -> Optional[Tuple[int, np.ndarray, float]]:
        """Chờ khung có số thứ tự > `after_seq`; trả (seq, frame, timestamp) hoặc None."""
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        with self._cond:
            while True:
                if self._latest is not None and self._latest[0] > after_seq:
                    return self._latest
                if self._stop_event.is_set() or self._failed:
                    return None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cond.wait(remaining)
                else:
                    self._cond.wait(0.2)

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
