"""Luồng nhận diện realtime: camera thread + worker nhận diện + IoU tracking + cache embedding + bình chọn.

Ý tưởng chính (giảm mạnh thời gian xử lý mỗi khung so với detect + embed mọi khung):
  1. `LatestFrameCamera`: đọc webcam ở thread riêng, chỉ giữ khung MỚI NHẤT (và lật ngang
     như gương nếu bật `mirror`) — vòng lặp nhận diện không bao giờ xử lý khung cũ.
  2. `RecognitionWorker`: chạy `RealtimeAttendance.process()` ở thread riêng, công bố kết quả
     mới nhất; giao diện chỉ đọc kết quả (không chờ model) nên video vẽ mượt theo nhịp camera
     kể cả khi ArcFace đang trích embedding (~0.3 s trên CPU).
  3. `RealtimeAttendance`: SCRFD chỉ chạy mỗi `det_interval` khung; giữa các khung tái sử
     dụng bbox/landmark của track cũ (gán theo IoU). ArcFace chỉ chạy khi track mới,
     sau `rec_interval` khung, hoặc khi được yêu cầu chốt điểm danh (`force_embed=True`).
     `process()` được tuần tự hóa bằng `lock` để gọi chốt điểm danh từ luồng giao diện an toàn.
  4. Kết quả chốt điểm danh (`best`) là kết quả BÌNH CHỌN trên `vote_frames` khung gần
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
from .roi import compute_roi, expand_rect, face_in_roi, roi_params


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
                   roi: Optional[dict] = None, **overrides) -> "RealtimeAttendance":
    """Tạo RealtimeAttendance từ cấu hình + override (cú pháp như build_realtime_params).

    `roi`: khối cấu hình khung hướng dẫn (mục `roi` trong default.yaml); None = tắt ROI.
    """
    return RealtimeAttendance(system, roi=roi, **build_realtime_params(rt_cfg, **overrides))


# Thông báo khi bấm điểm danh mà không có ai trong khung / khuôn mặt chưa đủ phiếu
NO_FACE_MESSAGE = "Chưa có khuôn mặt trong khung — vui lòng đưa khuôn mặt vào khung để chấm công"
PENDING_MESSAGE = "Đang nhận diện — giữ yên khuôn mặt trong khung"


def perform_checkin(rt: "RealtimeAttendance", session: AttendanceSession, frame_bgr,
                    when, ignore_quality: bool = False, source: str = "webcam") -> str:
    """Chốt 1 lượt chấm công thủ công trên khung hiện tại (nút bấm / SPACE).

    Buộc detect + trích embedding mới (`force_embed=True`) rồi dùng kết quả bình chọn
    đa khung của `rt`; ghi vào `session` và trả về chuỗi thông báo để hiển thị:
      - Không có khuôn mặt trong khung (kể cả chỉ có người ngoài khung ROI):
        nhắc đưa khuôn mặt vào khung, KHÔNG ghi sự kiện gì.
      - Khuôn mặt mới vào khung, khớp người trong DB nhưng chưa đủ phiếu bình chọn:
        nhắc giữ yên trong khung, KHÔNG ghi nhầm là người lạ.
      - Lần đầu trong ngày: "CÓ MẶT: ..." hoặc "ĐI TRỄ: ...".
      - Các lần sau: "VỀ SỚM: ... — Về sớm — nộp giấy xin ra cổng để về" hoặc "VỀ ĐÚNG GIỜ: ...".
      - Không đạt chất lượng / cooldown / người lạ thật: thông báo tương ứng như trước.
    """
    fr = rt.process(frame_bgr, force_embed=True)
    if not fr.has_face:
        return NO_FACE_MESSAGE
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
    if fr.best is not None and float(fr.best.similarity) >= float(rt.system.threshold):
        return PENDING_MESSAGE
    sim = float(fr.best.similarity) if fr.best is not None else 0.0
    session.record_unknown(sim, when, source=source)
    return f"Nguoi la ({sim:.2f}) - da ghi log"


class RealtimeAttendance:
    """Nhận diện realtime có tracking + cache embedding + bình chọn đa khung.

    ROI (khung hướng dẫn):
      - `roi` là khối cấu hình (mục `roi` trong default.yaml) hoặc None = tắt ROI.
      - Khi bật ROI: mỗi khung hình chỉ cắt vùng khung (kèm viền nới `pad_ratio`) để đo
        chất lượng + chạy SCRFD; chỉ giữ khuôn mặt có phần lớn diện tích nằm trong khung.
        Khuôn mặt ngoài khung KHÔNG được trích embedding / so khớp / tạo track.
      - Track không còn được thấy trong khung (misses > 0) bị ẩn khỏi faces/best/vote
        ngay từ lần detect kế tiếp; vào lại thì bình chọn lại từ đầu.
    """

    def __init__(self, system: AttendanceSystem,
                 det_size: int = 320, det_size_far: int = 640, far_face_px: float = 100.0,
                 det_interval: int = 2, rec_interval: int = 6,
                 track_iou: float = 0.35, max_miss: int = 6,
                 vote_frames: int = 3, smooth_bbox: float = 0.5,
                 max_embeds_per_frame: int = 1,
                 use_gates: bool = True,
                 roi: Optional[dict] = None):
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
        # Khung hướng dẫn: None = tắt (nhận diện toàn khung hình như cũ)
        self.roi_cfg: Optional[dict] = (roi_params(roi)
                                        if (roi and bool(roi.get("enabled", True))) else None)
        self.roi: Optional[Tuple[int, int, int, int]] = None   # khung pixel của khung hình gần nhất

        self.tracks: List[Track] = []
        self.frame_idx = 0
        self._next_id = 1
        self._last_face_small = False
        self.stats = {"frames": 0, "detect_calls": 0, "embed_calls": 0,
                      "detect_ms": 0.0, "embed_ms": 0.0, "total_ms": 0.0}
        # Tuần tự hóa process(): luồng nhận diện (RecognitionWorker) và lúc chốt điểm danh
        # thủ công (perform_checkin từ luồng giao diện) không được sửa track cùng lúc.
        self.lock = threading.RLock()

    @property
    def min_votes(self) -> int:
        """Số phiếu tối thiểu để chấp nhận (K=3 -> cần 2 khung)."""
        return self.vote_frames // 2 + 1

    def reset(self) -> None:
        """Xóa toàn bộ track và bộ đếm khung (giữ nguyên tham số cấu hình)."""
        with self.lock:
            self.tracks.clear()
            self.frame_idx = 0
            self._last_face_small = False

    def idle_result(self, frame_shape=None) -> FrameRecognition:
        """Kết quả rỗng (chưa nhận diện khung nào) để giao diện vẽ ngay khung ROI khi mới mở."""
        roi = None
        if frame_shape is not None and self.roi_cfg is not None:
            roi = compute_roi(frame_shape, self.roi_cfg)
        return FrameRecognition(faces=[], best=None, roi=roi, in_frame=False)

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

    @staticmethod
    def _offset_dets(dets: List[FaceDetection], x0: int, y0: int) -> List[FaceDetection]:
        """Dịch bbox/kps từ toạ độ vùng cắt (vùng ROI) về toạ độ khung hình đầy đủ."""
        if x0 == 0 and y0 == 0:
            return dets
        dx = np.array([x0, y0, x0, y0], dtype=np.float32)
        dp = np.array([x0, y0], dtype=np.float32)
        out: List[FaceDetection] = []
        for d in dets:
            bbox = np.asarray(d.bbox, dtype=np.float32).reshape(4) + dx
            kps = None if d.kps is None else np.asarray(d.kps, dtype=np.float32) + dp
            out.append(FaceDetection(bbox=tuple(float(v) for v in bbox),
                                     det_score=float(d.det_score), kps=kps))
        return out

    def _face_inside_roi(self, bbox) -> bool:
        """True nếu khuôn mặt nằm trong khung hướng dẫn (ROI tắt -> luôn True)."""
        if self.roi is None or self.roi_cfg is None:
            return True
        return face_in_roi(bbox, self.roi, float(self.roi_cfg.get("min_inside", 0.85)))

    def _detect_and_update(self, work: np.ndarray, offset: Tuple[int, int] = (0, 0)) -> None:
        x0, y0 = int(offset[0]), int(offset[1])
        had_tracks = bool(self.tracks)
        use_far = self._last_face_small and self.det_size_far > self.det_size
        size = self.det_size_far if use_far else self.det_size
        # SCRFD chạy trên vùng cắt ROI (hoặc toàn khung nếu tắt ROI) -> dịch về toạ độ khung hình
        dets = self._offset_dets(self._detect_filtered(work, size), x0, y0)
        if self.roi is not None:
            dets = [d for d in dets if self._face_inside_roi(d.bbox)]
        used_far = size == self.det_size_far
        if not dets and had_tracks and not used_far:
            # Có thể khuôn mặt vừa đi xa / thu nhỏ -> thử lại 1 lần ở kích thước lớn hơn.
            dets = self._offset_dets(self._detect_filtered(work, self.det_size_far), x0, y0)
            if self.roi is not None:
                dets = [d for d in dets if self._face_inside_roi(d.bbox)]

        # Track đang bị mất (đã rời khung ROI) mà khớp lại -> quay lại khung, phải bình chọn lại từ đầu
        returning = ({tr.track_id for tr in self.tracks if tr.misses > 0}
                     if self.roi is not None else set())
        alive, _lost, unmatched = associate_tracks(
            self.tracks, dets, iou_thr=self.track_iou, max_miss=self.max_miss,
            smooth=self.smooth_bbox)
        self.tracks = alive
        for tr in self.tracks:
            if tr.misses == 0:
                tr.last_det_frame = self.frame_idx
                if tr.track_id in returning:
                    tr.history.clear()
                    tr.embedding = None
                    tr.match = None
                    tr.last_embed_frame = -10**9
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

        Khi bật ROI: chỉ cắt vùng khung hướng dẫn (kèm viền nới) để đo chất lượng + phát hiện;
        khuôn mặt ngoài khung bị bỏ qua — không trích embedding, không so khớp.
        `force_embed=True`: dùng khi chốt điểm danh — buộc detect + trích embedding mới
        và cập nhật kết quả mới nhất vào lịch sử bình chọn của từng track.

        An toàn khi gọi từ nhiều luồng (tuần tự hóa bằng `self.lock`).
        """
        with self.lock:
            return self._process(frame_bgr, force_embed)

    def _process(self, frame_bgr: np.ndarray, force_embed: bool = False) -> FrameRecognition:
        t0 = time.perf_counter()
        self.frame_idx += 1
        self.stats["frames"] += 1
        system = self.system

        # Vùng đưa vào nhận diện: khung ROI (+ viền nới) nếu bật, ngược lại toàn khung hình
        x0 = y0 = 0
        if self.roi_cfg is not None:
            self.roi = compute_roi(frame_bgr.shape, self.roi_cfg)
            x0, y0, x1, y1 = expand_rect(self.roi, float(self.roi_cfg.get("pad_ratio", 0.12)),
                                         frame_bgr.shape)
            raw = frame_bgr[y0:y1, x0:x1]
        else:
            self.roi = None
            raw = frame_bgr

        work, sharp, bright, flags = system.assess_quality(raw, use_gates=self.use_gates)

        if self._should_detect(force_embed):
            self._detect_and_update(work, offset=(x0, y0))

        # Bật ROI: chỉ xét các track vừa được thấy trong khung (misses == 0). Track vừa rời
        # khung bị ẩn ngay (không vote / không ghi nhận); vẫn giữ tối đa `max_miss` lần detect
        # để ghép lại nếu chỉ bị trượt detect tạm thời.
        if self.roi is not None:
            visible: List[Track] = [tr for tr in self.tracks if tr.misses == 0]
        else:
            visible = list(self.tracks)

        # Cache embedding: chỉ chạy ArcFace khi cần, và GIÃN ra tối đa `max_embeds_per_frame`
        # track mỗi khung (ưu tiên track chưa có embedding, rồi track lâu chưa embed nhất).
        # Khi force_embed=True (chốt điểm danh thủ công) thì embed tất cả track cần.
        candidates: List[Track] = []
        for tr in visible:
            need = (tr.embedding is None or force_embed
                    or (self.frame_idx - tr.last_embed_frame) >= self.rec_interval)
            if need:
                candidates.append(tr)
        candidates.sort(key=lambda t: (t.embedding is not None, t.last_embed_frame))
        if not force_embed:
            candidates = candidates[:self.max_embeds_per_frame]
        dx = np.array([x0, y0, x0, y0], dtype=np.float32)
        dp = np.array([x0, y0], dtype=np.float32)
        for tr in candidates:
            # engine.embed nhận ảnh `work` (vùng cắt) nên bbox/kps phải ở toạ độ vùng cắt
            local_bbox = np.asarray(tr.raw_bbox, dtype=np.float32).reshape(4) - dx
            local_kps = None if tr.kps is None else np.asarray(tr.kps, dtype=np.float32) - dp
            det = FaceDetection(bbox=tuple(float(v) for v in local_bbox),
                                det_score=float(tr.det_score), kps=local_kps)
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

        # Bình chọn đa khung cho từng track (chỉ các track đang thấy trong khung)
        best_voted: Optional[MatchResult] = None
        for tr in visible:
            voted = vote_matches(list(tr.history), self.min_votes)
            if voted is not None and voted.accepted:
                if best_voted is None or voted.similarity > best_voted.similarity:
                    best_voted = voted

        faces: List[FaceMatch] = []
        best_rejected: Optional[MatchResult] = None
        for tr in visible:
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

        if self.use_gates and visible and system.min_face_px > 0:
            largest_tr = max(visible, key=lambda t: _bbox_area(t.raw_bbox))
            if _bbox_face_px(largest_tr.raw_bbox) < float(system.min_face_px):
                if "too_far" not in flags:
                    flags.append("too_far")

        elapsed = (time.perf_counter() - t0) * 1000.0
        self.stats["total_ms"] += elapsed
        return FrameRecognition(faces=faces, best=best, sharpness=sharp, brightness=bright,
                                quality_flags=flags, latency_ms=elapsed,
                                roi=self.roi, in_frame=bool(visible))

    def stats_summary(self) -> dict:
        """Thống kê tốc độ trung bình cho tới hiện tại."""
        with self.lock:
            s = dict(self.stats)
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

    `mirror=True`: lật ngang mỗi khung ngay khi đọc (như soi gương) — mọi nơi dùng khung
    này (nhận diện, khung ROI, vẽ overlay, điểm danh tay) đều nhất quán. Có thể đổi
    `cam.mirror` khi đang chạy để bật/tắt gương.
    """

    def __init__(self, cap, name: str = "LatestFrameCamera", mirror: bool = False):
        super().__init__(name=name, daemon=True)
        self.cap = cap
        self.mirror = bool(mirror)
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
            if self.mirror:
                frame = np.ascontiguousarray(frame[:, ::-1])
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


# ---------------------------------------------------------------------------
# Luồng nhận diện riêng: tách model khỏi vòng vẽ video
# ---------------------------------------------------------------------------
class RecognitionWorker(threading.Thread):
    """Thread chạy `realtime.process()` liên tục trên khung MỚI NHẤT của camera.

    Giao diện (Tkinter / cửa sổ OpenCV) chỉ việc vẽ khung camera ở nhịp riêng và đọc
    `latest_result()` (không chờ) — nhờ vậy video luôn mượt kể cả khi SCRFD/ArcFace đang
    chạy (ArcFace ~0.3 s trên CPU). Khung cũ bị bỏ qua, không bao giờ trễ tích lũy.

    Kết quả công bố: `(seq, frame, timestamp, FrameRecognition)` — `seq` khớp với
    `LatestFrameCamera` tại thời điểm khung được chụp.
    """

    def __init__(self, realtime: RealtimeAttendance, cam: LatestFrameCamera,
                 name: str = "RecognitionWorker", max_fps: Optional[float] = None):
        super().__init__(name=name, daemon=True)
        self.realtime = realtime
        self.cam = cam
        # Giới hạn nhịp xử lý (khung/giây) để không đốt CPU liên tục khi không có mặt;
        # None = không giới hạn (mặc định, dùng cho test).
        self.min_interval = (1.0 / float(max_fps)) if max_fps and max_fps > 0 else 0.0
        self._cond = threading.Condition()
        self._latest: Optional[Tuple[int, np.ndarray, float, FrameRecognition]] = None
        self._stop_event = threading.Event()
        self.processed = 0
        self.error: Optional[BaseException] = None

    def run(self) -> None:  # pragma: no cover - luồng, được test gián tiếp
        last_seq = -1
        try:
            while not self._stop_event.is_set():
                item = self.cam.latest(after_seq=last_seq, timeout=0.1)
                if item is None:
                    if self.cam.failed or self.cam.stopped or self._stop_event.is_set():
                        break
                    continue
                last_seq, frame, ts = item
                t0 = time.monotonic()
                fr = self.realtime.process(frame)
                with self._cond:
                    self._latest = (last_seq, frame, ts, fr)
                    self.processed += 1
                    self._cond.notify_all()
                if self.min_interval > 0:
                    remaining = self.min_interval - (time.monotonic() - t0)
                    if remaining > 0:
                        self._stop_event.wait(remaining)
        except BaseException as exc:  # lỗi model/camera -> báo lại cho giao diện
            self.error = exc
        finally:
            with self._cond:
                self._cond.notify_all()

    def latest_result(self) -> Optional[Tuple[int, np.ndarray, float, FrameRecognition]]:
        """Kết quả nhận diện mới nhất (không chờ); None nếu chưa xử lý khung nào."""
        with self._cond:
            return self._latest

    def wait_result(self, after_seq: int = -1,
                    timeout: Optional[float] = None) -> Optional[Tuple[int, np.ndarray, float, FrameRecognition]]:
        """Chờ kết quả có `seq > after_seq`; trả None nếu hết hạn / luồng dừng / camera lỗi."""
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        with self._cond:
            while True:
                if self._latest is not None and self._latest[0] > after_seq:
                    return self._latest
                if self._stop_event.is_set() or self.error is not None or self.cam.failed:
                    return None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cond.wait(remaining)
                else:
                    self._cond.wait(0.05)

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
