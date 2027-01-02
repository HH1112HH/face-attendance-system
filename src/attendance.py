"""Nghiệp vụ chấm công: phiên chấm công, trạng thái, bình chọn đa khung hình, xuất báo cáo."""
from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import conditions as C
from .database import FaceDatabase, MatchResult
from .face_engine import FaceEngine, FaceResult

STATUS_PRESENT = "CÓ MẶT"              # vào đúng giờ (≤ late_after)
STATUS_LATE = "ĐI TRỄ"                 # vào muộn hơn late_after
STATUS_ABSENT = "VẮNG"                 # không có lượt vào nào
STATUS_UNKNOWN = "NGƯỜI LẠ"             # khuôn mặt không khớp ai trong DB
STATUS_EARLY_LEAVE = "VỀ SỚM"           # bấm về trước leave_grace
STATUS_ON_TIME_LEAVE = "VỀ ĐÚNG GIỜ"    # bấm về từ leave_grace trở đi

KIND_IN = "IN"            # lượt vào (lần điểm danh đầu tiên trong ngày)
KIND_OUT = "OUT"          # lượt ra (các lần bấm sau)
KIND_UNKNOWN = "UNKNOWN"  # khuôn mặt người lạ

DEFAULT_EARLY_LEAVE_NOTE = "Về sớm — nộp giấy xin ra cổng để về"


def parse_hhmm(text: str) -> dtime:
    hh, mm = text.strip().split(":")[:2]
    return dtime(int(hh), int(mm))


def auto_window_active(when: datetime | dtime, window_start: str = "07:00",
                       window_end: str = "09:00") -> bool:
    """True nếu thời điểm `when` nằm trong khung tự động [window_start, window_end).

    Mốc cuối không tính (vd 09:00:00 -> đã tắt auto). Hỗ trợ cả khung qua nửa đêm (22:00–06:00).
    """
    t = when.time() if isinstance(when, datetime) else when
    start, end = parse_hhmm(window_start), parse_hhmm(window_end)
    if start <= end:
        return start <= t < end
    return t >= start or t < end


class AutoSchedule:
    """Quyết định chế độ chấm công TỰ ĐỘNG theo khung giờ + ghi đè thủ công.

    - Trong khung [window_start, window_end) (mặc định 07:00–09:00): tự động BẬT.
    - Ngoài khung: tự động TẮT, chỉ chấm thủ công (nút bấm / SPACE).
    - Người dùng vẫn bật/tắt thủ công được bất cứ lúc nào (`toggle`); khi qua mốc khung giờ
      kế tiếp, quyền điều khiển trả lại cho lịch (bật/tắt theo khung).
    """

    def __init__(self, window_start: str = "07:00", window_end: str = "09:00",
                 manual: Optional[bool] = None):
        self.window_start = str(window_start)
        self.window_end = str(window_end)
        self.manual = manual          # None = theo khung giờ; True/False = ép thủ công
        self._last_window: Optional[bool] = None

    def window_on(self, when: datetime | dtime) -> bool:
        return auto_window_active(when, self.window_start, self.window_end)

    def current(self, when: datetime | dtime) -> bool:
        """Trạng thái auto hiện tại tại thời điểm `when` (xử lý cả mốc chuyển khung giờ)."""
        win = self.window_on(when)
        if self._last_window is not None and win != self._last_window:
            self.manual = None        # qua mốc khung giờ -> trả quyền cho lịch
        self._last_window = win
        return win if self.manual is None else bool(self.manual)

    def toggle(self, when: datetime | dtime) -> bool:
        """Bật/tắt thủ công; trả về trạng thái mới."""
        self.manual = not self.current(when)
        return self.manual


# ---------------------------------------------------------------------------
# Bình chọn đa khung hình
# ---------------------------------------------------------------------------
def vote_matches(predictions: Sequence[Optional[MatchResult]],
                 min_votes: Optional[int] = None) -> Optional[MatchResult]:
    """Bình chọn đa khung hình: một người phải được ≥ min_votes khung chấp nhận.

    - predictions: kết quả so khớp của từng khung hình (None nếu không có mặt).
    - min_votes mặc định = ceil(K/2) (với K=3 khung: cần ít nhất 2 khung trùng người).
    - Trả về MatchResult của người thắng (similarity = trung bình các khung bỏ phiếu),
      hoặc None nếu không ai đủ phiếu (UNKNOWN).
    """
    k = len(predictions)
    if k == 0:
        return None
    need = int(min_votes) if min_votes is not None else (k // 2 + 1)
    accepted = [p for p in predictions if p is not None and p.accepted and p.person_id]
    if not accepted:
        return None
    counts = Counter(p.person_id for p in accepted)
    person_id, votes = counts.most_common(1)[0]
    if votes < need:
        return None
    # Đồng phiếu tối đa giữa nhiều người -> không kết luận
    top = [pid for pid, c in counts.items() if c == votes]
    if len(top) > 1:
        return None
    sims = [p.similarity for p in accepted if p.person_id == person_id]
    winner = next(p for p in accepted if p.person_id == person_id)
    return MatchResult(person_id=person_id, name=winner.name,
                       similarity=float(np.mean(sims)), accepted=True,
                       second_best=winner.second_best, candidate_id=person_id)


# ---------------------------------------------------------------------------
# Phiên chấm công
# ---------------------------------------------------------------------------
@dataclass
class CheckInEvent:
    timestamp: str
    employee_id: Optional[str]
    name: Optional[str]
    similarity: float
    status: str
    source: str = "image"
    note: str = ""
    kind: str = KIND_IN           # IN = lượt vào, OUT = lượt ra, UNKNOWN = người lạ


class AttendanceSession:
    """Một ngày chấm công: ghi lượt VÀO (lần đầu) và các lượt RA (các lần bấm sau).

    Quy tắc (theo configs/default.yaml):
      - Lượt đầu tiên trong ngày = Giờ vào: ≤ late_after (09:15) -> CÓ MẶT, muộn hơn -> ĐI TRỄ.
      - Các lượt bấm sau (ngoài cooldown_seconds) = Giờ ra, ghi vào nhật ký: trước leave_grace
        (16:55) -> VỀ SỚM + nhắc nộp giấy xin ra cổng; từ leave_grace trở đi -> VỀ ĐÚNG GIỜ.
      - Bảng tổng hợp lấy lượt RA CUỐI CÙNG làm Giờ về (ra ngoài giữa buổi không bị phạt oan).
      - Bấm lại trong cooldown_seconds -> bỏ qua (trả None). Người không có lượt nào -> VẮNG.
    """

    SUMMARY_FIELDS = ["Mã", "Họ và tên", "Giờ vào", "Trạng thái", "Giờ về",
                      "Tình trạng về", "Ghi chú", "Similarity"]
    EVENT_FIELDS = ["timestamp", "kind", "employee_id", "name", "similarity",
                    "status", "source", "note"]

    def __init__(self, session_date: str, employees: Sequence[dict],
                 work_start: str = "09:00", late_after: str = "09:15",
                 cooldown_seconds: int = 30, session_name: str = "phien",
                 leave_at: str = "17:00", leave_grace: str = "16:55",
                 early_leave_note: str = DEFAULT_EARLY_LEAVE_NOTE):
        self.session_date = session_date
        self.session_name = session_name
        self.work_start = parse_hhmm(work_start)
        self.late_after = parse_hhmm(late_after)
        self.leave_at = parse_hhmm(leave_at)
        self.leave_grace = parse_hhmm(leave_grace)
        self.early_leave_note = early_leave_note or DEFAULT_EARLY_LEAVE_NOTE
        self.cooldown_seconds = int(cooldown_seconds)
        self.employees: List[dict] = [
            {"person_id": e["person_id"], "name": e.get("name", e["person_id"])}
            for e in employees
        ]
        self.events: List[CheckInEvent] = []
        self.first_checkin: Dict[str, CheckInEvent] = {}
        self.last_leave: Dict[str, CheckInEvent] = {}
        self._last_seen: Dict[str, datetime] = {}

    # -- ghi nhận ---------------------------------------------------------
    def _unknown_event(self, similarity: float, when: datetime, source: str, note: str) -> CheckInEvent:
        return CheckInEvent(when.strftime("%Y-%m-%d %H:%M:%S"), None, None, float(similarity),
                            STATUS_UNKNOWN, source, note, KIND_UNKNOWN)

    def record(self, match: Optional[MatchResult], when: Optional[datetime] = None,
               source: str = "image", note: str = "") -> Optional[CheckInEvent]:
        """Ghi một lượt chấm công thủ công: lần đầu = VÀO, các lần sau = RA.

        Trả về CheckInEvent vừa tạo (kể cả sự kiện người lạ); trả None nếu bị bỏ qua do cooldown.
        """
        when = when or datetime.now()
        if match is None or not match.accepted or not match.person_id:
            sim = float(match.similarity) if match is not None else 0.0
            ev = self._unknown_event(sim, when, source, note)
            self.events.append(ev)
            return ev
        pid = match.person_id
        # cooldown: không ghi trùng liên tiếp trong khoảng thời gian ngắn
        last = self._last_seen.get(pid)
        if last is not None and (when - last).total_seconds() < self.cooldown_seconds:
            return None
        self._last_seen[pid] = when
        ts = when.strftime("%Y-%m-%d %H:%M:%S")
        if pid not in self.first_checkin:
            # lượt VÀO đầu tiên trong ngày
            status = STATUS_LATE if when.time() > self.late_after else STATUS_PRESENT
            ev = CheckInEvent(ts, pid, match.name, float(match.similarity), status, source,
                              note, KIND_IN)
            self.events.append(ev)
            self.first_checkin[pid] = ev
            return ev
        # lượt RA: trước leave_grace là về sớm (kèm nhắc nộp giấy), từ leave_grace là đúng giờ
        if when.time() < self.leave_grace:
            status = STATUS_EARLY_LEAVE
            out_note = note or self.early_leave_note
        else:
            status = STATUS_ON_TIME_LEAVE
            out_note = note
        ev = CheckInEvent(ts, pid, match.name, float(match.similarity), status, source,
                          out_note, KIND_OUT)
        self.events.append(ev)
        self.last_leave[pid] = ev
        return ev

    def record_auto(self, match: Optional[MatchResult], when: Optional[datetime] = None,
                    source: str = "webcam_auto") -> Optional[CheckInEvent]:
        """Ghi nhận TỰ ĐỘNG (khung 07:00–09:00): chỉ ghi lượt VÀO cho người chưa điểm danh.

        - Khuôn mặt không được chấp nhận -> bỏ qua (không ghi người lạ, trả None).
        - Người đã có Giờ vào -> bỏ qua (trả None) để auto không tạo lượt RA ảo khi người
          vẫn đứng trước camera.
        """
        when = when or datetime.now()
        if match is None or not match.accepted or not match.person_id:
            return None
        if match.person_id in self.first_checkin:
            return None
        return self.record(match, when, source=source)

    def record_unknown(self, similarity: float = 0.0, when: Optional[datetime] = None,
                       source: str = "image", note: str = "") -> CheckInEvent:
        """Ghi nhận một khuôn mặt không khớp ai (người lạ)."""
        when = when or datetime.now()
        ev = self._unknown_event(similarity, when, source, note)
        self.events.append(ev)
        return ev

    # -- tổng hợp ---------------------------------------------------------
    def summary(self) -> List[dict]:
        rows = []
        for e in self.employees:
            ev = self.first_checkin.get(e["person_id"])
            lv = self.last_leave.get(e["person_id"])
            rows.append({
                "Mã": e["person_id"], "Họ và tên": e["name"],
                "Giờ vào": ev.timestamp.split(" ")[1] if ev else "",
                "Trạng thái": ev.status if ev else STATUS_ABSENT,
                "Giờ về": lv.timestamp.split(" ")[1] if lv else "",
                "Tình trạng về": lv.status if lv else "",
                "Ghi chú": lv.note if lv else "",
                "Similarity": round(ev.similarity, 4) if ev else "",
            })
        return rows

    def counts(self) -> Dict[str, int]:
        """Đếm người theo tình trạng: CÓ MẶT, ĐI TRỄ, VẮNG (theo Giờ vào) và VỀ SỚM (theo lần về cuối)."""
        rows = self.summary()
        c = Counter(r["Trạng thái"] for r in rows)
        out = {s: int(c.get(s, 0)) for s in (STATUS_PRESENT, STATUS_LATE, STATUS_ABSENT)}
        out[STATUS_EARLY_LEAVE] = sum(1 for r in rows if r["Tình trạng về"] == STATUS_EARLY_LEAVE)
        return out

    def unknown_count(self) -> int:
        return sum(1 for ev in self.events if ev.status == STATUS_UNKNOWN)

    # -- xuất báo cáo -----------------------------------------------------
    def export_csv(self, out_dir: str | Path) -> tuple[Path, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / f"cham_cong_{self.session_name}.csv"
        events_path = out_dir / f"su_kien_{self.session_name}.csv"
        with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=self.SUMMARY_FIELDS)
            w.writeheader()
            w.writerows(self.summary())
        with open(events_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=self.EVENT_FIELDS)
            w.writeheader()
            for ev in self.events:
                w.writerow(asdict(ev))
        return summary_path, events_path

    def export_excel(self, out_dir: str | Path) -> Path:
        """Xuất Excel 3 sheet: ChamCong, SuKien, ThongTin."""
        import pandas as pd

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        xlsx_path = out_dir / f"cham_cong_{self.session_name}.xlsx"
        info = [{
            "Phiên": self.session_name, "Ngày": self.session_date,
            "Bắt đầu làm": self.work_start.strftime("%H:%M"),
            "Trễ sau": self.late_after.strftime("%H:%M"),
            "Tan làm": self.leave_at.strftime("%H:%M"),
            "Về đúng giờ từ": self.leave_grace.strftime("%H:%M"),
            "Số nhân viên": len(self.employees),
            **self.counts(), "Người lạ": self.unknown_count(),
        }]
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            pd.DataFrame(self.summary(), columns=self.SUMMARY_FIELDS).to_excel(
                writer, sheet_name="ChamCong", index=False)
            ev_df = pd.DataFrame([asdict(e) for e in self.events], columns=self.EVENT_FIELDS)
            ev_df.to_excel(writer, sheet_name="SuKien", index=False)
            pd.DataFrame(info).to_excel(writer, sheet_name="ThongTin", index=False)
        return xlsx_path


# ---------------------------------------------------------------------------
# Nhận diện trên một khung hình
# ---------------------------------------------------------------------------
@dataclass
class FaceMatch:
    face: FaceResult
    match: MatchResult


@dataclass
class FrameRecognition:
    faces: List[FaceMatch] = field(default_factory=list)
    best: Optional[MatchResult] = None
    sharpness: float = 0.0
    brightness: float = 0.0
    quality_flags: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    roi: Optional[Tuple[int, int, int, int]] = None   # khung hướng dẫn (pixel) nếu đang bật ROI
    in_frame: bool = False                            # có khuôn mặt trong khung (đã lọc theo ROI)

    @property
    def quality_ok(self) -> bool:
        return len(self.quality_flags) == 0

    @property
    def has_face(self) -> bool:
        """True nếu có ít nhất một khuôn mặt trong khung (kể cả chưa có kết quả so khớp)."""
        return bool(self.in_frame or self.faces)


class AttendanceSystem:
    """Kết hợp FaceEngine + FaceDatabase + kiểm tra chất lượng khung hình."""

    def __init__(self, engine: FaceEngine, db: FaceDatabase, threshold: float = 0.40,
                 min_det_score: float = 0.50, min_face_px: float = 0.0,
                 blur_threshold: float = 0.0, dark_threshold: float = 0.0,
                 auto_brighten: bool = False, enhance_gamma: float = 2.2):
        self.engine = engine
        self.db = db
        self.threshold = float(threshold)
        self.min_det_score = float(min_det_score)
        self.min_face_px = float(min_face_px)
        self.blur_threshold = float(blur_threshold)
        self.dark_threshold = float(dark_threshold)
        self.auto_brighten = bool(auto_brighten)
        self.enhance_gamma = float(enhance_gamma)

    def assess_quality(self, image_bgr: np.ndarray, use_gates: bool = True):
        """Đo độ nét/độ sáng và áp dụng cổng chất lượng (blur/dark + tự làm sáng gamma).

        Trả về (ảnh_dùng_để_nhận_diện, sharpness, brightness, flags). Khi ảnh tối và
        `auto_brighten=True`, ảnh trả về đã được làm sáng bằng gamma và flags được cập nhật.
        """
        work = image_bgr
        sharp = C.sharpness(work)
        bright = C.image_brightness(work)
        flags: List[str] = []
        if use_gates:
            if self.blur_threshold > 0 and sharp < self.blur_threshold:
                flags.append("blur")
            if self.dark_threshold > 0 and bright < self.dark_threshold:
                flags.append("dark")
                if self.auto_brighten:
                    # Phương pháp được chọn trên validation: hiệu chỉnh gamma 2,2
                    work = C.gamma_brighten(work, self.enhance_gamma)
                    sharp = C.sharpness(work)
                    bright = C.image_brightness(work)
                    # sau khi làm sáng, ảnh có thể đủ chất lượng để tiếp tục nhận diện
                    if self.blur_threshold > 0 and sharp < self.blur_threshold:
                        if "blur" not in flags:
                            flags.append("blur")
                    else:
                        flags = [f for f in flags if f != "blur"]
                    flags = [f for f in flags if f != "dark"]
        return work, sharp, bright, flags

    def match_embedding(self, embedding: np.ndarray,
                        threshold: Optional[float] = None) -> MatchResult:
        """So khớp một embedding với cơ sở dữ liệu (ngưỡng mặc định = self.threshold)."""
        thr = self.threshold if threshold is None else float(threshold)
        return self.db.match(embedding, thr)

    def recognize(self, image_bgr: np.ndarray, threshold: Optional[float] = None,
                  use_gates: bool = True) -> FrameRecognition:
        """Nhận diện khuôn mặt lớn nhất trong ảnh kèm cờ chất lượng (blur/dark/too_far)."""
        import time as _time

        t0 = _time.perf_counter()
        thr = self.threshold if threshold is None else float(threshold)
        work, sharp, bright, flags = self.assess_quality(image_bgr, use_gates=use_gates)
        faces = self.engine.analyze(work)
        results: List[FaceMatch] = []
        if faces:
            largest = faces[0]
            if use_gates and self.min_face_px > 0 and largest.face_px < self.min_face_px:
                flags.append("too_far")
            for f in faces:
                if f.det_score < self.min_det_score:
                    continue
                m = self.match_embedding(f.embedding, thr)
                results.append(FaceMatch(face=f, match=m))
        accepted = [fm for fm in results if fm.match.accepted]
        best = max(accepted, key=lambda fm: fm.match.similarity).match if accepted else None
        if best is None and results:
            # giữ thông tin ứng viên tốt nhất để hiển thị "người lạ"
            best = max(results, key=lambda fm: fm.match.similarity).match
        elapsed = (_time.perf_counter() - t0) * 1000.0
        return FrameRecognition(faces=results, best=best, sharpness=sharp,
                                brightness=bright, quality_flags=flags, latency_ms=elapsed,
                                in_frame=bool(results))
