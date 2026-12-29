"""Nghiệp vụ chấm công: phiên chấm công, trạng thái, bình chọn đa khung hình, xuất báo cáo."""
from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import conditions as C
from .database import FaceDatabase, MatchResult
from .face_engine import FaceEngine, FaceResult

STATUS_PRESENT = "CÓ MẶT"
STATUS_LATE = "ĐI TRỄ"
STATUS_ABSENT = "VẮNG"
STATUS_UNKNOWN = "NGƯỜI LẠ"
STATUS_DUPLICATE = "ĐÃ ĐIỂM DANH"


def parse_hhmm(text: str) -> dtime:
    hh, mm = text.strip().split(":")[:2]
    return dtime(int(hh), int(mm))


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


class AttendanceSession:
    """Một buổi chấm công: ghi nhận event, tính có mặt/trễ/vắng, xuất CSV/Excel."""

    def __init__(self, session_date: str, employees: Sequence[dict],
                 work_start: str = "07:00", late_after: str = "07:15",
                 cooldown_seconds: int = 30, session_name: str = "phien"):
        self.session_date = session_date
        self.session_name = session_name
        self.work_start = parse_hhmm(work_start)
        self.late_after = parse_hhmm(late_after)
        self.cooldown_seconds = int(cooldown_seconds)
        self.employees: List[dict] = [
            {"person_id": e["person_id"], "name": e.get("name", e["person_id"])}
            for e in employees
        ]
        self.events: List[CheckInEvent] = []
        self.first_checkin: Dict[str, CheckInEvent] = {}
        self._last_seen: Dict[str, datetime] = {}

    # -- ghi nhận ---------------------------------------------------------
    def record(self, match: Optional[MatchResult], when: Optional[datetime] = None,
               source: str = "image", note: str = "") -> Optional[CheckInEvent]:
        """Ghi nhận kết quả nhận diện một lượt.

        Trả về CheckInEvent vừa tạo (kể cả sự kiện bị bỏ qua do cooldown thì trả None).
        """
        when = when or datetime.now()
        if match is None or not match.accepted or not match.person_id:
            sim = float(match.similarity) if match is not None else 0.0
            ev = CheckInEvent(when.strftime("%Y-%m-%d %H:%M:%S"), None, None, sim,
                              STATUS_UNKNOWN, source, note)
            self.events.append(ev)
            return ev
        pid = match.person_id
        # cooldown: không ghi trùng liên tiếp trong khoảng thời gian ngắn
        last = self._last_seen.get(pid)
        if last is not None and (when - last).total_seconds() < self.cooldown_seconds:
            return None
        self._last_seen[pid] = when
        if pid in self.first_checkin:
            ev = CheckInEvent(when.strftime("%Y-%m-%d %H:%M:%S"), pid, match.name,
                              float(match.similarity), STATUS_DUPLICATE, source, note)
            self.events.append(ev)
            return ev
        status = STATUS_LATE if when.time() > self.late_after else STATUS_PRESENT
        ev = CheckInEvent(when.strftime("%Y-%m-%d %H:%M:%S"), pid, match.name,
                          float(match.similarity), status, source, note)
        self.events.append(ev)
        self.first_checkin[pid] = ev
        return ev

    def record_unknown(self, similarity: float = 0.0, when: Optional[datetime] = None,
                       source: str = "image", note: str = "") -> CheckInEvent:
        """Ghi nhận một khuôn mặt không khớp ai (người lạ)."""
        when = when or datetime.now()
        ev = CheckInEvent(when.strftime("%Y-%m-%d %H:%M:%S"), None, None, float(similarity),
                          STATUS_UNKNOWN, source, note)
        self.events.append(ev)
        return ev

    # -- tổng hợp ---------------------------------------------------------
    def summary(self) -> List[dict]:
        rows = []
        for e in self.employees:
            ev = self.first_checkin.get(e["person_id"])
            rows.append({
                "Mã": e["person_id"], "Họ và tên": e["name"],
                "Giờ vào": ev.timestamp.split(" ")[1] if ev else "",
                "Trạng thái": ev.status if ev else STATUS_ABSENT,
                "Similarity": round(ev.similarity, 4) if ev else "",
            })
        return rows

    def counts(self) -> Dict[str, int]:
        c = Counter(r["Trạng thái"] for r in self.summary())
        return {s: int(c.get(s, 0)) for s in (STATUS_PRESENT, STATUS_LATE, STATUS_ABSENT)}

    def unknown_count(self) -> int:
        return sum(1 for ev in self.events if ev.status == STATUS_UNKNOWN)

    # -- xuất báo cáo -----------------------------------------------------
    def export_csv(self, out_dir: str | Path) -> tuple[Path, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / f"cham_cong_{self.session_name}.csv"
        events_path = out_dir / f"su_kien_{self.session_name}.csv"
        with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["Mã", "Họ và tên", "Giờ vào", "Trạng thái", "Similarity"])
            w.writeheader()
            w.writerows(self.summary())
        with open(events_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["timestamp", "employee_id", "name", "similarity",
                                              "status", "source", "note"])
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
            "Số nhân viên": len(self.employees),
            **self.counts(), "Người lạ": self.unknown_count(),
        }]
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            pd.DataFrame(self.summary()).to_excel(writer, sheet_name="ChamCong", index=False)
            ev_df = pd.DataFrame([asdict(e) for e in self.events])
            if ev_df.empty:
                ev_df = pd.DataFrame(columns=["timestamp", "employee_id", "name", "similarity",
                                              "status", "source", "note"])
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

    @property
    def quality_ok(self) -> bool:
        return len(self.quality_flags) == 0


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
                                brightness=bright, quality_flags=flags, latency_ms=elapsed)
