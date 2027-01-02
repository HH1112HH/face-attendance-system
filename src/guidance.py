"""Sinh câu hướng dẫn hiển thị cho người dùng theo trạng thái khung hình chấm công.

Thứ tự ưu tiên (từ trên xuống):
  1. Không có khuôn mặt trong khung   -> mời đưa khuôn mặt vào khung để chấm công.
  2. Đã chấm công (chế độ tự động)    -> báo đã chấm công lúc mấy giờ (không ghi lặp).
  3. Khuôn mặt kém chất lượng          -> nhắc gần hơn / đủ sáng / giữ yên.
  4. Nhận diện được, đủ phiếu          -> "Đã nhận diện: ... — giữ yên trong khung".
  5. Chưa đủ phiếu bình chọn           -> "Đang nhận diện — giữ yên khuôn mặt trong khung".
  6. Không khớp ai trong DB            -> "Khuôn mặt chưa được đăng ký (người lạ)".

Module thuần logic (không phụ thuộc cv2/Tk) để dùng chung cho overlay OpenCV
(`src/overlay.py`) và giao diện Tkinter (`scripts/attendance_gui.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Mã trạng thái hướng dẫn
GUIDE_NO_FACE = "no_face"
GUIDE_QUALITY = "quality"
GUIDE_RECOGNIZING = "recognizing"
GUIDE_UNKNOWN = "unknown"
GUIDE_RECOGNIZED = "recognized"
GUIDE_CHECKED_IN = "checked_in"

# Mức độ hiển thị
LEVEL_INFO = "info"
LEVEL_WARN = "warn"
LEVEL_OK = "ok"

MSG_NO_FACE = "Vui lòng đưa khuôn mặt vào khung để chấm công"
MSG_RECOGNIZING = "Đang nhận diện — giữ yên khuôn mặt trong khung"
MSG_UNKNOWN = "Khuôn mặt chưa được đăng ký (người lạ)"

# Gợi ý theo cờ chất lượng, xếp theo thứ tự ưu tiên
QUALITY_HINTS = (
    ("too_far", "Đưa khuôn mặt gần camera hơn"),
    ("dark", "Thiếu sáng — hãy đứng nơi sáng hơn"),
    ("blur", "Giữ yên, ảnh bị mờ — tránh rung camera"),
)


@dataclass(frozen=True)
class Guidance:
    code: str
    text: str
    level: str = LEVEL_INFO


def frame_guidance(fr, session=None, auto: bool = False, threshold: float = 0.0) -> Guidance:
    """Trả câu hướng dẫn cho khung hình `fr` (FrameRecognition hoặc None).

    - `session`: AttendanceSession để biết người đã chấm công chưa (chế độ tự động).
    - `auto`: đang bật chế độ tự động hay không.
    - `threshold`: ngưỡng cosine để phân biệt "đang chờ đủ phiếu" và "người lạ".
    """
    if fr is None or not fr.has_face:
        return Guidance(GUIDE_NO_FACE, MSG_NO_FACE, LEVEL_INFO)

    best = getattr(fr, "best", None)
    flags = list(getattr(fr, "quality_flags", []) or [])
    accepted = bool(best is not None and best.accepted and best.person_id)

    # Đã chấm công (chế độ tự động): báo mốc giờ vào, kể cả khi ảnh hơi kém chất lượng
    if accepted and auto and session is not None:
        ev = getattr(session, "first_checkin", {}).get(best.person_id)
        if ev is not None:
            hhmm = str(ev.timestamp).split(" ")[-1][:5]
            return Guidance(GUIDE_CHECKED_IN, f"Đã chấm công lúc {hhmm}", LEVEL_OK)

    # Khuôn mặt kém chất lượng -> nhắc chỉnh (chưa nên ghi nhận)
    if flags:
        for flag, text in QUALITY_HINTS:
            if flag in flags:
                return Guidance(GUIDE_QUALITY, text, LEVEL_WARN)
        return Guidance(GUIDE_QUALITY, "Chất lượng ảnh chưa đạt (" + ", ".join(flags) + ")", LEVEL_WARN)

    if accepted:
        return Guidance(GUIDE_RECOGNIZED, f"Đã nhận diện: {best.name} — giữ yên trong khung", LEVEL_OK)

    if best is not None and float(best.similarity) >= float(threshold):
        # Khớp người trong DB ở khung hiện tại nhưng chưa đủ phiếu bình chọn đa khung
        return Guidance(GUIDE_RECOGNIZING, MSG_RECOGNIZING, LEVEL_INFO)

    if best is not None:
        return Guidance(GUIDE_UNKNOWN, MSG_UNKNOWN, LEVEL_WARN)

    # Có khuôn mặt trong khung nhưng chưa có kết quả so khớp (vd. track mới chưa embed)
    return Guidance(GUIDE_RECOGNIZING, MSG_RECOGNIZING, LEVEL_INFO)


def guidance_for(fr, session=None, auto: bool = False, threshold: float = 0.0) -> str:
    """Tiện ích: chỉ trả chuỗi câu hướng dẫn."""
    return frame_guidance(fr, session=session, auto=auto, threshold=threshold).text
