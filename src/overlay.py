"""Vẽ overlay lên khung camera: khung hướng dẫn, khung nhận diện, trạng thái phiên, FPS, hướng dẫn.

Dùng chung cho cửa sổ OpenCV (`scripts/attendance_webcam.py`) và giao diện Tkinter
(`scripts/attendance_gui.py`).
"""
from __future__ import annotations

import unicodedata
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .attendance import AttendanceSession, FrameRecognition
from .guidance import LEVEL_OK, LEVEL_WARN, frame_guidance

# Ký tự tiếng Việt / ký hiệu không có trong font Hershey của OpenCV -> thay bằng ASCII
_ASCII_MAP = {
    "đ": "d", "Đ": "D", "—": "-", "–": "-", "•": "-", "…": "...", "→": "->",
    "≤": "<=", "≥": ">=", "×": "x", "•": "-",
}

# Màu BGR cho khung hướng dẫn và câu gợi ý
ROI_COLOR_EMPTY = (0, 215, 255)      # vàng: chưa có ai trong khung
ROI_COLOR_PENDING = (0, 165, 255)    # cam: có mặt trong khung nhưng chưa nhận diện xong
ROI_COLOR_OK = (0, 200, 0)           # xanh lá: đã nhận diện được người trong khung
HINT_COLORS = {LEVEL_OK: (0, 220, 0), LEVEL_WARN: (0, 165, 255)}
HINT_COLOR_INFO = (0, 255, 255)      # vàng tươi


def to_ascii(text) -> str:
    """Chuyển chuỗi tiếng Việt có dấu sang ASCII không dấu để cv2.putText hiển thị đúng."""
    s = str(text)
    for k, v in _ASCII_MAP.items():
        s = s.replace(k, v)
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.encode("ascii", "ignore").decode("ascii")


def _draw_text_banner(img: np.ndarray, text: str, y: int, color: Tuple[int, int, int],
                      scale: float = 0.6, thickness: int = 2) -> None:
    """Vẽ dòng chữ căn giữa có nền tối để dễ đọc trên mọi nền video."""
    h, w = img.shape[:2]
    txt = to_ascii(text)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    if tw > w - 24 and tw > 0:
        scale = max(0.36, scale * (w - 24) / tw)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(8, (w - tw) // 2)
    y = int(max(th + 8, min(h - 4, int(y))))
    cv2.rectangle(img, (x - 6, y - th - 6), (x + tw + 6, y + 8), (18, 20, 26), -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_roi(img: np.ndarray, roi: Sequence[float], color: Tuple[int, int, int]) -> None:
    """Làm tối vùng ngoài khung + vẽ khung hướng dẫn (viền + 4 góc đậm + nhãn)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in roi[:4]]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))

    # Làm tối nhẹ vùng ngoài khung để người dùng thấy rõ vùng cần đưa mặt vào.
    # Dùng 4 dải chữ nhật + convertScaleAbs (không tạo mask/toàn ảnh float) — nhanh gấp ~25 lần.
    if y1 > 0:
        img[:y1, :] = cv2.convertScaleAbs(img[:y1, :], alpha=0.55)
    if y2 < h:
        img[y2:, :] = cv2.convertScaleAbs(img[y2:, :], alpha=0.55)
    if y2 > y1:
        if x1 > 0:
            img[y1:y2, :x1] = cv2.convertScaleAbs(img[y1:y2, :x1], alpha=0.55)
        if x2 < w:
            img[y1:y2, x2:] = cv2.convertScaleAbs(img[y1:y2, x2:], alpha=0.55)

    cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), color, 3)
    # 4 góc đậm nét để dễ nhận ra khung
    length = max(16, min(x2 - x1, y2 - y1) // 5)
    corners = ((x1, y1, 1, 1), (x2 - 1, y1, -1, 1),
               (x1, y2 - 1, 1, -1), (x2 - 1, y2 - 1, -1, -1))
    for px, py, sx, sy in corners:
        cv2.line(img, (px, py), (px + sx * length, py), color, 6, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + sy * length), color, 6, cv2.LINE_AA)

    # Nhãn vẽ gọn bên trong góc trên-trái của khung (không đè dòng trạng thái/cảnh báo phía trên)
    label = "KHUNG CHAM CONG"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    if (x2 - x1) >= tw + 24 and (y2 - y1) >= th + 28:
        lx, ly = x1 + 10, y1 + th + 14
        cv2.rectangle(img, (lx - 5, ly - th - 5), (lx + tw + 5, ly + 6), (18, 20, 26), -1)
        cv2.putText(img, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_overlay(frame, fr: FrameRecognition, session: AttendanceSession, threshold: float,
                 message: str = "", auto: bool = False, fixed_time: Optional[str] = None,
                 fps: Optional[float] = None):
    """Trả về bản sao `frame` kèm khung hướng dẫn, khung/tên khuôn mặt, thông tin phiên,
    FPS, câu hướng dẫn theo trạng thái và thông báo."""
    img = frame.copy()
    h, w = img.shape[:2]
    guide = frame_guidance(fr, session=session, auto=auto, threshold=threshold)

    # Khung hướng dẫn (ROI): màu theo trạng thái nhận diện của người trong khung
    roi = getattr(fr, "roi", None)
    if roi:
        accepted = bool(fr.best is not None and fr.best.accepted and fr.best.person_id)
        if accepted:
            roi_color = ROI_COLOR_OK
        elif fr.has_face:
            roi_color = ROI_COLOR_PENDING
        else:
            roi_color = ROI_COLOR_EMPTY
        _draw_roi(img, roi, roi_color)

    best_pid = fr.best.person_id if (fr.best is not None and fr.best.accepted) else None
    for fm in fr.faces:
        x1, y1, x2, y2 = [int(v) for v in fm.face.bbox]
        pid = fm.match.person_id
        sim = float(fm.match.similarity)
        if fm.match.accepted and pid and best_pid is not None and pid == best_pid:
            color = (0, 200, 0)                        # xanh: đã nhận diện (đủ phiếu bình chọn)
            label = f"{fm.match.name} {sim:.2f}"
        elif sim >= float(threshold):
            color = ROI_COLOR_PENDING                 # cam: khớp DB nhưng đang chờ đủ phiếu
            label = f"Dang nhan dien {sim:.2f}"
        else:
            color = (0, 0, 255)                        # đỏ: người lạ
            label = f"Nguoi la {sim:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        ty = max(20, y1 - 8)
        cv2.putText(img, to_ascii(label), (max(0, x1), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    c = session.counts()
    info = (f"Phien: {to_ascii(session.session_name)} | nguong={threshold:.2f} | "
            f"Co mat {c['CÓ MẶT']} - Tre {c['ĐI TRỄ']} - Vang {c['VẮNG']} - Ve som {c['VỀ SỚM']} | "
            f"Auto: {'ON' if auto else 'OFF'}")
    cv2.putText(img, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if fps is not None and fps > 0:
        # Dòng 2 bên phải để không đè dòng trạng thái dài bên trái
        txt = f"{fps:.1f} FPS | {fr.latency_ms:.0f} ms"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(img, txt, (max(0, w - tw - 8), 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 0), 1, cv2.LINE_AA)
    if fr.quality_flags and fr.has_face:
        q = "Canh bao chat luong: " + ", ".join(fr.quality_flags)
        cv2.putText(img, q, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    # Câu hướng dẫn theo trạng thái (luôn hiển thị, ưu tiên trên thông báo tạm thời)
    hint_color = HINT_COLORS.get(guide.level, HINT_COLOR_INFO)
    _draw_text_banner(img, guide.text, h - 66, hint_color, scale=0.62, thickness=2)

    guide_txt = "[SPACE] diem danh  [A] auto  [M] guong  [Q] thoat" + (f"  (gio co dinh {fixed_time})" if fixed_time else "")
    cv2.putText(img, guide_txt, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if message:
        msg = to_ascii(message)
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        scale = 0.55 if tw <= w - 16 else max(0.35, 0.55 * (w - 16) / max(1, tw))
        cv2.putText(img, msg, (8, h - 38), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 2)
    return img
