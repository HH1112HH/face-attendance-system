"""Vẽ overlay lên khung camera: khung nhận diện, trạng thái phiên, FPS, hướng dẫn.

Dùng chung cho cửa sổ OpenCV (`scripts/attendance_webcam.py`) và giao diện Tkinter
(`scripts/attendance_gui.py`).
"""
from __future__ import annotations

from typing import Optional

import cv2

from .attendance import AttendanceSession, FrameRecognition


def draw_overlay(frame, fr: FrameRecognition, session: AttendanceSession, threshold: float,
                 message: str = "", auto: bool = False, fixed_time: Optional[str] = None,
                 fps: Optional[float] = None):
    """Trả về bản sao `frame` kèm khung/tên khuôn mặt, thông tin phiên và FPS."""
    img = frame.copy()
    for fm in fr.faces:
        x1, y1, x2, y2 = [int(v) for v in fm.face.bbox]
        ok = fm.match.accepted
        color = (0, 200, 0) if ok else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = (f"{fm.match.name} {fm.match.similarity:.2f}" if ok
                 else f"Nguoi la {fm.match.similarity:.2f}")
        ty = max(20, y1 - 8)
        cv2.putText(img, label, (max(0, x1), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    h, w = img.shape[:2]
    c = session.counts()
    info = (f"Phien: {session.session_name} | nguong={threshold:.2f} | "
            f"Co mat {c['CÓ MẶT']} - Tre {c['ĐI TRỄ']} - Vang {c['VẮNG']} | "
            f"Auto: {'ON' if auto else 'OFF'}")
    cv2.putText(img, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if fps is not None and fps > 0:
        txt = f"{fps:.1f} FPS | {fr.latency_ms:.0f} ms"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(img, txt, (max(0, w - tw - 8), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 0), 1, cv2.LINE_AA)
    if fr.quality_flags:
        q = "Canh bao chat luong: " + ", ".join(fr.quality_flags)
        cv2.putText(img, q, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
    guide = "[SPACE] diem danh  [A] auto  [Q] thoat" + (f"  (gio co dinh {fixed_time})" if fixed_time else "")
    cv2.putText(img, guide, (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if message:
        cv2.putText(img, message, (8, h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return img
