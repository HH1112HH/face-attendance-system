"""Khung hướng dẫn (ROI) để người dùng đưa khuôn mặt vào chấm công.

- Khung là một hình chữ nhật cố định (giữa khung hình camera) được vẽ lên video.
- Hệ thống chỉ phát hiện / nhận diện khuôn mặt NẰM TRONG khung: vùng ảnh được cắt
  theo khung (kèm viền nới nhỏ để bộ phát hiện đủ ngữ cảnh) rồi mới chạy SCRFD;
  khuôn mặt ngoài khung (người đi qua, người đang xếp hàng phía sau) bị bỏ qua
  hoàn toàn — không tạo track, không trích embedding, không so khớp DB.

Module thuần Python (không phụ thuộc cv2) để test dễ.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

Rect = Tuple[int, int, int, int]  # (x1, y1, x2, y2) theo pixel của khung hình

# Tham số mặc định của khung hướng dẫn (phải khớp configs/default.yaml -> mục roi)
DEFAULT_ROI = {
    "enabled": True,
    "width_ratio": 0.42,     # bề rộng khung / bề rộng khung hình
    "height_ratio": 0.68,    # chiều cao khung / chiều cao khung hình
    "center_x": 0.5,         # tâm khung theo trục ngang (tỉ lệ bề rộng)
    "center_y": 0.45,        # tâm khung theo trục dọc (tỉ lệ chiều cao; hơi cao cho ngang tầm mặt)
    "min_inside": 0.85,      # tỉ lệ diện tích khuôn mặt nằm trong khung tối thiểu
    "pad_ratio": 0.12,       # nới vùng cắt quanh khung (tỉ lệ kích thước khung) cho đủ ngữ cảnh
}


def roi_params(cfg: Optional[Mapping] = None) -> dict:
    """Gộp tham số ROI: mặc định < khối `roi` trong cấu hình (khóa không có thì bỏ qua)."""
    out = dict(DEFAULT_ROI)
    for k in DEFAULT_ROI:
        v = (cfg or {}).get(k)
        if v is not None:
            out[k] = v
    return out


def compute_roi(frame_shape: Sequence[int], cfg: Optional[Mapping] = None) -> Rect:
    """Tính khung hướng dẫn (pixel) từ kích thước khung hình và tham số cấu hình."""
    p = roi_params(cfg)
    h, w = int(frame_shape[0]), int(frame_shape[1])
    rw = max(1.0, min(float(w), w * float(p["width_ratio"])))
    rh = max(1.0, min(float(h), h * float(p["height_ratio"])))
    cx = float(p["center_x"]) * w
    cy = float(p["center_y"]) * h
    x1 = int(round(cx - rw / 2.0))
    y1 = int(round(cy - rh / 2.0))
    x2 = int(round(cx + rw / 2.0))
    y2 = int(round(cy + rh / 2.0))
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return (x1, y1, x2, y2)


def expand_rect(rect: Sequence[float], pad_ratio: float, frame_shape: Sequence[int]) -> Rect:
    """Nới rộng `rect` thêm `pad_ratio` mỗi cạnh (tỉ lệ kích thước rect), cắt trong khung hình."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    x1, y1, x2, y2 = [int(round(float(v))) for v in rect[:4]]
    pr = max(0.0, float(pad_ratio))
    px = int(round((x2 - x1) * pr))
    py = int(round((y2 - y1) * pr))
    return (max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py))


def roi_inside_ratio(bbox: Sequence[float], roi: Sequence[float]) -> float:
    """Tỉ lệ diện tích khuôn mặt (`bbox`) nằm trong khung `roi` (0..1)."""
    bx1, by1, bx2, by2 = [float(v) for v in bbox[:4]]
    rx1, ry1, rx2, ry2 = [float(v) for v in roi[:4]]
    iw = max(0.0, min(bx2, rx2) - max(bx1, rx1))
    ih = max(0.0, min(by2, ry2) - max(by1, ry1))
    area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area <= 0.0:
        return 0.0
    return float(iw * ih / area)


def face_in_roi(bbox: Sequence[float], roi: Sequence[float], min_inside: float = 0.85) -> bool:
    """True nếu khuôn mặt `bbox` nằm trong khung `roi`.

    Điều kiện: tâm khuôn mặt nằm trong khung VÀ phần diện tích khuôn mặt nằm trong
    khung đạt tối thiểu `min_inside` (mặc định 0,85 — mặt áp sát viền khung vẫn tính).
    """
    bx1, by1, bx2, by2 = [float(v) for v in bbox[:4]]
    rx1, ry1, rx2, ry2 = [float(v) for v in roi[:4]]
    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
        return False
    need = max(0.0, min(1.0, float(min_inside)))
    return roi_inside_ratio(bbox, roi) >= need
