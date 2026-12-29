"""Mô phỏng các điều kiện chụp ảnh và tiền xử lý ảnh cho thí nghiệm LFW.

5 điều kiện (đã hiệu chỉnh bằng thí nghiệm thăm dò trên LFW):
  - chuan        : ảnh LFW gốc (đủ sáng, chính diện, gần)
  - thieu_sang   : giảm độ sáng ×0.18 + nhiễu Gaussian σ=5 (mô phỏng thiếu sáng)
  - goc_nghieng  : quay mặt ngang (yaw phối cảnh 0.45) + nghiêng đầu ±35°
  - khoang_cach  : thu nhỏ khuôn mặt trên khung 640×640, frac=0.07 (đứng xa)
  - mo           : làm mờ Gaussian σ=4.0 (mô phỏng rung tay / mất nét)

Ngoài ra cung cấp:
  - clahe()             : tăng cường tương phản cục bộ (giải pháp cho thiếu sáng)
  - gamma_brighten()    : hiệu chỉnh gamma làm sáng ảnh
  - auto_brighten()     : tự động kéo độ sáng trung bình về ngưỡng mục tiêu
  - sharpness()         : phương sai Laplacian vùng trung tâm (đo độ nét / lọc ảnh mờ)
  - brightness()        : độ sáng trung bình của ảnh
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

CANVAS = 640
CONDITIONS = ["chuan", "thieu_sang", "goc_nghieng", "khoang_cach", "mo"]
CONDITION_LABELS = {
    "chuan": "Đủ sáng (chuẩn)",
    "thieu_sang": "Thiếu sáng",
    "goc_nghieng": "Nghiêng / quay đầu",
    "khoang_cach": "Khoảng cách xa",
    "mo": "Ảnh mờ",
}

# Tham số mô phỏng (đã hiệu chỉnh bằng thí nghiệm thăm dò trên LFW)
DARK_FACTOR = 0.18          # hệ số nhân độ sáng
DARK_NOISE_SIGMA = 5.0      # độ lệch chuẩn nhiễu Gaussian (mức xám)
TILT_ANGLE = 35.0           # độ nghiêng đầu (độ)
YAW_STRENGTH = 0.45         # cường độ ép phối cảnh mô phỏng quay mặt ngang
FAR_FRAC = 0.07             # tỉ lệ cạnh ảnh LFW trên khung 640 (càng nhỏ = càng xa)
BLUR_SIGMA = 4.0            # độ lệch chuẩn Gaussian blur
BG_VALUE = 25               # màu nền khung mô phỏng


def darken(img: np.ndarray, factor: float = DARK_FACTOR,
           noise_sigma: float = DARK_NOISE_SIGMA,
           rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Giảm độ sáng + thêm nhiễu nhẹ để mô phỏng ảnh thiếu sáng."""
    out = img.astype(np.float32) * factor
    if noise_sigma > 0:
        gen = rng if rng is not None else np.random.default_rng(0)
        out = out + gen.normal(0.0, noise_sigma, out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Xoay ảnh quanh tâm một góc `angle` (độ), giữ nguyên kích thước."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def place_far(img: np.ndarray, frac: float = FAR_FRAC, canvas: int = CANVAS,
              bg: int = BG_VALUE) -> np.ndarray:
    """Đặt ảnh nhỏ vào giữa khung lớn (mô phỏng người đứng xa camera)."""
    h, w = img.shape[:2]
    target = max(8, int(round(canvas * frac)))
    scale = min(target / w, target / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((canvas, canvas, 3), bg, dtype=np.uint8)
    y0 = (canvas - nh) // 2
    x0 = (canvas - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def blur(img: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    """Làm mờ Gaussian."""
    if sigma <= 0:
        return img.copy()
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def apply_condition(img_bgr: np.ndarray, condition: str, frame_idx: int = 0,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Trả về ảnh đã áp dụng điều kiện `condition` cho ảnh LFW gốc 250×250.

    `frame_idx` dùng để đổi chiều nghiêng qua các khung hình (+25°, −25°, +25°…).
    """
    if condition == "chuan":
        return img_bgr.copy()
    if condition == "thieu_sang":
        return darken(img_bgr, rng=rng)
    if condition == "goc_nghieng":
        direction = 1 if frame_idx % 2 == 0 else -1
        angle = TILT_ANGLE if frame_idx % 2 == 0 else -TILT_ANGLE
        return rotate(yaw_perspective(img_bgr, YAW_STRENGTH, direction), angle)
    if condition == "khoang_cach":
        return place_far(img_bgr)
    if condition == "mo":
        return blur(img_bgr)
    raise ValueError(f"Điều kiện không hợp lệ: {condition}")


def clahe(img_bgr: np.ndarray, clip_limit: float = 2.0,
          tile_grid: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Tăng cường tương phản cục bộ CLAHE trên kênh sáng (LAB-L)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l2 = op.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)


def gamma_brighten(img_bgr: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """Hiệu chỉnh gamma: V_out = 255·(V_in/255)^(1/gamma).

    gamma > 1 làm sáng ảnh (thường dùng 2.0–2.5 khi thiếu sáng); gamma < 1 làm tối.
    """
    gamma = max(gamma, 1e-6)
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)],
                     dtype=np.uint8)
    return cv2.LUT(img_bgr, table)


def yaw_perspective(img_bgr: np.ndarray, strength: float = 0.22,
                    direction: int = 1) -> np.ndarray:
    """Mô phỏng quay mặt ngang (yaw) bằng phép biến đổi phối cảnh.

    Ép một cạnh ảnh vào trong tạo hiệu ứng mặt bị thu hẹp một phía như khi quay đầu.
    `direction` = +1 ép cạnh trái, = −1 ép cạnh phải (quay ngược lại).
    """
    h, w = img_bgr.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[strength * w, 0.06 * h], [w, 0], [w, h], [strength * w, 0.94 * h]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    if direction < 0:
        warped = cv2.flip(warped, 1)
    return warped


def auto_brighten(img_bgr: np.ndarray, target_mean: float = 110.0) -> np.ndarray:
    """Tự động tăng độ sáng tuyến tính để ảnh tối đạt độ sáng trung bình mục tiêu."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    mean = float(gray.mean())
    if mean >= target_mean or mean < 1.0:
        return img_bgr.copy()
    gain = min(6.0, target_mean / mean)
    return np.clip(img_bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def center_crop(img: np.ndarray, ratio: float = 0.6) -> np.ndarray:
    h, w = img.shape[:2]
    ch, cw = int(h * ratio), int(w * ratio)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]


def sharpness(img_bgr: np.ndarray, ratio: float = 0.6) -> float:
    """Phương sai Laplacian trên vùng trung tâm — càng nhỏ càng mờ."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    crop = center_crop(gray, ratio)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def image_brightness(img_bgr: np.ndarray) -> float:
    """Độ sáng trung bình (0–255) của ảnh (kênh xám)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return float(gray.mean())
