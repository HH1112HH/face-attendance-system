"""Tài nguyên tĩnh của giao diện (logo, biểu tượng ứng dụng).

Hoạt động ở cả hai chế độ:
  - Chạy từ mã nguồn: đọc trong `he_thong_cham_cong/assets/`.
  - Chạy từ bản đóng gói (.exe): ưu tiên `assets/` đặt cạnh file .exe (có thể thay logo mà
    không cần build lại), sau đó tới bản nhúng trong gói PyInstaller (`sys._MEIPASS`).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOGO_NAME = "logo_app.png"
ICON_NAME = "logo_app.ico"


def _asset_candidates(name: str) -> List[Path]:
    if getattr(sys, "frozen", False):
        out = [Path(sys.executable).resolve().parent / "assets" / name]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            out.append(Path(meipass) / "assets" / name)
        return out
    return [PROJECT_ROOT / "assets" / name]


def asset_path(name: str) -> Path:
    """Đường dẫn tới file trong `assets/` (bản tìm thấy đầu tiên; nếu thiếu trả về vị trí mong đợi)."""
    candidates = _asset_candidates(name)
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def logo_path() -> Path:
    """Ảnh logo (PNG nền trong suốt, góc bo tròn) dùng trong giao diện."""
    return asset_path(LOGO_NAME)


def icon_path() -> Path:
    """Biểu tượng đa kích thước (.ico) dùng khi đóng gói .exe."""
    return asset_path(ICON_NAME)


def load_logo_rgba(size: int):
    """Đọc logo thành ảnh PIL RGBA `size` x `size`; trả về None nếu thiếu file hoặc lỗi ảnh."""
    try:
        from PIL import Image
        with Image.open(logo_path()) as im:
            return im.convert("RGBA").resize((int(size), int(size)), Image.LANCZOS)
    except Exception:
        return None


def set_window_icon(root, size: int = 256):
    """Đặt logo làm biểu tượng cửa sổ / taskbar cho cửa sổ Tkinter.

    Trả về đối tượng PhotoImage để giao diện giữ tham chiếu (Tk sẽ xoá ảnh nếu bị thu gom);
    trả về None nếu thiếu ảnh hoặc không đặt được (không làm hỏng giao diện).
    """
    try:
        from PIL import ImageTk
        img = load_logo_rgba(size)
        if img is None:
            return None
        photo = ImageTk.PhotoImage(img)
        root.iconphoto(True, photo)
        return photo
    except Exception:
        return None
