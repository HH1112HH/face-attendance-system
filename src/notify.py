"""Âm thanh phản hồi (chuông hệ thống Windows) cho các sự kiện tích cực.

Quy tắc:
  - KÊU "ting": CÓ MẶT (vào đúng giờ), VỀ ĐÚNG GIỜ, đăng ký khuôn mặt thành công.
  - IM LẶNG: ĐI TRỄ, VỀ SỚM, NGƯỜI LẠ, hết cooldown / ảnh kém chất lượng (không có sự kiện mới).
Dùng `winsound.MessageBeep(MB_ICONASTERISK)` — không chặn, không cần file âm thanh; máy không phải
Windows hoặc lỗi âm thanh thì bỏ qua an toàn.
"""
from __future__ import annotations

from typing import Optional

# Chỉ các trạng thái "đúng giờ" mới kêu ting (đi trễ / về sớm / người lạ thì im lặng)
CHIME_STATUSES = frozenset({"CÓ MẶT", "VỀ ĐÚNG GIỜ"})


def should_chime(status: Optional[str]) -> bool:
    """True nếu trạng thái sự kiện cần kêu 'ting' (CÓ MẶT hoặc VỀ ĐÚNG GIỜ)."""
    return bool(status) and str(status) in CHIME_STATUSES


def chime_enabled(cfg: Optional[dict] = None) -> bool:
    """Đọc cờ `notify.chime_enabled` trong config (mặc định bật)."""
    section = (cfg or {}).get("notify", {}) or {}
    return bool(section.get("chime_enabled", True))


def play_chime() -> bool:
    """Kêu một tiếng 'ting' bằng chuông hệ thống Windows (MB_ICONASTERISK).

    Trả True nếu đã gọi được chuông; False nếu môi trường không hỗ trợ (bỏ qua an toàn).
    """
    try:
        import winsound  # chỉ có trên Windows
        winsound.MessageBeep(winsound.MB_ICONASTERISK)
        return True
    except Exception:
        return False


def outcome_status(session, n_events_before: int) -> Optional[str]:
    """Trạng thái của sự kiện mới nhất được ghi thêm vào `session.events` kể từ `n_events_before`.

    - Không có sự kiện mới (cooldown, ảnh kém chất lượng, không có mặt...) -> None.
    - Có sự kiện mới -> trả `status` của sự kiện cuối cùng (vd 'CÓ MẶT', 'VỀ SỚM', 'NGƯỜI LẠ').
    """
    try:
        new_events = list(session.events)[int(n_events_before):]
    except Exception:
        return None
    if not new_events:
        return None
    return new_events[-1].status
