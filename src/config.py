"""Đọc/ghi cấu hình và các đường dẫn chuẩn của dự án."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict

import yaml


def _project_root() -> Path:
    """Thư mục gốc dữ liệu.

    - Chạy từ mã nguồn: thư mục `he_thong_cham_cong/`.
    - Chạy từ ứng dụng đã đóng gói (PyInstaller, `sys.frozen`): thư mục chứa file .exe
      (configs/, models/, data/, outputs/ nằm cạnh .exe).
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


# Thư mục gốc dữ liệu (`he_thong_cham_cong/` khi chạy mã nguồn; thư mục chứa .exe khi đóng gói)
PROJECT_ROOT = _project_root()

DEFAULTS: Dict[str, Any] = {
    "model": {
        "name": "buffalo_l",
        "det_size": 640,
        "providers": ["CPUExecutionProvider"],
        "allowed_modules": ["detection", "recognition"],
    },
    "thresholds": {
        "cosine": 0.35,
        "min_det_score": 0.50,
        "blur_laplacian": 80.0,
        "min_face_px": 70,
    },
    "attendance": {
        "work_start": "09:00",
        "late_after": "09:15",
        "leave_at": "17:00",
        "leave_grace": "16:55",
        "early_leave_note": "Về sớm — nộp giấy xin ra cổng để về",
        "auto_window_start": "07:00",
        "auto_window_end": "09:00",
        "cooldown_seconds": 30,
        "vote_frames": 3,
    },
    "realtime": {
        "mirror": True,
    },
    "roi": {
        "enabled": True,
        "width_ratio": 0.42,
        "height_ratio": 0.68,
        "center_x": 0.5,
        "center_y": 0.45,
        "min_inside": 0.85,
        "pad_ratio": 0.12,
    },
    "notify": {
        "chime_enabled": True,
    },
    "enrollment": {
        "target_count": 5,
        "min_count": 3,
        "min_det_score": 0.60,
        "min_face_px": 120,
        "min_sharpness": 40.0,
        "min_brightness": 55.0,
        "outlier_cosine": 0.15,
        "duplicate_warn_cosine": 0.40,
    },
    "paths": {"models": "models", "data": "data", "outputs": "outputs"},
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Đọc file YAML (mặc định `configs/default.yaml`) và gộp với giá trị mặc định."""
    if path:
        cfg_path = Path(path)
    else:
        cfg_path = PROJECT_ROOT / "configs" / "default.yaml"
        if not cfg_path.exists() and getattr(sys, "frozen", False):
            # Bản đóng gói: dùng config đi kèm trong gói (_MEIPASS); người dùng vẫn có thể đặt
            # configs/default.yaml cạnh file .exe để ghi đè.
            bundled = Path(getattr(sys, "_MEIPASS", "")) / "configs" / "default.yaml"
            if bundled.exists():
                cfg_path = bundled
    data: Dict[str, Any] = {}
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    cfg = _deep_merge(DEFAULTS, data)
    cfg["_paths"] = {
        "root": PROJECT_ROOT,
        "models": (PROJECT_ROOT / cfg["paths"]["models"]).resolve(),
        "data": (PROJECT_ROOT / cfg["paths"]["data"]).resolve(),
        "outputs": (PROJECT_ROOT / cfg["paths"]["outputs"]).resolve(),
        "config_file": cfg_path.resolve(),
    }
    return cfg
