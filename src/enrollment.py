"""Logic đăng ký khuôn mặt: kiểm tra chất lượng ảnh, dựng template (loại outlier), cảnh báo trùng người.

Thuần Python/numpy (không phụ thuộc Tkinter/model) để test được, dùng chung cho:
  - `scripts/register_gui.py`  : giao diện đăng ký khuôn mặt (chụp webcam / nạp thư mục)
  - `scripts/register_faces.py`: đăng ký bằng dòng lệnh

Khuyến nghị dữ liệu: chỉ cần 3–5 ảnh đúng "điều kiện chấm công" (cùng camera, 0.5–0.8 m, đủ sáng,
chính diện). Không cần trộn ảnh tối/mờ/xa — lợi ích nhỏ nhưng dễ kéo lệch template.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import conditions as C
from .database import FaceDatabase
from .face_engine import l2_normalize

DEFAULT_ENROLLMENT: Dict[str, float] = {
    "target_count": 5,            # số ảnh nên chụp để đăng ký
    "min_count": 3,               # số ảnh tối thiểu sau khi loại outlier
    "min_det_score": 0.60,        # độ tin cậy phát hiện tối thiểu
    "min_face_px": 120.0,         # cạnh ngắn khuôn mặt tối thiểu (pixel)
    "min_sharpness": 40.0,        # phương sai Laplacian vùng trung tâm tối thiểu
    "min_brightness": 55.0,       # độ sáng trung bình tối thiểu
    "outlier_cosine": 0.15,       # loại ảnh nếu 1 - cosine(ảnh, mean) > ngưỡng này
    "duplicate_warn_cosine": 0.40,  # cảnh báo trùng nếu cosine(template, người trong DB) >= ngưỡng
}

REASON_LABELS: Dict[str, str] = {
    "no_face": "Không thấy khuôn mặt",
    "det_score": "Độ tin cậy phát hiện thấp",
    "face_px": "Khuôn mặt quá nhỏ / ở xa",
    "sharpness": "Ảnh bị mờ / rung",
    "brightness": "Ảnh quá tối",
}


def get_enrollment_cfg(cfg: Optional[dict] = None) -> dict:
    """Gộp khối `enrollment` trong config (đã load bằng load_config) với giá trị mặc định."""
    out = dict(DEFAULT_ENROLLMENT)
    raw = (cfg or {}).get("enrollment", {}) or {}
    for k in DEFAULT_ENROLLMENT:
        if raw.get(k) is not None:
            out[k] = raw[k]
    return out


# ---------------------------------------------------------------------------
# Kiểm tra chất lượng 1 khung hình đăng ký
# ---------------------------------------------------------------------------
@dataclass
class QualityReport:
    """Kết quả kiểm tra chất lượng 1 khung hình đăng ký."""
    ok: bool
    reasons: List[str] = field(default_factory=list)   # mã lý do (khoá của REASON_LABELS)
    checks: Dict[str, bool] = field(default_factory=dict)
    det_score: float = 0.0
    face_px: float = 0.0
    sharpness: float = 0.0
    brightness: float = 0.0

    @property
    def messages(self) -> List[str]:
        return [REASON_LABELS.get(r, r) for r in self.reasons]


def assess_enroll_frame(face, sharpness: float, brightness: float,
                        enroll_cfg: Optional[dict] = None) -> QualityReport:
    """Đánh giá 1 khung đã phát hiện khuôn mặt (`face` có det_score, face_px) có đạt chuẩn đăng ký không.

    `enroll_cfg`: dict cấu hình enrollment (có thể chỉ truyền vài khóa cần ghi đè).
    Trả về QualityReport: `ok`, `reasons` (mã), `messages` (tiếng Việt), `checks` (từng tiêu chí).
    """
    c = dict(DEFAULT_ENROLLMENT)
    c.update(enroll_cfg or {})
    checks: Dict[str, bool] = {"no_face": face is not None, "det_score": False,
                               "face_px": False, "sharpness": False, "brightness": False}
    rep = QualityReport(ok=False, checks=checks,
                        sharpness=float(sharpness), brightness=float(brightness))
    reasons: List[str] = []
    if face is None:
        reasons.append("no_face")
    else:
        rep.det_score = float(face.det_score)
        rep.face_px = float(face.face_px)
        checks["det_score"] = rep.det_score >= float(c["min_det_score"])
        checks["face_px"] = rep.face_px >= float(c["min_face_px"])
        if not checks["det_score"]:
            reasons.append("det_score")
        if not checks["face_px"]:
            reasons.append("face_px")
    checks["sharpness"] = rep.sharpness >= float(c["min_sharpness"])
    checks["brightness"] = rep.brightness >= float(c["min_brightness"])
    if not checks["sharpness"]:
        reasons.append("sharpness")
    if not checks["brightness"]:
        reasons.append("brightness")
    rep.reasons = reasons
    rep.ok = (face is not None) and len(reasons) == 0
    return rep


def assess_frame_bgr(frame_bgr: Optional[np.ndarray], face,
                     enroll_cfg: Optional[dict] = None) -> QualityReport:
    """Như `assess_enroll_frame` nhưng tự đo độ nét / độ sáng từ ảnh BGR."""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return assess_enroll_frame(None, 0.0, 0.0, enroll_cfg)
    return assess_enroll_frame(face, C.sharpness(frame_bgr), C.image_brightness(frame_bgr), enroll_cfg)


# ---------------------------------------------------------------------------
# Dựng template + loại outlier
# ---------------------------------------------------------------------------
@dataclass
class TemplatePick:
    """Kết quả dựng template từ nhiều embedding."""
    template: np.ndarray                 # embedding trung bình đã chuẩn hóa L2
    kept: List[int]                      # chỉ số các ảnh được dùng
    dropped: List[int]                   # chỉ số ảnh bị loại (outlier)
    pairwise_mean: float = 1.0           # cosine trung bình giữa các ảnh được giữ
    pairwise_min: float = 1.0            # cosine nhỏ nhất giữa các ảnh được giữ
    mean_cosine_kept: float = 1.0        # cosine trung bình của từng ảnh với template


def pick_template(embeddings: Sequence[np.ndarray], outlier_cosine: float = 0.15,
                  min_count: int = 3) -> TemplatePick:
    """Dựng template = trung bình các embedding (chuẩn hóa L2), tự loại tối đa 1 ảnh outlier.

    - Cần ít nhất `min_count` embedding, nếu không sẽ raise ValueError.
    - Khi có nhiều hơn `min_count` ảnh: tính template trung bình tạm, tìm ảnh có cosine với
      template tạm nhỏ nhất; nếu ``1 - cosine > outlier_cosine`` thì loại ảnh đó rồi tính lại
      (vẫn giữ tối thiểu `min_count` ảnh).
    """
    n = len(embeddings)
    min_count = max(1, int(min_count))
    if n < min_count:
        raise ValueError(f"Cần ít nhất {min_count} ảnh đạt chất lượng để tạo template (hiện có {n}).")
    E = np.stack([l2_normalize(e) for e in embeddings])
    kept = list(range(n))
    dropped: List[int] = []
    if n > min_count:
        mean_all = l2_normalize(E.mean(axis=0))
        sims = E @ mean_all
        worst = int(np.argmin(sims))
        if (1.0 - float(sims[worst])) > float(outlier_cosine):
            dropped = [worst]
            kept = [i for i in range(n) if i != worst]
    Ek = E[kept]
    template = l2_normalize(Ek.mean(axis=0))
    k = len(kept)
    if k >= 2:
        S = Ek @ Ek.T
        iu = np.triu_indices(k, 1)
        pair_mean = float(S[iu].mean())
        pair_min = float(S[iu].min())
    else:
        pair_mean = pair_min = 1.0
    return TemplatePick(template=template, kept=kept, dropped=dropped,
                        pairwise_mean=pair_mean, pairwise_min=pair_min,
                        mean_cosine_kept=float((Ek @ template).mean()))


# ---------------------------------------------------------------------------
# Cảnh báo trùng người trong DB
# ---------------------------------------------------------------------------
def warn_duplicates(template: np.ndarray, db: FaceDatabase, threshold: float = 0.40,
                    exclude_id: Optional[str] = None) -> List[dict]:
    """Tìm người trong DB có cosine với template mới >= threshold (sắp xếp giảm dần).

    Trả về danh sách dict {person_id, name, similarity}. `exclude_id`: bỏ qua chính mã đang
    đăng ký lại (thay thế người cũ).
    """
    if len(db) == 0:
        return []
    sims = db.similarities(template)
    out: List[dict] = []
    for i, pid in enumerate(db.person_ids):
        if exclude_id is not None and pid == exclude_id:
            continue
        s = float(sims[i])
        if s >= float(threshold):
            out.append({"person_id": pid, "name": db.names[i], "similarity": round(s, 4)})
    out.sort(key=lambda r: -r["similarity"])
    return out
