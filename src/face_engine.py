"""Bọc (wrapper) InsightFace FaceAnalysis: SCRFD phát hiện + ArcFace trích đặc trưng."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """Chuẩn hóa vector về độ dài 1 (an toàn với vector 0)."""
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / (n + 1e-12)


@dataclass
class FaceResult:
    """Kết quả phát hiện + nhận diện một khuôn mặt."""
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2
    det_score: float                          # độ tin cậy phát hiện của SCRFD
    embedding: np.ndarray                     # vector 512 chiều đã chuẩn hóa L2

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def face_px(self) -> float:
        """Kích thước cạnh ngắn của khung khuôn mặt (pixel)."""
        return min(self.width, self.height)


class FaceEngine:
    """Phát hiện khuôn mặt bằng SCRFD và trích đặc trưng bằng ArcFace."""

    def __init__(self, model_name: str = "buffalo_l",
                 root: str | Path = "models",
                 det_size: int | Sequence[int] = 640,
                 providers: Sequence[str] = ("CPUExecutionProvider",),
                 allowed_modules: Sequence[str] = ("detection", "recognition")):
        from insightface.app import FaceAnalysis  # import muộn để lỗi hiện rõ khi thiếu gói

        if isinstance(det_size, int):
            det_size = (det_size, det_size)
        self.model_name = model_name
        self.det_size = tuple(int(x) for x in det_size)
        self.root = str(root)
        self.providers = list(providers)
        self.app = FaceAnalysis(name=model_name, root=self.root,
                                providers=self.providers,
                                allowed_modules=list(allowed_modules))
        self.app.prepare(ctx_id=-1, det_size=self.det_size)
        self.embedding_dim = 512

    def analyze(self, image_bgr: np.ndarray) -> List[FaceResult]:
        """Trả về danh sách khuôn mặt (sắp xếp theo diện tích giảm dần)."""
        if image_bgr is None or image_bgr.size == 0:
            return []
        faces = self.app.get(image_bgr) or []
        results: List[FaceResult] = []
        for f in faces:
            emb = getattr(f, "normed_embedding", None)
            if emb is None:
                emb = f.embedding
            emb = l2_normalize(emb)
            bbox = tuple(float(x) for x in f.bbox)
            results.append(FaceResult(bbox=bbox,  # type: ignore[arg-type]
                                      det_score=float(f.det_score),
                                      embedding=emb))
        results.sort(key=lambda r: r.area, reverse=True)
        return results

    def analyze_timed(self, image_bgr: np.ndarray) -> Tuple[List[FaceResult], float]:
        """Như `analyze` nhưng trả thêm thời gian xử lý (ms)."""
        t0 = time.perf_counter()
        faces = self.analyze(image_bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return faces, elapsed_ms

    def largest_face(self, image_bgr: np.ndarray) -> FaceResult | None:
        faces = self.analyze(image_bgr)
        return faces[0] if faces else None
