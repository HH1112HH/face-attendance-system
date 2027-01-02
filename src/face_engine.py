"""Bọc (wrapper) InsightFace FaceAnalysis: SCRFD phát hiện + ArcFace trích đặc trưng.

Ngoài `analyze()` (detect + embed gộp, dùng cho ảnh/thí nghiệm), engine còn tách riêng:
  - `detect()` : chỉ chạy SCRFD (nhanh) -> bbox + landmark + det_score
  - `embed()`  : chỉ chạy ArcFace cho một khuôn mặt đã phát hiện
  - `warmup()` : khởi động sẵn các ONNX session theo kích thước detect cần dùng
để luồng webcam realtime (src/realtime.py) tái sử dụng kết quả giữa các khung.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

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


@dataclass
class FaceDetection:
    """Kết quả phát hiện khuôn mặt (chưa trích embedding) từ SCRFD."""
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2 (toạ độ ảnh gốc)
    det_score: float                          # độ tin cậy phát hiện
    kps: Optional[np.ndarray] = None          # (5, 2) landmark, cần cho ArcFace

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
                 allowed_modules: Sequence[str] = ("detection", "recognition"),
                 intra_op_threads: Optional[int] = None,
                 sequential: bool = True,
                 allow_spinning: bool = False):
        from insightface.app import FaceAnalysis  # import muộn để lỗi hiện rõ khi thiếu gói

        if isinstance(det_size, int):
            det_size = (det_size, det_size)
        self.model_name = model_name
        self.det_size = tuple(int(x) for x in det_size)
        self.root = str(root)
        self.providers = list(providers)
        self.intra_op_threads = intra_op_threads

        kwargs = dict(providers=self.providers, allowed_modules=list(allowed_modules))
        if intra_op_threads is not None or sequential:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            if intra_op_threads is not None:
                opts.intra_op_num_threads = max(1, int(intra_op_threads))
            if sequential:
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if not allow_spinning:
                # Tắt spin-wait của thread pool ONNX Runtime: CPU giảm ~2-3 lần, detect/embed
                # trên CPU còn nhanh hơn (benchmark 6 luồng: detect320 27 ms thay vì 76 ms,
                # CPU 125 ms thay vì 395 ms) — quan trọng để video webcam không bị lag.
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            kwargs["sess_options"] = opts
        self.app = FaceAnalysis(name=model_name, root=self.root, **kwargs)
        self.app.prepare(ctx_id=-1, det_size=self.det_size)
        self.embedding_dim = 512
        self._rec = self.app.models.get("recognition")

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

    def detect(self, image_bgr: np.ndarray, det_size: Optional[int | Sequence[int]] = None,
               max_num: int = 0) -> List[FaceDetection]:
        """Chỉ chạy SCRFD (không trích embedding) — nhanh, dùng cho tracking realtime.

        `det_size` có thể là int hoặc (w, h); mặc định dùng `self.det_size`.
        Kết quả sắp xếp theo diện tích giảm dần.
        """
        if image_bgr is None or image_bgr.size == 0:
            return []
        if det_size is None:
            size = self.det_size
        elif isinstance(det_size, (int, np.integer)):
            size = (int(det_size), int(det_size))
        else:
            size = tuple(int(x) for x in det_size)
        boxes, kpss = self.app.det_model.detect(image_bgr, input_size=size, max_num=max_num)
        results: List[FaceDetection] = []
        if boxes is None:
            return results
        for i in range(int(boxes.shape[0])):
            bbox = tuple(float(x) for x in boxes[i, :4])
            kps = None if kpss is None else np.asarray(kpss[i], dtype=np.float32)
            results.append(FaceDetection(bbox=bbox,  # type: ignore[arg-type]
                                         det_score=float(boxes[i, 4]), kps=kps))
        results.sort(key=lambda r: r.area, reverse=True)
        return results

    def embed(self, image_bgr: np.ndarray, detection: FaceDetection) -> np.ndarray:
        """Chỉ chạy ArcFace cho một khuôn mặt đã phát hiện; trả embedding đã chuẩn hóa L2."""
        if self._rec is None:
            raise RuntimeError("Model nhận diện (recognition) chưa được nạp trong FaceEngine")
        from insightface.app.common import Face

        kps = None if detection.kps is None else np.asarray(detection.kps, dtype=np.float32)
        face = Face(bbox=np.asarray(detection.bbox, dtype=np.float32),
                    kps=kps, det_score=float(detection.det_score))
        self._rec.get(image_bgr, face)
        emb = face.embedding
        if emb is None:
            raise RuntimeError("ArcFace không trả về embedding cho khuôn mặt này")
        return l2_normalize(emb)

    def warmup(self, det_sizes: Optional[Sequence[int]] = None) -> None:
        """Khởi động sẵn session SCRFD cho từng kích thước và nhánh ArcFace.

        Lần detect đầu tiên ở một kích thước mới phải tạo ONNX session (~0,5-2 s);
        gọi warmup lúc khởi động để không bị khựng ở khung hình đầu tiên.
        """
        sizes = [int(s) for s in (det_sizes if det_sizes is not None else [self.det_size[0]])]
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        for s in sizes:
            self.detect(img, det_size=(s, s))
        if self._rec is not None:
            dummy = FaceDetection(
                bbox=(8.0, 8.0, 56.0, 56.0), det_score=1.0,
                kps=np.array([[20, 24], [44, 24], [32, 34], [22, 44], [42, 44]], dtype=np.float32))
            self.embed(img, dummy)

    def analyze_timed(self, image_bgr: np.ndarray) -> Tuple[List[FaceResult], float]:
        """Như `analyze` nhưng trả thêm thời gian xử lý (ms)."""
        t0 = time.perf_counter()
        faces = self.analyze(image_bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return faces, elapsed_ms

    def largest_face(self, image_bgr: np.ndarray) -> FaceResult | None:
        faces = self.analyze(image_bgr)
        return faces[0] if faces else None
