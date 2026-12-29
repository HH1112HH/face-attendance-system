"""Cơ sở dữ liệu khuôn mặt đã đăng ký (template embedding) và so khớp cosine."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

from .face_engine import l2_normalize


@dataclass
class MatchResult:
    """Kết quả so khớp một embedding với cơ sở dữ liệu."""
    person_id: Optional[str]      # None nếu bị từ chối (UNKNOWN)
    name: Optional[str]
    similarity: float             # cosine similarity cao nhất
    accepted: bool                # similarity >= threshold
    second_best: float = 0.0      # similarity của người xếp thứ hai
    candidate_id: Optional[str] = None   # người có similarity cao nhất (kể cả chưa đạt ngưỡng)

    @property
    def margin(self) -> float:
        return float(self.similarity - self.second_best)


class FaceDatabase:
    """Lưu template trung bình (đã chuẩn hóa L2) cho từng người."""

    def __init__(self) -> None:
        self.person_ids: List[str] = []
        self.names: List[str] = []
        self._templates: List[np.ndarray] = []
        self.sample_counts: List[int] = []

    # ------------------------------------------------------------------ #
    # Đăng ký / cập nhật
    # ------------------------------------------------------------------ #
    def add_person(self, person_id: str, name: str,
                   embeddings: Sequence[np.ndarray] | np.ndarray,
                   replace: bool = True) -> np.ndarray:
        """Thêm một người từ nhiều embedding; template = trung bình các embedding chuẩn hóa."""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            raise ValueError("Cần ít nhất một embedding để đăng ký")
        normed = np.stack([l2_normalize(e) for e in arr])
        template = l2_normalize(normed.mean(axis=0))
        if person_id in self.person_ids:
            if not replace:
                raise ValueError(f"Mã người {person_id} đã tồn tại")
            idx = self.person_ids.index(person_id)
            self.names[idx] = name
            self._templates[idx] = template
            self.sample_counts[idx] = int(arr.shape[0])
        else:
            self.person_ids.append(person_id)
            self.names.append(name)
            self._templates.append(template)
            self.sample_counts.append(int(arr.shape[0]))
        return template

    def remove_person(self, person_id: str) -> bool:
        if person_id not in self.person_ids:
            return False
        idx = self.person_ids.index(person_id)
        for lst in (self.person_ids, self.names, self._templates, self.sample_counts):
            lst.pop(idx)
        return True

    def clear(self) -> None:
        self.person_ids.clear()
        self.names.clear()
        self._templates.clear()
        self.sample_counts.clear()

    # ------------------------------------------------------------------ #
    # Thuộc tính
    # ------------------------------------------------------------------ #
    @property
    def templates(self) -> np.ndarray:
        if not self._templates:
            return np.zeros((0, 512), dtype=np.float32)
        return np.stack(self._templates)

    def __len__(self) -> int:
        return len(self.person_ids)

    def name_of(self, person_id: str) -> Optional[str]:
        if person_id in self.person_ids:
            return self.names[self.person_ids.index(person_id)]
        return None

    def info(self) -> List[dict]:
        return [{"person_id": pid, "name": n, "samples": c}
                for pid, n, c in zip(self.person_ids, self.names, self.sample_counts)]

    # ------------------------------------------------------------------ #
    # So khớp
    # ------------------------------------------------------------------ #
    def similarities(self, embedding: np.ndarray) -> np.ndarray:
        """Cosine similarity giữa một embedding và toàn bộ template."""
        db_t = self.templates
        if db_t.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        return db_t @ l2_normalize(embedding)

    def match(self, embedding: np.ndarray, threshold: float) -> MatchResult:
        """Tìm người giống nhất; từ chối (UNKNOWN) nếu similarity < threshold."""
        sims = self.similarities(embedding)
        if sims.size == 0:
            return MatchResult(None, None, 0.0, False, 0.0, None)
        order = np.argsort(sims)[::-1]
        best = int(order[0])
        second = float(sims[order[1]]) if len(order) > 1 else 0.0
        best_sim = float(sims[best])
        accepted = best_sim >= float(threshold)
        if accepted:
            return MatchResult(self.person_ids[best], self.names[best], best_sim,
                               True, second, self.person_ids[best])
        return MatchResult(None, None, best_sim, False, second, self.person_ids[best])

    # ------------------------------------------------------------------ #
    # Lưu / tải
    # ------------------------------------------------------------------ #
    def save(self, npz_path: str | Path, json_path: str | Path | None = None) -> None:
        npz_path = Path(npz_path)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz_path, templates=self.templates,
                 person_ids=np.array(self.person_ids, dtype=object),
                 names=np.array(self.names, dtype=object),
                 sample_counts=np.array(self.sample_counts, dtype=np.int32))
        if json_path is None:
            json_path = npz_path.with_suffix(".json")
        meta = {"person_ids": self.person_ids, "names": self.names,
                "sample_counts": self.sample_counts,
                "embedding_dim": int(self.templates.shape[1]) if len(self) else 512}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, npz_path: str | Path) -> "FaceDatabase":
        data = np.load(Path(npz_path), allow_pickle=True)
        db = cls()
        db.person_ids = [str(x) for x in data["person_ids"].tolist()]
        db.names = [str(x) for x in data["names"].tolist()]
        db.sample_counts = [int(x) for x in data["sample_counts"].tolist()]
        tpl = np.asarray(data["templates"], dtype=np.float32)
        db._templates = [tpl[i] for i in range(tpl.shape[0])]
        return db
