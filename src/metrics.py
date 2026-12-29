"""Các hàm tính chỉ số đánh giá nhận diện và thống kê mô tả."""
from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence

import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson 95% cho tỷ lệ k/n (phù hợp n nhỏ)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def summarize(values: Sequence[float]) -> Dict[str, float]:
    """Thống kê mô tả: n, mean, std, min, median, p95, max."""
    arr = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))],
                     dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"),
                "median": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def roc_auc(genuine_scores: Sequence[float], impostor_scores: Sequence[float]) -> float | None:
    """AUC của bộ phân loại ngưỡng (genuine similarity vs impostor similarity)."""
    g = np.asarray(list(genuine_scores), dtype=np.float64)
    i = np.asarray(list(impostor_scores), dtype=np.float64)
    if g.size == 0 or i.size == 0:
        return None
    try:
        from sklearn.metrics import roc_auc_score
        y = np.concatenate([np.ones(g.size), np.zeros(i.size)])
        s = np.concatenate([g, i])
        return float(roc_auc_score(y, s))
    except Exception:
        # Công thức Mann-Whitney U (xử lý trường hợp bằng nhau)
        diff = g[:, None] - i[None, :]
        return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (g.size * i.size))


def confusion_from_outcomes(genuine_outcomes: Iterable[str],
                            impostor_outcomes: Iterable[str]) -> Dict[str, float]:
    """Tính chỉ số từ chuỗi kết quả.

    genuine_outcomes : 'CA' (chấp nhận đúng), 'FR' (từ chối sai), 'MI' (nhận nhầm người khác)
    impostor_outcomes: 'CR' (từ chối đúng), 'FA' (chấp nhận sai)
    """
    g = list(genuine_outcomes)
    i = list(impostor_outcomes)
    ca = sum(1 for x in g if x == "CA")
    fr = sum(1 for x in g if x == "FR")
    mi = sum(1 for x in g if x == "MI")
    cr = sum(1 for x in i if x == "CR")
    fa = sum(1 for x in i if x == "FA")
    ng, ni = len(g), len(i)
    out = {
        "n_genuine": ng, "n_impostor": ni,
        "CA": ca, "FR": fr, "MI": mi, "CR": cr, "FA": fa,
        "accuracy": (ca + cr) / (ng + ni) if (ng + ni) else float("nan"),
        "tpr": ca / ng if ng else float("nan"),
        "frr": (fr + mi) / ng if ng else float("nan"),
        "frr_only_reject": fr / ng if ng else float("nan"),
        "misidentification_rate": mi / ng if ng else float("nan"),
        "far": fa / ni if ni else float("nan"),
        "tnr": cr / ni if ni else float("nan"),
    }
    if ng and ni:
        out["balanced_accuracy"] = 0.5 * (out["tpr"] + out["tnr"])
    else:
        out["balanced_accuracy"] = float("nan")
    return out
