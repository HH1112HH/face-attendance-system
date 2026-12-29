"""Đánh giá một khuôn mặt mới (vd ME01) sau khi đã đăng ký vào DB LFW.

Script làm 4 việc:
  1. Genuine: ảnh test chuẩn (webcam) + các điều kiện mô phỏng giống LFW
     (thiếu sáng, nghiêng/quay đầu, mờ, xa tự động) + 2 biến thể "xa công bằng"
     (cắt quanh mặt rồi đặt xa như LFW để mặt còn ~28-45 px).
  2. Impostor: template người mới vs 30 template LFW; ảnh test LFW (chuan/mo) so với người mới
     (kiểm tra người mới có "chiếm" top1 của người LFW nào không).
  3. Quét ngưỡng cosine: TPR/FRR của người mới vs FPR trên ảnh LFW.
  4. Xuất CSV + báo cáo Markdown vào thư mục --out.

Ví dụ:
  .venv\\Scripts\\python.exe -X utf8 scripts\\evaluate_new_member.py --person-id ME01 ^
      --name "Ho Van Thien Hoang" --db outputs/db/lfw_plus_me_db.npz ^
      --photos data/nhom_photos/ME01/test/chuan --out outputs/results/me01_eval
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import conditions as C  # noqa: E402
from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.face_engine import FaceEngine, FaceResult  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THRESHOLD_GRID = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)

# 5 điều kiện cơ bản (giống thí nghiệm LFW) + 2 biến thể khoảng cách công bằng
BASE_CONDITIONS = ["chuan", "thieu_sang", "goc_nghieng", "mo", "khoang_cach"]
FAR_SCALES = [("khoang_cach_vua", 1.6), ("khoang_cach_lfw", 1.05)]
CONDITION_LABELS = {
    "chuan": "Đủ sáng (chuẩn, ảnh webcam thật)",
    "thieu_sang": "Thiếu sáng (mô phỏng)",
    "goc_nghieng": "Nghiêng / quay đầu (mô phỏng)",
    "mo": "Ảnh mờ (mô phỏng)",
    "khoang_cach": "Xa — place_far nguyên ảnh (khắc nghiệt)",
    "khoang_cach_vua": "Xa vừa — crop 1.6x quanh mặt",
    "khoang_cach_lfw": "Xa như LFW — crop 1.05x quanh mặt",
}
ALL_CONDITIONS = BASE_CONDITIONS + [name for name, _ in FAR_SCALES]


# ---------------------------------------------------------------------------
# Hàm thuần (test được, không cần model)
# ---------------------------------------------------------------------------
def _is_nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def classify_outcome(top_id: Optional[str], person_id: str, sim_person: float,
                     threshold: float) -> str:
    """Phân loại 1 lượt genuine của người mới: CA (đúng), FR (đúng người nhưng dưới ngưỡng),
    MI (không có mặt hoặc top1 là người khác)."""
    if top_id is None:
        return "MI"
    if top_id == person_id:
        return "CA" if float(sim_person) >= float(threshold) else "FR"
    return "MI"


def summarize_attempts(rows: Sequence[dict],
                       conditions: Optional[Sequence[str]] = None,
                       threshold: float = 0.40) -> List[dict]:
    """Tổng hợp theo điều kiện: det_rate, CA/FR/MI, similarity, face_px, brightness."""
    if conditions is None:
        seen: List[str] = []
        for r in rows:
            if r["condition"] not in seen:
                seen.append(r["condition"])
        conditions = seen
    out: List[dict] = []
    for cond in conditions:
        rr = [r for r in rows if r["condition"] == cond]
        if not rr:
            continue
        n = len(rr)
        detected = [r for r in rr if r.get("top1") is not None]
        sims = [float(r["sim_person"]) for r in detected if not _is_nan(r.get("sim_person"))]
        lfws = [float(r["sim_lfw_max"]) for r in detected if not _is_nan(r.get("sim_lfw_max"))]
        px = [float(r["face_px"]) for r in detected if not _is_nan(r.get("face_px"))]
        brs = [float(r["brightness"]) for r in rr if not _is_nan(r.get("brightness"))]
        out.append({
            "condition": cond,
            "label": CONDITION_LABELS.get(cond, cond),
            "n": n,
            "det_rate": round(len(detected) / n, 4),
            "CA": sum(1 for r in rr if r["outcome"] == "CA"),
            "FR": sum(1 for r in rr if r["outcome"] == "FR"),
            "MI": sum(1 for r in rr if r["outcome"] == "MI"),
            "sim_person_mean": round(sum(sims) / len(sims), 4) if sims else None,
            "sim_person_min": round(min(sims), 4) if sims else None,
            "sim_person_max": round(max(sims), 4) if sims else None,
            "max_sim_lfw": round(max(lfws), 4) if lfws else None,
            "face_px_mean": round(sum(px) / len(px), 1) if px else 0.0,
            "brightness_mean": round(sum(brs) / len(brs), 1) if brs else None,
        })
    return out


def threshold_sweep(genuine_rows: Sequence[dict], person_id: str,
                    impostor_sims: Sequence[float],
                    thresholds: Sequence[float] = THRESHOLD_GRID) -> List[dict]:
    """Quét ngưỡng: TPR = tỉ lệ lượt genuine được chấp nhận (top1 đúng & sim >= thr);
    FPR = tỉ lệ ảnh impostor có cosine với người mới >= thr."""
    n_gen = len(genuine_rows)
    n_imp = len(impostor_sims)
    out: List[dict] = []
    for thr in thresholds:
        accepted = 0
        for r in genuine_rows:
            if (r.get("top1") == person_id and not _is_nan(r.get("sim_person"))
                    and float(r["sim_person"]) >= thr):
                accepted += 1
        tpr = accepted / n_gen if n_gen else 0.0
        fpr = (sum(1 for s in impostor_sims if s >= thr) / n_imp) if n_imp else 0.0
        out.append({"threshold": float(thr), "tpr": round(tpr, 4), "frr": round(1.0 - tpr, 4),
                    "fpr": round(fpr, 4), "n_genuine": n_gen, "n_impostor": n_imp})
    return out


def make_far_variant(img_bgr: np.ndarray, bbox: Sequence[float], scale: float,
                     canvas: int = C.CANVAS, frac: float = C.FAR_FRAC) -> np.ndarray:
    """Mô phỏng đứng xa công bằng: cắt vùng quanh mặt (hệ số `scale`), đưa về 250x250 như ảnh LFW
    rồi đặt nhỏ vào giữa khung 640x640 (place_far). scale ~1.05 -> mặt ~43-45 px như LFW."""
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * float(scale)
    h, w = img_bgr.shape[:2]
    sx1 = int(max(0, cx - side / 2.0))
    sy1 = int(max(0, cy - side / 2.0))
    sx2 = int(min(w, cx + side / 2.0))
    sy2 = int(min(h, cy + side / 2.0))
    if sx2 - sx1 < 2 or sy2 - sy1 < 2:
        return C.place_far(cv2.resize(img_bgr, (250, 250)), frac=frac, canvas=canvas)
    crop = cv2.resize(img_bgr[sy1:sy2, sx1:sx2], (250, 250), interpolation=cv2.INTER_AREA)
    return C.place_far(crop, frac=frac, canvas=canvas)


def make_condition_image(img_bgr: np.ndarray, cond: str, idx: int,
                         base_bbox: Optional[Sequence[float]] = None) -> np.ndarray:
    """Sinh ảnh cho một điều kiện đánh giá (tất định theo idx)."""
    if cond == "chuan":
        return img_bgr.copy()
    if cond == "khoang_cach":
        return C.apply_condition(img_bgr, "khoang_cach")
    if cond in dict(FAR_SCALES):
        if base_bbox is None:
            return img_bgr.copy()
        return make_far_variant(img_bgr, base_bbox, dict(FAR_SCALES)[cond])
    return C.apply_condition(img_bgr, cond, frame_idx=idx, rng=np.random.default_rng(1000 + idx))


def score_face(face: FaceResult, templates: np.ndarray, person_idx: int,
               lfw_idx: Sequence[int]) -> dict:
    """So khớp embedding của 1 khuôn mặt với toàn bộ template trong DB."""
    sims = templates @ np.asarray(face.embedding, dtype=np.float32)
    top = int(np.argmax(sims))
    sim_person = float(sims[person_idx])
    sim_lfw = float(np.max(sims[list(lfw_idx)])) if len(lfw_idx) else float("nan")
    return {
        "sim_person": sim_person,
        "sim_lfw_max": sim_lfw,
        "top1_idx": top,
        "top1_sim": float(sims[top]),
    }


def _fmt_num(v, digits: int = 3) -> str:
    if _is_nan(v):
        return "—"
    return f"{float(v):.{digits}f}"


def render_markdown(meta: dict, summary: Sequence[dict], sweep: Sequence[dict],
                    tmpl_rows: Sequence[dict], lfw_rows: Sequence[dict],
                    lfw_summary: Sequence[dict]) -> str:
    """Sinh báo cáo Markdown từ kết quả đánh giá."""
    p = meta["person_id"]
    thr = meta["threshold"]
    lines: List[str] = []
    lines.append(f"# Kết quả đánh giá khuôn mặt mới {p}"
                 + (f" ({meta['name']})" if meta.get("name") else "")
                 + " trên bộ dữ liệu LFW")
    lines.append("")
    lines.append(f"- Ngày đánh giá: {meta['date']}")
    lines.append(f"- DB: `{meta['db']}` — {meta['db_size']} người "
                 f"(30 người LFW + {p}); ảnh test: {meta['n_test_images']} ảnh `{meta['photos']}`")
    lines.append(f"- Ngưỡng cosine đang dùng: **{thr:.2f}**; phát hiện SCRFD det_size={meta['det_size']}")
    lines.append("")

    total = sum(s["n"] for s in summary)
    ca = sum(s["CA"] for s in summary)
    fr = sum(s["FR"] for s in summary)
    mi = sum(s["MI"] for s in summary)
    det = sum(round(s["det_rate"] * s["n"]) for s in summary)
    tmpl_max = max(tmpl_rows, key=lambda r: r["cosine"]) if tmpl_rows else None
    lfw_det = [r for r in lfw_rows if r["detected"]]
    imp_sims = [float(r["sim_person"]) for r in lfw_det if not _is_nan(r["sim_person"])]
    stolen = sum(1 for r in lfw_det if r["top1"] == p)
    top1_ok = sum(1 for r in lfw_det if r["correct_top1"])

    lines.append("## 1. Tóm tắt")
    lines.append("")
    lines.append(f"- Genuine ({total} lượt, {len(summary)} điều kiện): phát hiện {det}/{total}, "
                 f"đúng (CA) **{ca}/{total}** = {ca / total:.1%}, FR {fr}, MI {mi}.")
    over = [s for s in summary if s["condition"] in ("chuan", "thieu_sang", "goc_nghieng", "mo",
                                                      "khoang_cach_vua", "khoang_cach_lfw")]
    over_n = sum(s["n"] for s in over)
    over_ca = sum(s["CA"] for s in over)
    over_fr = sum(s["FR"] for s in over)
    lines.append(f"- Không kể điều kiện xa khắc nghiệt (`khoang_cach` — place_far nguyên ảnh): "
                 f"**{over_ca}/{over_n}** đạt (FR {over_fr}).")
    if tmpl_max is not None:
        lines.append(f"- Impostor cấp template: cosine({p}, 30 người LFW) TB "
                     f"**{meta['tmpl_mean']:.3f}**, max **{tmpl_max['cosine']:.3f}** "
                     f"({tmpl_max['lfw_id']}); vượt {thr:.2f}: "
                     f"{sum(1 for r in tmpl_rows if r['cosine'] >= thr)}/30.")
    if imp_sims:
        lines.append(f"- Ảnh test LFW ({len(lfw_det)} ảnh `chuan`+`mo` của 30 người) so với {p}: "
                     f"cosine TB {sum(imp_sims) / len(imp_sims):.4f}, max {max(imp_sims):.4f}; "
                     f"vượt {thr:.2f}: {sum(1 for s in imp_sims if s >= thr)}/{len(imp_sims)}; "
                     f"top1 nhầm sang {p}: {stolen}/{len(lfw_det)}; "
                     f"top1 đúng chủ sở hữu: {top1_ok}/{len(lfw_det)}.")
    lines.append("")

    lines.append("## 2. Kết quả genuine theo điều kiện")
    lines.append("")
    lines.append("| Điều kiện | n | Det | CA | FR | MI | sim TB | sim min | sim max | max sim LFW | face px | brightness |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in summary:
        lines.append(
            f"| {s['label']} | {s['n']} | {s['det_rate']:.2f} | {s['CA']} | {s['FR']} | {s['MI']} | "
            f"{_fmt_num(s['sim_person_mean'])} | {_fmt_num(s['sim_person_min'])} | "
            f"{_fmt_num(s['sim_person_max'])} | {_fmt_num(s['max_sim_lfw'])} | "
            f"{s['face_px_mean']:.1f} | {_fmt_num(s['brightness_mean'], 1)} |")
    lines.append("")

    lines.append("## 3. Quét ngưỡng cosine")
    lines.append("")
    lines.append(f"TPR = tỉ lệ lượt genuine của {p} được chấp nhận (top1 đúng & similarity ≥ ngưỡng) "
                 f"trên {total} lượt; FPR = tỉ lệ ảnh LFW-impostor có cosine với {p} ≥ ngưỡng "
                 f"({len(imp_sims)} ảnh).")
    lines.append("")
    lines.append("| Ngưỡng | TPR | FRR | FPR |")
    lines.append("|---|---|---|---|")
    for r in sweep:
        mark = " **←**" if abs(r["threshold"] - thr) < 1e-9 else ""
        lines.append(f"| {r['threshold']:.2f}{mark} | {r['tpr']:.3f} | {r['frr']:.3f} | {r['fpr']:.3f} |")
    lines.append("")

    lines.append("## 4. So sánh với 30 người LFW (cùng ngưỡng, nếu có `lfw_test_summary.csv`)")
    lines.append("")
    if lfw_summary:
        lines.append("| Điều kiện | Genuine sim TB — LFW | Genuine sim TB — " + p +
                     " | FRR — LFW | FRR — " + p + " |")
        lines.append("|---|---|---|---|---|")
        by_cond = {s["condition"]: s for s in summary}
        for r in lfw_summary:
            s = by_cond.get(r["condition"])
            if s is None:
                continue
            lfw_frr = f"{float(r['frr']):.2%}"
            lines.append(f"| {s['label']} | {float(r['gen_sim_mean']):.3f} | "
                         f"{_fmt_num(s['sim_person_mean'])} | {lfw_frr} | "
                         f"{s['FR'] / s['n']:.2%} |")
        lines.append("")
        lines.append("Lưu ý: `khoang_cach` của LFW là mặt ~45 px trên khung 640×640, còn "
                     "`khoang_cach` (place_far nguyên ảnh webcam) ở trên khắc nghiệt hơn; "
                     "so sánh công bằng nên dùng dòng `khoang_cach_lfw` (crop 1.05x quanh mặt, cỡ mặt tương đương LFW).")
    else:
        lines.append("Không tìm thấy `outputs/results/lfw_test_summary.csv` để so sánh.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Chạy đánh giá
# ---------------------------------------------------------------------------
def _write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _round_row(row: dict) -> dict:
    out = dict(row)
    for k in ("sim_person", "sim_lfw_max", "top1_sim"):
        if not _is_nan(out.get(k)):
            out[k] = round(float(out[k]), 4)
    if out.get("det_score") is not None:
        out["det_score"] = round(float(out["det_score"]), 4)
    for k in ("face_px", "brightness", "latency_ms"):
        if out.get(k) is not None:
            out[k] = round(float(out[k]), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Đánh giá khuôn mặt mới trên DB LFW")
    ap.add_argument("--person-id", required=True, help="Mã người mới đã đăng ký trong DB, vd ME01")
    ap.add_argument("--name", default="", help="Họ tên (chỉ để hiển thị trong báo cáo)")
    ap.add_argument("--db", default=str(PROJECT_ROOT / "outputs" / "db" / "lfw_plus_me_db.npz"))
    ap.add_argument("--photos", required=True, help="Thư mục ảnh test chuẩn (webcam) của người mới")
    ap.add_argument("--out", default=None, help="Thư mục xuất CSV + Markdown")
    ap.add_argument("--threshold", type=float, default=0.40)
    ap.add_argument("--det-size", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    thr = float(args.threshold)
    cfg = load_config(args.config)
    db_path = Path(args.db)
    db = FaceDatabase.load(db_path)
    if args.person_id not in db.person_ids:
        ap.error(f"Không có {args.person_id} trong DB {db_path}. Hãy đăng ký trước bằng register_faces.py")
    person_idx = db.person_ids.index(args.person_id)
    lfw_idx = [i for i, pid in enumerate(db.person_ids) if pid != args.person_id]
    T = db.templates

    photos_dir = Path(args.photos)
    photos = sorted([p for p in photos_dir.iterdir() if p.suffix.lower() in IMG_EXTS]) \
        if photos_dir.is_dir() else []
    if not photos:
        ap.error(f"Không có ảnh test trong {photos_dir}")
    out_dir = Path(args.out) if args.out else (cfg["_paths"]["outputs"] / "results" / f"eval_{args.person_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    det_size = int(args.det_size if args.det_size is not None else cfg["model"]["det_size"])
    engine = FaceEngine(model_name=cfg["model"]["name"], root=cfg["_paths"]["models"],
                        det_size=det_size, providers=cfg["model"]["providers"],
                        allowed_modules=cfg["model"]["allowed_modules"])
    t0 = time.time()
    print(f"Đánh giá {args.person_id} trên DB {len(db)} người | {len(photos)} ảnh test | ngưỡng {thr:.2f}")

    # 1) Genuine: ảnh chuẩn + điều kiện mô phỏng (dùng lại kết quả analyze ảnh gốc cho 'chuan')
    base_faces: List[Optional[FaceResult]] = []
    rows: List[dict] = []
    for idx, p in enumerate(photos):
        img = cv2.imread(str(p))
        if img is None:
            base_faces.append(None)
            continue
        base_list = engine.analyze(img)
        base_face = base_list[0] if base_list else None
        base_faces.append(base_face)
        base_bbox = base_face.bbox if base_face is not None else None
        for cond in ALL_CONDITIONS:
            im = make_condition_image(img, cond, idx, base_bbox)
            t1 = time.perf_counter()
            if cond == "chuan":
                face = base_face
            else:
                faces = engine.analyze(im)
                face = faces[0] if faces else None
            latency = (time.perf_counter() - t1) * 1000.0
            row = {"condition": cond, "condition_label": CONDITION_LABELS[cond], "image": p.name,
                   "outcome": "MI", "sim_person": None, "sim_lfw_max": None, "top1": None,
                   "top1_sim": None, "det_score": None, "face_px": None,
                   "brightness": round(C.image_brightness(im), 1), "latency_ms": latency}
            if face is not None:
                sc = score_face(face, T, person_idx, lfw_idx)
                top_id = db.person_ids[sc["top1_idx"]]
                row.update({"outcome": classify_outcome(top_id, args.person_id, sc["sim_person"], thr),
                            "sim_person": sc["sim_person"], "sim_lfw_max": sc["sim_lfw_max"],
                            "top1": top_id, "top1_sim": sc["top1_sim"],
                            "det_score": float(face.det_score), "face_px": float(face.face_px)})
            rows.append(_round_row(row))
        print(f"  [{idx + 1}/{len(photos)}] {p.name}: xong {len(ALL_CONDITIONS)} điều kiện", flush=True)

    summary = summarize_attempts(rows, ALL_CONDITIONS, thr)

    # 2) Impostor cấp template
    tmpl_sims = T[lfw_idx] @ T[person_idx]
    tmpl_rows = sorted([{"lfw_id": db.person_ids[i], "cosine": round(float(s), 4)}
                        for i, s in zip(lfw_idx, tmpl_sims)], key=lambda r: -r["cosine"])

    # 3) Ảnh test LFW (chuan, mo) so với người mới
    lfw_rows: List[dict] = []
    imp_sims: List[float] = []
    lfw_rows_out: List[dict] = []
    split_path = PROJECT_ROOT / "data" / "lfw" / "split.json"
    lfw_dir = PROJECT_ROOT / "data" / "lfw" / "lfw_funneled"
    if split_path.exists() and lfw_dir.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        for sub in split["subjects"]:
            if not sub.get("enrolled"):
                continue
            sid = sub["subject_id"]
            if sid not in db.person_ids:
                continue
            own_idx = db.person_ids.index(sid)
            img = cv2.imread(str(lfw_dir / sub["test"][0]))
            if img is None:
                continue
            for cond in ("chuan", "mo"):
                im = img if cond == "chuan" else C.apply_condition(img, "mo", frame_idx=0)
                faces = engine.analyze(im)
                row = {"subject_id": sid, "condition": cond, "detected": False, "top1": None,
                       "top1_sim": None, "sim_person": None, "own_sim": None,
                       "correct_top1": False, "accepted_own": False}
                if faces:
                    sc = score_face(faces[0], T, person_idx, lfw_idx)
                    top_id = db.person_ids[sc["top1_idx"]]
                    own_sim = float(T[own_idx] @ faces[0].embedding)
                    row.update({"detected": True, "top1": top_id,
                                "top1_sim": round(sc["top1_sim"], 4),
                                "sim_person": round(sc["sim_person"], 4),
                                "own_sim": round(own_sim, 4),
                                "correct_top1": bool(top_id == sid),
                                "accepted_own": bool(top_id == sid and own_sim >= thr)})
                    lfw_rows.append(row)
                    if not _is_nan(row["sim_person"]):
                        imp_sims.append(float(row["sim_person"]))
                lfw_rows_out.append(row)
        print(f"  LFW-impostor: {len(lfw_rows)}/{len(lfw_rows_out)} ảnh phát hiện mặt", flush=True)

    # 4) Quét ngưỡng
    sweep = threshold_sweep(rows, args.person_id, imp_sims, THRESHOLD_GRID)

    # 5) So sánh LFW (nếu có)
    lfw_summary: List[dict] = []
    lfw_csv = PROJECT_ROOT / "outputs" / "results" / "lfw_test_summary.csv"
    if lfw_csv.exists():
        with open(lfw_csv, "r", encoding="utf-8-sig") as f:
            lfw_summary = list(csv.DictReader(f))

    # 6) Ghi file
    pid = args.person_id
    _write_csv(out_dir / f"{pid.lower()}_attempts.csv", rows,
               ["condition", "condition_label", "image", "outcome", "sim_person", "sim_lfw_max",
                "top1", "top1_sim", "det_score", "face_px", "brightness", "latency_ms"])
    _write_csv(out_dir / f"{pid.lower()}_summary.csv", summary,
               ["condition", "label", "n", "det_rate", "CA", "FR", "MI", "sim_person_mean",
                "sim_person_min", "sim_person_max", "max_sim_lfw", "face_px_mean", "brightness_mean"])
    _write_csv(out_dir / "threshold_sweep.csv", sweep,
               ["threshold", "tpr", "frr", "fpr", "n_genuine", "n_impostor"])
    _write_csv(out_dir / f"{pid.lower()}_template_impostor.csv", tmpl_rows, ["lfw_id", "cosine"])
    if lfw_rows_out:
        _write_csv(out_dir / f"lfw_impostor_vs_{pid.lower()}.csv", lfw_rows_out,
                   ["subject_id", "condition", "detected", "top1", "top1_sim", "sim_person",
                    "own_sim", "correct_top1", "accepted_own"])
    if lfw_summary:
        by_cond = {s["condition"]: s for s in summary}
        cmp_rows = []
        for r in lfw_summary:
            s = by_cond.get(r["condition"])
            if s is None:
                continue
            cmp_rows.append({"condition": r["condition"], "label": s["label"],
                             "lfw_gen_sim_mean": round(float(r["gen_sim_mean"]), 4),
                             "person_gen_sim_mean": s["sim_person_mean"],
                             "lfw_frr": round(float(r["frr"]), 4),
                             "person_frr": round(s["FR"] / s["n"], 4)})
        if cmp_rows:
            _write_csv(out_dir / "so_sanh_lfw.csv", cmp_rows,
                       ["condition", "label", "lfw_gen_sim_mean", "person_gen_sim_mean",
                        "lfw_frr", "person_frr"])

    meta = {"person_id": pid, "name": args.name, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "db": str(db_path), "db_size": len(db), "n_test_images": len(photos),
            "photos": str(photos_dir), "threshold": thr, "det_size": det_size,
            "tmpl_mean": float(tmpl_sims.mean())}
    md = render_markdown(meta, summary, sweep, tmpl_rows, lfw_rows_out, lfw_summary)
    (out_dir / f"KET_QUA_{pid.upper()}.md").write_text(md, encoding="utf-8")

    # 7) In bảng tóm tắt
    print("\n=== Tóm tắt theo điều kiện (ngưỡng %.2f) ===" % thr)
    print(f"{'Điều kiện':<44} {'n':>3} {'det':>5} {'CA':>3} {'FR':>3} {'MI':>3} {'sim_TB':>7} {'min':>6} {'maxLFW':>7}")
    for s in summary:
        print(f"{s['label']:<44} {s['n']:>3} {s['det_rate']:>5.2f} {s['CA']:>3} {s['FR']:>3} {s['MI']:>3} "
              f"{_fmt_num(s['sim_person_mean'], 3):>7} {_fmt_num(s['sim_person_min'], 3):>6} "
              f"{_fmt_num(s['max_sim_lfw'], 3):>7}")
    print(f"\nTemplate impostor: mean={tmpl_sims.mean():.4f} max={tmpl_sims.max():.4f} "
          f"({db.person_ids[lfw_idx[int(np.argmax(tmpl_sims))]]})")
    if imp_sims:
        print(f"LFW-impostor ({len(imp_sims)} ảnh): mean={np.mean(imp_sims):.4f} max={max(imp_sims):.4f} "
              f"| top1 nhầm sang {pid}: {sum(1 for r in lfw_rows if r['top1'] == pid)}/{len(lfw_rows)}")
    print(f"\nĐã xuất CSV + Markdown vào: {out_dir}")
    print(f"Hoàn tất sau {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
