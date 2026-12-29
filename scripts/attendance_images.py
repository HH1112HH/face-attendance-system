"""Chấm công từ danh sách ảnh chụp (mỗi ảnh = một lượt quẹt thẻ).

Ảnh hàng loạt dùng để ghi lượt VÀO đầu tiên trong ngày (mỗi người tối đa 1 lượt;
ảnh trùng của cùng người được bỏ qua) — lượt RA / về sớm chấm qua webcam hoặc giao diện.

Ví dụ:
  .venv\\Scripts\\python.exe -X utf8 he_thong_cham_cong\\scripts\\attendance_images.py ^
      --images thu_muc_anh --session-name demo --time 08:30 --date 2026-12-29
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import List

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.attendance import AttendanceSession, AttendanceSystem, parse_hhmm  # noqa: E402
from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.face_engine import FaceEngine  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def gather_images(inputs: List[str]) -> List[Path]:
    out: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            out.extend(sorted([q for q in p.iterdir() if q.suffix.lower() in IMG_EXTS]))
        elif p.is_file():
            out.append(p)
        else:
            print(f"[bỏ qua] không tìm thấy: {item}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Chấm công từ ảnh")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--db", type=str, default=None)
    ap.add_argument("--session-name", type=str, default="phien")
    ap.add_argument("--date", type=str, default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--time", type=str, default=None, help="Giờ cố định HH:MM (mặc định: giờ hiện tại)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    db_path = Path(args.db) if args.db else (cfg["_paths"]["outputs"] / "db" / "face_db.npz")
    if not db_path.exists():
        raise FileNotFoundError(f"Chưa có DB {db_path}. Hãy đăng ký bằng register_faces.py")
    db = FaceDatabase.load(db_path)
    if len(db) == 0:
        raise RuntimeError("DB rỗng. Hãy đăng ký ít nhất một người.")

    engine = FaceEngine(model_name=cfg["model"]["name"], root=cfg["_paths"]["models"],
                        det_size=cfg["model"]["det_size"], providers=cfg["model"]["providers"],
                        allowed_modules=cfg["model"]["allowed_modules"])
    tcfg = cfg["thresholds"]
    system = AttendanceSystem(engine, db,
                              threshold=args.threshold if args.threshold is not None else tcfg["cosine"],
                              min_det_score=tcfg["min_det_score"])

    a = cfg["attendance"]
    session = AttendanceSession(session_date=args.date, employees=db.info(),
                                work_start=a["work_start"], late_after=a["late_after"],
                                cooldown_seconds=0, session_name=args.session_name,
                                leave_at=a.get("leave_at", "17:00"),
                                leave_grace=a.get("leave_grace", "16:55"),
                                early_leave_note=a.get("early_leave_note", ""))
    images = gather_images(args.images)
    if args.time:
        when = datetime.strptime(f"{args.date} {args.time}", "%Y-%m-%d %H:%M")
    else:
        when = datetime.now()

    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        fr = system.recognize(img, use_gates=False)
        if not fr.faces:
            session.record_unknown(0.0, when, source=p.name, note="không phát hiện khuôn mặt")
            continue
        accepted_any = False
        for fm in fr.faces:
            if fm.match.accepted:
                # ảnh hàng loạt = lượt VÀO: mỗi người chỉ ghi 1 lần (ảnh trùng bị bỏ qua)
                session.record_auto(fm.match, when, source=p.name)
                accepted_any = True
        if not accepted_any and fr.best is not None:
            # chỉ ghi 1 sự kiện "người lạ" cho khuôn mặt ứng viên tốt nhất (tránh nhiễu khuôn mặt nền)
            session.record_unknown(fr.best.similarity, when, source=p.name,
                                   note=f"ứng viên {fr.best.candidate_id or '-'}")

    out_dir = Path(args.out) if args.out else (cfg["_paths"]["outputs"] / "attendance" / args.session_name)
    csv_paths = session.export_csv(out_dir)
    xlsx_path = session.export_excel(out_dir)

    print(f"\n=== Phiên chấm công: {args.session_name} ({args.date}) | ngưỡng={system.threshold:.2f} ===")
    for row in session.summary():
        extra = (f" | về {row['Giờ về']} {row['Tình trạng về']}" if row["Giờ về"] else "")
        print(f"  {row['Mã']:>7s} | {row['Họ và tên']:<28s} | {row['Giờ vào'] or '--:--':>5s} | "
              f"{row['Trạng thái']}{extra}")
    print("Tổng hợp:", session.counts(), "| Người lạ:", session.unknown_count())
    print(f"Đã xuất: {csv_paths[0]} | {csv_paths[1]} | {xlsx_path}")


if __name__ == "__main__":
    main()
