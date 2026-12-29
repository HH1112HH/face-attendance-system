"""Chấm công realtime qua webcam: nhấn SPACE để điểm danh, 'a' bật/tắt tự động, 'q' thoát.

Ví dụ:
  .venv\\Scripts\\python.exe -X utf8 he_thong_cham_cong\\scripts\\attendance_webcam.py ^
      --session-name demo_webcam --time 07:05 --auto
  (bỏ --time để dùng giờ thực; --max-seconds 10 để tự thoát sau 10 giây, tiện chạy thử)
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.attendance import (AttendanceSession, AttendanceSystem,  # noqa: E402
                            STATUS_UNKNOWN)
from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.face_engine import FaceEngine  # noqa: E402


def open_camera(index: int) -> Optional[cv2.VideoCapture]:
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
        cap.release()
    return None


def draw_overlay(frame, fr, session: AttendanceSession, threshold: float,
                 message: str, auto: bool, fixed_time: Optional[str]):
    img = frame.copy()
    for fm in fr.faces:
        x1, y1, x2, y2 = [int(v) for v in fm.face.bbox]
        ok = fm.match.accepted
        color = (0, 200, 0) if ok else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = (f"{fm.match.name} {fm.match.similarity:.2f}" if ok
                 else f"Nguoi la {fm.match.similarity:.2f}")
        ty = max(20, y1 - 8)
        cv2.putText(img, label, (max(0, x1), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    h = img.shape[0]
    c = session.counts()
    info = (f"Phien: {session.session_name} | nguong={threshold:.2f} | "
            f"Co mat {c['CÓ MẶT']} - Tre {c['ĐI TRỄ']} - Vang {c['VẮNG']} | "
            f"Auto: {'ON' if auto else 'OFF'}")
    cv2.putText(img, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if fr.quality_flags:
        q = "Canh bao chat luong: " + ", ".join(fr.quality_flags)
        cv2.putText(img, q, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
    guide = "[SPACE] diem danh  [A] auto  [Q] thoat" + (f"  (gio co dinh {fixed_time})" if fixed_time else "")
    cv2.putText(img, guide, (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if message:
        cv2.putText(img, message, (8, h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description="Chấm công bằng webcam")
    ap.add_argument("--db", type=str, default=None)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--session-name", type=str, default="phien_webcam")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--date", type=str, default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--time", type=str, default=None, help="Giờ cố định HH:MM (chế độ demo)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--auto", action="store_true", help="Bật chế độ tự động điểm danh")
    ap.add_argument("--auto-interval", type=float, default=1.5)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--flip", action="store_true", help="Lật ngang ảnh camera (như gương)")
    ap.add_argument("--ignore-quality", action="store_true", help="Bỏ qua cảnh báo chất lượng")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Tự thoát sau N giây (0 = không giới hạn)")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["thresholds"]
    db_path = Path(args.db) if args.db else (cfg["_paths"]["outputs"] / "db" / "face_db.npz")
    if not db_path.exists():
        raise FileNotFoundError(f"Chưa có DB {db_path}. Hãy đăng ký bằng register_faces.py")
    db = FaceDatabase.load(db_path)
    if len(db) == 0:
        raise RuntimeError("DB rỗng. Hãy đăng ký ít nhất một người.")

    engine = FaceEngine(model_name=cfg["model"]["name"], root=cfg["_paths"]["models"],
                        det_size=cfg["model"]["det_size"], providers=cfg["model"]["providers"],
                        allowed_modules=cfg["model"]["allowed_modules"])
    system = AttendanceSystem(
        engine, db,
        threshold=args.threshold if args.threshold is not None else tcfg["cosine"],
        min_det_score=tcfg["min_det_score"], min_face_px=tcfg["min_face_px"],
        blur_threshold=tcfg["blur_laplacian"], dark_threshold=tcfg.get("dark_brightness", 0.0),
        auto_brighten=True)

    a = cfg["attendance"]
    cooldown = 0 if args.time else int(a["cooldown_seconds"])
    session = AttendanceSession(session_date=args.date, employees=db.info(),
                                work_start=a["work_start"], late_after=a["late_after"],
                                cooldown_seconds=cooldown, session_name=args.session_name)

    cap = open_camera(args.camera)
    if cap is None:
        print("Không mở được webcam. Kiểm tra kết nối / quyền truy cập camera.")
        sys.exit(1)

    show = not args.no_window
    if show:
        cv2.namedWindow("Cham cong khuon mat - SCRFD + ArcFace", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Cham cong khuon mat - SCRFD + ArcFace", 960, 720)

    auto = bool(args.auto)
    t_start = time.time()
    last_auto = 0.0
    message = ""
    message_until = 0.0
    frame_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_count += 1
            if args.flip:
                frame = cv2.flip(frame, 1)
            if args.time:
                hh, mm = [int(x) for x in args.time.split(":")[:2]]
                when = datetime.strptime(args.date, "%Y-%m-%d").replace(hour=hh, minute=mm)
            else:
                when = datetime.now()
            fr = system.recognize(frame, use_gates=True)
            now = time.time()

            def try_record() -> str:
                if fr.quality_flags and not args.ignore_quality:
                    return "Khong dat chat luong: " + ", ".join(fr.quality_flags) + " -> chup lai"
                if fr.best is not None and fr.best.accepted and fr.best.person_id:
                    ev = session.record(fr.best, when, source="webcam")
                    if ev is None:
                        return "Bo qua (cooldown)"
                    return f"{ev.status}: {ev.name} ({ev.similarity:.2f})"
                sim = fr.best.similarity if fr.best is not None else 0.0
                session.record_unknown(sim, when, source="webcam")
                return f"Nguoi la ({sim:.2f}) - da ghi log"

            key = -1
            if show:
                vis = draw_overlay(frame, fr, session, system.threshold,
                                   message if now < message_until else "",
                                   auto, args.time)
                cv2.imshow("Cham cong khuon mat - SCRFD + ArcFace", vis)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("s"), ord(" "), 13):
                message = try_record()
                message_until = now + 3.0
                print(message, flush=True)
            if key == ord("a"):
                auto = not auto
                message = f"Auto {'ON' if auto else 'OFF'}"
                message_until = now + 2.0

            if auto and (now - last_auto) >= args.auto_interval:
                last_auto = now
                if fr.quality_ok and fr.best is not None and fr.best.accepted:
                    ev = session.record(fr.best, when, source="webcam_auto")
                    if ev is not None and ev.status != "ĐÃ ĐIỂM DANH":
                        message = f"{ev.status}: {ev.name} ({ev.similarity:.2f})"
                        message_until = now + 3.0
                        print(message, flush=True)

            if args.max_seconds > 0 and (now - t_start) >= args.max_seconds:
                break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()

    out_dir = Path(args.out) if args.out else (cfg["_paths"]["outputs"] / "attendance" / args.session_name)
    csv_paths = session.export_csv(out_dir)
    xlsx_path = session.export_excel(out_dir)
    print(f"\nPhiên {args.session_name}: {frame_count} khung hình đã xử lý | {session.counts()} | "
          f"người lạ: {session.unknown_count()}")
    print(f"Đã xuất: {csv_paths[0]} | {csv_paths[1]} | {xlsx_path}")


if __name__ == "__main__":
    main()
