"""Chấm công realtime qua webcam: nhấn SPACE để điểm danh, 'a' bật/tắt tự động, 'q' thoát.

Luồng xử lý tối ưu (xem src/realtime.py):
  - Camera đọc ở thread riêng, chỉ giữ khung MỚI NHẤT (không xử lý khung cũ -> không trễ/khựng).
  - SCRFD chỉ chạy mỗi `det_interval` khung (det_size 320); giữa các khung dùng IoU tracking.
  - ArcFace chỉ chạy khi có track mới / sau `rec_interval` khung / lúc chốt điểm danh.
  - Kết quả chốt được bình chọn qua `vote_frames` khung gần nhất (mặc định 3).

Ví dụ:
  .venv\\Scripts\\python.exe -X utf8 he_thong_cham_cong\\scripts\\attendance_webcam.py ^
      --session-name demo_webcam --time 07:05 --auto
  (bỏ --time để dùng giờ thực; --max-seconds 10 để tự thoát sau 10 giây, tiện chạy thử;
   thêm --stats để in thống kê tốc độ khi thoát)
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

from src.attendance import (AttendanceSession, AttendanceSystem, FrameRecognition)  # noqa: E402
from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.face_engine import FaceEngine  # noqa: E402
from src.realtime import LatestFrameCamera, RealtimeAttendance  # noqa: E402

WINDOW_TITLE = "Cham cong khuon mat - SCRFD + ArcFace"


def open_camera(index: int) -> Optional[cv2.VideoCapture]:
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # giảm buffer nội bộ của driver camera
            return cap
        cap.release()
    return None


def draw_overlay(frame, fr: FrameRecognition, session: AttendanceSession, threshold: float,
                 message: str, auto: bool, fixed_time: Optional[str],
                 fps: Optional[float] = None):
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
    h, w = img.shape[:2]
    c = session.counts()
    info = (f"Phien: {session.session_name} | nguong={threshold:.2f} | "
            f"Co mat {c['CÓ MẶT']} - Tre {c['ĐI TRỄ']} - Vang {c['VẮNG']} | "
            f"Auto: {'ON' if auto else 'OFF'}")
    cv2.putText(img, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if fps is not None and fps > 0:
        txt = f"{fps:.1f} FPS | {fr.latency_ms:.0f} ms"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(img, txt, (max(0, w - tw - 8), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 0), 1, cv2.LINE_AA)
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
    # Cờ cho luồng realtime tối ưu
    ap.add_argument("--det-size", type=int, default=None, help="Kích thước SCRFD realtime (mặc định theo config: 320)")
    ap.add_argument("--det-interval", type=int, default=None, help="Cứ N khung chạy phát hiện 1 lần (mặc định 2)")
    ap.add_argument("--rec-interval", type=int, default=None, help="Mỗi track chỉ trích embedding lại sau N khung (mặc định 4)")
    ap.add_argument("--vote-frames", type=int, default=None, help="Số khung bình chọn khi chốt điểm danh (mặc định 3)")
    ap.add_argument("--threads", type=int, default=None, help="Số luồng CPU cho ONNX Runtime (mặc định theo config: 4)")
    ap.add_argument("--no-vote", action="store_true", help="Tắt bình chọn đa khung (chỉ dùng kết quả mới nhất)")
    ap.add_argument("--stats", action="store_true", help="In thống kê tốc độ khi kết thúc")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["thresholds"]
    rt_cfg = cfg.get("realtime", {}) or {}
    det_size = int(args.det_size if args.det_size is not None else rt_cfg.get("det_size", 320))
    det_size_far = max(det_size, int(rt_cfg.get("det_size_far", 640)))
    det_interval = int(args.det_interval if args.det_interval is not None
                       else rt_cfg.get("det_interval", 2))
    rec_interval = int(args.rec_interval if args.rec_interval is not None
                       else rt_cfg.get("rec_interval", 4))
    vote_frames = 1 if args.no_vote else int(
        args.vote_frames if args.vote_frames is not None
        else rt_cfg.get("vote_frames", cfg["attendance"].get("vote_frames", 3)))
    onnx_threads = int(args.threads if args.threads is not None
                       else rt_cfg.get("onnx_threads", 4))
    cv_threads = int(rt_cfg.get("cv_threads", 2))
    cv2.setNumThreads(max(1, cv_threads))

    db_path = Path(args.db) if args.db else (cfg["_paths"]["outputs"] / "db" / "face_db.npz")
    if not db_path.exists():
        raise FileNotFoundError(f"Chưa có DB {db_path}. Hãy đăng ký bằng register_faces.py")
    db = FaceDatabase.load(db_path)
    if len(db) == 0:
        raise RuntimeError("DB rỗng. Hãy đăng ký ít nhất một người.")

    print("Đang khởi động model SCRFD + ArcFace ...", flush=True)
    engine = FaceEngine(model_name=cfg["model"]["name"], root=cfg["_paths"]["models"],
                        det_size=cfg["model"]["det_size"], providers=cfg["model"]["providers"],
                        allowed_modules=cfg["model"]["allowed_modules"],
                        intra_op_threads=onnx_threads)
    engine.warmup(sorted({det_size, det_size_far}))
    system = AttendanceSystem(
        engine, db,
        threshold=args.threshold if args.threshold is not None else tcfg["cosine"],
        min_det_score=tcfg["min_det_score"], min_face_px=tcfg["min_face_px"],
        blur_threshold=tcfg["blur_laplacian"], dark_threshold=tcfg.get("dark_brightness", 0.0),
        auto_brighten=True, enhance_gamma=tcfg.get("enhance_gamma", 2.2))
    realtime = RealtimeAttendance(
        system, det_size=det_size, det_size_far=det_size_far,
        far_face_px=float(rt_cfg.get("far_face_px", 100)),
        det_interval=det_interval, rec_interval=rec_interval,
        track_iou=float(rt_cfg.get("track_iou", 0.35)),
        max_miss=int(rt_cfg.get("max_miss", 6)),
        vote_frames=vote_frames, smooth_bbox=float(rt_cfg.get("smooth_bbox", 0.5)),
        max_embeds_per_frame=int(rt_cfg.get("max_embeds_per_frame", 1)),
        use_gates=True)

    a = cfg["attendance"]
    cooldown = 0 if args.time else int(a["cooldown_seconds"])
    session = AttendanceSession(session_date=args.date, employees=db.info(),
                                work_start=a["work_start"], late_after=a["late_after"],
                                cooldown_seconds=cooldown, session_name=args.session_name)

    cap = open_camera(args.camera)
    if cap is None:
        print("Không mở được webcam. Kiểm tra kết nối / quyền truy cập camera.")
        sys.exit(1)
    cam = LatestFrameCamera(cap)
    cam.start()

    show = not args.no_window
    if show:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, 960, 720)

    auto = bool(args.auto)
    t_start = time.time()
    last_auto = 0.0
    message = ""
    message_until = 0.0
    frame_count = 0
    last_seq = -1
    fps_ema = 0.0
    t_prev: Optional[float] = None

    def when_of_now() -> datetime:
        if args.time:
            hh, mm = [int(x) for x in args.time.split(":")[:2]]
            return datetime.strptime(args.date, "%Y-%m-%d").replace(hour=hh, minute=mm)
        return datetime.now()

    def try_record(fr: FrameRecognition, when: datetime) -> str:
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

    try:
        while True:
            item = cam.latest(after_seq=last_seq)
            if item is None:
                break
            last_seq, frame, _ts = item
            frame_count += 1
            now = time.time()
            if t_prev is not None:
                dt = now - t_prev
                if dt > 1e-6:
                    inst = 1.0 / dt
                    fps_ema = inst if fps_ema <= 0 else 0.9 * fps_ema + 0.1 * inst
            t_prev = now
            if args.flip:
                frame = cv2.flip(frame, 1)

            fr = realtime.process(frame)
            if show:
                vis = draw_overlay(frame, fr, session, system.threshold,
                                   message if now < message_until else "", auto, args.time, fps=fps_ema)
                cv2.imshow(WINDOW_TITLE, vis)
            key = cv2.waitKey(1) & 0xFF if show else -1
            if key in (ord("q"), 27):
                break

            confirm_manual = key in (ord("s"), ord(" "), 13)
            if key == ord("a"):
                auto = not auto
                message = f"Auto {'ON' if auto else 'OFF'}"
                message_until = now + 2.0

            confirm_auto = auto and (now - last_auto) >= args.auto_interval
            if confirm_auto:
                last_auto = now

            if confirm_manual or confirm_auto:
                when = when_of_now()
                if confirm_manual:
                    # Chốt thủ công (SPACE/S): buộc detect + trích embedding mới cho mọi track
                    # rồi bình chọn trên khung hiện tại.
                    fr = realtime.process(frame, force_embed=True)
                    new_msg = try_record(fr, when)
                    print(new_msg, flush=True)
                else:
                    # Auto: dùng ngay kết quả bình chọn đã có (không ép embed lại -> không khựng)
                    new_msg = ""
                    if fr.quality_ok and fr.best is not None and fr.best.accepted:
                        ev = session.record(fr.best, when, source="webcam_auto")
                        if ev is not None and ev.status != "ĐÃ ĐIỂM DANH":
                            new_msg = f"{ev.status}: {ev.name} ({ev.similarity:.2f})"
                            print(new_msg, flush=True)
                if new_msg:
                    message = new_msg
                    message_until = now + 3.0
                if show:
                    vis = draw_overlay(frame, fr, session, system.threshold,
                                       message if now < message_until else "", auto, args.time, fps=fps_ema)
                    cv2.imshow(WINDOW_TITLE, vis)
                    cv2.waitKey(1)

            if args.max_seconds > 0 and (time.time() - t_start) >= args.max_seconds:
                break
    finally:
        cam.stop()
        cap.release()
        if show:
            cv2.destroyAllWindows()

    out_dir = Path(args.out) if args.out else (cfg["_paths"]["outputs"] / "attendance" / args.session_name)
    csv_paths = session.export_csv(out_dir)
    xlsx_path = session.export_excel(out_dir)
    print(f"\nPhiên {session.session_name}: {frame_count} khung hình đã xử lý | {session.counts()} | "
          f"người lạ: {session.unknown_count()}")
    print(f"Đã xuất: {csv_paths[0]} | {csv_paths[1]} | {xlsx_path}")
    if args.stats:
        s = realtime.stats_summary()
        print(f"[stats] frames={s['frames']} | detect={s['detect_calls']} lần (TB {s['avg_detect_ms']:.1f} ms) | "
              f"embed={s['embed_calls']} lần (TB {s['avg_embed_ms']:.1f} ms) | "
              f"xử lý TB {s['avg_total_ms']:.1f} ms/khung (~{s['avg_fps']:.1f} FPS) | "
              f"FPS hiển thị ~{fps_ema:.1f}")


if __name__ == "__main__":
    main()
