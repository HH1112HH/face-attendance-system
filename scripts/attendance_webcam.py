"""Chấm công realtime qua webcam: nhấn SPACE để điểm danh, 'a' bật/tắt tự động, 'm' lật gương, 'q' thoát.

Luồng xử lý tối ưu (xem src/realtime.py):
  - Camera đọc ở thread riêng, chỉ giữ khung MỚI NHẤT và lật gương sẵn (mặc định theo
    `realtime.mirror`; tắt bằng `--no-flip`) — không xử lý khung cũ, không trễ/khựng.
  - Nhận diện (SCRFD + ArcFace) chạy ở thread riêng (`RecognitionWorker`); vòng vẽ video chỉ
    đọc kết quả mới nhất, không bao giờ chờ model -> video mượt theo nhịp camera.
  - Khung hướng dẫn (ROI, mục `roi` trong config): chỉ đưa khuôn mặt vào khung giữa ảnh mới được
    nhận diện; khuôn mặt ngoài khung (người đi qua / xếp hàng phía sau) bị bỏ qua hoàn toàn.
  - SCRFD chỉ chạy mỗi `det_interval` khung (det_size 320); giữa các khung dùng IoU tracking.
  - ArcFace chỉ chạy khi có track mới / sau `rec_interval` khung / lúc chốt điểm danh.
  - Kết quả chốt được bình chọn qua `vote_frames` khung gần nhất (mặc định 3).
  - Không có ai trong khung -> hiện lời nhắc đưa khuôn mặt vào khung; bấm điểm danh khi trống
    không ghi gì (không ghi nhầm "người lạ").

Quy tắc chấm công (theo configs/default.yaml):
  - Lần đầu trong ngày = Giờ vào: ≤ 09:15 CÓ MẶT, muộn hơn ĐI TRỄ.
  - Các lần bấm sau = Giờ về: trước 16:55 VỀ SỚM (nhắc nộp giấy xin ra cổng), từ 16:55 VỀ ĐÚNG GIỜ.
  - Chế độ tự động luôn BẬT trong khung 07:00–09:00, tự TẮT ngoài khung (chỉ chấm thủ công).

Ví dụ:
  .venv\\Scripts\\python.exe -X utf8 he_thong_cham_cong\\scripts\\attendance_webcam.py ^
      --session-name demo_webcam --time 08:30
  (bỏ --time để dùng giờ thực; --max-seconds 10 để tự thoát sau 10 giây, tiện chạy thử;
   thêm --stats để in thống kê tốc độ khi thoát; thêm --gui để dùng giao diện nút bấm Tkinter)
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

from src.attendance import (AttendanceSession, AttendanceSystem, AutoSchedule,  # noqa: E402
                            DEFAULT_EARLY_LEAVE_NOTE, FrameRecognition)
from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.face_engine import FaceEngine  # noqa: E402
from src.notify import chime_enabled, outcome_status, play_chime, should_chime  # noqa: E402
from src.overlay import draw_overlay  # noqa: E402
from src.realtime import (LatestFrameCamera, RecognitionWorker, build_realtime,  # noqa: E402
                          build_realtime_params, perform_checkin)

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


def add_common_args(ap: argparse.ArgumentParser, default_session: str) -> None:
    """Các tham số dùng chung cho cả chế độ cửa sổ và GUI."""
    ap.add_argument("--db", type=str, default=None)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--session-name", type=str, default=default_session)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--date", type=str, default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--time", type=str, default=None, help="Giờ cố định HH:MM (chế độ demo)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--auto", action="store_true",
                    help="Bật thủ công chế độ tự động ngay từ đầu (mặc định auto tự theo khung giờ 07:00–09:00)")
    ap.add_argument("--auto-interval", type=float, default=1.5)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--flip", action=argparse.BooleanOptionalAction, default=None,
                    help="Lật ngang ảnh camera như gương (mặc định theo config realtime.mirror: BẬT; "
                         "dùng --no-flip để tắt)")
    ap.add_argument("--ignore-quality", action="store_true", help="Bỏ qua cảnh báo chất lượng")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Tự thoát sau N giây (0 = không giới hạn)")
    ap.add_argument("--det-size", type=int, default=None, help="Kích thước SCRFD realtime (mặc định theo config: 320)")
    ap.add_argument("--det-interval", type=int, default=None, help="Cứ N khung chạy phát hiện 1 lần (mặc định 2)")
    ap.add_argument("--rec-interval", type=int, default=None, help="Mỗi track chỉ trích embedding lại sau N khung (mặc định 6)")
    ap.add_argument("--vote-frames", type=int, default=None, help="Số khung bình chọn khi chốt điểm danh (mặc định 3)")
    ap.add_argument("--threads", type=int, default=None, help="Số luồng CPU cho ONNX Runtime (mặc định theo config: 6)")
    ap.add_argument("--no-vote", action="store_true", help="Tắt bình chọn đa khung (chỉ dùng kết quả mới nhất)")
    ap.add_argument("--no-roi", action="store_true",
                    help="Tắt khung hướng dẫn ROI (nhận diện toàn khung hình như cũ — để so sánh/chẩn đoán)")
    ap.add_argument("--stats", action="store_true", help="In thống kê tốc độ khi kết thúc")


def resolve_mirror(args, cfg) -> bool:
    """Lật gương camera: ưu tiên cờ dòng lệnh (--flip/--no-flip), mặc định theo config realtime.mirror."""
    flip = getattr(args, "flip", None)
    if flip is None:
        return bool((cfg.get("realtime") or {}).get("mirror", True))
    return bool(flip)


def build_attendance_runtime(args, cfg, engine, db):
    """Dựng (realtime, session, system, rt_kwargs) từ config + engine + DB đã nạp sẵn.

    Dùng chung cho `build_pipeline` (chế độ cửa sổ OpenCV) và ứng dụng GUI hợp nhất
    (`scripts/app_gui.py`): ở GUI, engine + camera được tạo 1 lần rồi dùng chung cho cả
    tab Chấm công lẫn tab Đăng ký khuôn mặt.
    """
    tcfg = cfg["thresholds"]
    rt_cfg = cfg.get("realtime", {}) or {}
    det_size = int(args.det_size if getattr(args, "det_size", None) is not None
                   else rt_cfg.get("det_size", 320))
    det_size_far = max(det_size, int(rt_cfg.get("det_size_far", 640)))
    system = AttendanceSystem(
        engine, db,
        threshold=args.threshold if getattr(args, "threshold", None) is not None else tcfg["cosine"],
        min_det_score=tcfg["min_det_score"], min_face_px=tcfg["min_face_px"],
        blur_threshold=tcfg["blur_laplacian"], dark_threshold=tcfg.get("dark_brightness", 0.0),
        auto_brighten=True, enhance_gamma=tcfg.get("enhance_gamma", 2.2))
    rt_kwargs = build_realtime_params(
        rt_cfg, det_size=det_size, det_size_far=det_size_far,
        det_interval=getattr(args, "det_interval", None),
        rec_interval=getattr(args, "rec_interval", None),
        vote_frames=1 if getattr(args, "no_vote", False) else getattr(args, "vote_frames", None))
    # Khung hướng dẫn (ROI): mục `roi` trong config; --no-roi để tắt khi cần so sánh
    roi_cfg = dict(cfg.get("roi", {}) or {})
    if getattr(args, "no_roi", False):
        roi_cfg["enabled"] = False
    realtime = build_realtime(system, rt_cfg, roi=roi_cfg, **rt_kwargs)

    a = cfg["attendance"]
    cooldown = 0 if getattr(args, "time", None) else int(a["cooldown_seconds"])
    session = AttendanceSession(session_date=args.date, employees=db.info(),
                                work_start=a["work_start"], late_after=a["late_after"],
                                cooldown_seconds=cooldown, session_name=args.session_name,
                                leave_at=a.get("leave_at", "17:00"),
                                leave_grace=a.get("leave_grace", "16:55"),
                                early_leave_note=a.get("early_leave_note", DEFAULT_EARLY_LEAVE_NOTE))
    return realtime, session, system, rt_kwargs


def build_pipeline(args):
    """Nạp cấu hình, DB, model và trả (realtime, session, system, cfg, rt_kwargs)."""
    cfg = load_config(args.config)
    args.flip = resolve_mirror(args, cfg)          # chốt chế độ gương camera cho cả GUI/cửa sổ
    rt_cfg = cfg.get("realtime", {}) or {}
    det_size = int(args.det_size if args.det_size is not None else rt_cfg.get("det_size", 320))
    det_size_far = max(det_size, int(rt_cfg.get("det_size_far", 640)))
    onnx_threads = int(args.threads if args.threads is not None else rt_cfg.get("onnx_threads", 6))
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
    realtime, session, system, rt_kwargs = build_attendance_runtime(args, cfg, engine, db)
    return realtime, session, system, cfg, rt_kwargs


def when_of(args) -> datetime:
    if args.time:
        hh, mm = [int(x) for x in args.time.split(":")[:2]]
        return datetime.strptime(args.date, "%Y-%m-%d").replace(hour=hh, minute=mm)
    return datetime.now()


def main() -> None:
    ap = argparse.ArgumentParser(description="Chấm công bằng webcam")
    add_common_args(ap, "phien_webcam")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--gui", action="store_true", help="Mở giao diện nút bấm (Tkinter) thay cho cửa sổ phím tắt")
    args = ap.parse_args()

    if args.gui:
        from scripts.attendance_gui import run_gui  # import muộn: tkinter chỉ cần khi dùng GUI
        run_gui(args)
        return

    realtime, session, system, cfg, _ = build_pipeline(args)
    chime_on = chime_enabled(cfg)

    cap = open_camera(args.camera)
    if cap is None:
        print("Không mở được webcam. Kiểm tra kết nối / quyền truy cập camera.")
        sys.exit(1)
    cam = LatestFrameCamera(cap, mirror=bool(args.flip))
    cam.start()
    worker = RecognitionWorker(realtime, cam, max_fps=12)
    worker.start()

    show = not args.no_window
    if show:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, 960, 720)

    a_cfg = cfg["attendance"]
    # Auto theo khung giờ (mặc định 07:00–09:00 tự bật); --auto = bật thủ công ngay từ đầu
    sched = AutoSchedule(str(a_cfg.get("auto_window_start", "07:00")),
                         str(a_cfg.get("auto_window_end", "09:00")),
                         manual=True if args.auto else None)
    auto = sched.current(when_of(args))
    _w0 = when_of(args)
    print(f"Tự động ban đầu: {'BẬT' if auto else 'TẮT'} "
          f"(khung {sched.window_start}–{sched.window_end}, giờ {_w0.strftime('%H:%M')})", flush=True)
    print(f"Camera: {'gương (lật ngang)' if args.flip else 'không lật'} — nhấn M để đổi | "
          f"nhận diện chạy ở luồng riêng, video vẽ mượt theo nhịp camera", flush=True)
    t_start = time.time()
    last_auto = 0.0
    message = ""
    message_until = 0.0
    frame_count = 0
    last_seq = -1
    last_result_seq = -1
    fr = realtime.idle_result()
    frame = None
    fps_ema = 0.0
    t_prev: Optional[float] = None

    try:
        while True:
            now = time.time()
            item = cam.latest(after_seq=last_seq, timeout=0.01)
            got_frame = item is not None
            if got_frame:
                last_seq, frame, _ts = item
                frame_count += 1
                if t_prev is not None:
                    dt = now - t_prev
                    if dt > 1e-6:
                        inst = 1.0 / dt
                        fps_ema = inst if fps_ema <= 0 else 0.9 * fps_ema + 0.1 * inst
                t_prev = now

            when = when_of(args)
            # Auto tự bật trong khung 07:00–09:00, tự tắt ngoài khung (trừ khi bật thủ công)
            new_auto = sched.current(when)
            if new_auto != auto:
                auto = new_auto
                message = f"Auto {'ON' if auto else 'OFF'}"
                message_until = now + 2.0
                print(f"Tự động {'BẬT' if auto else 'TẮT'} theo khung "
                      f"{sched.window_start}–{sched.window_end}", flush=True)

            # Kết quả nhận diện mới nhất từ luồng riêng (không bao giờ chờ model)
            res = worker.latest_result()
            new_result = False
            if res is not None and res[0] > last_result_seq:
                last_result_seq = res[0]
                fr = res[3]
                new_result = True
                # Auto: chỉ ghi lượt VÀO cho người chưa điểm danh (không ép embed lại)
                if auto and (now - last_auto) >= args.auto_interval:
                    last_auto = now
                    if fr.quality_ok and fr.best is not None and fr.best.accepted:
                        ev = session.record_auto(fr.best, when, source="webcam_auto")
                        if ev is not None:
                            chimed = chime_on and should_chime(ev.status)
                            if chimed:
                                play_chime()
                            message = f"{ev.status}: {ev.name} ({ev.similarity:.2f})"
                            message_until = now + 3.0
                            print(message + (" 🔔" if chimed else ""), flush=True)

            if show and frame is not None and (got_frame or new_result):
                vis = draw_overlay(frame, fr, session, system.threshold,
                                   message if now < message_until else "", auto, args.time, fps=fps_ema)
                cv2.imshow(WINDOW_TITLE, vis)
            key = cv2.waitKey(1) & 0xFF if show else -1
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                auto = sched.toggle(when)
                message = f"Auto {'ON' if auto else 'OFF'}"
                message_until = now + 2.0
                print(f"Tự động (thủ công): {'BẬT' if auto else 'TẮT'}", flush=True)
            elif key in (ord("m"), ord("M")):
                cam.mirror = not bool(cam.mirror)
                message = "Camera guong (lat ngang)" if cam.mirror else "Camera khong lat"
                message_until = now + 2.0
                print(f"Camera: {'gương (lật ngang)' if cam.mirror else 'không lật'}", flush=True)
            elif key in (ord("s"), ord(" "), 13) and frame is not None:
                # Chốt thủ công (SPACE/S): buộc detect + trích embedding mới rồi bình chọn
                n0 = len(session.events)
                new_msg = perform_checkin(realtime, session, frame, when,
                                          ignore_quality=args.ignore_quality)
                chimed = chime_on and should_chime(outcome_status(session, n0))
                if chimed:
                    play_chime()          # ting khi CÓ MẶT / VỀ ĐÚNG GIỜ (im khi trễ / về sớm / người lạ)
                print(new_msg + (" 🔔" if chimed else ""), flush=True)
                message = new_msg
                message_until = now + 3.0

            if worker.error is not None:
                print(f"Lỗi luồng nhận diện: {worker.error}", flush=True)
                break
            if cam.failed and not got_frame and not worker.is_alive():
                break
            if args.max_seconds > 0 and (time.time() - t_start) >= args.max_seconds:
                break
    finally:
        worker.stop()
        cam.stop()
        worker.join(timeout=1.5)
        cam.join(timeout=1.5)
        cap.release()
        if show:
            cv2.destroyAllWindows()

    out_dir = Path(args.out) if args.out else (cfg["_paths"]["outputs"] / "attendance" / args.session_name)
    csv_paths = session.export_csv(out_dir)
    xlsx_path = session.export_excel(out_dir)
    print(f"\nPhiên {session.session_name}: {frame_count} khung hiển thị / {worker.processed} khung nhận diện | "
          f"{session.counts()} | người lạ: {session.unknown_count()}")
    print(f"Đã xuất: {csv_paths[0]} | {csv_paths[1]} | {xlsx_path}")
    if args.stats:
        s = realtime.stats_summary()
        print(f"[stats] frames={s['frames']} | detect={s['detect_calls']} lần (TB {s['avg_detect_ms']:.1f} ms) | "
              f"embed={s['embed_calls']} lần (TB {s['avg_embed_ms']:.1f} ms) | "
              f"xử lý TB {s['avg_total_ms']:.1f} ms/khung (~{s['avg_fps']:.1f} FPS) | "
              f"FPS hiển thị ~{fps_ema:.1f}")


if __name__ == "__main__":
    main()
