"""Ứng dụng hợp nhất (Tkinter) — 1 cửa sổ duy nhất gồm 2 tab: Chấm công & Đăng ký khuôn mặt.

Trước đây chấm công và đăng ký là 2 file .exe riêng, mỗi app tự nạp model + mở camera.
Nay chỉ còn MỘT ứng dụng (`ChamCongKhuonMat.exe`):
  - Thanh tiêu đề trên cùng: logo + tên ứng dụng + 2 nút chuyển tab
    "📷 Chấm công" và "🖊️ Đăng ký khuôn mặt".
  - Dùng chung 1 model SCRFD + ArcFace, 1 luồng camera (đã lật gương theo config) và 1 DB
    khuôn mặt => tiết kiệm RAM/CPU, đổi tab không phải chờ khởi động lại model.
  - Chỉ tab đang hiển thị mới chạy nhận diện: ở tab Chấm công là `RecognitionWorker` chạy
    nền; khi sang tab Đăng ký, worker dừng hẳn để nhường CPU cho SCRFD xem trước + chụp ảnh
    (không bao giờ gọi model đồng thời từ 2 luồng).
  - Đăng ký / xóa người ở tab Đăng ký -> tab Chấm công tự cập nhật DB ngay (không cần mở
    app riêng hay bấm nạp lại). Lần đầu chưa có DB, ứng dụng mở sẵn tab Đăng ký để tạo DB.

Chạy từ mã nguồn:
  .venv\\Scripts\\python.exe -X utf8 scripts\\app_gui.py --session-name sang --time 08:30
Chạy bản đóng gói: ChamCongKhuonMat.exe (trong dist\\FaceAttendanceApp\\).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tkinter as tk  # noqa: E402
from tkinter import messagebox  # noqa: E402
from PIL import ImageTk  # noqa: E402

from scripts.attendance_gui import AttendanceApp, BG, BLUE, MUTED, TEXT  # noqa: E402
from scripts.attendance_webcam import add_common_args, open_camera, resolve_mirror  # noqa: E402
from scripts.register_gui import RegisterApp  # noqa: E402
from src.assets import load_logo_rgba, set_window_icon  # noqa: E402
from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.face_engine import FaceEngine  # noqa: E402
from src.notify import chime_enabled  # noqa: E402
from src.realtime import LatestFrameCamera  # noqa: E402

WINDOW_TITLE = "Hệ thống chấm công khuôn mặt — SCRFD + ArcFace"
APP_TITLE = "HỆ THỐNG CHẤM CÔNG KHUÔN MẶT"
APP_SUBTITLE = "SCRFD + ArcFace — chấm công & đăng ký khuôn mặt trong một ứng dụng"
TABS = ("attendance", "register")


def pick_start_tab(requested: Optional[str], db_count: int) -> str:
    """Chọn tab mở đầu: chưa có người trong DB thì luôn mở tab Đăng ký để tạo DB trước."""
    if db_count <= 0:
        return "register"
    if requested in ("attendance", "register"):
        return requested
    return "attendance"


class FaceAttendanceApp:
    """Cửa sổ ứng dụng duy nhất: quản lý model/camera/DB dùng chung + điều phối 2 tab."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cfg = load_config(getattr(args, "config", None))
        # Chốt chế độ gương camera 1 lần cho cả 2 tab (config realtime.mirror, --flip/--no-flip)
        self.args.flip = resolve_mirror(self.args, self.cfg)
        rt_cfg = self.cfg.get("realtime", {}) or {}
        cv2.setNumThreads(max(1, int(rt_cfg.get("cv_threads", 2))))
        onnx_threads = int(getattr(args, "threads", None)
                           if getattr(args, "threads", None) is not None
                           else rt_cfg.get("onnx_threads", 6))

        # --- DB dùng chung (có thể chưa tồn tại ở lần chạy đầu -> tab Đăng ký tạo mới) ---
        self.db_path = (Path(args.db) if getattr(args, "db", None)
                        else self.cfg["_paths"]["outputs"] / "db" / "face_db.npz")
        self.db = FaceDatabase.load(self.db_path) if self.db_path.exists() else FaceDatabase()

        # --- model dùng chung: nạp + warmup 1 lần ---
        print("Đang khởi động model SCRFD + ArcFace ...", flush=True)
        self.engine = FaceEngine(model_name=self.cfg["model"]["name"],
                                 root=self.cfg["_paths"]["models"],
                                 det_size=self.cfg["model"]["det_size"],
                                 providers=self.cfg["model"]["providers"],
                                 allowed_modules=self.cfg["model"]["allowed_modules"],
                                 intra_op_threads=onnx_threads)
        det_size = int(args.det_size if getattr(args, "det_size", None) is not None
                       else rt_cfg.get("det_size", 320))
        det_size_far = max(det_size, int(rt_cfg.get("det_size_far", 640)))
        self.engine.warmup(sorted({det_size, det_size_far, int(self.cfg["model"]["det_size"])}))

        # --- camera dùng chung: đọc + lật gương ở thread riêng ---
        cap = open_camera(int(getattr(args, "camera", 0)))
        if cap is None:
            raise RuntimeError("Không mở được webcam. Kiểm tra kết nối / quyền truy cập camera.")
        self.cap = cap
        self.cam = LatestFrameCamera(cap, mirror=bool(self.args.flip))
        self.cam.start()
        self.chime_on = chime_enabled(self.cfg)

        self._running = True
        self._t_start = time.time()
        self._tick_id: Optional[str] = None
        self.current: Optional[str] = None
        self.attendance: Optional[AttendanceApp] = None
        self.register: Optional[RegisterApp] = None
        self.tab_btns = {}

        self._build_root()
        # 2 tab dùng chung root / engine / camera / DB
        self.att_frame = tk.Frame(self.body, bg=BG)
        self.reg_frame = tk.Frame(self.body, bg=BG)
        self.attendance = AttendanceApp(self, self.att_frame)
        self.register = RegisterApp(self, self.reg_frame)

        # Tab mở đầu: --tab auto (mặc định) -> Chấm công nếu DB đã có người, ngược lại Đăng ký;
        # DB rỗng/chưa có thì luôn mở tab Đăng ký trước để tạo DB.
        start = pick_start_tab(getattr(args, "tab", "auto"), len(self.db))
        self.show_tab(start, force=True)
        self._tick_id = self.root.after(15, self._tick)
        self.root.after(200, self.root.focus_force)

    # ------------------------------------------------------- giao diện -----
    def _build_root(self) -> None:
        self.root = tk.Tk()
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1340x830")
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self._icon_photo = set_window_icon(self.root)       # logo ở thanh tiêu đề / taskbar

        # --- thanh trên cùng: logo + tên ứng dụng + 2 nút chuyển tab ---
        top = tk.Frame(self.root, bg="#ffffff", padx=14, pady=6)
        top.pack(side="top", fill="x")
        tk.Frame(self.root, bg="#d9dee7", height=1).pack(side="top", fill="x")
        self._logo_photo = None
        logo = load_logo_rgba(42)
        if logo is not None:
            self._logo_photo = ImageTk.PhotoImage(logo)
            tk.Label(top, image=self._logo_photo, bg="#ffffff").pack(side="left", padx=(0, 10))
        head = tk.Frame(top, bg="#ffffff")
        head.pack(side="left", fill="x", expand=True)
        tk.Label(head, text=APP_TITLE, bg="#ffffff", fg=TEXT,
                 font=("Segoe UI", 14, "bold")).pack(anchor="w")
        tk.Label(head, text=APP_SUBTITLE, bg="#ffffff", fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w")

        nav = tk.Frame(top, bg="#ffffff")
        nav.pack(side="right")
        for key, text in (("attendance", "📷  Chấm công"),
                          ("register", "🖊️  Đăng ký khuôn mặt")):
            b = tk.Button(nav, text=text, font=("Segoe UI", 11, "bold"), relief="flat", bd=0,
                          cursor="hand2", takefocus=0, padx=14, pady=8,
                          command=lambda k=key: self.show_tab(k))
            b.pack(side="left", padx=(6, 0))
            self.tab_btns[key] = b

        self.body = tk.Frame(self.root, bg=BG)
        self.body.pack(side="top", fill="both", expand=True)

        # Phím tắt dùng chung: chỉ chuyển cho tab đang hiển thị (gõ chữ ở tab Đăng ký không bị lẫn)
        for key in ("a", "A", "m", "M", "q", "Q", "space", "Return", "KP_Enter"):
            self.root.bind(f"<KeyPress-{key}>", self._on_key)
        # Bấm chuột ra ngoài 2 ô nhập (Mã NV, Họ tên) khi ở tab Đăng ký -> thoát nhập liệu để SPACE chụp ảnh
        self.root.bind("<ButtonPress-1>", self._on_global_click, add="+")

    def _refresh_tab_styles(self) -> None:
        for key, btn in self.tab_btns.items():
            if key == self.current:
                btn.configure(bg=BLUE, fg="white", activebackground="#0d47a1", activeforeground="white")
            else:
                btn.configure(bg="#e8edf5", fg=TEXT, activebackground="#d5deea", activeforeground=TEXT)

    def show_tab(self, name: str, force: bool = False) -> None:
        """Chuyển tab trong cùng cửa sổ; tạm dừng nhận diện của tab cũ, bật tab mới."""
        if name not in TABS:
            name = "attendance"
        if not force and name == self.current:
            self.root.focus_set()
            return
        prev = self.current
        if prev == "attendance" and self.attendance is not None:
            self.attendance.on_hide()
        elif prev == "register" and self.register is not None:
            self.register.on_hide()
        if prev is not None:
            (self.att_frame if prev == "attendance" else self.reg_frame).pack_forget()
        self.current = name
        frame = self.att_frame if name == "attendance" else self.reg_frame
        frame.pack(fill="both", expand=True)
        self._refresh_tab_styles()
        view = self.attendance if name == "attendance" else self.register
        view.on_show()

    # ------------------------------------------------------- sự kiện -------
    def _on_key(self, event=None):
        """Điều phối phím tắt cho tab đang hiển thị (attendance: SPACE/A/M/Q; register: SPACE, M)."""
        if self.current == "attendance":
            return self.attendance._on_key(event)
        if self.current == "register":
            key = getattr(event, "keysym", "")
            if key in ("m", "M") and self.attendance is not None:
                self.attendance._on_toggle_mirror()     # camera dùng chung: lật gương cả 2 tab
                return "break"
            return self.register._on_key(event)
        return None

    def _on_global_click(self, event=None):
        """Bấm chuột ra ngoài ô nhập ở tab Đăng ký -> trả focus về cửa sổ để SPACE = Chụp ảnh."""
        if self.current == "register" and self.register is not None:
            return self.register._on_global_click(event)
        return None

    def on_db_changed(self, db_path, db: FaceDatabase, source: Optional[str] = None) -> None:
        """DB dùng chung thay đổi (đăng ký/xóa/đổi DB/nạp lại) -> đồng bộ cả 2 tab."""
        self.db_path = Path(db_path)
        self.db = db
        if self.register is not None:
            self.register.db = db
            self.register.db_path = Path(db_path)
            if source != "register":
                self.register._refresh_people()
        if self.attendance is not None:
            self.attendance.apply_db(self.db_path, self.db)

    # ------------------------------------------------------- vòng lặp -----
    def _tick(self) -> None:
        if not self._running:
            return
        max_seconds = float(getattr(self.args, "max_seconds", 0.0) or 0.0)
        if max_seconds > 0 and (time.time() - self._t_start) >= max_seconds:
            self.quit()
            return
        if self.current == "attendance" and self.attendance is not None:
            self.attendance._tick()
        elif self.current == "register" and self.register is not None:
            self.register._tick()
        if self._running:
            self._tick_id = self.root.after(15, self._tick)

    def quit(self) -> None:
        """Đóng ứng dụng: dừng nhận diện, xuất báo cáo phiên, nhả camera và đóng cửa sổ."""
        if not self._running:
            return
        self._running = False
        if self._tick_id is not None:
            try:
                self.root.after_cancel(self._tick_id)
            except Exception:
                pass
            self._tick_id = None
        if self.attendance is not None:
            self.attendance.shutdown()
        if self.register is not None:
            print(f"Đóng tab Đăng ký: {self.register._frames} khung hình | "
                  f"DB: {self.register.db_path} ({len(self.register.db)} người)", flush=True)
        try:
            self.cam.stop()
            self.cam.join(timeout=1.5)
        except Exception:
            pass
        try:
            self.cap.release()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Hệ thống chấm công khuôn mặt — 1 ứng dụng gồm Chấm công + Đăng ký khuôn mặt")
    add_common_args(ap, "phien_gui")
    ap.add_argument("--count", type=int, default=None,
                    help="Số ảnh cần chụp khi đăng ký (mặc định theo config: 5)")
    ap.add_argument("--countdown", type=float, default=2.0,
                    help="Giây đếm ngược trước khi chụp ảnh đăng ký (mặc định 2.0)")
    ap.add_argument("--tab", choices=("auto", "attendance", "register"), default="auto",
                    help="Tab mở đầu tiên (auto: Chấm công nếu DB đã có người, ngược lại Đăng ký)")
    return ap


def run_app(args: argparse.Namespace) -> int:
    try:
        app = FaceAttendanceApp(args)
    except Exception as exc:  # hiển thị lỗi khởi động rõ ràng (kể cả bản .exe không có console)
        print(f"Không khởi động được ứng dụng: {exc}", flush=True)
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Lỗi khởi động", str(exc))
            root.destroy()
        except Exception:
            pass
        return 1
    app.root.mainloop()
    return 0


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    sys.exit(run_app(args))


if __name__ == "__main__":
    main()
