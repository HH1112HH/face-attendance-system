"""Giao diện chấm công có nút bấm (Tkinter) — thân thiện, tiếng Việt, không cần ghi nhớ phím.

Quy tắc chấm công (theo configs/default.yaml):
  - Lần đầu trong ngày = Giờ vào: ≤ 09:15 CÓ MẶT, muộn hơn ĐI TRỄ.
  - Các lần bấm sau = Giờ về: trước 16:55 VỀ SỚM (nhắc nộp giấy xin ra cổng), từ 16:55 VỀ ĐÚNG GIỜ.
  - Tự động BẬT trong khung 07:00–09:00, TẮT ngoài khung (chỉ chấm thủ công bằng nút/SPACE).

Chạy trực tiếp:
  .venv\\Scripts\\python.exe -X utf8 scripts\\attendance_gui.py --session-name phien_gui
hoặc dùng cờ --gui của attendance_webcam.py (tham số giống nhau, xem `add_common_args`).

Nút bấm:
  📷 Điểm danh        : chốt điểm danh bằng khung hình hiện tại (embed mới + bình chọn đa khung)
  🔄 Tự động BẬT/TẮT  : bật/tắt chế độ ghi nhận tự động
  📂 Mở thư mục báo cáo: mở thư mục chứa CSV/Excel của phiên
  ⏹ Thoát             : dừng và xuất báo cáo CSV + Excel
Phím tắt vẫn dùng được: SPACE / A / Q (giống chế độ cửa sổ OpenCV).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tkinter as tk  # noqa: E402
from tkinter import ttk  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402

from scripts.attendance_webcam import (add_common_args, build_pipeline,  # noqa: E402
                                       open_camera, when_of)
from src.attendance import AutoSchedule  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.notify import (chime_enabled, outcome_status, play_chime,  # noqa: E402
                        should_chime)
from src.overlay import draw_overlay  # noqa: E402
from src.realtime import LatestFrameCamera, perform_checkin  # noqa: E402

# Màu sắc giao diện
BG = "#f4f6fb"           # nền chung
BG_VIDEO = "#151821"     # nền vùng video
PANEL = "#ffffff"        # nền khối thông tin
TEXT = "#26303b"
MUTED = "#6b7683"
GREEN = "#2e7d32"
GREEN_D = "#1b5e20"
RED = "#c0392b"
RED_D = "#922b21"
ORANGE_ON = "#ef6c00"
ORANGE_OFF = "#cfd6df"
BLUE = "#1565c0"

STATUS_COLORS = {"CÓ MẶT": GREEN, "ĐI TRỄ": "#e67e22", "VẮNG": "#95a5a6",
                 "VỀ SỚM": RED, "VỀ ĐÚNG GIỜ": GREEN}


def build_register_command(db_path, camera: int, flip: bool = False,
                           frozen: bool = False, exe_path: Optional[str] = None,
                           project_root: Optional[Path] = None) -> list:
    """Tạo lệnh mở giao diện đăng ký khuôn mặt.

    - Chạy từ mã nguồn: gọi Python chạy `scripts/register_gui.py`.
    - Chạy từ bản đóng gói (.exe): gọi `DangKyKhuonMat.exe` nằm cạnh file thực thi.
    Trả về list rỗng nếu là bản đóng gói nhưng không tìm thấy file .exe đi kèm.
    """
    common = ["--db", str(db_path), "--camera", str(int(camera))]
    if frozen:
        base = Path(exe_path).resolve().parent if exe_path else Path(sys.executable).resolve().parent
        for name in ("DangKyKhuonMat.exe", "register_gui.exe"):
            exe = base / name
            if exe.exists():
                cmd = [str(exe)] + common
                if flip:
                    cmd.append("--flip")
                return cmd
        return []
    root = Path(project_root) if project_root else PROJECT_ROOT
    cmd = [sys.executable, "-X", "utf8", str(root / "scripts" / "register_gui.py")] + common
    if flip:
        cmd.append("--flip")
    return cmd


class AttendanceApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.realtime, self.session, self.system, self.cfg, _ = build_pipeline(args)
        self.threshold = float(self.system.threshold)
        self.db_path = (Path(args.db) if args.db
                        else self.cfg["_paths"]["outputs"] / "db" / "face_db.npz")
        self._register_proc: Optional[subprocess.Popen] = None
        self.chime_on = chime_enabled(self.cfg)

        cap = open_camera(args.camera)
        if cap is None:
            raise RuntimeError("Không mở được webcam. Kiểm tra kết nối / quyền truy cập camera.")
        self.cap = cap
        self.cam = LatestFrameCamera(cap)
        self.cam.start()

        self.last_seq = -1
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.fr: Optional[object] = None
        a_cfg = self.cfg["attendance"]
        # Auto theo khung giờ (mặc định 07:00–09:00 tự bật); --auto = bật thủ công từ đầu
        self.sched = AutoSchedule(str(a_cfg.get("auto_window_start", "07:00")),
                                  str(a_cfg.get("auto_window_end", "09:00")),
                                  manual=True if args.auto else None)
        self.auto = self.sched.current(when_of(args))
        self.last_auto = 0.0
        self.t_start = time.time()
        self.fps_ema = 0.0
        self.t_prev: Optional[float] = None
        self.message = ""
        self.message_until = 0.0
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._running = True
        self._frames = 0

        self._build_ui()
        self._set_auto_button_state()
        self.root.after(40, self._tick)

    # ------------------------------------------------------------- UI ------
    def _build_ui(self) -> None:
        self.root = tk.Tk()
        self.root.title("Chấm công khuôn mặt — SCRFD + ArcFace (GUI)")
        self.root.geometry("1340x800")
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_quit)
        for key in ("a", "A", "q", "Q", "space", "Return", "KP_Enter"):
            self.root.bind(f"<KeyPress-{key}>", self._on_key)

        # --- vùng video (trái) ---
        left = tk.Frame(self.root, bg=BG_VIDEO, padx=10, pady=10)
        left.pack(side="left", fill="both", expand=True)
        self.video_lbl = tk.Label(left, bg=BG_VIDEO, text="Đang mở camera...", fg="#ffffff",
                                  font=("Segoe UI", 13))
        self.video_lbl.pack(expand=True)

        # --- bảng điều khiển (phải) ---
        right = tk.Frame(self.root, bg=BG, width=560, padx=16, pady=14)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="CHẤM CÔNG KHUÔN MẶT", bg=BG, fg=TEXT,
                 font=("Segoe UI", 16, "bold")).pack(anchor="w")
        tk.Label(right, text="SCRFD + ArcFace — nhận diện và điểm danh tự động",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 10))

        tk.Label(right, text="Thông tin phiên", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.lbl_session = tk.Label(right, bg=BG, fg=TEXT, justify="left",
                                    font=("Segoe UI", 11, "bold"), anchor="w")
        self.lbl_session.pack(anchor="w", fill="x", pady=(0, 10))
        self._update_session_label()

        btns = tk.Frame(right, bg=BG)
        btns.pack(fill="x", pady=(0, 12))
        style = {"font": ("Segoe UI", 11, "bold"), "relief": "flat", "bd": 0,
                 "cursor": "hand2", "takefocus": 0, "activeforeground": "white"}
        btn_big = {"font": ("Segoe UI", 13, "bold"), "relief": "flat", "bd": 0,
                   "cursor": "hand2", "takefocus": 0, "activeforeground": "white"}
        self.btn_checkin = tk.Button(btns, text="📷  Điểm danh\n(SPACE)", bg=GREEN, fg="white",
                                     activebackground=GREEN_D, command=self._on_checkin, **btn_big)
        self.btn_checkin.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=4)
        self.btn_auto = tk.Button(btns, bg=ORANGE_OFF, fg="#34495e",
                                  activebackground="#b7c0cb", command=self._on_toggle_auto, **style)
        self.btn_auto.grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=4)
        self.btn_register = tk.Button(btns, text="🖊️  Đăng ký khuôn mặt", bg="#e8f0fe", fg=BLUE,
                                      activebackground="#c9daf8", command=self._on_open_register, **style)
        self.btn_register.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=4)
        self.btn_reload = tk.Button(btns, text="🔄  Nạp lại DB", bg="#eceff4", fg=TEXT,
                                    activebackground="#d9dee7", command=self._on_reload_db, **style)
        self.btn_reload.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=4)
        self.btn_open = tk.Button(btns, text="📂  Mở thư mục báo cáo", bg="#eceff4", fg=TEXT,
                                  activebackground="#d9dee7", command=self._on_open_folder, **style)
        self.btn_open.grid(row=2, column=0, sticky="ew", padx=(0, 4), pady=4)
        self.btn_quit = tk.Button(btns, text="⏹  Thoát (Q)", bg=RED, fg="white",
                                  activebackground=RED_D, command=self._on_quit, **style)
        self.btn_quit.grid(row=2, column=1, sticky="ew", padx=(4, 0), pady=4)
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)

        self.lbl_stats = tk.Label(right, bg=PANEL, fg=TEXT, anchor="w",
                                  font=("Segoe UI", 10), padx=10, pady=6)
        self.lbl_stats.pack(fill="x", pady=(0, 6))
        self.lbl_counts = tk.Label(right, bg=PANEL, fg=TEXT, anchor="w",
                                   font=("Segoe UI", 10, "bold"), padx=10, pady=6)
        self.lbl_counts.pack(fill="x", pady=(0, 6))
        self.lbl_message = tk.Label(right, bg="#fff6e5", fg="#b26a00", anchor="w",
                                    wraplength=510, justify="left",
                                    font=("Segoe UI", 10, "bold"), padx=10, pady=6)
        self.lbl_message.pack(fill="x", pady=(0, 10))
        self._refresh_status()

        tk.Label(right, text="Danh sách điểm danh", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w")
        table = tk.Frame(right, bg=BG)
        table.pack(fill="both", expand=True, pady=(2, 6))
        cols = ("ma", "ten", "vao", "tt", "ve", "tve", "sim")
        self.tree = ttk.Treeview(table, columns=cols, show="headings", height=6)
        for cid, text, wid, anchor in (("ma", "Mã", 52, "w"), ("ten", "Họ và tên", 120, "w"),
                                       ("vao", "Giờ vào", 58, "center"),
                                       ("tt", "Trạng thái", 80, "center"),
                                       ("ve", "Giờ về", 58, "center"),
                                       ("tve", "Tình trạng về", 88, "center"),
                                       ("sim", "Sim", 48, "e")):
            self.tree.heading(cid, text=text)
            self.tree.column(cid, width=wid, anchor=anchor, stretch=False)
        vsb = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        for name, color in STATUS_COLORS.items():
            self.tree.tag_configure(name, foreground=color)
        self.tree.tag_configure("unknown", foreground=MUTED)
        self._refresh_table()

        tk.Label(right, text="Nhật ký phiên", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(4, 2))
        self.log = tk.Text(right, height=5, bg="#10151c", fg="#c7d3e0", wrap="word",
                           state="disabled", font=("Consolas", 9), relief="flat", padx=8, pady=6,
                           highlightthickness=0)
        self.log.pack(fill="both")
        self._log(f"Đã khởi động phiên '{self.session.session_name}' — DB: {len(self.session.employees)} người; "
                  f"ngưỡng {self.threshold:.2f}", print_too=True)
        self._log(f"Quy tắc: vào ≤ {self.session.late_after.strftime('%H:%M')} = CÓ MẶT, muộn hơn = ĐI TRỄ; "
                  f"bấm về trước {self.session.leave_grace.strftime('%H:%M')} = VỀ SỚM (nhắc nộp giấy ra cổng).")
        self._log(f"Auto tự bật trong khung {self.sched.window_start}–{self.sched.window_end}, "
                  f"ngoài khung chỉ chấm thủ công (nút 📷 / SPACE).")
        self._log(f"Tự động ban đầu: {'BẬT' if self.auto else 'TẮT'} "
                  f"(giờ {when_of(self.args).strftime('%H:%M')}).")
        # SPACE luôn = Điểm danh kể cả khi một nút bấm đang giữ focus (tránh kích hoạt nhầm nút khác)
        self._bind_keys_widgets(self.root)
        self.root.after(200, self.root.focus_force)

    def _bind_keys_widgets(self, widget) -> None:
        """Gắn phím tắt SPACE/Enter vào mọi nút để phím luôn có tác dụng dù nút đang giữ focus."""
        for child in widget.winfo_children():
            if isinstance(child, (tk.Button, ttk.Button, ttk.Treeview)):
                child.bind("<KeyPress-space>", self._on_key)
                child.bind("<KeyPress-Return>", self._on_key)
            self._bind_keys_widgets(child)

    # ------------------------------------------------------- cập nhật ------
    def _set_auto_button_state(self) -> None:
        if self.auto:
            self.btn_auto.configure(text="🔄  Tự động: BẬT\n(nhấn A để tắt)", bg=ORANGE_ON, fg="white",
                                    activebackground="#c25700")
        else:
            self.btn_auto.configure(text="🔄  Tự động: TẮT\n(nhấn A để bật)", bg=ORANGE_OFF, fg="#34495e",
                                    activebackground="#b7c0cb")

    def _update_session_label(self) -> None:
        when = "giờ cố định " + self.args.time if self.args.time else "giờ thực"
        s = self.session
        self.lbl_session.configure(
            text=f"• Phiên: {s.session_name}  |  Ngày: {s.session_date} — {when}\n"
                 f"• Làm việc: {s.work_start.strftime('%H:%M')}–{s.leave_at.strftime('%H:%M')} "
                 f"(trễ sau {s.late_after.strftime('%H:%M')}, về đúng giờ từ {s.leave_grace.strftime('%H:%M')})\n"
                 f"• Tự động: {self.sched.window_start}–{self.sched.window_end}  |  "
                 f"Đã đăng ký: {len(s.employees)} người")

    def _refresh_table(self) -> None:
        rows = self.session.summary()
        for item in self.tree.get_children():
            self.tree.delete(item)
        for r in rows:
            early = r["Tình trạng về"] == "VỀ SỚM"
            tag = "VỀ SỚM" if early else r["Trạng thái"]
            self.tree.insert("", "end", values=(r["Mã"], r["Họ và tên"], r["Giờ vào"] or "—",
                                                 r["Trạng thái"], r["Giờ về"] or "—",
                                                 r["Tình trạng về"] or "—", r["Similarity"]),
                             tags=(tag,))

    def _refresh_status(self) -> None:
        c = self.session.counts()
        fps_txt = f"{self.fps_ema:.1f}" if self.fps_ema > 0 else "—"
        lat = self.fr.latency_ms if self.fr is not None else 0.0
        self.lbl_stats.configure(text=f"FPS: {fps_txt}   |   xử lý: {lat:.0f} ms/khung   |   "
                                      f"khung: {self._frames}   |   ngưỡng: {self.threshold:.2f}")
        self.lbl_counts.configure(
            text=f"✅ Có mặt: {c['CÓ MẶT']}   ⏰ Đi trễ: {c['ĐI TRỄ']}   "
                 f"🏃 Về sớm: {c['VỀ SỚM']}   👻 Người lạ: {self.session.unknown_count()}")

    def _announce(self, text: str, seconds: float = 3.0) -> None:
        self.message = text
        self.message_until = time.time() + seconds
        self.lbl_message.configure(text=text)

    def _log(self, text: str, print_too: bool = False) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {text}"
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        lines = int(self.log.index("end-1c").split(".")[0])
        if lines > 200:
            self.log.delete("1.0", "100.0")
        self.log.see("end")
        self.log.configure(state="disabled")
        if print_too:
            print(line, flush=True)

    def _update_video(self, frame: np.ndarray, fr, now: float) -> None:
        vis = draw_overlay(frame, fr, self.session, self.threshold,
                           self.message if now < self.message_until else "",
                           self.auto, self.args.time, fps=self.fps_ema)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((760, 570), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(img)
        self.video_lbl.configure(image=self._photo)

    # ------------------------------------------------------- vòng lặp -----
    def _tick(self) -> None:
        if not self._running:
            return
        item = self.cam.latest(after_seq=self.last_seq, timeout=0.2)
        if item is not None:
            self.last_seq, frame, _ts = item
            self._frames += 1
            now = time.time()
            if self.t_prev is not None:
                dt = now - self.t_prev
                if dt > 1e-6:
                    inst = 1.0 / dt
                    self.fps_ema = inst if self.fps_ema <= 0 else 0.9 * self.fps_ema + 0.1 * inst
            self.t_prev = now
            if self.args.flip:
                frame = cv2.flip(frame, 1)
            self.frame = frame
            when = when_of(self.args)
            # Auto tự bật trong khung 07:00–09:00, tự tắt ngoài khung (trừ khi bật thủ công)
            new_auto = self.sched.current(when)
            if new_auto != self.auto:
                self.auto = new_auto
                self._set_auto_button_state()
                text = (f"Tự động {'BẬT' if self.auto else 'TẮT'} theo khung "
                        f"{self.sched.window_start}–{self.sched.window_end}")
                self._log(text, print_too=True)
                self._announce(text, 2.5)
            self.fr = self.realtime.process(frame)

            # tự động điểm danh: chỉ ghi lượt VÀO cho người chưa điểm danh (không ép embed lại)
            if self.auto and (now - self.last_auto) >= self.args.auto_interval:
                self.last_auto = now
                if (self.fr.quality_ok and self.fr.best is not None
                        and self.fr.best.accepted and self.fr.best.person_id):
                    ev = self.session.record_auto(self.fr.best, when, source="webcam_auto")
                    if ev is not None:
                        chimed = self._maybe_chime(ev.status)
                        text = f"{ev.status}: {ev.name} ({ev.similarity:.2f})"
                        self._log(f"Tự động: {text}{' 🔔' if chimed else ''}", print_too=True)
                        self._announce(text)
                        self._refresh_table()

            if self.args.max_seconds > 0 and (now - self.t_start) >= self.args.max_seconds:
                self.root.after(0, self._on_quit)
                return

            self._update_video(frame, self.fr, now)
            self._refresh_status()
        elif self.cam.failed:
            self._log("Camera đã ngừng truyền khung hình — đang đóng phiên.")
            self.root.after(0, self._on_quit)
            return
        self.root.after(40, self._tick)

    # ------------------------------------------------------- hành động ----
    def _maybe_chime(self, status: Optional[str]) -> bool:
        """Kêu chuông 'ting' nếu trạng thái là sự kiện tích cực (CÓ MẶT / VỀ ĐÚNG GIỜ)."""
        if self.chime_on and should_chime(status):
            play_chime()
            return True
        return False

    def _on_checkin(self) -> None:
        if not self._running:
            return
        self.root.focus_set()                 # trả focus về cửa sổ chính để SPACE luôn = Điểm danh
        n0 = len(self.session.events)
        msg = perform_checkin(self.realtime, self.session, self.frame, when_of(self.args),
                              ignore_quality=self.args.ignore_quality)
        chimed = self._maybe_chime(outcome_status(self.session, n0))
        self._log(f"Điểm danh tay: {msg}{' 🔔' if chimed else ''}", print_too=True)
        self._announce(msg)
        self._refresh_table()
        self._refresh_status()

    def _on_toggle_auto(self) -> None:
        self.root.focus_set()
        self.auto = self.sched.toggle(when_of(self.args))
        self._set_auto_button_state()
        self._log(f"Tự động (thủ công): {'BẬT' if self.auto else 'TẮT'}", print_too=True)
        self._announce(f"Tự động: {'BẬT' if self.auto else 'TẮT'}")

    def _on_open_register(self) -> None:
        """Mở giao diện đăng ký khuôn mặt (register_gui.py hoặc DangKyKhuonMat.exe) ở cửa sổ riêng."""
        self.root.focus_set()
        if self._register_proc is not None and self._register_proc.poll() is None:
            self._log("Giao diện đăng ký khuôn mặt đang mở sẵn (đợi vài giây để model khởi động).")
            self._announce("Giao diện đăng ký đang mở — xem cửa sổ 'Đăng ký khuôn mặt'")
            return
        cmd = build_register_command(self.db_path, self.args.camera, bool(self.args.flip),
                                     frozen=bool(getattr(sys, "frozen", False)),
                                     exe_path=sys.executable)
        if not cmd:
            self._log("Không tìm thấy DangKyKhuonMat.exe cạnh ứng dụng — hãy đặt 2 file .exe cùng thư mục.",
                      print_too=True)
            self._announce("Thiếu DangKyKhuonMat.exe cạnh ứng dụng")
            return
        try:
            self._register_proc = subprocess.Popen(cmd)
        except Exception as exc:  # pragma: no cover - hiếm khi xảy ra
            self._log(f"Không mở được giao diện đăng ký: {exc}", print_too=True)
            return
        self._log("Đang mở giao diện đăng ký khuôn mặt (mất 3–5 giây khởi động model)… "
                  "Đăng ký xong bấm 🔄 Nạp lại DB để nhận người mới.", print_too=True)
        self._announce("Đang mở giao diện đăng ký khuôn mặt…")

    def _on_reload_db(self) -> None:
        """Nạp lại FaceDatabase từ file (sau khi đăng ký / xóa người ở cửa sổ đăng ký)."""
        self.root.focus_set()
        if not self.db_path.exists():
            self._log(f"Không tìm thấy DB {self.db_path} — giữ nguyên DB đang dùng.")
            self._announce("Không tìm thấy file DB")
            return
        db = FaceDatabase.load(self.db_path)
        if len(db) == 0:
            self._log("DB rỗng — giữ nguyên DB đang dùng.")
            self._announce("DB rỗng — không nạp")
            return
        self.realtime.system.db = db
        self.system.db = db
        self.session.employees = [{"person_id": e["person_id"], "name": e.get("name", e["person_id"])}
                                  for e in db.info()]
        self._update_session_label()
        self._refresh_table()
        self._log(f"Đã nạp lại DB: {len(db)} người ({', '.join(db.person_ids)}).", print_too=True)
        self._announce(f"Đã nạp lại DB: {len(db)} người")

    def _on_open_folder(self) -> None:
        self.root.focus_set()
        out_dir = (Path(self.args.out) if self.args.out
                   else self.cfg["_paths"]["outputs"] / "attendance" / self.args.session_name)
        out_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(str(out_dir))
        self._log(f"Đã mở thư mục báo cáo: {out_dir}")

    def _on_key(self, event=None) -> Optional[str]:
        key = getattr(event, "keysym", "")
        if key in ("space", "Return", "KP_Enter"):
            self._on_checkin()
            return "break"
        if key in ("a", "A"):
            self._on_toggle_auto()
            return "break"
        if key in ("q", "Q"):
            self._on_quit()
            return "break"
        return None

    def _on_quit(self, event=None) -> None:
        if not self._running:
            return
        self._running = False
        self.cam.stop()
        self.cap.release()
        out_dir = (Path(self.args.out) if self.args.out
                   else self.cfg["_paths"]["outputs"] / "attendance" / self.args.session_name)
        csv_paths = self.session.export_csv(out_dir)
        xlsx_path = self.session.export_excel(out_dir)
        print(f"\nPhiên {self.session.session_name}: {self._frames} khung hình đã xử lý | "
              f"{self.session.counts()} | người lạ: {self.session.unknown_count()}")
        print(f"Đã xuất: {csv_paths[0]} | {csv_paths[1]} | {xlsx_path}", flush=True)
        if self.args.stats:
            s = self.realtime.stats_summary()
            print(f"[stats] frames={s['frames']} | detect={s['detect_calls']} lần (TB {s['avg_detect_ms']:.1f} ms) | "
                  f"embed={s['embed_calls']} lần (TB {s['avg_embed_ms']:.1f} ms) | "
                  f"xử lý TB {s['avg_total_ms']:.1f} ms/khung (~{s['avg_fps']:.1f} FPS)", flush=True)
        self._log("Đã xuất CSV + Excel và đóng phiên.")
        self.root.destroy()


def run_gui(args: argparse.Namespace) -> int:
    try:
        app = AttendanceApp(args)
    except Exception as exc:  # hiển thị lỗi khởi động rõ ràng
        print(f"Không khởi động được giao diện: {exc}", flush=True)
        return 1
    app.root.mainloop()
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Chấm công bằng webcam — giao diện có nút bấm (Tkinter)")
    add_common_args(ap, "phien_gui")
    args = ap.parse_args()
    sys.exit(run_gui(args))


if __name__ == "__main__":
    main()
