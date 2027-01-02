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
Phím tắt vẫn dùng được: SPACE / A / M (lật gương camera) / Q (giống chế độ cửa sổ OpenCV).

Luồng xử lý: camera đọc + lật gương ở thread riêng (`LatestFrameCamera`) → nhận diện chạy ở
thread riêng (`RecognitionWorker`) → giao diện chỉ vẽ khung camera mới nhất kèm kết quả mới
nhất, không bao giờ chờ SCRFD/ArcFace nên video luôn mượt.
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
from src.assets import load_logo_rgba, set_window_icon  # noqa: E402
from src.attendance import AutoSchedule  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.guidance import LEVEL_INFO, LEVEL_OK, LEVEL_WARN, frame_guidance  # noqa: E402
from src.notify import (chime_enabled, outcome_status, play_chime,  # noqa: E402
                        should_chime)
from src.overlay import draw_overlay  # noqa: E402
from src.realtime import LatestFrameCamera, RecognitionWorker, perform_checkin  # noqa: E402

VIDEO_W, VIDEO_H = 760, 570      # kích thước vùng hiển thị video trong giao diện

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
# Màu nền/chữ của dòng hướng dẫn theo mức độ (info / warn / ok)
GUIDE_COLORS = {LEVEL_INFO: ("#e8f0fe", BLUE), LEVEL_WARN: ("#fff3e0", "#b26a00"),
                LEVEL_OK: ("#e8f5e9", GREEN_D)}


def build_register_command(db_path, camera: int, flip: bool = False,
                           frozen: bool = False, exe_path: Optional[str] = None,
                           project_root: Optional[Path] = None) -> list:
    """Tạo lệnh mở giao diện đăng ký khuôn mặt.

    - Chạy từ mã nguồn: gọi Python chạy `scripts/register_gui.py`.
    - Chạy từ bản đóng gói (.exe): gọi `DangKyKhuonMat.exe` nằm cạnh file thực thi.
    Trả về list rỗng nếu là bản đóng gói nhưng không tìm thấy file .exe đi kèm.
    """
    common = ["--db", str(db_path), "--camera", str(int(camera))]
    # register_gui mặc định lật gương theo config; truyền cờ rõ ràng để khớp trạng thái app chấm công
    flip_flag = "--flip" if flip else "--no-flip"
    if frozen:
        base = Path(exe_path).resolve().parent if exe_path else Path(sys.executable).resolve().parent
        for name in ("DangKyKhuonMat.exe", "register_gui.exe"):
            exe = base / name
            if exe.exists():
                return [str(exe)] + common + [flip_flag]
        return []
    root = Path(project_root) if project_root else PROJECT_ROOT
    cmd = [sys.executable, "-X", "utf8", str(root / "scripts" / "register_gui.py")] + common
    return cmd + [flip_flag]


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
        # Camera đọc + lật gương ở thread riêng: mọi nơi (nhận diện, ROI, điểm danh tay, video)
        # dùng chung khung đã lật. args.flip đã được build_pipeline chốt theo config/--no-flip.
        self.cam = LatestFrameCamera(cap, mirror=bool(getattr(args, "flip", False)))
        self.cam.start()
        # Nhận diện chạy ở thread riêng: giao diện không bao giờ chờ SCRFD/ArcFace -> video mượt.
        # max_fps=12: đủ nhạy để nhận ra khuôn mặt mới (<0.1 s) nhưng không đốt CPU liên tục.
        self.worker = RecognitionWorker(self.realtime, self.cam, max_fps=12)
        self.worker.start()

        self.last_seq = -1              # số thứ tự khung camera mới nhất đã vẽ
        self.last_result_seq = -1       # số thứ tự kết quả nhận diện mới nhất đã xử lý
        self._last_status_refresh = 0.0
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
        self._guide_text: Optional[str] = None
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._running = True
        self._frames = 0

        self._build_ui()
        self._set_auto_button_state()
        self.root.after(15, self._tick)

    # ------------------------------------------------------------- UI ------
    def _build_ui(self) -> None:
        self.root = tk.Tk()
        self.root.title("Chấm công khuôn mặt — SCRFD + ArcFace (GUI)")
        self.root.geometry("1340x800")
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_quit)
        self._icon_photo = set_window_icon(self.root)       # logo ở thanh tiêu đề / taskbar
        for key in ("a", "A", "m", "M", "q", "Q", "space", "Return", "KP_Enter"):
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

        # Đầu bảng điều khiển: logo ứng dụng + tiêu đề
        header = tk.Frame(right, bg=BG)
        header.pack(fill="x", pady=(0, 8))
        self._logo_photo = None
        _logo = load_logo_rgba(58)
        if _logo is not None:
            self._logo_photo = ImageTk.PhotoImage(_logo)
            tk.Label(header, image=self._logo_photo, bg=BG).pack(side="left", padx=(0, 12))
        head_txt = tk.Frame(header, bg=BG)
        head_txt.pack(side="left", fill="x", expand=True)
        tk.Label(head_txt, text="CHẤM CÔNG KHUÔN MẶT", bg=BG, fg=TEXT,
                 font=("Segoe UI", 16, "bold")).pack(anchor="w")
        tk.Label(head_txt, text="SCRFD + ArcFace — nhận diện và điểm danh tự động",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w")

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
        # Dòng hướng dẫn động theo trạng thái khung hình (đưa mặt vào khung / giữ yên / đã chấm công…)
        self.lbl_guide = tk.Label(right, bg="#e8f0fe", fg=BLUE, anchor="w", wraplength=510,
                                  justify="left", font=("Segoe UI", 11, "bold"), padx=10, pady=8)
        self.lbl_guide.pack(fill="x", pady=(0, 6))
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
        self._log(f"Camera: {'gương (lật ngang)' if self.args.flip else 'không lật'} — "
                  f"nhấn M để đổi; nhận diện chạy ở luồng riêng để video luôn mượt.")
        if getattr(self.realtime, "roi_cfg", None):
            self._log("Đưa khuôn mặt vào KHUNG CHĂM CÔNG ở giữa camera — khuôn mặt ngoài khung "
                      "bị bỏ qua (không ảnh hưởng khi có người đi qua / xếp hàng phía sau).")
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
        guide = frame_guidance(self.fr, self.session, self.auto, self.threshold)
        if guide.text != self._guide_text:
            self._guide_text = guide.text
            bg, fg = GUIDE_COLORS.get(guide.level, GUIDE_COLORS[LEVEL_INFO])
            self.lbl_guide.configure(text=guide.text, bg=bg, fg=fg)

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
        # Thu nhỏ bằng OpenCV (nhanh gấp nhiều lần PIL LANCZOS) rồi mới chuyển sang ảnh Tk
        small = cv2.resize(vis, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(img)
        self.video_lbl.configure(image=self._photo)

    # ------------------------------------------------------- vòng lặp -----
    def _handle_new_result(self, fr, now: float) -> None:
        """Xử lý kết quả nhận diện mới (trên luồng giao diện): auto theo giờ + ghi tự động."""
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
        # tự động điểm danh: chỉ ghi lượt VÀO cho người chưa điểm danh (không ép embed lại)
        if self.auto and (now - self.last_auto) >= self.args.auto_interval:
            self.last_auto = now
            if (fr.quality_ok and fr.best is not None
                    and fr.best.accepted and fr.best.person_id):
                ev = self.session.record_auto(fr.best, when, source="webcam_auto")
                if ev is not None:
                    chimed = self._maybe_chime(ev.status)
                    text = f"{ev.status}: {ev.name} ({ev.similarity:.2f})"
                    self._log(f"Tự động: {text}{' 🔔' if chimed else ''}", print_too=True)
                    self._announce(text)
                    self._refresh_table()

    def _tick(self) -> None:
        if not self._running:
            return
        now = time.time()
        # 1) Kết quả nhận diện mới nhất từ luồng riêng (không chờ model -> không khựng video)
        res = self.worker.latest_result()
        if res is not None and res[0] > self.last_result_seq:
            self.last_result_seq, _rframe, _rts, fr = res
            self.fr = fr
            self._handle_new_result(fr, now)

        # 2) Vẽ khung camera mới nhất (kể cả khi model còn đang xử lý khung trước)
        item = self.cam.latest(after_seq=self.last_seq, timeout=0)
        if item is not None:
            self.last_seq, frame, _ts = item
            self._frames += 1
            if self.t_prev is not None:
                dt = now - self.t_prev
                if dt > 1e-6:
                    inst = 1.0 / dt
                    self.fps_ema = inst if self.fps_ema <= 0 else 0.9 * self.fps_ema + 0.1 * inst
            self.t_prev = now
            self.frame = frame
            fr_view = self.fr if self.fr is not None else self.realtime.idle_result(frame.shape)
            self._update_video(frame, fr_view, now)
            # Cập nhật chữ/FPS ~5 lần/giây để không tốn thời gian vẽ giao diện mỗi khung
            if now - self._last_status_refresh >= 0.2:
                self._last_status_refresh = now
                self._refresh_status()
        elif self.cam.failed and not self.worker.is_alive():
            self._log("Camera đã ngừng truyền khung hình — đang đóng phiên.")
            self.root.after(0, self._on_quit)
            return
        if self.worker.error is not None:
            self._log(f"Lỗi luồng nhận diện: {self.worker.error} — đang đóng phiên.", print_too=True)
            self.root.after(0, self._on_quit)
            return
        if self.args.max_seconds > 0 and (now - self.t_start) >= self.args.max_seconds:
            self.root.after(0, self._on_quit)
            return
        self.root.after(15, self._tick)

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

    def _on_toggle_mirror(self) -> None:
        """Lật gương camera (như soi gương) khi đang chạy — phím M."""
        self.root.focus_set()
        self.args.flip = not bool(getattr(self.args, "flip", False))
        self.cam.mirror = self.args.flip
        text = "Camera: gương (lật ngang)" if self.args.flip else "Camera: không lật"
        self._log(text, print_too=True)
        self._announce(text)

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
        if key in ("m", "M"):
            self._on_toggle_mirror()
            return "break"
        if key in ("q", "Q"):
            self._on_quit()
            return "break"
        return None

    def _on_quit(self, event=None) -> None:
        if not self._running:
            return
        self._running = False
        self.worker.stop()
        self.cam.stop()
        self.worker.join(timeout=1.5)
        self.cam.join(timeout=1.5)
        self.cap.release()
        out_dir = (Path(self.args.out) if self.args.out
                   else self.cfg["_paths"]["outputs"] / "attendance" / self.args.session_name)
        csv_paths = self.session.export_csv(out_dir)
        xlsx_path = self.session.export_excel(out_dir)
        print(f"\nPhiên {self.session.session_name}: {self._frames} khung hiển thị / "
              f"{self.worker.processed} khung nhận diện | "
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
