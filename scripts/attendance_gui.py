"""Giao diện chấm công (Tkinter) — một phần của ứng dụng hợp nhất `scripts/app_gui.py`.

Quy tắc chấm công (theo configs/default.yaml):
  - Lần đầu trong ngày = Giờ vào: ≤ 09:15 CÓ MẶT, muộn hơn ĐI TRỄ.
  - Các lần bấm sau = Giờ về: trước 16:55 VỀ SỚM (nhắc nộp giấy xin ra cổng), từ 16:55 VỀ ĐÚNG GIỜ.
  - Tự động BẬT trong khung 07:00–09:00, TẮT ngoài khung (chỉ chấm thủ công bằng nút/SPACE).

Kiến trúc: `scripts/app_gui.py` tạo 1 cửa sổ duy nhất gồm thanh tiêu đề + 2 tab
"Chấm công" và "Đăng ký khuôn mặt", dùng chung 1 model SCRFD+ArcFace và 1 luồng camera.
Lớp `AttendanceApp` ở đây chỉ dựng phần giao diện chấm công và chạy nhận diện khi tab này
đang được chọn (camera đọc + lật gương ở `LatestFrameCamera`; nhận diện ở `RecognitionWorker`).

Nút bấm:
  📷 Điểm danh        : chốt điểm danh bằng khung hình hiện tại (embed mới + bình chọn đa khung)
  🔄 Tự động BẬT/TẮT  : bật/tắt chế độ ghi nhận tự động
  📂 Mở thư mục báo cáo: mở thư mục chứa CSV/Excel của phiên
  🖊️ Đăng ký khuôn mặt: chuyển sang tab đăng ký trong CÙNG ứng dụng
  ⏹ Thoát             : dừng và xuất báo cáo CSV + Excel
Phím tắt (khi đang ở tab Chấm công): SPACE/Enter = điểm danh, A = tự động, M = lật gương, Q = thoát.
"""
from __future__ import annotations

import os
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

from scripts.attendance_webcam import build_attendance_runtime, when_of  # noqa: E402
from src.attendance import AutoSchedule  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.guidance import LEVEL_INFO, LEVEL_OK, LEVEL_WARN, frame_guidance  # noqa: E402
from src.notify import outcome_status, play_chime, should_chime  # noqa: E402
from src.overlay import draw_overlay  # noqa: E402
from src.realtime import RecognitionWorker, perform_checkin  # noqa: E402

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

NO_DB_VIDEO_MSG = ("Chưa có dữ liệu khuôn mặt\n"
                   "Hãy đăng ký ở tab «Đăng ký khuôn mặt»")


class AttendanceApp:
    """Tab Chấm công trong ứng dụng hợp nhất (dùng chung engine + camera với tab Đăng ký)."""

    def __init__(self, app, parent) -> None:
        self.app = app
        self.args = app.args
        self.root = app.root                   # cửa sổ Tk dùng chung của ứng dụng
        self.cfg = app.cfg
        self.chime_on = app.chime_on
        self.db_path = Path(app.db_path)
        self.cam = app.cam                     # luồng camera dùng chung (đã lật gương theo config)
        self.realtime = None
        self.session = None
        self.system = None
        self.worker: Optional[RecognitionWorker] = None
        self.total_processed = 0
        self.threshold = float((self.cfg.get("thresholds") or {}).get("cosine", 0.4))
        self.sched: Optional[AutoSchedule] = None
        self.auto = False
        self.ready = False
        self.last_seq = -1              # số thứ tự khung camera mới nhất đã vẽ
        self.last_result_seq = -1       # số thứ tự kết quả nhận diện mới nhất đã xử lý
        self._last_status_refresh = 0.0
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.fr: Optional[object] = None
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

        self._build_ui(parent)
        self._set_ready(False)

    # ------------------------------------------------------------- UI ------
    def _build_ui(self, parent) -> None:
        self.container = parent
        # --- vùng video (trái) ---
        left = tk.Frame(parent, bg=BG_VIDEO, padx=10, pady=10)
        left.pack(side="left", fill="both", expand=True)
        self.video_lbl = tk.Label(left, bg=BG_VIDEO, text="Đang mở camera...", fg="#ffffff",
                                  font=("Segoe UI", 13))
        self.video_lbl.pack(expand=True)

        # --- bảng điều khiển (phải) ---
        right = tk.Frame(parent, bg=BG, width=560, padx=16, pady=12)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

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

        tk.Label(right, text="Nhật ký phiên", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(4, 2))
        self.log = tk.Text(right, height=5, bg="#10151c", fg="#c7d3e0", wrap="word",
                           state="disabled", font=("Consolas", 9), relief="flat", padx=8, pady=6,
                           highlightthickness=0)
        self.log.pack(fill="both")
        # SPACE luôn = Điểm danh kể cả khi một nút bấm đang giữ focus (tránh kích hoạt nhầm nút khác)
        self._bind_keys_widgets(parent)

    def _set_ready(self, ready: bool) -> None:
        """Bật/tắt phần chấm công tuỳ theo DB đã có người hay chưa."""
        self.ready = bool(ready)
        state = "normal" if self.ready else "disabled"
        for b in (self.btn_checkin, self.btn_auto, self.btn_open, self.btn_reload):
            b.configure(state=state)
        if self.ready:
            self.last_seq = -1
            self.last_result_seq = -1
            self.fr = None
            self.t_prev = None
            self.fps_ema = 0.0
            self.last_auto = 0.0
            self._guide_text = None
            self._last_status_refresh = 0.0
            self.t_start = time.time()
            self._set_auto_button_state()
            self._update_session_label()
            self._refresh_table()
            self._refresh_status()
        else:
            self._stop_worker()
            self._photo = None
            self.video_lbl.configure(image="", text=NO_DB_VIDEO_MSG)
            self.lbl_session.configure(
                text="Chưa có dữ liệu khuôn mặt trong DB — hãy đăng ký ở tab «Đăng ký khuôn mặt».")
            self.lbl_stats.configure(text="FPS: —   |   xử lý: —   |   khung: 0   |   ngưỡng: —")
            self.lbl_counts.configure(text="DB chưa có người — chưa thể chấm công")
            self.lbl_guide.configure(
                text="Bước 1: mở tab «Đăng ký khuôn mặt» để đăng ký ít nhất 1 người. "
                     "Bước 2: quay lại đây để chấm công.",
                bg="#e8f0fe", fg=BLUE)
            self.lbl_message.configure(text="")
            self._guide_text = None
            for item in self.tree.get_children():
                self.tree.delete(item)

    def _bind_keys_widgets(self, widget) -> None:
        """Gắn phím tắt SPACE/Enter vào mọi nút để phím luôn có tác dụng dù nút đang giữ focus."""
        for child in widget.winfo_children():
            if isinstance(child, (tk.Button, ttk.Button, ttk.Treeview)):
                child.bind("<KeyPress-space>", self._on_key)
                child.bind("<KeyPress-Return>", self._on_key)
            self._bind_keys_widgets(child)

    # ------------------------------------------------------- khởi tạo -----
    def _init_runtime(self, db: FaceDatabase) -> None:
        """Dựng luồng nhận diện + phiên chấm công lần đầu khi DB đã có người."""
        rt, session, system, _ = build_attendance_runtime(
            self.args, self.cfg, self.app.engine, db)
        self.realtime, self.session, self.system = rt, session, system
        self.threshold = float(system.threshold)
        a_cfg = self.cfg["attendance"]
        # Auto theo khung giờ (mặc định 07:00–09:00 tự bật); --auto = bật thủ công từ đầu
        self.sched = AutoSchedule(str(a_cfg.get("auto_window_start", "07:00")),
                                  str(a_cfg.get("auto_window_end", "09:00")),
                                  manual=True if getattr(self.args, "auto", False) else None)
        self.auto = self.sched.current(when_of(self.args))
        self._set_ready(True)
        self._log_intro()

    def _log_intro(self) -> None:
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

    def apply_db(self, db_path, db: FaceDatabase) -> None:
        """Đồng bộ DB dùng chung: khởi tạo nhận diện nếu vừa có người, hoặc nạp lại danh sách."""
        self.db_path = Path(db_path)
        if db is None or len(db) == 0:
            self.realtime = None
            self.session = None
            self.system = None
            self._set_ready(False)
            return
        if self.ready and self.realtime is not None:
            self.realtime.system.db = db
            self.system.db = db
            self.session.employees = [{"person_id": e["person_id"], "name": e.get("name", e["person_id"])}
                                      for e in db.info()]
            self._update_session_label()
            self._refresh_table()
            self._refresh_status()
            return
        self._init_runtime(db)

    def on_show(self) -> None:
        """Được ứng dụng gọi khi người dùng chuyển sang tab Chấm công."""
        self.root.focus_set()
        self.apply_db(self.app.db_path, self.app.db)
        if self.ready and (self.worker is None or not self.worker.is_alive()):
            self.last_seq = -1
            self.last_result_seq = -1
            self.worker = RecognitionWorker(self.realtime, self.cam, max_fps=12)
            self.worker.start()

    def on_hide(self) -> None:
        """Rời tab Chấm công: dừng luồng nhận diện để nhường CPU/model cho tab Đăng ký."""
        self._stop_worker()

    def _stop_worker(self) -> None:
        w = self.worker
        if w is not None:
            w.stop()
            w.join(timeout=2.0)
            self.total_processed += int(getattr(w, "processed", 0) or 0)
            self.worker = None

    # ------------------------------------------------------- cập nhật ------
    def _set_auto_button_state(self) -> None:
        if self.auto:
            self.btn_auto.configure(text="🔄  Tự động: BẬT\n(nhấn A để tắt)", bg=ORANGE_ON, fg="white",
                                    activebackground="#c25700")
        else:
            self.btn_auto.configure(text="🔄  Tự động: TẮT\n(nhấn A để bật)", bg=ORANGE_OFF, fg="#34495e",
                                    activebackground="#b7c0cb")

    def _update_session_label(self) -> None:
        if self.session is None:
            return
        s = self.session
        when = "giờ cố định " + self.args.time if self.args.time else "giờ thực"
        self.lbl_session.configure(
            text=f"• Phiên: {s.session_name}  |  Ngày: {s.session_date} — {when}\n"
                 f"• Làm việc: {s.work_start.strftime('%H:%M')}–{s.leave_at.strftime('%H:%M')} "
                 f"(trễ sau {s.late_after.strftime('%H:%M')}, về đúng giờ từ {s.leave_grace.strftime('%H:%M')})\n"
                 f"• Tự động: {self.sched.window_start}–{self.sched.window_end}  |  "
                 f"Đã đăng ký: {len(s.employees)} người")

    def _refresh_table(self) -> None:
        if self.session is None:
            return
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
        if not getattr(self, "ready", True) or self.session is None:
            return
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
        """Một bước cập nhật giao diện (ứng dụng gọi ~15 ms/lần khi tab này đang hiển thị)."""
        if not self._running or not self.ready or self.worker is None:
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
            self._log("Camera đã ngừng truyền khung hình — đang đóng ứng dụng.")
            self.root.after(0, self._on_quit)
            return
        if self.worker.error is not None:
            self._log(f"Lỗi luồng nhận diện: {self.worker.error} — đang đóng ứng dụng.", print_too=True)
            self.root.after(0, self._on_quit)
            return

    # ------------------------------------------------------- hành động ----
    def _maybe_chime(self, status: Optional[str]) -> bool:
        """Kêu chuông 'ting' nếu trạng thái là sự kiện tích cực (CÓ MẶT / VỀ ĐÚNG GIỜ)."""
        if self.chime_on and should_chime(status):
            play_chime()
            return True
        return False

    def _on_checkin(self) -> None:
        if not self._running or not self.ready or self.session is None:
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
        if not self.ready or self.sched is None:
            return
        self.auto = self.sched.toggle(when_of(self.args))
        self._set_auto_button_state()
        self._log(f"Tự động (thủ công): {'BẬT' if self.auto else 'TẮT'}", print_too=True)
        self._announce(f"Tự động: {'BẬT' if self.auto else 'TẮT'}")

    def _on_toggle_mirror(self) -> None:
        """Lật gương camera (như soi gương) khi đang chạy — phím M (áp dụng cho cả 2 tab)."""
        self.root.focus_set()
        self.args.flip = not bool(getattr(self.args, "flip", False))
        self.cam.mirror = self.args.flip
        text = "Camera: gương (lật ngang)" if self.args.flip else "Camera: không lật"
        self._log(text, print_too=True)
        self._announce(text)

    def _on_open_register(self) -> None:
        """Chuyển sang tab Đăng ký khuôn mặt trong CÙNG ứng dụng (không mở cửa sổ riêng)."""
        self.root.focus_set()
        app = getattr(self, "app", None)
        if app is not None:
            app.show_tab("register")

    def _on_reload_db(self) -> None:
        """Nạp lại FaceDatabase từ file (sau khi đăng ký / xóa người ở tab Đăng ký)."""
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
        if not getattr(self, "ready", True) and hasattr(self, "apply_db"):
            self.apply_db(self.db_path, db)
        else:
            self.realtime.system.db = db
            self.system.db = db
            self.session.employees = [{"person_id": e["person_id"], "name": e.get("name", e["person_id"])}
                                      for e in db.info()]
            self._update_session_label()
            self._refresh_table()
        self._log(f"Đã nạp lại DB: {len(db)} người ({', '.join(db.person_ids)}).", print_too=True)
        self._announce(f"Đã nạp lại DB: {len(db)} người")
        app = getattr(self, "app", None)
        if app is not None and hasattr(app, "on_db_changed"):
            app.on_db_changed(self.db_path, db, source="attendance")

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
        app = getattr(self, "app", None)
        if app is not None:
            app.quit()
            return
        self._running = False
        self._stop_worker()

    def shutdown(self) -> None:
        """Dừng nhận diện và xuất báo cáo CSV + Excel của phiên (gọi khi đóng ứng dụng)."""
        self._running = False
        self._stop_worker()
        if self.session is None:
            return
        out_dir = (Path(self.args.out) if self.args.out
                   else self.cfg["_paths"]["outputs"] / "attendance" / self.args.session_name)
        csv_paths = self.session.export_csv(out_dir)
        xlsx_path = self.session.export_excel(out_dir)
        print(f"\nPhiên {self.session.session_name}: {self._frames} khung hiển thị / "
              f"{self.total_processed} khung nhận diện | "
              f"{self.session.counts()} | người lạ: {self.session.unknown_count()}")
        print(f"Đã xuất: {csv_paths[0]} | {csv_paths[1]} | {xlsx_path}", flush=True)
        if getattr(self.args, "stats", False) and self.realtime is not None:
            s = self.realtime.stats_summary()
            print(f"[stats] frames={s['frames']} | detect={s['detect_calls']} lần (TB {s['avg_detect_ms']:.1f} ms) | "
                  f"embed={s['embed_calls']} lần (TB {s['avg_embed_ms']:.1f} ms) | "
                  f"xử lý TB {s['avg_total_ms']:.1f} ms/khung (~{s['avg_fps']:.1f} FPS)", flush=True)
        try:
            self._log("Đã xuất CSV + Excel và đóng phiên.")
        except Exception:
            pass


def run_gui(args) -> int:
    """Tương thích cũ: `attendance_webcam.py --gui` mở ứng dụng hợp nhất (tab Chấm công)."""
    from scripts.app_gui import run_app
    return run_app(args)


def main() -> None:
    """Chạy trực tiếp `scripts\\attendance_gui.py` -> mở ứng dụng hợp nhất (1 cửa sổ)."""
    from scripts.app_gui import main as app_main
    app_main()


if __name__ == "__main__":
    main()
