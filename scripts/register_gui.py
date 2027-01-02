"""Giao diện đăng ký khuôn mặt (Tkinter) — chụp webcam hoặc nạp ảnh từ thư mục.

- Kiểm tra chất lượng từng ảnh (điểm tin cậy, cỡ mặt, đủ nét, đủ sáng) trước khi nhận vào bộ ảnh.
- Chụp 3–5 ảnh đúng "điều kiện chấm công" (cùng camera, 0.5–0.8 m, đủ sáng, chính diện) — không cần
  trộn ảnh tối/mờ/xa để giữ template ổn định.
- Khi bấm ✍️ Đăng ký: tự loại tối đa 1 ảnh outlier, lưu template vào DB, cảnh báo nếu trùng khuôn mặt
  với người đã có trong DB; lưu ảnh enroll vào data/nhom_photos/<id>/enroll/ (local, không đưa lên git).

Ví dụ:
  .venv\\Scripts\\python.exe -X utf8 scripts\\register_gui.py
  .venv\\Scripts\\python.exe -X utf8 scripts\\register_gui.py --db outputs\\db\\face_db.npz
Phím: SPACE = chụp ảnh (khi không đang gõ chữ), Q = thoát. Bấm chuột ra ngoài 2 ô nhập
(Mã NV, Họ tên) sẽ thoát chế độ nhập liệu để SPACE chụp ảnh ngay; hoặc bấm nút 📷 Chụp ảnh.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, ttk  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402

from scripts.attendance_webcam import open_camera, resolve_mirror  # noqa: E402
from src import conditions as C  # noqa: E402
from src.assets import load_logo_rgba, set_window_icon  # noqa: E402
from src.config import load_config  # noqa: E402
from src.database import FaceDatabase  # noqa: E402
from src.enrollment import (QualityReport, assess_enroll_frame,  # noqa: E402
                            get_enrollment_cfg, pick_template, warn_duplicates)
from src.face_engine import FaceEngine  # noqa: E402
from src.notify import chime_enabled, play_chime  # noqa: E402
from src.overlay import to_ascii  # noqa: E402
from src.realtime import LatestFrameCamera  # noqa: E402

# Màu giao diện (thống nhất với attendance_gui.py)
BG = "#f4f6fb"
BG_VIDEO = "#151821"
PANEL = "#ffffff"
TEXT = "#26303b"
MUTED = "#6b7683"
GREEN = "#2e7d32"
GREEN_D = "#1b5e20"
RED = "#c0392b"
RED_D = "#922b21"
BLUE = "#1565c0"
BLUE_D = "#0d47a1"
GREY_BTN = "#eceff4"
GREY_BTN_D = "#d9dee7"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_W, VIDEO_H = 760, 570
THUMB_W, THUMB_H = 94, 70


class RegisterApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cfg = load_config(args.config)
        self.e_cfg = get_enrollment_cfg(self.cfg)
        self.chime_on = chime_enabled(self.cfg)
        self.target_count = max(int(args.count if args.count else self.e_cfg["target_count"]), 1)
        self.min_count = max(1, min(int(self.e_cfg["min_count"]), self.target_count))
        self.countdown_sec = max(0.0, float(args.countdown))
        self.db_path = (Path(args.db) if args.db
                        else self.cfg["_paths"]["outputs"] / "db" / "face_db.npz")
        self.db = FaceDatabase.load(self.db_path) if self.db_path.exists() else FaceDatabase()
        self.preview_det_size = int((self.cfg.get("realtime") or {}).get("det_size", 320))

        # --- model + camera ---
        rt_cfg = self.cfg.get("realtime", {}) or {}
        onnx_threads = int(args.threads if args.threads is not None
                           else rt_cfg.get("onnx_threads", 6))
        cv2.setNumThreads(max(1, int(rt_cfg.get("cv_threads", 2))))
        print("Đang khởi động model SCRFD + ArcFace ...", flush=True)
        self.engine = FaceEngine(model_name=self.cfg["model"]["name"],
                                 root=self.cfg["_paths"]["models"],
                                 det_size=self.cfg["model"]["det_size"],
                                 providers=self.cfg["model"]["providers"],
                                 allowed_modules=self.cfg["model"]["allowed_modules"],
                                 intra_op_threads=onnx_threads)
        self.engine.warmup(sorted({self.preview_det_size, int(self.engine.det_size[0])}))
        cap = open_camera(args.camera)
        if cap is None:
            raise RuntimeError("Không mở được webcam. Kiểm tra kết nối / quyền truy cập camera.")
        self.cap = cap
        # Lật gương camera theo config realtime.mirror / cờ --flip, --no-flip (mặc định BẬT)
        self.mirror = resolve_mirror(args, self.cfg)
        self.cam = LatestFrameCamera(cap, mirror=self.mirror)
        self.cam.start()

        # --- trạng thái ---
        self.last_seq = -1
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.preview_face = None
        self.preview_report: Optional[QualityReport] = None
        self.last_preview = 0.0
        self.captured: List[dict] = []          # {"embedding", "image", "report", "source"}
        self.countdown_until: Optional[float] = None
        self.t_start = time.time()
        self.message = ""
        self.message_until = 0.0
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._thumbs: List[Optional[ImageTk.PhotoImage]] = [None] * self.target_count
        self._running = True
        self._frames = 0

        self._build_ui()
        self._refresh_people()
        self._refresh_capture_state()
        self.root.after(33, self._tick)

    # ------------------------------------------------------------- UI ------
    def _build_ui(self) -> None:
        self.root = tk.Tk()
        self.root.title("Đăng ký khuôn mặt — SCRFD + ArcFace (GUI)")
        self.root.geometry("1340x830")
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_quit)
        self._icon_photo = set_window_icon(self.root)       # logo ở thanh tiêu đề / taskbar

        # --- video (trái) ---
        left = tk.Frame(self.root, bg=BG_VIDEO, padx=10, pady=10)
        left.pack(side="left", fill="both", expand=True)
        self.video_lbl = tk.Label(left, bg=BG_VIDEO, text="Đang mở camera...", fg="#ffffff",
                                  font=("Segoe UI", 13))
        self.video_lbl.pack(expand=True)

        # --- bảng điều khiển (phải) ---
        right = tk.Frame(self.root, bg=BG, width=560, padx=16, pady=12)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        # Đầu bảng điều khiển: logo ứng dụng + tiêu đề
        header = tk.Frame(right, bg=BG)
        header.pack(fill="x", pady=(0, 6))
        self._logo_photo = None
        _logo = load_logo_rgba(56)
        if _logo is not None:
            self._logo_photo = ImageTk.PhotoImage(_logo)
            tk.Label(header, image=self._logo_photo, bg=BG).pack(side="left", padx=(0, 12))
        head_txt = tk.Frame(header, bg=BG)
        head_txt.pack(side="left", fill="x", expand=True)
        tk.Label(head_txt, text="ĐĂNG KÝ KHUÔN MẶT", bg=BG, fg=TEXT,
                 font=("Segoe UI", 16, "bold")).pack(anchor="w")
        tk.Label(head_txt, text="SCRFD + ArcFace — 5 ảnh đủ sáng, chính diện, đúng điều kiện chấm công",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10), wraplength=440, justify="left").pack(anchor="w")

        # thông tin người đăng ký
        form = tk.Frame(right, bg=BG)
        form.pack(fill="x", pady=(0, 6))
        tk.Label(form, text="Mã NV:", bg=BG, fg=TEXT, font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, sticky="w", pady=2)
        self.ent_id = tk.Entry(form, width=16, font=("Segoe UI", 11), relief="solid", bd=1)
        self.ent_id.grid(row=0, column=1, sticky="w", padx=(6, 14), pady=2)
        tk.Label(form, text="(vd NV001, ME02)", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9)).grid(row=0, column=2, sticky="w")
        tk.Label(form, text="Họ tên:", bg=BG, fg=TEXT, font=("Segoe UI", 10, "bold")).grid(
            row=1, column=0, sticky="w", pady=2)
        self.ent_name = tk.Entry(form, width=34, font=("Segoe UI", 11), relief="solid", bd=1)
        self.ent_name.grid(row=1, column=1, columnspan=2, sticky="w", padx=(6, 0), pady=2)
        tk.Label(form, text="DB:", bg=BG, fg=TEXT, font=("Segoe UI", 10, "bold")).grid(
            row=2, column=0, sticky="w", pady=2)
        self.lbl_db = tk.Label(form, bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w")
        self.lbl_db.grid(row=2, column=1, sticky="w", padx=(6, 4), pady=2)
        tk.Button(form, text="Chọn DB…", bg=GREY_BTN, fg=TEXT, activebackground=GREY_BTN_D,
                  relief="flat", bd=0, cursor="hand2", takefocus=0,
                  font=("Segoe UI", 9, "bold"), command=self._on_choose_db).grid(
            row=2, column=2, sticky="e", pady=2)
        tk.Label(right, text="Gõ xong thì bấm chuột ra ngoài 2 ô nhập để SPACE = Chụp ảnh "
                             "(hoặc bấm nút 📷 Chụp ảnh)",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8), anchor="w").pack(anchor="w", pady=(0, 2))

        # đèn chất lượng
        qframe = tk.Frame(right, bg=PANEL, padx=10, pady=6)
        qframe.pack(fill="x", pady=(4, 6))
        self.q_labels = {}
        for idx, (key, label) in enumerate((("det_score", "Điểm tin cậy"), ("face_px", "Cỡ mặt"),
                                            ("sharpness", "Đủ nét"), ("brightness", "Đủ sáng"))):
            lbl = tk.Label(qframe, bg=PANEL, fg=MUTED, anchor="w", font=("Segoe UI", 10, "bold"))
            lbl.grid(row=idx // 2, column=idx % 2, sticky="w", padx=(0, 14))
            self.q_labels[key] = lbl
        self._update_quality(None)

        # ảnh đã chụp
        tk.Label(right, text=f"Ảnh đăng ký (tối thiểu {self.min_count}, nên đủ {self.target_count})",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.thumbs_frame = tk.Frame(right, bg=BG)
        self.thumbs_frame.pack(anchor="w", pady=(2, 2))
        self.thumb_boxes = []
        self.thumb_labels = []
        for i in range(self.target_count):
            # Khung cố định kích thước PIXEL: nếu đặt width/height trực tiếp lên Label đang
            # hiển thị số thứ tự thì Tk hiểu là số ký tự/dòng -> ô placeholder phình to,
            # đẩy nút "Chụp ảnh" ra ngoài cửa sổ.
            box = tk.Frame(self.thumbs_frame, width=THUMB_W, height=THUMB_H, bg="#dde2ea",
                           highlightthickness=0, bd=0)
            box.grid(row=i // 5, column=i % 5, padx=(0, 4), pady=(0, 4))
            box.grid_propagate(False)
            lbl = tk.Label(box, bg="#dde2ea", fg=MUTED, font=("Segoe UI", 14, "bold"),
                           text=str(i + 1), relief="flat", bd=0, padx=0, pady=0)
            lbl.place(relx=0.5, rely=0.5, anchor="center")
            self.thumb_boxes.append(box)
            self.thumb_labels.append(lbl)
        self.lbl_capture = tk.Label(right, bg=BG, fg=TEXT, anchor="w",
                                    font=("Segoe UI", 10, "bold"))
        self.lbl_capture.pack(anchor="w", pady=(0, 4))

        # nút bấm
        btns = tk.Frame(right, bg=BG)
        btns.pack(fill="x", pady=(0, 8))
        b_style = {"font": ("Segoe UI", 11, "bold"), "relief": "flat", "bd": 0,
                   "cursor": "hand2", "takefocus": 0, "activeforeground": "white"}
        self.btn_capture = tk.Button(btns, text="📷  Chụp ảnh (SPACE)", bg=GREEN, fg="white",
                                     activebackground=GREEN_D, command=self._on_capture, **b_style)
        self.btn_capture.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=3)
        self.btn_load = tk.Button(btns, text="📂  Nạp thư mục", bg=GREY_BTN, fg=TEXT,
                                  activebackground=GREY_BTN_D, command=self._on_load_folder, **b_style)
        self.btn_load.grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=3)
        self.btn_register = tk.Button(btns, text="✍️  Đăng ký", bg=BLUE, fg="white",
                                      activebackground=BLUE_D, command=self._on_register, **b_style)
        self.btn_register.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=3)
        self.btn_clear = tk.Button(btns, text="↺  Làm lại ảnh", bg=GREY_BTN, fg=TEXT,
                                   activebackground=GREY_BTN_D, command=self._on_clear, **b_style)
        self.btn_clear.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=3)
        self.btn_delete = tk.Button(btns, text="🗑️  Xóa người chọn", bg="#fdecea", fg=RED_D,
                                    activebackground="#f5c6c0", command=self._on_delete, **b_style)
        self.btn_delete.grid(row=2, column=0, sticky="ew", padx=(0, 4), pady=3)
        self.btn_quit = tk.Button(btns, text="⏹  Thoát", bg=RED, fg="white",
                                  activebackground=RED_D, command=self._on_quit, **b_style)
        self.btn_quit.grid(row=2, column=1, sticky="ew", padx=(4, 0), pady=3)
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)

        # danh sách đã đăng ký
        tk.Label(right, text="Đã đăng ký trong DB", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w")
        table = tk.Frame(right, bg=BG)
        table.pack(fill="x", pady=(2, 6))
        self.tree = ttk.Treeview(table, columns=("ma", "ten", "anh"), show="headings", height=4)
        for cid, text, wid, anchor in (("ma", "Mã", 90, "w"), ("ten", "Họ và tên", 330, "w"),
                                       ("anh", "Số ảnh", 80, "center")):
            self.tree.heading(cid, text=text)
            self.tree.column(cid, width=wid, anchor=anchor, stretch=False)
        vsb = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="x", expand=True)
        vsb.pack(side="right", fill="y")
        self.tree.tag_configure("ok", foreground=TEXT)

        tk.Label(right, text="Nhật ký", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 2))
        self.log = tk.Text(right, height=5, bg="#10151c", fg="#c7d3e0", wrap="word",
                           state="disabled", font=("Consolas", 9), relief="flat", padx=8, pady=5,
                           highlightthickness=0)
        self.log.pack(fill="x")
        tk.Label(right, text="Bằng việc bấm Đăng ký, bạn xác nhận người trong ảnh đã đồng ý cho dùng ảnh "
                             "vào đồ án (ẩn danh khi nộp). Ảnh/DB chỉ lưu ở máy local, không đưa lên GitHub.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8), wraplength=520, justify="left").pack(
            anchor="w", pady=(4, 0))

        # phím tắt SPACE: luôn là Chụp ảnh, trừ khi đang gõ trong ô nhập.
        # Bấm chuột ra bất kì đâu ngoài 2 ô nhập (Mã NV, Họ tên) sẽ thoát chế độ nhập liệu
        # để SPACE dùng được ngay (kể cả khi vừa gõ xong mà chưa bấm Enter/Tab).
        self.root.bind("<KeyPress-space>", self._on_key)
        self.root.bind("<ButtonPress-1>", self._on_global_click, add="+")
        self._bind_space_widgets(self.root)

        self.lbl_db.configure(text=self._short_db_path())
        self._log(f"DB: {self.db_path} — hiện có {len(self.db)} người. DB mới sẽ được tạo khi lưu."
                  if not self.db_path.exists() else
                  f"DB: {self.db_path} — hiện có {len(self.db)} người.", print_too=True)
        self._log(f"Quy tắc ảnh đăng ký: det ≥ {self.e_cfg['min_det_score']}, mặt ≥ {self.e_cfg['min_face_px']:.0f} px, "
                  f"nét ≥ {self.e_cfg['min_sharpness']:.0f}, sáng ≥ {self.e_cfg['min_brightness']:.0f}; "
                  f"chụp {self.min_count}–{self.target_count} ảnh đủ sáng, chính diện, KHÔNG cần trộn ảnh tối/mờ.")
        self.root.after(200, self.root.focus_force)

    def _short_db_path(self) -> str:
        try:
            return str(self.db_path.resolve().relative_to(PROJECT_ROOT))
        except Exception:
            return str(self.db_path)

    def _bind_space_widgets(self, widget) -> None:
        """Gắn SPACE = Chụp ảnh cho mọi nút/khung (trừ ô nhập Entry để còn gõ chữ)."""
        for child in widget.winfo_children():
            if isinstance(child, (tk.Entry, ttk.Entry)):
                continue
            child.bind("<KeyPress-space>", self._on_key)
            self._bind_space_widgets(child)

    def _on_global_click(self, event=None) -> None:
        """Bấm chuột bất kì đâu ngoài 2 ô nhập ký tự -> thoát chế độ nhập liệu.

        Trả focus về cửa sổ chính để phím SPACE ngay sau đó là Chụp ảnh (không gõ dấu cách
        vào ô Mã NV / Họ tên nữa). Bấm vào chính ô nhập thì giữ nguyên để gõ bình thường.
        """
        widget = getattr(event, "widget", None)
        if widget is not None and isinstance(widget, (tk.Entry, ttk.Entry)):
            return None
        self.root.focus_set()
        return None

    # ------------------------------------------------------- cập nhật ------
    def _update_quality(self, rep: Optional[QualityReport]) -> None:
        keys = (("det_score", "Điểm tin cậy"), ("face_px", "Cỡ mặt"),
                ("sharpness", "Đủ nét"), ("brightness", "Đủ sáng"))
        if rep is None:
            for k, label in keys:
                self.q_labels[k].configure(text=f"● {label}: —", fg=MUTED)
            return
        has_face = bool(rep.checks.get("no_face"))
        values = {"det_score": f"{rep.det_score:.2f}" if has_face else "—",
                  "face_px": f"{rep.face_px:.0f} px" if has_face else "—",
                  "sharpness": f"{rep.sharpness:.0f}", "brightness": f"{rep.brightness:.0f}"}
        for k, label in keys:
            ok = bool(rep.checks.get(k, False))
            self.q_labels[k].configure(text=f"● {label}: {values[k]}", fg=GREEN if ok else RED)

    def _refresh_capture_state(self) -> None:
        n = len(self.captured)
        for i, lbl in enumerate(self.thumb_labels):
            if i < n:
                img = self.captured[i]["image"]
                small = cv2.resize(img, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                self._thumbs[i] = ImageTk.PhotoImage(Image.fromarray(rgb))
                lbl.configure(image=self._thumbs[i], text="")
            else:
                self._thumbs[i] = None
                lbl.configure(image="", text=str(i + 1))
        note = ""
        if n >= self.target_count:
            note = " — đủ ảnh, bấm ✍️ Đăng ký"
        elif n >= self.min_count:
            note = f" — có thể Đăng ký (nên đủ {self.target_count} ảnh)"
        self.lbl_capture.configure(text=f"Đã chụp {n}/{self.target_count} ảnh{note}")
        self.btn_register.configure(state="normal" if n >= self.min_count else "disabled")

    def _refresh_people(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for info in self.db.info():
            self.tree.insert("", "end", values=(info["person_id"], info["name"], info["samples"]),
                             tags=("ok",))
        self.lbl_db.configure(text=self._short_db_path())

    def _announce(self, text: str, seconds: float = 3.5) -> None:
        self.message = text
        self.message_until = time.time() + seconds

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

    def _update_video(self, frame: np.ndarray, now: float) -> None:
        vis = frame.copy()
        h, w = vis.shape[:2]
        info = (f"Anh: {len(self.captured)}/{self.target_count} | DB: {to_ascii(self.db_path.stem)} "
                f"({len(self.db)} nguoi) | [SPACE] Chup anh")
        cv2.putText(vis, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if self.preview_face is not None and self.preview_report is not None:
            x1, y1, x2, y2 = [int(v) for v in self.preview_face.bbox]
            ok = bool(self.preview_report.ok)
            color = (0, 200, 0) if ok else (0, 165, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            if ok:
                tip = "San sang dang ky"
            else:
                tip = "; ".join(to_ascii(m) for m in self.preview_report.messages)
            cv2.putText(vis, to_ascii(tip), (max(0, x1), max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        else:
            cv2.putText(vis, to_ascii("Dua khuon mat vao khung hinh"), (8, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
        if self.countdown_until is not None:
            remain = max(0.0, self.countdown_until - now)
            txt = f"{remain:.1f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 2.2, 5)
            cv2.putText(vis, txt, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        2.2, (0, 255, 0), 5, cv2.LINE_AA)
            cv2.putText(vis, to_ascii("Giu yen - sap chup"), (w // 2 - 110, h // 2 + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        if self.message and now < self.message_until:
            msg = to_ascii(self.message)
            (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            scale = 0.55 if tw <= w - 16 else max(0.35, 0.55 * (w - 16) / max(1, tw))
            cv2.putText(vis, msg, (8, h - 14), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 2)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((VIDEO_W, VIDEO_H), Image.LANCZOS)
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
            self.frame = frame
            now = time.time()
            if now - self.last_preview >= 0.04:
                dets = self.engine.detect(frame, det_size=(self.preview_det_size, self.preview_det_size))
                self.preview_face = dets[0] if dets else None
                if self.preview_face is not None:
                    self.preview_report = assess_enroll_frame(
                        self.preview_face, C.sharpness(frame), C.image_brightness(frame), self.e_cfg)
                else:
                    self.preview_report = assess_enroll_frame(
                        None, C.sharpness(frame), C.image_brightness(frame), self.e_cfg)
                self.last_preview = now
                self._update_quality(self.preview_report)
            if self.countdown_until is not None and now >= self.countdown_until:
                self.countdown_until = None
                self._do_capture(frame)
            self._update_video(frame, now)
            if self.args.max_seconds > 0 and (now - self.t_start) >= self.args.max_seconds:
                self.root.after(0, self._on_quit)
                return
        elif self.cam.failed:
            self._log("Camera đã ngừng truyền khung hình — đang đóng.")
            self.root.after(0, self._on_quit)
            return
        self.root.after(33, self._tick)

    # ------------------------------------------------------- hành động ----
    def _on_key(self, event=None) -> Optional[str]:
        key = getattr(event, "keysym", "")
        if key == "space":
            if isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry)):
                return None                       # đang gõ chữ -> để SPACE nhập bình thường
            self._on_capture()
            return "break"
        return None

    def _on_capture(self) -> None:
        if not self._running or self.countdown_until is not None:
            return
        self.root.focus_set()
        if len(self.captured) >= self.target_count:
            self._announce(f"Đã đủ {self.target_count} ảnh — bấm ✍️ Đăng ký hoặc ↺ Làm lại ảnh")
            return
        self.countdown_until = time.time() + self.countdown_sec
        self._announce(f"Chuẩn bị chụp sau {self.countdown_sec:.1f}s — giữ yên, nhìn thẳng camera", 2.5)

    def _do_capture(self, frame: np.ndarray) -> None:
        if len(self.captured) >= self.target_count:
            return
        faces = self.engine.analyze(frame)
        if not faces:
            msg = "Không thấy khuôn mặt — chưa chụp, hãy đưa mặt vào khung"
            self._announce(msg)
            self._log("Chụp: không thấy khuôn mặt")
            return
        face = faces[0]
        report = assess_enroll_frame(face, C.sharpness(frame), C.image_brightness(frame), self.e_cfg)
        if not report.ok:
            msg = "Ảnh chưa đạt: " + "; ".join(report.messages) + " — chụp lại"
            self._announce(msg)
            self._log("Chụp: " + msg)
            return
        self.captured.append({"embedding": face.embedding, "image": frame.copy(),
                              "report": report, "source": "webcam"})
        self._log(f"Đã chụp {len(self.captured)}/{self.target_count}: det {report.det_score:.2f}, "
                  f"mặt {report.face_px:.0f} px, nét {report.sharpness:.0f}, sáng {report.brightness:.0f}",
                  print_too=True)
        self._refresh_capture_state()
        if len(self.captured) >= self.target_count:
            self._announce(f"Đủ {self.target_count} ảnh — bấm ✍️ Đăng ký để lưu template")
        else:
            self._announce(f"Đã chụp {len(self.captured)}/{self.target_count} ảnh")

    def _on_load_folder(self) -> None:
        if not self._running:
            return
        self.root.focus_set()
        if self.captured and not messagebox.askyesno(
                "Thay ảnh đã chụp?", "Thay bộ ảnh đang chụp bằng ảnh nạp từ thư mục?"):
            return
        folder = filedialog.askdirectory(title="Chọn thư mục ảnh chân dung",
                                         initialdir=str(self.cfg["_paths"]["root"]))
        if not folder:
            return
        files = sorted([p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS])
        if not files:
            self._log(f"Thư mục không có ảnh hợp lệ: {folder}")
            self._announce("Thư mục không có ảnh hợp lệ")
            return
        self.captured.clear()
        skipped = []
        for p in files:
            if len(self.captured) >= self.target_count:
                break
            img = cv2.imread(str(p))
            if img is None:
                skipped.append((p.name, "Không đọc được ảnh"))
                continue
            faces = self.engine.analyze(img)
            if not faces:
                skipped.append((p.name, "Không thấy khuôn mặt"))
                continue
            face = faces[0]
            report = assess_enroll_frame(face, C.sharpness(img), C.image_brightness(img), self.e_cfg)
            if not report.ok:
                skipped.append((p.name, "; ".join(report.messages)))
                continue
            self.captured.append({"embedding": face.embedding, "image": img.copy(),
                                  "report": report, "source": p.name})
            self._log(f"Nạp {p.name}: đạt (det {report.det_score:.2f}, mặt {report.face_px:.0f} px)")
        for name, reason in skipped:
            self._log(f"  bỏ {name}: {reason}")
        self._refresh_capture_state()
        msg = f"Nạp {len(self.captured)}/{self.target_count} ảnh đạt từ thư mục ({len(skipped)} ảnh bị bỏ)"
        self._log(msg, print_too=True)
        self._announce(msg)

    def _on_clear(self) -> None:
        if not self._running:
            return
        self.root.focus_set()
        self.captured.clear()
        self.countdown_until = None
        self._refresh_capture_state()
        self._log("Đã xóa các ảnh đã chụp — làm lại từ đầu.")
        self._announce("Đã xóa ảnh đã chụp")

    def _on_register(self) -> None:
        if not self._running:
            return
        self.root.focus_set()
        pid = self.ent_id.get().strip()
        name = self.ent_name.get().strip() or pid
        if not pid:
            self._announce("Nhập Mã NV trước khi Đăng ký")
            self.ent_id.focus_set()
            return
        if len(self.captured) < self.min_count:
            self._announce(f"Cần ít nhất {self.min_count} ảnh đạt chất lượng")
            return
        embs = [c["embedding"] for c in self.captured]
        try:
            pick = pick_template(embs, outlier_cosine=float(self.e_cfg["outlier_cosine"]),
                                 min_count=self.min_count)
        except ValueError as exc:
            self._announce(str(exc))
            self._log(f"Lỗi tạo template: {exc}")
            return
        if pid in self.db.person_ids:
            if not messagebox.askyesno(
                    "Thay thế người đã có?",
                    f"Mã {pid} đã có trong DB ({self.db.name_of(pid)}).\n"
                    f"Thay thế bằng template mới từ {len(pick.kept)} ảnh?"):
                self._log(f"Hủy đăng ký {pid} (không thay thế).")
                return
        dups = warn_duplicates(pick.template, self.db,
                               float(self.e_cfg["duplicate_warn_cosine"]), exclude_id=pid)
        if dups:
            desc = "; ".join(f"{d['person_id']} - {d['name']} (cosine {d['similarity']:.2f})"
                             for d in dups)
            self._log(f"Cảnh báo trùng khuôn mặt: {desc}", print_too=True)
            if not messagebox.askyesno(
                    "Cảnh báo trùng khuôn mặt",
                    f"Template mới giống người đã có trong DB:\n{desc}\n\n"
                    f"Có thể là cùng một người hoặc hai người trông giống nhau.\n"
                    f"Vẫn lưu template cho {pid}?"):
                self._log(f"Hủy đăng ký {pid} do cảnh báo trùng.")
                self._announce("Đã hủy — kiểm tra lại mã người cho đúng")
                return
        used = [embs[i] for i in pick.kept]
        self.db.add_person(pid, name, used, replace=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db.save(self.db_path)
        # lưu ảnh đã dùng để đăng ký (local, không commit) + info.json có xác nhận đồng ý
        out_dir = self.cfg["_paths"]["data"] / "nhom_photos" / pid / "enroll"
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("enroll_*.jpg"):
            old.unlink(missing_ok=True)
        photos = []
        for k, idx in enumerate(pick.kept, start=1):
            fn = out_dir / f"enroll_{k:03d}.jpg"
            cv2.imwrite(str(fn), self.captured[idx]["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
            photos.append({"file": f"enroll/{fn.name}", "mode": "enroll", "condition": "chuan",
                           "source": self.captured[idx].get("source", "webcam"),
                           "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        info = {"person_id": pid, "name": name, "consent": True, "source": "register_gui",
                "photos": photos}
        (out_dir.parent / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
        dropped_txt = ""
        if pick.dropped:
            dropped_txt = ("; loại outlier: ảnh #" + ", #".join(str(i + 1) for i in pick.dropped)
                           + " (lệch quá xa so với các ảnh còn lại)")
        msg = (f"✔ Đã đăng ký {pid} - {name}: dùng {len(pick.kept)}/{len(embs)} ảnh{dropped_txt}; "
               f"cosine chéo TB {pick.pairwise_mean:.3f} (min {pick.pairwise_min:.3f})")
        chimed = bool(self.chime_on and play_chime())   # ting khi đăng ký thành công
        self._log(msg + (" 🔔" if chimed else ""), print_too=True)
        self._log(f"Đã lưu DB: {self.db_path} và {len(photos)} ảnh vào {out_dir}")
        self.captured.clear()
        self._refresh_capture_state()
        self._refresh_people()
        self._announce(f"Đã đăng ký {pid} - {name} ({len(pick.kept)} ảnh). Lưu DB + ảnh enroll.")

    def _on_delete(self) -> None:
        if not self._running:
            return
        self.root.focus_set()
        sel = self.tree.selection()
        if not sel:
            self._announce("Chọn 1 người trong danh sách bên dưới để xóa")
            return
        pid, name, _ = self.tree.item(sel[0], "values")
        if not messagebox.askyesno("Xóa người khỏi DB?", f"Xóa {pid} - {name} khỏi DB {self.db_path.name}?"):
            return
        if self.db.remove_person(pid):
            self.db.save(self.db_path)
            self._log(f"Đã xóa {pid} - {name} khỏi DB.", print_too=True)
            self._announce(f"Đã xóa {pid}")
            self._refresh_people()

    def _on_choose_db(self) -> None:
        self.root.focus_set()
        init_dir = self.db_path.parent if self.db_path.parent.exists() else PROJECT_ROOT
        chosen = filedialog.asksaveasfilename(
            title="Chọn hoặc đặt tên file DB (.npz)", defaultextension=".npz",
            filetypes=[("Face DB", "*.npz")], initialdir=str(init_dir),
            initialfile=self.db_path.name, confirmoverwrite=False)
        if not chosen:
            return
        self.db_path = Path(chosen)
        self.db = FaceDatabase.load(self.db_path) if self.db_path.exists() else FaceDatabase()
        self._log(f"Đổi DB -> {self.db_path} ({len(self.db)} người)")
        self._refresh_people()

    def _on_quit(self, event=None) -> None:
        if not self._running:
            return
        self._running = False
        self.cam.stop()
        self.cap.release()
        print(f"Đóng giao diện đăng ký: {self._frames} khung hình | DB: {self.db_path} ({len(self.db)} người)",
              flush=True)
        self.root.destroy()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Đăng ký khuôn mặt — giao diện nút bấm (Tkinter)")
    ap.add_argument("--db", type=str, default=None, help="File DB .npz (mặc định outputs/db/face_db.npz)")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--flip", action=argparse.BooleanOptionalAction, default=None,
                    help="Lật ngang ảnh camera như gương (mặc định theo config realtime.mirror: BẬT; "
                         "dùng --no-flip để tắt)")
    ap.add_argument("--count", type=int, default=None, help="Số ảnh cần chụp (mặc định theo config: 5)")
    ap.add_argument("--countdown", type=float, default=2.0, help="Giây đếm ngược trước khi chụp")
    ap.add_argument("--threads", type=int, default=None, help="Số luồng CPU cho ONNX Runtime")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="Tự thoát sau N giây (0 = không giới hạn)")
    return ap


def run_register_gui(args: argparse.Namespace) -> int:
    try:
        app = RegisterApp(args)
    except Exception as exc:
        print(f"Không khởi động được giao diện đăng ký: {exc}", flush=True)
        return 1
    app.root.mainloop()
    return 0


def main() -> None:
    args = build_parser().parse_args()
    sys.exit(run_register_gui(args))


if __name__ == "__main__":
    main()
