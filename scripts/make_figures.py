"""Vẽ toàn bộ hình minh họa và biểu đồ cho báo cáo (đọc từ outputs/results).

Chạy: .venv\\Scripts\\python.exe -X utf8 he_thong_cham_cong\\scripts\\make_figures.py
Hình được lưu vào bao_cao/figures/
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
RES = ROOT / "outputs" / "results"
FIG = PROJECT / "bao_cao" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from src import conditions as C  # noqa: E402

C_BLUE = "#1f4e79"
C_ORANGE = "#c55a11"
C_GREEN = "#2e7d32"
C_RED = "#b22222"
C_GRAY = "#7f7f7f"
SHORT = {
    "chuan": "Đủ sáng\n(chuẩn)", "thieu_sang": "Thiếu sáng", "goc_nghieng": "Nghiêng /\nquay đầu",
    "khoang_cach": "Khoảng\ncách xa", "mo": "Ảnh mờ",
}
FIGSIZE_W = 6.4


def setup_style() -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Times New Roman", "Arial", "DejaVu Sans"]:
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200, "savefig.dpi": 200,
        "savefig.bbox": "tight", "axes.unicode_minus": False,
    })


def save(fig, name: str) -> None:
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    print("  ->", path)


def load_json(name: str, default=None):
    p = RES / name
    if not p.exists():
        return default
    return json.load(open(p, encoding="utf-8"))


def box(ax, x, y, w, h, text, fc="#e8eef7", ec=C_BLUE, fontsize=8.5, bold=False, color="#1a1a1a"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.5",
                       linewidth=1.2, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", color=color, zorder=3, wrap=True)


def arrow(ax, x1, y1, x2, y2, color=C_BLUE, style="-|>", ls="-", lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                                 linewidth=lw, color=color, linestyle=ls, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---------------------------------------------------------------------------
def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off"); ax.grid(False)

    ax.text(50, 97.5, "SƠ ĐỒ KIẾN TRÚC HỆ THỐNG CHẤM CÔNG (SCRFD + ARCFACE)", ha="center", va="center",
            fontsize=13, fontweight="bold", color=C_BLUE)

    # --- Nhánh đăng ký ---------------------------------------------------
    ax.text(2, 90.5, "A. ĐĂNG KÝ KHUÔN MẶT (ngoại tuyến)", fontsize=10, fontweight="bold", color=C_ORANGE)
    y, h = 78.5, 9.5
    box(ax, 2, y, 19, h, "5 ảnh đăng ký\nmỗi người\n(đủ sáng, chính diện)", fc="#fdf1e6", ec=C_ORANGE)
    box(ax, 26, y, 22, h, "SCRFD: phát hiện\nkhuôn mặt + 5 điểm mốc", fc="#fdf1e6", ec=C_ORANGE)
    box(ax, 53, y, 19, h, "ArcFace:\nvector đặc trưng\n512 chiều (đã chuẩn hóa)", fc="#fdf1e6", ec=C_ORANGE)
    box(ax, 77, y, 21, h, "Template trung bình\nlưu trong CSDL\nkhuôn mặt (.npz)", fc="#fdf1e6", ec=C_ORANGE)
    for x1, x2 in ((21.4, 25.6), (48.4, 52.6), (72.4, 76.6)):
        arrow(ax, x1, y + h / 2, x2, y + h / 2, color=C_ORANGE)

    # --- Nhánh chấm công -------------------------------------------------
    ax.text(2, 70.5, "B. CHẤM CÔNG (trực tuyến: ảnh hoặc webcam)", fontsize=10, fontweight="bold", color=C_BLUE)
    y2, h2 = 49, 12.5
    boxes = [
        (1.5, 12.5, "Ảnh chụp\nhoặc\nwebcam"),
        (22.5, 19.5, "Kiểm tra chất lượng khung hình:\nđộ nét (Laplacian), độ sáng,\nkích thước khuôn mặt"),
        (48.5, 14.5, "SCRFD + ArcFace:\nphát hiện, căn chỉnh,\ntrích đặc trưng 512-d"),
        (66.5, 15.0, "So khớp cosine với\ntemplate, so ngưỡng τ*\nvà ngưỡng thích ứng"),
        (85.0, 13.5, "Bình chọn\n3 khung hình\n(≥ 2 phiếu)\nvà ghi nhận"),
    ]
    xs = [1.5, 22.5, 48.5, 66.5, 85.0]
    ws = [12.5, 19.5, 14.5, 15.0, 13.5]
    fills = ["#e8eef7", "#fff4d6", "#e8eef7", "#e8eef7", "#e2f0e2"]
    ecs = [C_BLUE, C_ORANGE, C_BLUE, C_BLUE, C_GREEN]
    for x, w, t, fc, ec in zip(xs, ws, [b[2] for b in boxes], fills, ecs):
        box(ax, x, y2, w, h2, t, fc=fc, ec=ec)
    for i in range(len(xs) - 1):
        arrow(ax, xs[i] + ws[i] + 0.5, y2 + h2 / 2, xs[i + 1] - 0.5, y2 + h2 / 2)

    # CSDL template -> so khớp
    arrow(ax, 87.5, y - 0.4, 74.0, y2 + h2 + 0.8, color=C_ORANGE, ls="--", rad=-0.1)
    ax.text(86.0, 65.5, "CSDL template", fontsize=8, color=C_ORANGE, ha="left")

    # Nhánh không đạt chất lượng -> chụp lại
    box(ax, 22.5, 26, 19.5, 9, "Không đạt chất lượng:\nyêu cầu chụp lại\n(mờ / tối / quá xa)", fc="#fde8e8", ec=C_RED, fontsize=8.5)
    arrow(ax, 32.2, y2 - 0.5, 32.2, 35.6, color=C_RED, ls="--")
    ax.text(33.2, 40.5, "không đạt", fontsize=8, color=C_RED)

    # Phiên chấm công & báo cáo
    box(ax, 48.5, 26, 50.0, 10.5,
        "Phiên chấm công: ghi giờ vào, trạng thái CÓ MẶT / ĐI TRỄ / VẮNG / NGƯỜI LẠ\n"
        "và xuất báo cáo CSV + Excel (sheet ChamCong, SuKien, ThongTin)",
        fc="#eef6ee", ec=C_GREEN, fontsize=8.8)
    arrow(ax, 91.7, y2 - 0.4, 85.0, 36.9, color=C_GREEN, rad=-0.1)

    # Ghi chú
    ax.text(2, 13.5,
            "Tham số chính: SCRFD det_size = 640×640 • ArcFace w600k_r50 (buffalo_l) • cosine similarity • τ* = 0,40 (chọn trên validation)\n"
            "Xử lý trên CPU bằng ONNX Runtime • Bình chọn đa khung: 3 khung, cần ≥ 2 phiếu trùng người • Ảnh LFW 250×250, 30 người đăng ký + 10 người lạ",
            fontsize=8.3, color="#404040", va="center")
    save(fig, "fig01_kien_truc.png")


# ---------------------------------------------------------------------------
def _sample_image(split: dict, lfw_dir: Path, subject: str = "E05", idx: int = 0):
    for s in split["subjects"]:
        if s["subject_id"] == subject:
            rel = s["test"][idx]
            return cv2.imread(str(lfw_dir / rel)), s, rel
    raise KeyError(subject)


def fig_conditions() -> None:
    split = json.load(open(ROOT / "data" / "lfw" / "split.json", encoding="utf-8"))
    lfw_dir = ROOT / "data" / "lfw" / "lfw_funneled"
    img, _, _ = _sample_image(split, lfw_dir, "E05", 0)
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 3.0))
    for ax, cond in zip(axes, C.CONDITIONS):
        rng = np.random.default_rng(1200 + C.CONDITIONS.index(cond))
        out = C.apply_condition(img, cond, frame_idx=0, rng=rng)
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        sharp = C.sharpness(out)
        bright = C.image_brightness(out)
        ax.set_title(SHORT[cond].replace("\n", " "), fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"Độ nét: {sharp:.0f} • Độ sáng: {bright:.0f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("Ví dụ 5 điều kiện chụp mô phỏng trên cùng một ảnh khuôn mặt (LFW)", fontsize=12, y=1.04)
    fig.tight_layout()
    save(fig, "fig02_dieu_kien.png")


# ---------------------------------------------------------------------------
def fig_threshold() -> None:
    sweep = pd.read_csv(RES / "lfw_threshold_sweep.csv")
    info = load_json("lfw_selected_threshold.json")
    fig, ax = plt.subplots(figsize=(FIGSIZE_W, 3.8))
    ax.plot(sweep["threshold"], sweep["frr"], color=C_RED, lw=2, label="FRR (bỏ sót người có mặt)")
    ax.plot(sweep["threshold"], sweep["far"], color=C_BLUE, lw=2, label="FAR (nhận nhầm người lạ)")
    ax.plot(sweep["threshold"], sweep["balanced_accuracy"], color=C_GREEN, lw=1.7, ls="--", label="Balanced accuracy")
    tau = info["threshold"]
    ax.axvline(tau, color=C_ORANGE, ls=":", lw=1.8)
    ax.annotate(f"τ* = {tau:.2f}".replace(".", ","), xy=(tau, 0.55), xytext=(tau - 0.30, 0.60),
                fontsize=10, color=C_ORANGE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_ORANGE))
    ax.set_xlabel("Ngưỡng cosine τ")
    ax.set_ylabel("Tỷ lệ")
    ax.set_xlim(0.05, 0.95); ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="center right", fontsize=9, framealpha=0.95)
    ax.set_title("Chọn ngưỡng cosine trên tập validation (điều kiện chuẩn)")
    save(fig, "fig03_nguong.png")


# ---------------------------------------------------------------------------
def fig_main_results() -> None:
    df = pd.read_csv(RES / "lfw_test_summary.csv")
    conds = [c for c in C.CONDITIONS if c in set(df["condition"])]
    df = df.set_index("condition").loc[conds]
    x = np.arange(len(conds))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    w = 0.38
    ax.bar(x - w / 2, df["det_rate_genuine"] * 100, w, color=C_BLUE, label="Tỷ lệ phát hiện khuôn mặt")
    ax.bar(x + w / 2, df["tpr"] * 100, w, color=C_GREEN, label="TPR (nhận đúng người)")
    for i, (d, t) in enumerate(zip(df["det_rate_genuine"] * 100, df["tpr"] * 100)):
        ax.text(i - w / 2, d + 0.8, f"{d:.1f}", ha="center", fontsize=8)
        ax.text(i + w / 2, t + 0.8, f"{t:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in conds], fontsize=9)
    ax.set_ylim(80, 104); ax.set_ylabel("%"); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("(a) Tỷ lệ phát hiện và nhận đúng theo điều kiện")

    ax = axes[1]
    frr = df["frr"] * 100
    yerr_lo = (df["frr"] - df["frr_ci_lo"]) * 100
    yerr_hi = (df["frr_ci_hi"] - df["frr"]) * 100
    ax.bar(x - w / 2, frr, w, color=C_RED, label="FRR (bỏ sót / nhận sai)",
           yerr=[yerr_lo.clip(lower=0), yerr_hi.clip(lower=0)], capsize=3)
    ax.bar(x + w / 2, df["far"] * 100, w, color=C_BLUE, label="FAR (nhận nhầm người lạ)")
    for i, v in enumerate(frr):
        ax.text(i - w / 2, v + 1.1, f"{v:.1f}%".replace(".", ","), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in conds], fontsize=9)
    ax.set_ylim(0, max(frr.max() * 1.35, 18)); ax.set_ylabel("%")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("(b) FRR (kèm khoảng tin cậy Wilson 95%) và FAR")
    fig.tight_layout()
    save(fig, "fig04_ket_qua_theo_dieu_kien.png")


# ---------------------------------------------------------------------------
def fig_similarity_box() -> None:
    test = pd.read_csv(RES / "lfw_test_attempts.csv")
    test["det_ok"] = test["det_ok"].astype(bool)
    info = load_json("lfw_selected_threshold.json")
    tau = info["threshold"]
    conds = [c for c in C.CONDITIONS if c in set(test["condition"])]
    fig, ax = plt.subplots(figsize=(FIGSIZE_W, 4.0))
    positions, data, colors, labels = [], [], [], []
    for i, c in enumerate(conds):
        g = test[(test["condition"] == c) & (test["role"] == "genuine") & test["det_ok"]]["similarity"]
        im = test[(test["condition"] == c) & (test["role"] == "impostor") & test["det_ok"]]["similarity"]
        positions += [i * 2.6, i * 2.6 + 0.9]
        data += [g.values, im.values]
        colors += [C_GREEN, C_ORANGE]
    bp = ax.boxplot(data, positions=positions, widths=0.72, patch_artist=True, showfliers=True,
                    flierprops=dict(markersize=2.5, alpha=0.5), medianprops=dict(color="black", lw=1.2))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col); patch.set_alpha(0.65); patch.set_edgecolor("black"); patch.set_linewidth(0.8)
    ax.axhline(tau, color=C_RED, ls="--", lw=1.6)
    ax.text(len(conds) * 2.6 - 1.0, tau + 0.02, f"τ* = {tau:.2f}".replace(".", ","), color=C_RED, fontsize=9.5, ha="right")
    ax.set_xticks([i * 2.6 + 0.45 for i in range(len(conds))])
    ax.set_xticklabels([SHORT[c] for c in conds], fontsize=9)
    ax.set_ylabel("Cosine similarity (chỉ ảnh phát hiện được)")
    ax.set_ylim(-0.02, 1.02)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=C_GREEN, alpha=0.65, label="Genuine (đúng người)"),
                       Patch(facecolor=C_ORANGE, alpha=0.65, label="Impostor (người lạ)")],
              loc="lower left", fontsize=8.5, ncol=2)
    ax.set_title("Phân bố cosine similarity giữa người đăng ký và người lạ theo điều kiện")
    save(fig, "fig05_similarity_boxplot.png")


# ---------------------------------------------------------------------------
def fig_latency() -> None:
    df = pd.read_csv(RES / "lfw_test_summary.csv").set_index("condition")
    conds = [c for c in C.CONDITIONS if c in df.index]
    x = np.arange(len(conds))
    fig, ax = plt.subplots(figsize=(FIGSIZE_W, 3.4))
    ax.bar(x, df.loc[conds, "latency_mean_ms"], 0.55, color=C_BLUE, label="Trung bình")
    ax.scatter(x, df.loc[conds, "latency_p95_ms"], color=C_ORANGE, zorder=3, marker="D", s=34, label="P95")
    for i, (m, p) in enumerate(zip(df.loc[conds, "latency_mean_ms"], df.loc[conds, "latency_p95_ms"])):
        ax.text(i, m + 12, f"{m:.0f} ms".replace(".", ","), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in conds], fontsize=9)
    ax.set_ylabel("Thời gian xử lý (ms/khung hình)")
    ax.set_ylim(0, max(df.loc[conds, "latency_p95_ms"].max() * 1.25, 600))
    ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title("Thời gian xử lý trung bình và P95 theo điều kiện (CPU, det_size = 640)")
    save(fig, "fig06_thoi_gian_xu_ly.png")


# ---------------------------------------------------------------------------
def fig_quality_distributions() -> None:
    val = pd.read_csv(RES / "lfw_val_attempts.csv")
    val["det_ok"] = val["det_ok"].astype(bool)
    params = load_json("solutions_params.json", {})
    thr_blur = params.get("blur", {}).get("threshold")
    thr_face = params.get("distance", {}).get("threshold_px")
    thr_dark = params.get("lowlight", {}).get("dark_brightness_threshold")
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.4))
    # (a) sharpness
    ax = axes[0]
    a = val[val["condition"] == "chuan"]["sharpness"]; b = val[val["condition"] == "mo"]["sharpness"]
    bins = np.linspace(0, max(a.max(), 260), 35)
    ax.hist(a.clip(upper=bins[-1]), bins=bins, color=C_BLUE, alpha=0.65, label="Chuẩn (đủ sáng)")
    ax.hist(b, bins=bins, color=C_RED, alpha=0.75, label="Ảnh mờ")
    if thr_blur:
        ax.axvline(thr_blur, color="black", ls="--", lw=1.3)
        ax.text(thr_blur + 6, ax.get_ylim()[1] * 0.9, f"ngưỡng {thr_blur:.0f}", fontsize=8)
    ax.set_xlabel("Phương sai Laplacian (độ nét)"); ax.set_ylabel("Số ảnh")
    ax.set_title("(a) Độ nét"); ax.legend(fontsize=7.5); ax.grid(True, alpha=0.25)
    # (b) face_px
    ax = axes[1]
    a = val[(val["condition"] == "chuan") & val["det_ok"]]["face_px"]
    b = val[(val["condition"] == "khoang_cach") & val["det_ok"]]["face_px"]
    bins = np.linspace(0, max(a.max(), 160), 30)
    ax.hist(a, bins=bins, color=C_BLUE, alpha=0.65, label="Chuẩn (gần)")
    ax.hist(b, bins=bins, color=C_ORANGE, alpha=0.8, label="Khoảng cách xa")
    if thr_face:
        ax.axvline(thr_face, color="black", ls="--", lw=1.3)
        ax.text(thr_face + 3, ax.get_ylim()[1] * 0.9, f"ngưỡng {thr_face:.0f} px", fontsize=8)
    ax.set_xlabel("Chiều cao khung khuôn mặt (pixel)"); ax.set_ylabel("Số ảnh")
    ax.set_title("(b) Kích thước khuôn mặt"); ax.legend(fontsize=7.5); ax.grid(True, alpha=0.25)
    # (c) brightness
    ax = axes[2]
    a = val[val["condition"] == "chuan"]["brightness"]; b = val[val["condition"] == "thieu_sang"]["brightness"]
    bins = np.linspace(0, 180, 30)
    ax.hist(a, bins=bins, color=C_BLUE, alpha=0.65, label="Chuẩn (đủ sáng)")
    ax.hist(b, bins=bins, color="#555555", alpha=0.8, label="Thiếu sáng")
    if thr_dark:
        ax.axvline(thr_dark, color="black", ls="--", lw=1.3)
        ax.text(thr_dark + 3, ax.get_ylim()[1] * 0.9, f"ngưỡng {thr_dark:.0f}", fontsize=8)
    ax.set_xlabel("Độ sáng trung bình (0–255)"); ax.set_ylabel("Số ảnh")
    ax.set_title("(c) Độ sáng"); ax.legend(fontsize=7.5); ax.grid(True, alpha=0.25)
    fig.tight_layout()
    save(fig, "fig07_phan_bo_chat_luong.png")


# ---------------------------------------------------------------------------
def fig_solutions() -> None:
    vote = pd.read_csv(RES / "solutions_vote.csv")
    adapt = pd.read_csv(RES / "solutions_adaptive_threshold.csv")
    low = pd.read_csv(RES / "solutions_lowlight.csv")
    conds = [c for c in C.CONDITIONS if c in set(vote["condition"])]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    # (a) vote
    ax = axes[0]
    v = vote.set_index("condition").loc[conds]
    x = np.arange(len(conds)); w = 0.38
    ax.bar(x - w / 2, v["single_frr"] * 100, w, color=C_GRAY, label="1 khung")
    ax.bar(x + w / 2, v["vote3_frr"] * 100, w, color=C_GREEN, label="Bình chọn 3 khung")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in conds], fontsize=7.5)
    ax.set_ylabel("FRR (%)"); ax.set_title("(a) Bình chọn đa khung hình"); ax.legend(fontsize=7.5)
    # (b) adaptive
    ax = axes[1]
    a = adapt[adapt["condition"].isin(conds)].set_index("condition").loc[conds]
    ax.bar(x - w / 2, a["frr_base"] * 100, w, color=C_GRAY, label="Ngưỡng cố định τ*")
    ax.bar(x + w / 2, a["frr_adapt"] * 100, w, color=C_BLUE, label="Ngưỡng thích ứng")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in conds], fontsize=7.5)
    ax.set_ylabel("FRR (%)"); ax.set_title("(b) Ngưỡng thích ứng theo det_score"); ax.legend(fontsize=7.5)
    # (c) low light
    ax = axes[2]
    vals = [low.iloc[0]["tpr"] * 100, low.iloc[1]["tpr"] * 100]
    bars = ax.bar(["Gốc\n(thiếu sáng)", "Có tăng cường\nánh sáng"], vals, color=[C_GRAY, C_ORANGE], width=0.55)
    for b, vv in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, vv + 1, f"{vv:.1f}%".replace(".", ","), ha="center", fontsize=9)
    ax.set_ylim(0, 115); ax.set_ylabel("TPR (%)")
    ax.set_title("(c) Tăng cường ảnh thiếu sáng\n(phương pháp chọn trên validation)", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig08_so_sanh_giai_phap.png")


# ---------------------------------------------------------------------------
def fig_pipeline() -> None:
    df = pd.read_csv(RES / "solutions_pipeline.csv")
    conds = [c for c in C.CONDITIONS if c in set(df["condition"])]
    d = df.set_index("condition").loc[conds]
    x = np.arange(len(conds)); w = 0.2
    fig, ax = plt.subplots(figsize=(FIGSIZE_W, 3.8))
    ax.bar(x - 1.5 * w, d["base_ca_rate"] * 100, w, color=C_GRAY, label="Gốc: 1 khung, ngưỡng cố định")
    ax.bar(x - 0.5 * w, d["prop_ca_rate_all"] * 100, w, color=C_GREEN, label="Đề xuất: nhận đúng (tính cả phiên phải chụp lại)")
    ax.bar(x + 0.5 * w, d["prop_retake_rate_genuine"] * 100, w, color=C_ORANGE, label="Đề xuất: yêu cầu chụp lại")
    ax.bar(x + 1.5 * w, d["prop_fa_rate"] * 100, w, color=C_RED, label="Đề xuất: người lạ bị nhận sai (FAR)")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in conds], fontsize=9)
    ax.set_ylabel("% phiên (3 khung hình)")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    ax.set_title("Hiệu quả pipeline đề xuất so với chấm công 1 khung (60 phiên thật + 20 phiên người lạ/điều kiện)")
    save(fig, "fig09_pipeline.png")


# ---------------------------------------------------------------------------
def fig_demo_attendance() -> None:
    """Ảnh minh họa kết quả nhận diện + chấm công trên một ảnh LFW (dùng hệ thống thật)."""
    from src.attendance import AttendanceSession, AttendanceSystem
    from src.config import load_config
    from src.database import FaceDatabase
    from src.face_engine import FaceEngine

    cfg = load_config()
    db = FaceDatabase.load(ROOT / "outputs" / "db" / "lfw_db.npz")
    engine = FaceEngine(model_name=cfg["model"]["name"], root=cfg["_paths"]["models"],
                        det_size=cfg["model"]["det_size"], providers=cfg["model"]["providers"],
                        allowed_modules=cfg["model"]["allowed_modules"])
    info = load_json("lfw_selected_threshold.json")
    system = AttendanceSystem(engine, db, threshold=info["threshold"], min_det_score=0.5)
    split = json.load(open(ROOT / "data" / "lfw" / "split.json", encoding="utf-8"))
    lfw_dir = ROOT / "data" / "lfw" / "lfw_funneled"

    # 3 ảnh minh họa: 2 người đăng ký + 1 người lạ
    from datetime import datetime
    from matplotlib.patches import Rectangle

    samples = [("E07", 0), ("E12", 2), ("U03", 1)]
    session = AttendanceSession("2026-12-27", db.info(), "07:00", "07:15",
                                cooldown_seconds=0, session_name="minh_hoa")
    t0 = datetime(2026, 12, 27, 7, 2)
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 4.3),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
    for k, (subj, idx) in enumerate(samples):
        s = next(x for x in split["subjects"] if x["subject_id"] == subj)
        rel = s["test"][idx]
        frame = cv2.imread(str(lfw_dir / rel))
        fr = system.recognize(frame, use_gates=False)
        ax = axes[k]
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        caption = "Không phát hiện khuôn mặt"
        if fr.faces:
            fm = fr.faces[0]
            x1, y1, x2, y2 = fm.face.bbox
            ok = fm.match.accepted
            col = C_GREEN if ok else C_RED
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=col, lw=2.2))
            who = fm.match.person_id if ok else "Người lạ"
            caption = f"{who}: {fm.match.similarity:.2f}"
            ax.set_xlabel(caption, fontsize=10, color=col, fontweight="bold")
            session.record(fm.match if ok else None, t0.replace(minute=2 + 3 * k), source="demo", note=subj)
        ax.set_title(f"Ảnh {k + 1} — {subj}", fontsize=10.5)
    # Bảng tổng hợp bên phải
    ax = axes[3]
    ax.axis("off"); ax.grid(False)
    ax.set_facecolor("#f7f7f7")
    lines = ["PHIÊN CHẤM CÔNG", "Ngày 27/12/2026 — Ngưỡng 0,40", ""]
    for row in session.summary()[:12]:
        st = row["Trạng thái"]
        lines.append(f"{row['Mã']}  ·  {st}  ·  {row['Giờ vào'] or '--:--'}")
    c = session.counts()
    lines += ["", f"Có mặt: {c['CÓ MẶT']}   Trễ: {c['ĐI TRỄ']}   Vắng: {c['VẮNG']}",
              f"Người lạ đã ghi log: {session.unknown_count()}"]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8.9, transform=ax.transAxes,
            linespacing=1.45, color="#1a1a1a")
    fig.suptitle("Minh họa kết quả nhận diện và chấm công trên ảnh dữ liệu LFW (hệ thống thật, chưa qua bước lọc chất lượng)",
                 fontsize=11.5, y=1.03)
    fig.tight_layout()
    save(fig, "fig10_minh_hoa_cham_cong.png")


# ---------------------------------------------------------------------------
def fig_placeholder_group():
    """Khung hình chờ để nhóm chèn ảnh và kết quả thử nghiệm với 3 thành viên."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
    for ax, name in zip(axes, ["Thành viên 1", "Thành viên 2", "Thành viên 3"]):
        ax.set_facecolor("#F2F2F2")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for spine in ax.spines.values():
            spine.set_color("#BFBFBF"); spine.set_linewidth(1.0)
        ax.text(0.5, 0.58, "Chèn ảnh chụp\ntại đây", ha="center", va="center",
                fontsize=13, color="#808080", transform=ax.transAxes)
        ax.set_title(name, fontsize=11.5, color="#404040")
        ax.text(0.5, 0.22, "điều kiện: ……… / kết quả: ………", ha="center", va="center",
                fontsize=10, color="#808080", transform=ax.transAxes)
    fig.suptitle("Khung chờ: kết quả thử nghiệm của nhóm trên ảnh của ba thành viên", fontsize=12, color="#404040")
    fig.tight_layout()
    save(fig, "fig11_khung_nhom.png")


def main() -> None:
    setup_style()
    fig_architecture()
    fig_conditions()
    fig_threshold()
    if (RES / "lfw_test_summary.csv").exists():
        fig_main_results()
        fig_similarity_box()
        fig_latency()
    else:
        print("Thiếu lfw_test_summary.csv — bỏ qua biểu đồ kết quả test")
    if (RES / "lfw_val_attempts.csv").exists():
        fig_quality_distributions()
    if (RES / "solutions_vote.csv").exists() and (RES / "solutions_lowlight.csv").exists():
        fig_solutions()
        fig_pipeline()
    if (ROOT / "outputs" / "db" / "lfw_db.npz").exists():
        fig_demo_attendance()
    fig_placeholder_group()


if __name__ == "__main__":
    main()
