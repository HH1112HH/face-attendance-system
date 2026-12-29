# Chấm công khuôn mặt bằng học sâu — SCRFD + ArcFace

Hệ thống **điểm danh tự động bằng nhận diện khuôn mặt** phục vụ đồ án môn **Kỹ năng viết báo cáo**
(Khoa Kỹ thuật và Công nghệ, Đại học Huế). Máy phát hiện khuôn mặt từ webcam/ảnh, tự nhận ra người
đã đăng ký, ghi lại giờ vào — trạng thái **CÓ MẶT / ĐI TRỄ / VẮNG / NGƯỜI LẠ** — và xuất báo cáo
CSV + Excel. Kèm theo bộ thí nghiệm đánh giá ảnh hưởng của 5 điều kiện chụp (đủ sáng, thiếu sáng,
nghiêng đầu, đứng xa, ảnh mờ) trên tập LFW và các giải pháp cải thiện.

> **Tóm tắt cho người mới:** mô hình SCRFD + ArcFace là **pretrained** (không cần huấn luyện);
> mỗi người chỉ cần **đăng ký 3–5 ảnh** → hệ thống lưu thành một template embedding 512 chiều và
> so khớp bằng cosine similarity. Chi tiết ở mục *Cơ chế hoạt động*.

---

## ✨ Tính năng

| Tính năng | Mô tả |
|---|---|
| 📷 Webcam thời gian thực | Nhận diện mượt 15–30 FPS nhờ IoU tracking + chỉ trích embedding khi cần (xem mục Hiệu năng) |
| 🖱️ Giao diện nút bấm | Cửa sổ Tkinter thân thiện: nút **Điểm danh / Tự động BẬT-TẮT / Mở báo cáo / Thoát**, bảng điểm danh trực tiếp, nhật ký phiên |
| ⌨️ Chế độ phím tắt | Cửa sổ OpenCV gọn: `SPACE` điểm danh, `A` tự động, `Q` thoát |
| 🖼️ Chấm công từ ảnh | Quét cả thư mục ảnh như từng lượt quẹt thẻ, xuất CSV + Excel (3 sheet) |
| 🗂️ Đăng ký khuôn mặt | `register_faces.py` — thêm/sửa/xóa người, xem danh sách |
| 🧪 Thí nghiệm LFW | Tái lập đầy đủ: enroll → chọn ngưỡng → test 5 điều kiện → 5 giải pháp → vẽ hình |
| 👤 Đánh giá thành viên mới | `evaluate_new_member.py` — tự đánh giá khuôn mặt bất kỳ + so với 30 người LFW → CSV + báo cáo |

## 🚀 Bắt đầu nhanh (2 phút)

```powershell
# 1. Lấy mã nguồn
git clone https://github.com/HH1112HH/face-attendance-system.git
cd face-attendance-system

# 2. Tạo môi trường + cài thư viện (khuyến nghị Python 3.10)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Đăng ký khuôn mặt của bạn (3–5 ảnh đủ sáng, chính diện)
.\.venv\Scripts\python.exe -X utf8 scripts\register_faces.py --id NV001 --name "Nguyen Van A" --images anh\NV001\enroll

# 4. Chạy giao diện nút bấm (hoặc attendance_webcam.py nếu thích phím tắt)
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_gui.py --session-name sang --time 07:05 --auto
```

- Lần chạy đầu, InsightFace **tự tải model** `buffalo_l.zip` (~282 MB) vào `models/` — chỉ một lần.
- Các thư mục `data/`, `models/`, `outputs/` tự sinh khi chạy và **không nằm trong repo**.
- Windows: luôn chạy kèm `-X utf8` (hoặc đặt `PYTHONUTF8=1`) để tiếng Việt hiển thị đúng.

## 🔍 Công nghệ và cơ chế hoạt động

| Thành phần | Công cụ | Vai trò |
|---|---|---|
| Phát hiện khuôn mặt | **SCRFD-10G** (gói InsightFace `buffalo_l`) | Tìm vị trí + 5 điểm mốc từng khuôn mặt |
| Nhận diện | **ArcFace w600k_r50** | Biến khuôn mặt thành vector 512 chiều |
| So khớp | Cosine similarity, ngưỡng **0.40** | ≥ ngưỡng → nhận ra người đã đăng ký; < ngưỡng → NGƯỜI LẠ |
| Đăng ký | Trung bình 3–5 embedding chuẩn hóa L2 | Mỗi người = 1 template; thêm/xóa tức thì, không huấn luyện lại |
| Thư viện suy luận | `insightface` + `onnxruntime` (CPU) | Chạy hoàn toàn trên CPU |
| Xử lý ảnh/video | OpenCV, scikit-image | Đọc webcam, tiền xử lý, vẽ overlay |
| Báo cáo | pandas + openpyxl | Xuất CSV / Excel 3 sheet (ChamCong, SuKien, ThongTin) |
| Dữ liệu thí nghiệm | **LFW-funneled** (Huang et al., 2008) | Ảnh công khai 250×250 để đánh giá định lượng |

## 📁 Cấu trúc thư mục

```
face-attendance-system/
├── configs/default.yaml          # ngưỡng cosine, chất lượng, giờ làm việc, tham số realtime…
├── src/
│   ├── conditions.py             # 5 điều kiện chụp giả lập + CLAHE/gamma/tăng sáng + đo nét
│   ├── face_engine.py            # bọc SCRFD + ArcFace (analyze; tách detect/embed/warmup cho realtime)
│   ├── database.py               # FaceDatabase: lưu template, so khớp cosine
│   ├── attendance.py             # phiên chấm công, bình chọn đa khung, xuất CSV/Excel
│   ├── realtime.py               # camera thread + IoU tracking + cache embedding + vote (chống lag)
│   ├── overlay.py                # vẽ khung/tên/trạng thái lên video (dùng chung 2 giao diện)
│   └── metrics.py                # Wilson CI, ROC-AUC, confusion matrix…
├── scripts/
│   ├── register_faces.py         # đăng ký / liệt kê / xóa khuôn mặt
│   ├── attendance_gui.py         # 🖱️ giao diện nút bấm (Tkinter)
│   ├── attendance_webcam.py      # ⌨️ chấm công webcam (phím tắt, kèm cờ --gui)
│   ├── attendance_images.py      # chấm công hàng loạt từ thư mục ảnh
│   ├── capture_dataset.py        # chụp ảnh thành viên theo điều kiện (có --consent)
│   ├── evaluate_new_member.py    # đánh giá khuôn mặt thành viên mới trên DB LFW
│   ├── download_lfw.py / prepare_lfw.py      # tải LFW + tạo danh sách chia dữ liệu
│   └── run_lfw_experiment.py / run_solutions_experiment.py / make_figures.py
├── docs/me01/                    # kết quả thử nghiệm thêm khuôn mặt thành viên (báo cáo + CSV)
├── tests/                        # 72 kiểm thử đơn vị (4 file, chạy < 2 giây)
├── requirements.txt
└── README.md
```

## 📖 Hướng dẫn sử dụng

### 1) Đăng ký khuôn mặt

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\register_faces.py ^
    --id NV001 --name "Nguyen Van A" --images anh\NV001\enroll
.\.venv\Scripts\python.exe -X utf8 scripts\register_faces.py --list
```

Mỗi người nên có **3–5 ảnh đủ sáng, chính diện** để template ổn định. DB lưu tại
`outputs/db/face_db.npz` (có thể trỏ DB khác bằng `--db`).

### 2) Chấm công từ ảnh (hàng loạt)

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_images.py ^
    --images anh\buoi_sang --session-name buoi_sang --date 2026-12-29 --time 07:05
```

### 3) Chấm công webcam — chế độ phím tắt

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_webcam.py --session-name demo --time 07:05 --auto
```

`SPACE` = điểm danh · `A` = bật/tắt tự động · `Q` = thoát (xuất CSV + Excel). Trên màn hình hiển thị
FPS thực tế và thời gian xử lý; `--stats` in thống kê khi thoát.

### 4) Chấm công webcam — giao diện nút bấm 🖱️

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_gui.py --session-name sang --time 07:05 --auto
# hoặc: attendance_webcam.py <...> --gui
```

| Nút | Công dụng |
|---|---|
| **📷 Điểm danh** | Chốt điểm danh bằng khung hình hiện tại (embedding mới + bình chọn 3 khung) |
| **🔄 Tự động BẬT/TẮT** | Ghi nhận tự động mỗi `--auto-interval` giây, không cần bấm |
| **📂 Mở thư mục báo cáo** | Mở thẳng thư mục chứa CSV/Excel của phiên |
| **⏹ Thoát (Q)** | Dừng và xuất báo cáo |

Cửa sổ gồm video nhận diện, **bảng điểm danh trực tiếp** (Mã, Họ tên, Trạng thái, Giờ vào, Similarity)
và nhật ký phiên; phím tắt `SPACE / A / Q` vẫn dùng được.

### 5) Đánh giá khuôn mặt thành viên mới

Xem báo cáo đầy đủ tại [`docs/me01/KET_QUA_THU_NGHIEM_ME01.md`](docs/me01/KET_QUA_THU_NGHIEM_ME01.md).
Tóm tắt: khi thêm khuôn mặt thành viên ME01 vào DB 30 người LFW — **48/48 lượt đúng ở các điều kiện thực tế
(similarity TB 0.77–0.91), 0/60 ảnh LFW nhận nhầm sang ME01** (cosine impostor ≤ 0.16). Lặp lại cho người khác:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\evaluate_new_member.py --person-id ME02 ^
    --name "Ten Thanh Vien" --db outputs\db\lfw_plus_me_db.npz ^
    --photos data\nhom_photos\ME02\test\chuan --out outputs\results\eval_ME02
```

## ⚡ Hiệu năng realtime (đã tối ưu để không lag)

| Giai đoạn | Thời gian xử lý | Ghi chú |
|---|---|---|
| Trước tối ưu (detect 640 + ArcFace mọi khung) | ~380–720 ms/khung (~1.4–2.6 FPS) | Hình khựng, trễ frame cũ |
| Sau tối ưu — 1 khuôn mặt (benchmark) | **~31 ms/khung (~32 FPS)** | trung vị 22 ms, p95 ~137 ms |
| Webcam thật 15 s (đo thực tế) | 70.4 ms/khung (~14 FPS), hiển thị ~31 FPS | Có tải hệ thống khác chạy cùng |

Cách đạt được: camera đọc ở **thread riêng chỉ giữ frame mới nhất** (không xử lý frame cũ) +
**IoU tracking** (SCRFD 320 chỉ chạy cách 2 khung, tự nâng 640 khi mặt nhỏ) +
**cache embedding** (ArcFace chỉ chạy khi track mới / sau 6 khung / lúc chốt) +
**giãn embedding ≤ 1 track/khung** + **bình chọn 3 khung** khi điểm danh.

Nếu máy vẫn chậm, giảm tải: `--det-size 256 --det-interval 3 --rec-interval 8` (đỏi trong
`configs/default.yaml` → mục `realtime`).

## 🧪 Tái lập thí nghiệm LFW

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\download_lfw.py
.\.venv\Scripts\python.exe -X utf8 scripts\prepare_lfw.py
.\.venv\Scripts\python.exe -X utf8 scripts\run_lfw_experiment.py --stage all      # ~20 phút
.\.venv\Scripts\python.exe -X utf8 scripts\run_solutions_experiment.py           # ~7 phút
.\.venv\Scripts\python.exe -X utf8 scripts\make_figures.py
# Chạy thử nhanh trước:
.\.venv\Scripts\python.exe -X utf8 scripts\run_lfw_experiment.py --stage all ^
    --max-enrolled 3 --max-unenrolled 2 --conditions chuan mo --tag smoke
```

Kết quả chính nằm ở `outputs/results/`: ngưỡng cosine τ* = **0.40** chọn trên validation;
accuracy 0.934–0.994 và AUC 0.972–0.996 tùy điều kiện; pipeline tổng hợp giúp chụp lại khi chất lượng kém.
(Khi clone về máy khác: chạy `download_lfw.py` trước, dữ liệu LFW không nằm trong repo.)

## ✅ Kiểm thử

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -p "test_*.py" -v
```

**72 test** (< 2 giây, không cần camera/model): nghiệp vụ chấm công & DB (16) ·
tracking/cache/vote/camera thread (30) · script đánh giá thành viên (14) · overlay & chốt điểm danh (12).

## 🔐 Đạo đức & dữ liệu cá nhân

- Ảnh khuôn mặt là **dữ liệu sinh trắc học**: chỉ chụp người đã đồng ý (cờ `--consent`), ẩn danh (ME01, ME02…)
  khi nộp bài. Ảnh, embedding và kết quả các phiên thử **không nằm trong repo** (đã bị `.gitignore`).
- LFW là tập ảnh công khai dùng cho nghiên cứu; chỉ dùng cho mục đích học thuật.
- Kết quả mang tính thí nghiệm trên mô phỏng và tập công khai — **chưa khuyến nghị triển khai thực tế**
  khi chưa kiểm chứng thêm (chống giả mạo, bảo mật lưu trữ, quy trình đồng thuận…).
