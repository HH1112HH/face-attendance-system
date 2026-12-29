# Hệ thống chấm công tự động nhận diện khuôn mặt bằng học sâu (SCRFD + ArcFace)

Mã nguồn phục vụ đồ án nhóm học phần **Kỹ năng viết báo cáo** — Khoa Kỹ thuật và Công nghệ, Đại học Huế.
Hệ thống gồm: đăng ký khuôn mặt, chấm công từ ảnh/webcam, ghi log CSV/Excel, và bộ thí nghiệm đánh giá
ảnh hưởng của điều kiện chụp cùng các giải pháp cải thiện.

## 1. Công nghệ

| Thành phần | Công cụ |
|---|---|
| Phát hiện khuôn mặt | **SCRFD-10G** (trong gói InsightFace `buffalo_l`) |
| Trích đặc trưng / nhận diện | **ArcFace w600k_r50** (embedding 512 chiều, cosine similarity) |
| Thư viện suy luận | `insightface` 2.2 + `onnxruntime` 1.23 (CPU) |
| Xử lý ảnh, đọc webcam | OpenCV (`opencv-python`) |
| Lưu báo cáo, thống kê | pandas + openpyxl (CSV/Excel) |
| Biểu đồ báo cáo | matplotlib |
| Dữ liệu thí nghiệm | **LFW-funneled** (Huang et al., 2008) — ảnh màu 250×250 |

Python: **3.10** (đã chạy thử; `insightface` chưa chắc có bản cài sẵn cho Python 3.14).

## 2. Cấu trúc thư mục

```
face-attendance-system/
├── configs/default.yaml          # ngưỡng cosine, chất lượng, giờ làm việc...
├── src/
│   ├── conditions.py             # 5 điều kiện chụp mô phỏng + CLAHE/gamma/auto-brighten + sharpness
│   ├── face_engine.py            # bọc InsightFace: SCRFD + ArcFace (analyze; tách detect/embed/warmup cho realtime)
│   ├── database.py               # FaceDatabase: template trung bình 512-d, so khớp cosine
│   ├── attendance.py             # nghiệp vụ chấm công, bình chọn đa khung, xuất CSV/Excel
│   ├── realtime.py               # luồng webcam tối ưu: camera thread, IoU tracking, cache embedding, vote
│   ├── overlay.py                # vẽ overlay lên khung camera (dùng chung cho cửa sổ + GUI)
│   └── metrics.py                # Wilson CI, Wilson/ROC-AUC, confusion...
├── scripts/
│   ├── download_lfw.py           # tải + giải nén LFW-funneled (243 MB)
│   ├── prepare_lfw.py            # tạo split.json: 30 người đăng ký + 10 người lạ; 5/3/8 ảnh mỗi người
│   ├── run_lfw_experiment.py     # thí nghiệm chính: enroll → chọn ngưỡng (val) → test 5 điều kiện
│   ├── run_solutions_experiment.py  # 5 giải pháp + pipeline tổng hợp
│   ├── make_figures.py           # vẽ toàn bộ hình cho báo cáo (ra bao_cao/figures/)
│   ├── register_faces.py         # đăng ký người dùng mới từ ảnh
│   ├── attendance_images.py      # chấm công từ danh sách ảnh (xuất CSV + Excel)
│   ├── attendance_webcam.py      # chấm công realtime qua webcam (luồng tối ưu, có FPS overlay, --stats, --gui)
│   ├── attendance_gui.py         # giao diện nút bấm (Tkinter): Điểm danh / Tự động / Mở báo cáo / Thoát
│   ├── evaluate_new_member.py    # đánh giá khuôn mặt thành viên mới trên DB LFW (CSV + Markdown)
│   └── capture_dataset.py        # công cụ chụp ảnh cho thành viên theo điều kiện (có --consent)
├── docs/me01/                    # kết quả thử nghiệm thêm khuôn mặt ME01 (báo cáo + CSV, không có ảnh)
├── tests/                        # 72 kiểm thử đơn vị: test_core (16), test_realtime (30), test_evaluate_new_member (14), test_overlay_and_checkin (12)
├── data/                         # (tự sinh, không nằm trong repo) lfw/, nhom_photos/
├── models/                       # (tự tải lần đầu, không nằm trong repo) buffalo_l
└── outputs/                      # (tự sinh, không nằm trong repo)
    ├── db/                       # face_db.npz (đăng ký thật), lfw_db.npz (thí nghiệm)
    ├── results/                  # CSV/JSON kết quả thí nghiệm
    ├── figures/                  # (hình gốc do make_figures sinh ra nằm ở bao_cao/figures/)
    ├── attendance/               # báo cáo chấm công từng phiên
    └── logs/                     # log chạy thí nghiệm
```

## 3. Cài đặt (một lần)

Từ thư mục gốc repo (khuyến nghị Python 3.10):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Lần chạy đầu tiên, InsightFace tự tải gói `buffalo_l.zip` (~282 MB) về `models/models/buffalo_l/` (thư mục `models/` không nằm trong repo, được tạo khi chạy lần đầu).
Lưu ý Windows: luôn chạy kèm `-X utf8` (hoặc đặt `PYTHONUTF8=1`) để in tiếng Việt không lỗi trên console.

## 4. Tái lập thí nghiệm LFW

```powershell
# B1. Tải LFW + tạo split (bỏ qua nếu đã có data/lfw/)
.\.venv\Scripts\python.exe -X utf8 scripts\download_lfw.py
.\.venv\Scripts\python.exe -X utf8 scripts\prepare_lfw.py

# B2. Thí nghiệm chính (~20 phút trên CPU, 1600 lượt test + 600 lượt validation)
.\.venv\Scripts\python.exe -X utf8 scripts\run_lfw_experiment.py --stage all

# B3. Đánh giá 5 giải pháp + pipeline tổng hợp (~7 phút)
.\.venv\Scripts\python.exe -X utf8 scripts\run_solutions_experiment.py

# B4. Vẽ hình cho báo cáo
.\.venv\Scripts\python.exe -X utf8 scripts\make_figures.py

# Chạy thử nhanh (3 người đăng ký + 2 người lạ, 2 điều kiện, có hậu tố smoke):
.\.venv\Scripts\python.exe -X utf8 scripts\run_lfw_experiment.py --stage all --max-enrolled 3 --max-unenrolled 2 --conditions chuan mo --tag smoke
```

Kết quả chính nằm ở `outputs/results/`:

| Tệp | Nội dung |
|---|---|
| `lfw_enroll.csv` | 150 ảnh đăng ký (30 người × 5 ảnh), tỷ lệ phát hiện, thời gian |
| `lfw_val_attempts.csv`, `lfw_val_summary.csv` | 600 lượt validation (5 điều kiện) |
| `lfw_threshold_sweep.csv`, `lfw_selected_threshold.json` | Quét ngưỡng cosine + ngưỡng chọn τ* (hiện tại 0,40) |
| `lfw_test_attempts.csv` | 1600 lượt test (5 điều kiện × 320 lượt): similarity, det_score, face_px, sharpness, brightness, latency, outcome |
| `lfw_test_summary.csv` | Bảng chỉ số theo điều kiện: detection rate, TPR/FRR, FAR, accuracy, AUC, Wilson CI, latency |
| `solutions_blur_filter.csv`, `solutions_distance_filter.csv` | Lọc ảnh mờ / lọc khoảng cách xa |
| `solutions_vote.csv` | Bình chọn 3 khung hình so với 1 khung |
| `solutions_adaptive_threshold.csv`, `solutions_adaptive_val.csv` | Ngưỡng thích ứng theo `det_score` (chọn tham số trên validation) |
| `solutions_lowlight_val.csv`, `solutions_lowlight.csv`, `lfw_test_attempts_thieu_sang_enhanced.csv` | Tăng cường ảnh thiếu sáng |
| `solutions_pipeline.csv`, `solutions_params.json` | Pipeline tổng hợp + toàn bộ tham số đề xuất |

## 5. Dùng hệ thống chấm công

### 5.1. Đăng ký khuôn mặt

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\register_faces.py ^
    --id NV001 --name "Nguyen Van A" --images anh\NV001\enroll
.\.venv\Scripts\python.exe -X utf8 scripts\register_faces.py --list
```

Mỗi người nên 3–5 ảnh đủ sáng, chính diện. DB lưu tại `outputs/db/face_db.npz` (có thể đổi bằng `--db`).

### 5.2. Chấm công từ ảnh

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_images.py ^
    --images anh\buoi_sang --session-name buoi_sang --date 2026-12-27 --time 07:05
```

Xuất ra `outputs/attendance/<session>/`: `cham_cong_<session>.csv/.xlsx` (sheet `ChamCong`, `SuKien`, `ThongTin`),
`su_kien_<session>.csv`. Trạng thái: **CÓ MẶT** (≤ giờ trễ), **ĐI TRỄ** (sau `late_after`), **VẮNG** (không có lượt nào),
**NGƯỜI LẠ** (similarity < ngưỡng, ghi vào sổ sự kiện), **ĐÃ ĐIỂM DANH** (trùng trong phiên).

### 5.3. Chấm công webcam

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_webcam.py ^
    --session-name demo_webcam --time 07:05 --auto
```

Phím: `SPACE` = điểm danh, `A` = bật/tắt tự động, `Q` = thoát và xuất báo cáo.
`--time HH:MM` dùng giờ cố định cho demo; `--max-seconds 10` tự thoát sau 10 giây; `--ignore-quality` bỏ qua cảnh báo mờ/tối/xa.

**Luồng xử lý realtime** (`src/realtime.py`, không đổi kết quả thí nghiệm LFW):

1. **Camera thread** (`LatestFrameCamera`) đọc webcam liên tục và chỉ giữ khung **mới nhất** — vòng lặp nhận diện không bao giờ xử lý khung cũ nên không bị trễ tích lũy/khựng.
2. **Phát hiện theo nhịp**: SCRFD chỉ chạy mỗi `det_interval` khung (mặc định 2) ở `det_size` 320; giữa các khung, khuôn mặt được **theo dõi bằng IoU tracking** (gán vào track cũ, làm mượt bbox để vẽ). Khi khuôn mặt nhỏ < `far_face_px` hoặc track vừa bị mất dấu, hệ thống tự thử lại ở `det_size_far` 640.
3. **Cache embedding**: ArcFace chỉ chạy khi track mới, sau `rec_interval` khung (mặc định 6), hoặc khi bấm `SPACE` để chốt; mỗi khung tối đa `max_embeds_per_frame` track được trích embedding (mặc định 1) để không dồn phép tính nặng vào cùng khung.
4. **Bình chọn đa khung**: kết quả chốt điểm danh (`SPACE` / auto) là kết quả bình chọn trên `vote_frames` khung gần nhất (mặc định 3 → cần ≥ 2 phiếu), dùng `vote_matches()`; track bị mất dấu sẽ xóa và bắt đầu lại lịch sử.
5. Overlay hiển thị thêm **FPS và số ms xử lý** ở góc trên phải.

Cờ CLI bổ sung: `--det-size`, `--det-interval`, `--rec-interval`, `--vote-frames`, `--threads` (số luồng ONNX Runtime), `--no-vote` (tắt bình chọn), `--stats` (in thống kê tốc độ khi thoát).

Ví dụ đo tốc độ trên máy CPU 8 nhân / 12 luồng (Core i5-12450HX, 1–2 khuôn mặt):

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_webcam.py ^
    --session-name demo_webcam --time 07:05 --auto --max-seconds 15 --stats
# [stats] frames=312 | detect=157 lần (TB 21.8 ms) | embed=52 lần (TB 129.7 ms) | xử lý TB 34.2 ms/khung (~29.3 FPS)
```

Nếu máy vẫn chậm, giảm tải theo thứ tự: `--det-size 256`, `--det-interval 3`, `--rec-interval 8`, hoặc tăng `onnx_threads` trong config.

### 5.5. Giao diện nút bấm (Tkinter)

Chạy bằng cờ `--gui` của `attendance_webcam.py` hoặc chạy trực tiếp `attendance_gui.py` (tham số giống nhau):

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_gui.py --session-name phien_gui --time 07:05 --auto
```

Cửa sổ gồm: video nhận diện bên trái; bên phải là **thông tin phiên, nút bấm, bảng điểm danh trực tiếp
(Mã/Họ tên/Trạng thái/Giờ vào/Similarity) và nhật ký phiên**. Nút bấm: **📷 Điểm danh**, **🔄 Tự động BẬT/TẮT**,
**📂 Mở thư mục báo cáo**, **⏹ Thoát** (thoát sẽ xuất CSV + Excel). Phím tắt `SPACE / A / Q` vẫn hoạt động.

### 5.6. Thử nghiệm thêm khuôn mặt thành viên vào bộ dữ liệu

Kết quả đăng ký + đánh giá khuôn mặt thành viên ME01 (thêm vào DB 30 người LFW) nằm ở
[`docs/me01/KET_QUA_THU_NGHIEM_ME01.md`](docs/me01/KET_QUA_THU_NGHIEM_ME01.md) kèm CSV số liệu.
Tóm tắt: 48/48 lượt đúng ở 6/7 điều kiện hợp lý (sim TB 0,77–0,91), 0/60 ảnh LFW nhận nhầm sang ME01
(cosine impostor ≤ 0,16). Quy trình lặp lại cho người khác bằng `scripts/evaluate_new_member.py`.
Ảnh/embedding khuôn mặt không nằm trong repo (chỉ ở máy local, đã bị `.gitignore`).

### 5.4. Chụp ảnh nhóm (3 thành viên) sau này

```powershell
# Mỗi người: 5 ảnh đăng ký
.\.venv\Scripts\python.exe -X utf8 scripts\capture_dataset.py ^
    --person-id E01 --name "Ho Van Thien Hoang" --mode enroll --count 5 --consent
# Mỗi người × 8 ảnh/điều kiện test
.\.venv\Scripts\python.exe -X utf8 scripts\capture_dataset.py ^
    --person-id E01 --mode test --condition thieu_sang --count 8 --consent
```

Ảnh lưu vào `data/nhom_photos/<person_id>/enroll|test/<condition>/` kèm `info.json`.
Sau khi có ảnh, có thể dùng `register_faces.py` + `attendance_images.py` để chạy lại toàn bộ pipeline thực tế.

## 6. Cấu hình (`configs/default.yaml`)

| Khóa | Ý nghĩa | Giá trị hiện tại |
|---|---|---|
| `model.name`, `model.det_size` | gói InsightFace, kích thước đầu vào SCRFD | `buffalo_l`, `640` |
| `thresholds.cosine` | ngưỡng cosine chấp nhận | `0.40` (chọn trên validation LFW) |
| `thresholds.min_det_score` | bỏ qua khuôn mặt có det_score thấp | `0.50` |
| `thresholds.blur_laplacian` | ngưỡng lọc ảnh mờ (phương sai Laplacian vùng trung tâm, ảnh 250×250) | `14.5` (chọn trên validation LFW) |
| `thresholds.min_face_px` | chiều cao khuôn mặt tối thiểu (pixel) | `50.8` |
| `thresholds.dark_brightness` | độ sáng trung bình để kích hoạt tăng cường sáng | `38.8` |
| `thresholds.enhance_gamma` | gamma làm sáng khi thiếu sáng | `2.2` |
| `attendance.work_start`, `late_after`, `cooldown_seconds` | nghiệp vụ chấm công | `07:00`, `07:15`, `30` |
| `realtime.det_size`, `det_size_far`, `far_face_px` | SCRFD cho webcam; tự nâng lên `det_size_far` khi mặt nhỏ hơn `far_face_px` | `320`, `640`, `100` |
| `realtime.det_interval`, `rec_interval` | số khung giữa 2 lần phát hiện / giữa 2 lần trích embedding mỗi track | `2`, `6` |
| `realtime.max_embeds_per_frame` | tối đa số track được trích embedding trong 1 khung (giãn tải) | `1` |
| `realtime.track_iou`, `max_miss`, `smooth_bbox` | ngưỡng IoU nối track, số lần mất dấu tối đa, hệ số làm mượt bbox | `0.35`, `6`, `0.5` |
| `realtime.vote_frames` | số khung bình chọn khi chốt điểm danh (cần ≥ ⌈K/2⌉ phiếu) | `3` |
| `realtime.onnx_threads`, `cv_threads` | số luồng CPU cho ONNX Runtime / OpenCV | `6`, `2` |

## 7. Kiểm thử

```powershell
# Toàn bộ kiểm thử (test_core 16 + test_realtime 30 + test_evaluate_new_member 14 + test_overlay_and_checkin 12 = 72 test)
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -p "test_*.py" -v
```

## 8. Đạo đức & dữ liệu cá nhân

- Ảnh khuôn mặt là dữ liệu sinh trắc học; chỉ thu ảnh của người đã đồng ý (`--consent`) và ẩn danh khi nộp.
- Bộ LFW là dữ liệu công khai dùng cho nghiên cứu (ảnh người nổi tiếng); không dùng để suy diễn thông tin cá nhân ngoài mục đích học thuật.
- Kết quả chỉ mang tính thí nghiệm trên mô phỏng và tập công khai, **không tuyên bố triển khai thực tế** khi chưa kiểm chứng thêm (chống giả mạo, đồng ý người dùng, lưu trữ bảo mật...).
