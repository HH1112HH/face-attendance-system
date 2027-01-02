# Chấm công khuôn mặt bằng học sâu — SCRFD + ArcFace

Hệ thống **điểm danh tự động bằng nhận diện khuôn mặt** phục vụ đồ án môn **Kỹ năng viết báo cáo**
(Khoa Kỹ thuật và Công nghệ, Đại học Huế). Máy phát hiện khuôn mặt từ webcam/ảnh, tự nhận ra người
đã đăng ký, ghi lại giờ vào — trạng thái **CÓ MẶT / ĐI TRỄ / VẮNG / NGƯỜI LẠ** — và xuất báo cáo
CSV + Excel. Kèm theo bộ thí nghiệm đánh giá ảnh hưởng của 5 điều kiện chụp (đủ sáng, thiếu sáng,
nghiêng đầu, đứng xa, ảnh mờ) trên tập LFW và các giải pháp cải thiện.

> **Tóm tắt cho người mới:** mô hình SCRFD + ArcFace là **pretrained** (không cần huấn luyện);
> mỗi người chỉ cần **đăng ký 3–5 ảnh** → hệ thống lưu thành một template embedding 512 chiều và
> so khớp bằng cosine similarity. Chi tiết ở mục *Cơ chế hoạt động*.
>
> **Quy tắc chấm công:** đi làm **09:00** (khoan trễ tới **09:15**, muộn hơn = **ĐI TRỄ**), tan làm **17:00**
> (bấm về trước **16:55** = **VỀ SỚM** kèm nhắc *nộp giấy xin ra cổng*; từ 16:55 = **VỀ ĐÚNG GIỜ**).
> Chế độ **tự động chỉ bật trong khung 07:00–09:00**, ngoài khung tự tắt và chỉ chấm thủ công (nút bấm / SPACE).

---

## ✨ Tính năng

| Tính năng | Mô tả |
|---|---|
| 📷 Webcam thời gian thực | Nhận diện mượt 15–30 FPS nhờ IoU tracking + chỉ trích embedding khi cần (xem mục Hiệu năng) |
| ⏰ Vào / ra, đi trễ, về sớm | Lần đầu = **Giờ vào** (CÓ MẶT / ĐI TRỄ); các lần sau = **Giờ về** (VỀ SỚM + nhắc nộp giấy ra cổng / VỀ ĐÚNG GIỜ); lấy lần về cuối làm tổng hợp |
| 🤖 Tự động theo khung giờ | Tự bật 07:00–09:00, tự tắt ngoài khung, chỉ ghi lượt vào 1 lần/người; vẫn bật/tắt tay được |
| 🖥️ Một ứng dụng hợp nhất | **1 cửa sổ, 1 file `.exe`** gồm 2 tab **📷 Chấm công** và **🖊️ Đăng ký khuôn mặt** (`app_gui.py`); dùng chung model, camera và DB — đổi tab không phải khởi động lại, đăng ký/xóa người xong tab Chấm công tự cập nhật |
| 🖱️ Giao diện chấm công | Nút **Điểm danh / Tự động BẬT-TẮT / Đăng ký khuôn mặt / Nạp lại DB / Mở báo cáo / Thoát**, bảng điểm danh (Giờ vào, Giờ về, Tình trạng về…), nhật ký phiên. Phím `SPACE` luôn = Điểm danh (kể cả khi nút khác đang giữ focus) |
| 🖊️ Giao diện đăng ký khuôn mặt | Tab trong cùng ứng dụng — chụp webcam hoặc nạp ảnh từ thư mục, **đèn chất lượng** (điểm tin cậy / cỡ mặt / đủ nét / đủ sáng), tự lọc ảnh kém, **loại ảnh outlier**, **cảnh báo trùng người**, xóa người trong DB. Chưa có DB, ứng dụng tự mở sẵn tab này để đăng ký người đầu tiên |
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

# 3. Mở ứng dụng hợp nhất (1 cửa sổ gồm 2 tab: Chấm công + Đăng ký khuôn mặt)
.\.venv\Scripts\python.exe -X utf8 scripts\app_gui.py --session-name sang --time 08:30
#    - Chưa có khuôn mặt trong DB -> app tự mở tab "Đăng ký khuôn mặt" để chụp/nạp ảnh trước.
#    - Đã có DB -> mở thẳng tab "Chấm công" (auto tự bật vì đang trong khung 07:00–09:00).
#    - Mở sẵn tab Đăng ký: app_gui.py --tab register   (hoặc scripts\register_gui.py)
#    (hoặc dòng lệnh: scripts\register_faces.py --id NV001 --name "Nguyen Van A" --images anh\NV001\enroll)
```

- Lần chạy đầu, InsightFace **tự tải model** `buffalo_l.zip` (~282 MB) vào `models/` — chỉ một lần.
- Các thư mục `data/`, `models/`, `outputs/` tự sinh khi chạy và **không nằm trong repo**.
- Windows: luôn chạy kèm `-X utf8` (hoặc đặt `PYTHONUTF8=1`) để tiếng Việt hiển thị đúng.

## 📦 Đóng gói thành ứng dụng `.exe` (dùng hằng ngày không cần gọi Python)

Muốn dùng như một ứng dụng bình thường (**nháy đôi là chạy**, không mở Terminal, máy dùng không cần cài Python):
tại thư mục gốc repo chạy **một lần**:

```powershell
.\build_app.ps1
```

Script tự cài PyInstaller (nếu thiếu), đóng gói **MỘT ứng dụng duy nhất** rồi gom vào thư mục
**`dist\FaceAttendanceApp\`** (kèm file nén `dist\FaceAttendanceApp.zip` để chép sang máy khác):

| File trong `dist\FaceAttendanceApp\` | Vai trò |
|---|---|
| `ChamCongKhuonMat.exe` | **Ứng dụng duy nhất** (~155 MB) gồm 2 tab **Chấm công** + **Đăng ký khuôn mặt** — nháy đôi để chạy |
| `models\models\buffalo_l\` | 2 file model cần thiết (`det_10g.onnx`, `w600k_r50.onnx` ~182 MB) để chạy offline |
| `configs\default.yaml` | Cấu hình (giờ làm, ngưỡng, âm thanh…) — sửa trực tiếp nếu muốn |
| `assets\` | Logo ứng dụng: `logo_app.png` (hiện trên thanh tiêu đề dùng chung + biểu tượng cửa sổ/taskbar) và `logo_app.ico` (biểu tượng nhúng sẵn vào file `.exe`) |
| `outputs\`, `data\` | Tự sinh cạnh file `.exe`: DB khuôn mặt, báo cáo CSV/Excel, ảnh enroll… |

**Cách dùng hằng ngày (không gõ lệnh):**

1. Mở thư mục `dist\FaceAttendanceApp\` → nháy đôi **`ChamCongKhuonMat.exe`**
   (có thể chuột phải → *Send to → Desktop (create shortcut)* để đưa biểu tượng ra màn hình chính).
2. Thanh trên cùng có 2 tab: **📷 Chấm công** và **🖊️ Đăng ký khuôn mặt**. Cần thêm người mới?
   Bấm tab **🖊️ Đăng ký khuôn mặt** (hoặc nút cùng tên trong tab Chấm công) → đăng ký xong chuyển lại tab
   **📷 Chấm công**: danh sách người và DB đã tự cập nhật, không mở thêm cửa sổ hay app nào khác.
3. Chưa có DB (máy mới): app tự mở tab **Đăng ký khuôn mặt** trước để tạo DB, sau đó mới chấm công được.
4. Chép cả thư mục `FaceAttendanceApp` (hoặc file `FaceAttendanceApp.zip`) sang máy khác là chạy — **máy đó không cần cài Python**.

**Lưu ý:**

- Cần Windows 10/11 64-bit; lần build đầu cần Internet để tải PyInstaller (model đã có trong `models\` thì không cần mạng).
- Nếu xoá thư mục `models\` trong app, lần chạy đầu app tự tải model `buffalo_l` (~282 MB) về cạnh file `.exe`.
- Muốn đổi cấu hình / giờ làm / ngưỡng / âm thanh: sửa `configs\default.yaml` **cạnh file `.exe`** (không cần build lại).
- Bản `.exe` chỉ là "vỏ" đóng gói mã nguồn + thư viện (PyInstaller onefile); dữ liệu khuôn mặt và báo cáo vẫn nằm trên máy bạn ở `outputs\`, `data\` cạnh app, không gửi đi đâu.
- Sửa code xong muốn cập nhật app: chạy lại `.\build_app.ps1` (thêm `-SkipInstall` nếu đã cài PyInstaller).
- Muốn đổi logo trong giao diện mà không build lại: thay file `assets\logo_app.png` cạnh file `.exe`
  (biểu tượng trong Explorer/taskbar vẫn lấy từ `--icon assets\logo_app.ico` lúc build).

<details>
<summary>Lệnh thủ công (nếu không dùng <code>build_app.ps1</code>)</summary>

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onefile --windowed --paths . ^
    --collect-all insightface --collect-all onnxruntime --collect-all cv2 ^
    --hidden-import PIL._tkinter_finder --hidden-import yaml ^
    --icon assets\logo_app.ico --add-data "assets;assets" --add-data "configs;configs" ^
    --name ChamCongKhuonMat scripts\app_gui.py
# Sau đó chép ChamCongKhuonMat.exe + assets\ + configs\ + models\models\buffalo_l\{det_10g,w600k_r50}.onnx vào cùng 1 thư mục
```
</details>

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
├── build_app.ps1                 # đóng gói 1 ứng dụng hợp nhất thành .exe (dist\FaceAttendanceApp\)
├── assets/                       # logo ứng dụng: logo_app.png (giao diện) + logo_app.ico (biểu tượng .exe)
├── configs/default.yaml          # ngưỡng cosine, chất lượng, giờ làm 09:00–17:00, khung auto 07:00–09:00, khung ROI, tham số realtime…
├── src/
│   ├── assets.py                 # đường dẫn + nạp logo/icon dùng chung cho bản chạy mã nguồn và .exe
│   ├── conditions.py             # 5 điều kiện chụp giả lập + CLAHE/gamma/tăng sáng + đo nét
│   ├── face_engine.py            # bọc SCRFD + ArcFace (analyze; tách detect/embed/warmup cho realtime)
│   ├── database.py               # FaceDatabase: lưu template, so khớp cosine
│   ├── attendance.py             # phiên chấm công, bình chọn đa khung, xuất CSV/Excel
│   ├── realtime.py               # camera thread (lật gương) + RecognitionWorker (nhận diện luồng riêng) + IoU/cache/vote, chỉ nhận diện trong khung ROI
│   ├── roi.py                    # khung hướng dẫn (ROI): tính khung pixel, cắt vùng, kiểm tra mặt nằm trong khung
│   ├── guidance.py               # câu hướng dẫn theo trạng thái (đưa mặt vào khung / giữ yên / đã chấm công…)
│   ├── enrollment.py             # đăng ký khuôn mặt: kiểm tra chất lượng ảnh, loại outlier, cảnh báo trùng
│   ├── notify.py                 # âm báo "ting" (chuông Windows) khi CÓ MẶT / VỀ ĐÚNG GIỜ / đăng ký thành công
│   ├── overlay.py                # vẽ khung ROI + khung/tên/trạng thái + câu hướng dẫn lên video (dùng chung 2 giao diện)
│   └── metrics.py                # Wilson CI, ROC-AUC, confusion matrix…
├── scripts/
│   ├── register_faces.py         # đăng ký / liệt kê / xóa khuôn mặt (dòng lệnh)
│   ├── app_gui.py                # 🖥️ ứng dụng hợp nhất: 1 cửa sổ, 2 tab, dùng chung model/camera/DB
│   ├── attendance_gui.py         # 📷 tab Chấm công (Tkinter) — chạy trực tiếp cũng mở ứng dụng hợp nhất
│   ├── register_gui.py           # 🖊️ tab Đăng ký khuôn mặt (Tkinter: webcam + nạp thư mục) — chạy trực tiếp mở sẵn tab này
│   ├── attendance_webcam.py      # ⌨️ chấm công webcam (phím tắt, kèm cờ --gui mở ứng dụng hợp nhất)
│   ├── attendance_images.py      # chấm công hàng loạt từ thư mục ảnh
│   ├── capture_dataset.py        # chụp ảnh thành viên theo điều kiện (có --consent)
│   ├── evaluate_new_member.py    # đánh giá khuôn mặt thành viên mới trên DB LFW
│   ├── download_lfw.py / prepare_lfw.py      # tải LFW + tạo danh sách chia dữ liệu
│   └── run_lfw_experiment.py / run_solutions_experiment.py / make_figures.py
├── docs/me01/                    # kết quả thử nghiệm thêm khuôn mặt thành viên (báo cáo + CSV)
├── tests/                        # 175 kiểm thử đơn vị (9 file, chạy ~2 giây)
├── requirements.txt
└── README.md
```

## 📖 Hướng dẫn sử dụng

### 1) Đăng ký khuôn mặt — tab trong ứng dụng hợp nhất 🖊️ (khuyên dùng)

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\app_gui.py --tab register
# hoặc: scripts\register_gui.py   (cũng mở ứng dụng hợp nhất, sẵn ở tab Đăng ký)
# chỉ định DB khác: app_gui.py --tab register --db outputs\db\face_db.npz
```

Hoặc ngay trong ứng dụng đang chạy: bấm tab **🖊️ Đăng ký khuôn mặt** (hoặc nút cùng tên trong tab Chấm công).
Tab này dùng chung model + camera + DB với tab Chấm công; đăng ký/xóa người xong quay lại tab Chấm công là
danh sách tự cập nhật (chỉ chạy nhận diện ở tab đang hiển thị để không tranh CPU với nhau).

| Thành phần | Công dụng |
|---|---|
| **📷 Chụp ảnh (SPACE)** | Đếm ngược 2 giây rồi chụp; ảnh không đạt chất lượng sẽ báo lý do và không tính |
| **📂 Nạp thư mục** | Lấy ảnh chân dung có sẵn trong thư mục (tự lọc ảnh kém, lấy tối đa 5 ảnh đạt đầu tiên) |
| **✍️ Đăng ký** | Tạo template (tự loại tối đa 1 ảnh outlier), lưu DB + ảnh enroll; **cảnh báo nếu trùng người khác** |
| **↺ Làm lại ảnh / 🗑️ Xóa người chọn / Chọn DB…** | Chụp lại, xóa người khỏi DB, đổi file DB |

- Có thể chụp bằng **nút 📷 Chụp ảnh** hoặc phím **SPACE**. Khi đang gõ trong 2 ô nhập (Mã NV / Họ tên),
  SPACE vẫn là nhập dấu cách; **bấm chuột ra bất kì đâu ngoài 2 ô nhập** sẽ thoát chế độ nhập liệu để SPACE
  chụp ảnh ngay.
- **Đèn chất lượng** hiển thị liên tục: *Điểm tin cậy ≥ 0.60 · Cỡ mặt ≥ 120 px · Đủ nét ≥ 40 · Đủ sáng ≥ 55*
  (ngưỡng trong `configs/default.yaml` → mục `enrollment`).
- Cần **3–5 ảnh** (nút Đăng ký bật từ 3 ảnh; nên đủ **5 ảnh**). Ảnh lưu ở `data/nhom_photos/<Mã NV>/enroll/`
  kèm `info.json` (có xác nhận đồng ý) — chỉ ở máy local, không đưa lên GitHub.
- **Nên chụp thế nào cho ổn định:** đúng **điều kiện lúc chấm công** (cùng camera, 0.5–0.8 m, đủ sáng,
  chính diện, biểu cảm tự nhiên). **Không cần** trộn ảnh tối/mờ/xa vào bộ đăng ký — lợi ích nhỏ
  (≈ +0.01–0.03 similarity) nhưng dễ kéo lệch template; hệ thống đã có tự tăng sáng khi thiếu sáng lúc chấm công.
  Nếu chấm công lúc sáng sớm trời còn tối thì chụp enroll đúng lúc đó.
- Khi bấm Đăng ký, hệ thống báo **cosine chéo giữa các ảnh** (càng gần 1 càng tốt, thường 0.85–0.95) và
  **cảnh báo trùng** nếu template giống người đã có trong DB (cosine ≥ 0.40).

| Khóa `enrollment.*` | Ý nghĩa | Giá trị |
|---|---|---|
| `target_count`, `min_count` | số ảnh nên chụp / số ảnh tối thiểu để tạo template | `5`, `3` |
| `min_det_score`, `min_face_px` | độ tin cậy phát hiện / cỡ mặt tối thiểu | `0.60`, `120` px |
| `min_sharpness`, `min_brightness` | độ nét (Laplacian) / độ sáng tối thiểu của ảnh | `40.0`, `55.0` |
| `outlier_cosine` | loại ảnh lệch tâm nếu `1 − cosine(ảnh, mean) > ngưỡng` | `0.15` |
| `duplicate_warn_cosine` | cảnh báo trùng nếu giống người trong DB ≥ ngưỡng | `0.40` |

### 1b) Đăng ký khuôn mặt — dòng lệnh (`register_faces.py`)

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\register_faces.py ^
    --id NV001 --name "Nguyen Van A" --images anh\NV001\enroll
.\.venv\Scripts\python.exe -X utf8 scripts\register_faces.py --list
```

Dùng chung logic với giao diện (tự loại outlier nếu ≥ 4 ảnh, cảnh báo trùng người khi in ra).
Mỗi người nên có **3–5 ảnh đủ sáng, chính diện** để template ổn định. DB lưu tại
`outputs/db/face_db.npz` (có thể trỏ DB khác bằng `--db`).

### 2) Chấm công từ ảnh (hàng loạt)

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_images.py ^
    --images anh\buoi_sang --session-name buoi_sang --date 2026-12-29 --time 08:30
```

Ảnh hàng loạt được tính là **lượt VÀO** đầu tiên trong ngày: mỗi người tối đa 1 lượt (ảnh trùng của cùng
một người được bỏ qua), người lạ được ghi log.

### 3) Chấm công webcam — chế độ phím tắt

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_webcam.py --session-name demo --time 08:30
```

`SPACE` = điểm danh (lần đầu = vào, các lần sau = về) · `A` = bật/tắt thủ công chế độ tự động · `M` = lật
gương camera · `Q` = thoát. Trên màn hình hiển thị đếm *Có mặt / Trễ / Vắng / Về sớm*, FPS và thời gian xử lý.
Camera **mặc định lật ngang như soi gương** (`realtime.mirror: true` trong config; tắt bằng `--no-flip` hoặc
phím `M`) — áp dụng thống nhất cho nhận diện, khung ROI, khung vẽ và cả giao diện đăng ký khuôn mặt.
`--auto` ép bật tự động ngay từ đầu; `--stats` in thống kê khi thoát.

**Khung hướng dẫn (ROI) — chỉ nhận diện khuôn mặt trong khung:**

- Giữa khung hình camera có **khung chấm công** (viền đổi màu: vàng = chưa có ai trong khung, cam = có mặt
  nhưng chưa nhận diện xong, xanh = đã nhận diện được); vùng ngoài khung được làm tối nhẹ để dễ canh khuôn mặt.
- Hệ thống **chỉ cắt vùng trong khung** (kèm viền nới nhỏ) để đo chất lượng ảnh và chạy SCRFD; khuôn mặt
  ngoài khung (người đi qua, người xếp hàng phía sau) **bị bỏ qua hoàn toàn** — không trích embedding,
  không so khớp DB, không tạo track, không ảnh hưởng tới kết quả hay chế độ tự động.
- Khuôn mặt phải nằm gần trọn trong khung (`min_inside`, mặc định 85% diện tích) mới được tính; rời khung là
  bị ẩn ngay, vào lại thì bình chọn lại từ đầu.
- **Câu hướng dẫn luôn hiện trên màn hình** (cả cửa sổ OpenCV lẫn dòng *Hướng dẫn* trong giao diện nút bấm):

  | Tình huống | Câu hướng dẫn |
  |---|---|
  | Không có khuôn mặt trong khung | **“Vui lòng đưa khuôn mặt vào khung để chấm công”** |
  | Có mặt nhưng quá xa / thiếu sáng / mờ | “Đưa khuôn mặt gần camera hơn” / “Thiếu sáng — hãy đứng nơi sáng hơn” / “Giữ yên, ảnh bị mờ…” |
  | Có mặt, khớp người trong DB nhưng chưa đủ phiếu | “Đang nhận diện — giữ yên khuôn mặt trong khung” |
  | Có mặt, không khớp ai trong DB | “Khuôn mặt chưa được đăng ký (người lạ)” |
  | Đã nhận diện được | “Đã nhận diện: &lt;tên&gt; — giữ yên trong khung” |
  | Đã chấm công (chế độ tự động) | “Đã chấm công lúc HH:MM” (không ghi lặp) |

- **Bấm điểm danh khi chưa có ai trong khung** → chỉ hiện lời nhắc đưa khuôn mặt vào khung, **không ghi sự kiện
  gì** (không còn ghi nhầm “người lạ 0.00”). Khuôn mặt vừa vào khung chưa đủ phiếu bình chọn cũng chỉ nhắc
  giữ yên, không ghi nhầm người lạ. Người lạ thật (similarity dưới ngưỡng) vẫn được ghi log như trước.
- Tùy chỉnh trong `configs/default.yaml` → mục `roi` (hoặc tắt tạm bằng cờ `--no-roi` để so sánh với
  nhận diện toàn khung hình như cũ):

  | Khóa | Ý nghĩa | Mặc định |
  |---|---|---|
  | `enabled` | bật/tắt khung hướng dẫn | `true` |
  | `width_ratio`, `height_ratio` | kích thước khung theo tỉ lệ khung hình camera | `0.42`, `0.68` |
  | `center_x`, `center_y` | tâm khung theo tỉ lệ khung hình (0..1) | `0.5`, `0.45` |
  | `min_inside` | tỉ lệ diện tích khuôn mặt phải nằm trong khung | `0.85` |
  | `pad_ratio` | viền nới vùng cắt quanh khung để bộ phát hiện đủ ngữ cảnh | `0.12` |

### 4) Chấm công webcam — giao diện nút bấm 🖱️

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\app_gui.py --session-name sang --time 08:30
# hoặc: attendance_webcam.py <...> --gui   /   attendance_gui.py <...>   (đều mở ứng dụng hợp nhất)
```

Ứng dụng gồm **một thanh tiêu đề chung** (logo + tên ứng dụng + 2 tab **📷 Chấm công** / **🖊️ Đăng ký khuôn mặt**)
và vùng nội dung của tab đang chọn. Mặc định mở tab Chấm công nếu DB đã có người; DB chưa có thì mở tab Đăng ký
(ép tab mở đầu bằng `--tab attendance|register|auto`).

| Nút | Công dụng |
|---|---|
| **📷 Điểm danh** | Chốt bằng khung hình hiện tại: lần đầu = **vào**, các lần bấm sau = **về** (kèm nhắc nộp giấy nếu về sớm) |
| **🔄 Tự động BẬT/TẮT** | Theo khung giờ 07:00–09:00 (tự bật/tắt); bấm để bật/tắt thủ công bất cứ lúc nào |
| **🖊️ Đăng ký khuôn mặt** | Chuyển sang tab Đăng ký khuôn mặt **trong cùng cửa sổ** (cùng app, cùng camera/model/DB) — đăng ký xong tab Chấm công tự cập nhật |
| **🔄 Nạp lại DB** | Nạp lại danh sách người từ file DB (nếu DB bị sửa từ bên ngoài) |
| **📂 Mở thư mục báo cáo** | Mở thẳng thư mục chứa CSV/Excel của phiên |
| **⏹ Thoát (Q)** | Dừng và xuất báo cáo, đóng cả ứng dụng (cả 2 tab) |

Cửa sổ gồm video nhận diện, **bảng điểm danh trực tiếp** (Mã, Họ tên, Giờ vào, Trạng thái, Giờ về,
Tình trạng về, Sim) và nhật ký phiên; phím tắt dùng được ngay cả khi một nút bấm đang giữ focus:
`SPACE` (hoặc `Enter`) = **Điểm danh**, `A` = bật/tắt tự động, `M` = lật gương camera, `Q` = thoát.
Nút **🖊️ Đăng ký khuôn mặt** chỉ chuyển tab (không mở `.exe`/tiến trình thứ 2); ở tab Đăng ký, `SPACE` = chụp ảnh
(khi đang gõ trong ô Mã NV/Họ tên thì SPACE vẫn là dấu cách), `M` vẫn lật gương camera dùng chung.

🔔 **Âm thanh phản hồi** (chuông hệ thống Windows — bật/tắt bằng `notify.chime_enabled` trong config):
kêu “ting” khi **CÓ MẶT** (vào đúng giờ), **VỀ ĐÚNG GIỜ** và **đăng ký khuôn mặt thành công**; im lặng khi
**ĐI TRỄ**, **VỀ SỚM**, **NGƯỜI LẠ** (thông báo chữ vẫn hiển thị như bình thường). Áp dụng cho cả cửa sổ
OpenCV (`attendance_webcam.py`), giao diện nút bấm (`attendance_gui.py`) và giao diện đăng ký (`register_gui.py`).

### 5) Quy tắc chấm công: vào / ra, đi trễ, về sớm, khung tự động

| Tình huống | Kết quả |
|---|---|
| Lần chấm đầu tiên trong ngày, **≤ 09:15** | **Giờ vào** · `CÓ MẶT` |
| Lần chấm đầu tiên **sau 09:15** | **Giờ vào** · `ĐI TRỄ` |
| Bấm lại (ngoài 30 giây cooldown) — **trước 16:55** | **Giờ về** · `VỀ SỚM` + hiện nhắc *“Về sớm — nộp giấy xin ra cổng để về”* trên màn hình, nhật ký và cột **Ghi chú** của Excel |
| Bấm lại — **từ 16:55 trở đi** | **Giờ về** · `VỀ ĐÚNG GIỜ` |
| Ra giữa buổi rồi về cuối ngày | Mọi lượt đều ghi trong nhật ký (`kind = OUT`); bảng tổng lấy **lượt về cuối cùng** → không bị phạt oan |
| Bấm trong vòng 30 giây kể từ lượt trước | Bỏ qua (`Bo qua (cooldown)`) |
| Không có lượt nào | `VẮNG` |
| Giờ **07:00–09:00** | Tự động **BẬT** (chỉ ghi lượt vào 1 lần/người, không tạo lượt ra ảo) |
| Ngoài 07:00–09:00 | Tự động **TẮT** — chỉ chấm thủ công (nút / SPACE); vẫn bật tay được nếu cần |

Bảng tổng hợp (`cham_cong_<phiên>.csv/.xlsx`) có các cột: `Mã, Họ và tên, Giờ vào, Trạng thái, Giờ về,
Tình trạng về, Ghi chú, Similarity`; file sự kiện `su_kien_<phiên>.csv` có thêm `kind` (`IN`/`OUT`/`UNKNOWN`).
Cấu hình trong `configs/default.yaml` → mục `attendance`:

| Khóa | Ý nghĩa | Giá trị |
|---|---|---|
| `work_start`, `late_after` | giờ vào làm, mốc tính đi trễ | `09:00`, `09:15` |
| `leave_at`, `leave_grace` | giờ tan làm, mốc tính về đúng giờ | `17:00`, `16:55` |
| `early_leave_note` | lời nhắc khi về sớm | “Về sớm — nộp giấy xin ra cổng để về” |
| `auto_window_start`, `auto_window_end` | khung giờ tự động bật | `07:00`, `09:00` |
| `cooldown_seconds`, `vote_frames` | chống ghi trùng, số khung bình chọn | `30`, `3` |

> **Lưu ý:** mỗi lần chạy là một **phiên trong ngày** (giữ trạng thái vào/ra trong bộ nhớ) — để nối
> lượt vào sáng với lượt về chiều, mở ứng dụng từ lúc điểm danh đến lúc tan làm. Đóng/mở lại giữa ngày
> sẽ bắt đầu phiên mới (lần bấm đầu tiên được tính là Giờ vào).

### 6) Đánh giá khuôn mặt thành viên mới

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

**Luồng xử lý tách giao diện khỏi model (bản sửa lag):**

| Thành phần | Vai trò |
|---|---|
| `LatestFrameCamera` (thread đọc camera) | Đọc + lật gương sẵn, chỉ giữ khung mới nhất |
| `RecognitionWorker` (thread nhận diện) | Chạy SCRFD + ArcFace trên khung mới nhất, công bố kết quả mới nhất, giới hạn ~12 khung/giây để không đốt CPU |
| Vòng vẽ giao diện (Tkinter / OpenCV) | Luôn vẽ khung camera mới nhất kèm kết quả nhận diện mới nhất — **không bao giờ chờ model** |

Nhờ vậy ArcFace (~0.2 s/lần trên CPU) không còn làm khựng video; khung cũ bị bỏ qua nên không trễ tích lũy.
Đồng thời tắt cơ chế spin-wait của ONNX Runtime (`session.intra_op.allow_spinning=0` trong `FaceEngine`):
benchmark 6 luồng cho thấy detect 320 nhanh hơn (~76 → 27 ms), ArcFace ~303 → 191 ms và CPU tiêu tốn
giảm ~2–3 lần; đo thực tế ứng dụng GUI đang nhận diện chỉ dùng ~1.5 nhân CPU thay vì ~9 nhân như trước.
Ngoài ra: làm tối vùng ngoài ROI bằng `cv2.convertScaleAbs` trên 4 dải chữ nhật (overlay 720p ~6 ms thay vì
~26 ms), thu nhỏ ảnh bằng `cv2.resize` (thay PIL LANCZOS) và chỉ cập nhật chữ/FPS ~5 lần/giây.
Nếu máy vẫn chậm, giảm tải: `--det-size 256 --det-interval 3 --rec-interval 8` (đổi trong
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

**175 test** (~2 giây, không cần camera/model):
`test_core` (25: nghiệp vụ chấm công, vào/ra, về sớm, khung auto, cấu hình) ·
`test_assets` (5: logo/icon hợp lệ, đường dẫn tài nguyên khi chạy mã nguồn và khi đóng gói .exe, giao diện + build dùng logo) ·
`test_realtime` (35: tracking/cache/vote/camera thread, lật gương, RecognitionWorker bỏ qua khung cũ + giới hạn nhịp) ·
`test_roi_and_guidance` (32: khung ROI chỉ nhận diện trong khung, mặt ngoài khung bị bỏ qua, mặt rời/vào lại khung,
câu hướng dẫn theo trạng thái, bấm điểm danh khi trống khung / đang chờ phiếu, overlay vẽ khung, cấu hình ROI, gương mặc định) ·
`test_evaluate_new_member` (14) · `test_overlay_and_checkin` (16) ·
`test_enrollment` (19: chất lượng ảnh đăng ký, loại outlier, cảnh báo trùng) ·
`test_gui_keys` (20: phím tắt SPACE/A/Q/M, bấm ra ngoài 2 ô nhập để SPACE chụp ảnh, ứng dụng hợp nhất 1 cửa sổ 2 tab — chuyển tab không mở tiến trình thứ 2, chọn tab mở đầu theo DB, đồng bộ DB giữa 2 tab, parser gộp tham số chấm công + đăng ký, nạp lại DB) ·
`test_notify` (9: quy tắc kêu “ting”/im lặng, chuông Windows, sự kiện mới).

## 🔐 Đạo đức & dữ liệu cá nhân

- Ảnh khuôn mặt là **dữ liệu sinh trắc học**: chỉ chụp người đã đồng ý (cờ `--consent`), ẩn danh (ME01, ME02…)
  khi nộp bài. Ảnh, embedding và kết quả các phiên thử **không nằm trong repo** (đã bị `.gitignore`).
- LFW là tập ảnh công khai dùng cho nghiên cứu; chỉ dùng cho mục đích học thuật.
- Kết quả mang tính thí nghiệm trên mô phỏng và tập công khai — **chưa khuyến nghị triển khai thực tế**
  khi chưa kiểm chứng thêm (chống giả mạo, bảo mật lưu trữ, quy trình đồng thuận…).
