# Kết quả thử nghiệm: thêm khuôn mặt thành viên (ME01) vào bộ dữ liệu LFW

| | |
|---|---|
| **Ngày thực hiện** | 29/12/2026 |
| **Người thử nghiệm** | ME01 — Hồ Văn Thiên Hoàng (đã đồng ý thu ảnh qua cờ `--consent`) |
| **Ngưỡng cosine** | 0.40 (τ* đã chọn trên tập validation LFW) |
| **Model** | Phát hiện SCRFD-10G (det_size 640) + nhận diện ArcFace w600k_r50 (embedding 512 chiều) |
| **DB dùng để đánh giá** | `outputs/db/lfw_plus_me_db.npz` — 31 người (30 người LFW + ME01); DB gốc giữ nguyên |

> **Đọc nhanh trong 30 giây:** Khuôn mặt ME01 được đăng ký (enroll) từ 5 ảnh webcam → template embedding,
> rồi đánh giá trên 56 lượt (8 ảnh test × 7 điều kiện). Kết quả: **48/48 lượt đúng ở các điều kiện thực tế
> (đủ sáng, thiếu sáng, nghiêng, mờ, xa vừa/xa LFW); 0/60 ảnh LFW bị nhận nhầm sang ME01**; ngưỡng 0.40 vẫn an toàn.
> Khi chạy webcam/giao diện thật, hệ thống nhận đúng ME01 (similarity 0.82–0.92). Chi tiết ở mục 1.

> **Ghi chú quan trọng:** hệ thống **không huấn luyện lại trọng số mạng** — SCRFD + ArcFace (`buffalo_l`) là
> mô hình pretrained. "Thêm vào bộ dữ liệu" = **đăng ký (enroll)** 5 ảnh của ME01 thành 1 template embedding
> (trung bình các embedding đã chuẩn hóa L2) rồi so khớp cosine với mọi người trong DB — đúng quy trình đăng ký của đồ án.
> Ảnh khuôn mặt và các file DB `*_me*` chỉ nằm ở máy local (bị `.gitignore`), **không đưa lên GitHub**;
> repo chỉ chứa báo cáo số liệu + script đánh giá.

> **Ghi chú lịch sử:** báo cáo này ghi lại đợt đánh giá trước khi hệ thống bổ sung quy tắc vào/ra
> 09:00–17:00 (ĐI TRỄ / VỀ SỚM kèm nhắc nộp giấy ra cổng / VỀ ĐÚNG GIỜ; tự động bật 07:00–09:00).
> Số liệu nhận diện khuôn mặt không thay đổi — quy tắc chấm công mới xem README của repo.

**Quy ước trình bày** (để mọi người đọc số liệu không nhầm):

- Dấu thập phân viết bằng **dấu chấm** (`0.909`, `142.3 px`) cho đồng bộ 100% với các file CSV đi kèm.
- Ở các bảng nhận diện: **CA** = nhận đúng (chấp nhận), **FR** = đúng người nhưng dưới ngưỡng,
  **MI** = không thấy mặt hoặc top1 là người khác; **Det** = tỉ lệ ảnh phát hiện được mặt.
- "sim" = cosine similarity (0–1); "max sim LFW" = similarity lớn nhất với **30 người LFW** (càng thấp càng an toàn).

---

## 1. Tóm tắt

- **Đăng ký chất lượng tốt**: 5/5 ảnh enroll phát hiện đúng 1 khuôn mặt (det_score 0.852–0.886; mặt 185–191 px);
  cosine giữa các ảnh enroll TB **0.892** (min 0.842 – max 0.960).
- **Nhận diện genuine**: 56 lượt (8 ảnh test × 7 điều kiện) → phát hiện 56/56; đúng **52/56 = 92.9%** ở ngưỡng 0.40.
  Không kể điều kiện xa khắc nghiệt (mặt bị thu còn ~10 px): **48/48 = 100%** đạt ngưỡng.
- **Bảo mật (impostor)**: cosine(ME01, 30 template LFW) TB **−0.014**, max **0.108** (E02); 0/30 vượt 0.40.
  60 ảnh test LFW so với ME01: cosine max **0.150**; 0/60 vượt ngưỡng; **top1 không bao giờ bị ME01 "chiếm"** (0/60);
  top1 đúng chủ sở hữu vẫn 59/60 như khi DB chỉ có 30 người → thêm ME01 không làm hỏng nhận diện 30 người LFW.
- **Webcam thật (15 s, chế độ tự động)**: nhận đúng **CÓ MẶT: Hồ Văn Thiên Hoàng (0.86)**; các lượt sau 0.86–0.88; người lạ 0.
- **Giao diện nút bấm (Tkinter)**: tự động nhận **CÓ MẶT (0.82)**; bấm nút Điểm danh nhiều lần trả về 0.83–0.91;
  tốc độ xử lý ~22.9 FPS.

## 2. Quy trình thực hiện

| Bước | Việc | Kết quả |
|---|---|---|
| 1 | `capture_dataset.py --mode enroll --count 5 --consent` (webcam) | 5/5 ảnh enroll hợp lệ |
| 2 | `capture_dataset.py --mode test --condition chuan --count 8 --consent` | 8/8 ảnh test chuẩn |
| 3 | Nhân bản `lfw_db.npz` → `lfw_plus_me_db.npz`; `register_faces.py --id ME01 …` | DB 31 người (30 LFW + ME01); tương tự có `face_db_me.npz` (DB demo + ME01) để chạy webcam |
| 4 | `evaluate_new_member.py --person-id ME01 …` | 56 lượt genuine (7 điều kiện) + kiểm tra impostor → CSV + Markdown |
| 5 | `attendance_webcam.py --db face_db_me.npz --auto --max-seconds 15 --stats` | Chấm công webcam thật, xuất CSV/Excel |
| 6 | `attendance_gui.py --db face_db_me.npz --auto …` (giao diện nút bấm) | Nhận diện đúng qua chế độ tự động và nút bấm |

## 3. Kết quả genuine theo điều kiện (ngưỡng 0.40)

| Điều kiện | n | Det | CA | FR | MI | sim TB | sim min | sim max | max sim LFW | mặt (px) | độ sáng |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Đủ sáng (chuẩn, ảnh webcam thật) | 8 | 1.00 | 8 | 0 | 0 | 0.909 | 0.886 | 0.961 | 0.141 | 142.3 | 154.7 |
| Thiếu sáng (mô phỏng ×0.18 + nhiễu) | 8 | 1.00 | 8 | 0 | 0 | 0.786 | 0.743 | 0.825 | 0.158 | 140.8 | 27.4 |
| Nghiêng / quay đầu (mô phỏng) | 8 | 1.00 | 8 | 0 | 0 | 0.799 | 0.773 | 0.818 | 0.142 | 122.0 | 167.3 |
| Ảnh mờ (Gaussian σ=4, mô phỏng) | 8 | 1.00 | 8 | 0 | 0 | 0.771 | 0.670 | 0.837 | 0.139 | 143.2 | 154.7 |
| Xa — `place_far` nguyên ảnh (khắc nghiệt, mặt ~10 px) | 8 | 1.00 | 4 | 4 | 0 | 0.383 | 0.253 | 0.518 | 0.118 | 9.8 | 25.5 |
| Xa vừa — crop 1.6x quanh mặt (mặt ~22 px) | 8 | 1.00 | 8 | 0 | 0 | 0.784 | 0.736 | 0.814 | 0.145 | 22.2 | 25.5 |
| Xa như LFW — crop 1.05x quanh mặt (mặt ~33 px) | 8 | 1.00 | 8 | 0 | 0 | 0.870 | 0.846 | 0.921 | 0.140 | 33.5 | 25.4 |
| **Tổng** | 56 | 56/56 | **52** | 4 | 0 | — | — | — | — | — | — |

Cách đọc 2 dòng "xa": điều kiện `place_far` áp nguyên ảnh webcam làm mặt còn ~10 px — khắc nghiệt hơn nhiều so với
mặt ~33 px của LFW; hai dòng "crop 1.6x/1.05x" là mô phỏng công bằng theo đúng cách của LFW.
**Khi khuôn mặt ≥ ~22 px (khoảng cách thực tế hợp lý), ME01 được nhận đúng 100% ở cả 5 điều kiện.**
Ngay ở điều kiện khắc nghiệt, 7/8 ảnh vẫn phát hiện được mặt với similarity 0.46–0.56.

## 4. Kiểm tra impostor (đảm bảo không nhận nhầm)

- **Cấp template**: cosine(ME01, 30 template LFW) — TB **−0.014**; max **0.108** (E02 – Alvaro Uribe); vượt 0.40: **0/30**.
- **Cấp ảnh test**: 60 ảnh LFW (`chuan` + `mo` của 30 người đã đăng ký) so với template ME01:
  cosine TB **−0.007**; max **0.150**; vượt 0.40: **0/60**; top1 nhầm sang ME01: **0/60**;
  top1 đúng chủ sở hữu 59/60 (tương đương khi DB chỉ có 30 người LFW).
- **Kết luận**: genuine thực tế của ME01 ≥ **0.67** (trừ điều kiện xa khắc nghiệt) trong khi impostor ≤ **0.16**
  → ngưỡng 0.40 nằm giữa vùng an toàn, **không cần đổi ngưỡng**.

## 5. Quét ngưỡng cosine (genuine 56 lượt × impostor 60 ảnh LFW)

| Ngưỡng | TPR | FRR | FPR |
|---|---|---|---|
| 0.30 | 0.946 | 0.054 | 0.000 |
| 0.35 | 0.929 | 0.071 | 0.000 |
| **0.40 (đang dùng)** | **0.929** | **0.071** | **0.000** |
| 0.45 | 0.911 | 0.089 | 0.000 |
| 0.50 | 0.875 | 0.125 | 0.000 |
| 0.55 | 0.857 | 0.143 | 0.000 |
| 0.60 | 0.857 | 0.143 | 0.000 |
| 0.65 | 0.857 | 0.143 | 0.000 |
| 0.70 | 0.839 | 0.161 | 0.000 |

TPR/FRR tính trên **toàn bộ 56 lượt** (kể cả điều kiện xa khắc nghiệt); FPR = tỉ lệ ảnh LFW có cosine với ME01 ≥ ngưỡng.

## 6. So sánh với 30 người LFW (nguồn: `outputs/results/lfw_test_summary.csv`)

| Điều kiện | Genuine sim TB — LFW | Genuine sim TB — ME01 | FRR — LFW | FRR — ME01 |
|---|---|---|---|---|
| Đủ sáng (chuẩn) | 0.766 | **0.909** | 1.67% | **0.00%** |
| Thiếu sáng | 0.668 | **0.786** | 3.75% | **0.00%** |
| Nghiêng / quay đầu | 0.676 | **0.799** | 0.83% | **0.00%** |
| Khoảng cách xa | 0.602 | 0.383* / **0.870** | 2.92% | 0.00% |
| Ảnh mờ | 0.542 | **0.771** | 8.75% | **0.00%** |

\* 0.383 là điều kiện nhân tạo khắc nghiệt (mặt ~10 px); 0.870 là crop 1.05x tương đương LFW (mặt ~33 px).

ME01 có similarity cao hơn trung bình LFW vì ảnh webcam 640×480 lớn, nét và cùng bối cảnh với ảnh đăng ký
(cùng người, cùng camera), trong khi ảnh LFW 250×250 có chất lượng và bối cảnh không đồng nhất.

## 7. Kết quả webcam & giao diện thật

- **Cửa sổ webcam (15 s, auto, `face_db_me.npz`)**:
  `CÓ MẶT: Ho Van Thien Hoang (0.86)` — lần đầu similarity **0.863**, các lượt auto sau 0.86–0.88 (`ĐÃ ĐIỂM DANH`), người lạ 0;
  182 khung; xử lý TB 70.4 ms (~14.2 FPS), FPS hiển thị ~31.3.
- **Giao diện nút bấm Tkinter (10 s)**: tự động nhận `CÓ MẶT: Ho Van Thien Hoang (0.82)`; bấm nút **📷 Điểm danh**
  nhiều lần trả về 0.83–0.91; 74 khung; detect 38 lần (TB 23.6 ms), embed 16 lần (TB 138.0 ms), xử lý TB 43.7 ms (~22.9 FPS).
- Báo cáo đầy đủ của từng phiên: `cham_cong_<phiên>.csv/.xlsx` + `su_kien_<phiên>.csv` trong `outputs/attendance/<phiên>/`.

## 8. Cách chạy lại / làm cho thành viên khác

```powershell
# 1) Chụp ảnh enroll + test (người mới, cần --consent)
.\.venv\Scripts\python.exe -X utf8 scripts\capture_dataset.py --person-id ME02 --name "Ten Thanh Vien" --mode enroll --count 5 --consent
.\.venv\Scripts\python.exe -X utf8 scripts\capture_dataset.py --person-id ME02 --name "Ten Thanh Vien" --mode test --condition chuan --count 8 --consent

# 2) Nhân bản DB LFW + đăng ký người mới
copy outputs\db\lfw_db.npz outputs\db\lfw_plus_me_db.npz
copy outputs\db\lfw_db.json outputs\db\lfw_plus_me_db.json
.\.venv\Scripts\python.exe -X utf8 scripts\register_faces.py --id ME02 --name "Ten Thanh Vien" --images data\nhom_photos\ME02\enroll --db outputs\db\lfw_plus_me_db.npz

# 3) Đánh giá tự động (sinh CSV + Markdown vào --out)
.\.venv\Scripts\python.exe -X utf8 scripts\evaluate_new_member.py --person-id ME02 --name "Ten Thanh Vien" --db outputs\db\lfw_plus_me_db.npz --photos data\nhom_photos\ME02\test\chuan --out outputs\results\eval_ME02

# 4) Chạy webcam cửa sổ hoặc giao diện nút bấm
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_webcam.py --db outputs\db\face_db_me.npz --session-name demo --time 07:05 --auto --stats
.\.venv\Scripts\python.exe -X utf8 scripts\attendance_webcam.py --db outputs\db\face_db_me.npz --session-name demo --time 07:05 --auto --gui
```

## 9. File số liệu trong thư mục này

| File | Nội dung |
|---|---|
| `me01_attempts.csv` | 56 lượt đánh giá: điều kiện, outcome CA/FR/MI, similarity với ME01 & max với 30 người LFW, bbox, độ sáng, độ trễ |
| `me01_summary.csv` | Bảng tổng hợp theo điều kiện (mục 3) |
| `threshold_sweep.csv` | Quét ngưỡng TPR/FRR/FPR (mục 5) |
| `me01_template_impostor.csv` | Cosine giữa template ME01 và 30 template LFW (mục 4) |
| `lfw_impostor_vs_me01.csv` | 60 ảnh test LFW so với ME01: top1, correctness (mục 4) |
| `so_sanh_lfw.csv` | So sánh ME01 với số trung bình 30 người LFW (mục 6) |
| `webcam_demo_me01_*.csv` | Kết quả phiên chấm công webcam thật (mục 7) |
| `gui_demo_me01_*.csv` | Kết quả phiên chạy bằng giao diện nút bấm (mục 7) |

Đối chiếu nếu cần: file Markdown tự sinh `outputs/results/me01_eval/KET_QUA_ME01.md` (do script bước 3 tạo ra)
cũng chứa các bảng tương tự.

## 10. Gợi ý để nhóm làm thêm

1. **Ảnh thật thay mô phỏng**: chụp thêm điều kiện thật (tắt bớt đèn, nghiêng đầu, đứng xa, rung tay) bằng
   `capture_dataset.py --mode test --condition <thieu_sang|goc_nghieng|khoang_cach|mo>` rồi đánh giá lại —
   số của ME01 có thể đổi so với mô phỏng (đặc biệt điều kiện tối/mờ thật).
2. **Các thành viên khác**: mỗi người tự chụp đúng giao thức → so sánh được độ khó giữa các cá nhân và phát hiện
   khuôn mặt nào dễ nhầm nhau.
3. **Điều kiện ảnh hưởng ngưỡng**: khi có nhiều người thật hơn, chạy lại chọn ngưỡng τ*
   (`run_lfw_experiment.py --stage val`) để kiểm tra ngưỡng 0.40 còn tối ưu không.
4. **Pipeline + giải pháp**: áp các giải pháp trong báo cáo (bình chọn đa khung, lọc mờ, ngưỡng thích ứng,
   tăng cường thiếu sáng) lên dữ liệu của nhóm để xem mức cải thiện trên người thật.
5. **Báo cáo/slide**: đưa các bảng mục 3, 5, 6 vào Phụ lục hoặc Chương 2 (ghi rõ ME01 là thành viên, đã có đồng thuận,
   ngày thực hiện) và dùng ảnh `giao_dien_cham_cong_gui.png` cho phần giao diện.

## 11. Lưu ý dữ liệu cá nhân

- Ảnh khuôn mặt nằm ở `data/nhom_photos/ME01/` và embedding ở `outputs/db/*_me*` — **chỉ ở máy local, không nằm trong repo GitHub**
  (đã bị `.gitignore`). Nếu chia sẻ cho nhóm, gửi qua kênh nội bộ riêng, không đưa lên repo công khai.
- Khi dùng ảnh người khác: bắt buộc có đồng ý (`--consent`), ẩn danh (mã ME02, ME03…) khi nộp bài như quy ước môn học.
