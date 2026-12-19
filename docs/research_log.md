# Nhật ký Nghiên cứu & Thực nghiệm (Research Log)

## 2026-12-19 — Tiếp tục triển khai pipeline sau tái cấu trúc
- Hoàn thiện các hàm tiền xử lý / EDA TV1, nhãn cốt lõi TV2 và toàn bộ builder + chọn lọc + baseline đặc trưng TV3 theo hợp đồng hiện có.
- Chốt cách tính ATR qua gap: True Range tại nến đầu segment chỉ dùng `high-low`; rolling ATR tiếp tục dùng các True Range hợp lệ trước đó thay vì khởi động lại warm-up sau mỗi rollover. Lý do: tránh đánh mất nhiều nến đầu mỗi ngày; gap lớn không còn làm ATR phình do close cũ.
- Chốt `XAU_1m_data.csv` là nguồn raw duy nhất; loader từ chối nguồn/file M15 thay thế và stage `data` luôn resample M1 sang M15. Dữ liệu giả lập chỉ phục vụ kiểm thử/phát triển.
- Sau khi đặt file raw vào workspace, đã chạy thành công ba stage `data`, `label`, `features`. Kiểm tra cú pháp (`compileall`) và whitespace đã thực hiện; chưa chạy bộ test nghiệm thu.

Mọi quyết định về dữ liệu, công thức nhãn, siêu tham số, phát hiện bất thường và kết quả chạy thực nghiệm đều phải ghi nhận có mốc thời gian tại đây để đảm bảo minh bạch và tái lập hoàn toàn.

---

## Ngày 1 (Khởi tạo Repo & Kiểm toán dữ liệu gốc Kaggle)

- **Người thực hiện kiểm toán:** TV1 — Đỗ Hoàng Minh (`24022399`) cùng hệ thống khởi tạo khung dự án.
- **Bộ dữ liệu đã chốt:** [`novandraanugrah/xauusd-gold-price-historical-data-2004present`](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004present) (License: `CC0-1.0`, nguồn MetaTrader 4).

### Kết quả kiểm toán 5 thông tin nền (từ thực thi trực tiếp trên `data/raw/XAU_1m_data.csv`)
1. **Cấu trúc file thực tế trong Kaggle archive (bản `2026-02-28`):**
   - Archive giải nén ra duy nhất 1 file: **`XAU_1m_data.csv`** (`377,724,839` bytes; `77,136,182` bytes zip).
   - **Điều chỉnh so với giả định ban đầu trong `project_spec.md`:** File thực tế dùng **dấu phẩy `,`** (không phải `;`), gồm 6 cột `Date,Open,High,Low,Close,Volume`, và là dữ liệu khung **M1** thay vì file `XAU_15m_data.csv` tách sẵn.
   - **Quyết định:** Xây dựng bước resample tất định **M1 → M15** trong `src/data_prep.py` *(nay là `src/data/resample.py`, xem mục Tái cấu trúc khung)* (`resample('15min', label='left', closed='left')` với `Open=first, High=max, Low=min, Close=last, Volume=sum`, bỏ các khung rỗng, không forward-fill).
2. **Mốc thời gian & Chất lượng bản ghi gốc:**
   - Tổng số dòng M1: **`6,822,714`** dòng.
   - Khoảng thời gian: **`2004-06-11 07:18:00`** → **`2026-02-27 05:41:00`**.
   - Kiểm tra toàn vẹn: `0` giá trị null, `0` timestamp trùng, sắp xếp đơn điệu tăng chặt (`is_monotonic_increasing = True`), `0` vi phạm `High < max(O,C)`, `0` vi phạm `Low > min(O,C)`, `0` giá $\le 0$, `0` volume âm.
   - Giá Close tăng từ `384.0` USD (06/2004) lên `5,192.795` USD (02/2026) → khẳng định bắt buộc dùng đặc trưng & nhãn **bất biến thang giá**.
3. **Xác minh múi giờ máy chủ MT4:**
   - Kiểm tra dữ liệu 2024–2026 cho thấy giờ bảo trì hằng ngày (Tue–Thu) rơi vào `00:00–00:59` server time; riêng các tuần lệch DST giữa Mỹ và Châu Âu vào **tháng 3** (539 nến M1 ở giờ `00`) và **tháng 10** (180 nến M1 ở giờ `00`) xuất hiện nến giờ `00`.
   - Thứ Sáu đóng cửa phổ biến `23:56–23:59`, Thứ Hai mở cửa `01:00` (hoặc `00:00` trong tuần lệch DST).
   - **Kết luận xác minh:** Dữ liệu ở múi giờ **`Europe/Helsinki`** (EET/EEST = UTC+2 mùa đông / UTC+3 mùa hè). Quy đổi sang **`UTC`** qua `tz_localize('Europe/Helsinki').tz_convert('UTC')` sạch 100% (0 timestamp mơ hồ/không tồn tại); mốc mở cửa Chủ Nhật đầu tuần `2021-01-03 23:05:00+00:00` khớp chính xác `18:05 America/New_York`.
4. **Phát hiện khoảng đứt dữ liệu quan trọng (Critical Data Anomaly):**
   - Trong giai đoạn 2021–2026 (`1,786,330` dòng M1 → **`119,630` nến M15**), phát hiện một **khoảng trống 776.2 giờ (~32 ngày)** từ **`2025-09-12 23:47:00`** đến **`2025-10-15 07:59:00`** (server time), cùng các kỳ nghỉ lễ (Giáng Sinh, Thứ Sáu Tuần Thánh, Tết Dương lịch) và 1 khoảng trống 17.6 giờ ngày `2026-02-18/19`.
   - **Quyết định chống lỗi gán nhãn:** Không chỉ loại ranh giới Thứ 6–Thứ 2 mà gắn cờ tổng quát `is_gap_boundary = (prev_gap_min >= 45)` để loại mọi cửa sổ tương lai $[t+1, t+H]$ cắt qua bất kỳ phiên rollover, cuối tuần, ngày lễ hay outage nào.
5. **Chốt mốc chia `Train / Validation / Test` và `Expanding-Window CV` (lưu cứng trong `src/config.py`):**
   - `Train`: `2021-01-01` → `2023-12-31` (`70,792` nến M15 — `59.2%`).
   - `Validation`: `2024-01-01` → `2024-12-31` (`23,738` nến M15 — `19.8%`).
   - `Test` (khóa kín): `2025-01-01` → `2026-02-27` (`25,100` nến M15 — `21.0%`, cân bằng sản lượng với `Val` sau khi trừ outage 09–10/2025).
   - `Expanding-Window CV`: 4 fold 6 tháng cân bằng (`2023H1`, `2023H2`, `2024H1`, `2024H2`) hoàn toàn nằm trong `Train + Val`.

---

## Tái cấu trúc khung dự án (sau Ngày 1)

- **Thay đổi:** Tách 6 module phẳng (`data_prep.py`, `labeling.py`, `unsupervised.py`, `features.py`, `models.py`, `evaluate.py`) thành 8 package theo stage (`src/data`, `src/eda`, `src/labeling`, `src/unsupervised`, `src/features`, `src/models`, `src/evaluation`, `src/utils`). Không có code chuyên môn nào bị mất (trước đó mọi hàm đều là stub).
- **Bổ sung hạ tầng đã cài đặt:** hợp đồng dữ liệu thực thi được (`src/utils/schemas.py`), giao thức `fit → tune → evaluate` + embargo 8 nến + khóa Test (`src/utils/splits.py`), `assert_causal` và quét mẫu rò rỉ (`src/utils/leakage.py`), dữ liệu giả lập có nhãn ground-truth (`src/utils/synthetic.py`), CLI `python -m src.pipeline`, metadata mỗi lần chạy (`results/runs/`).
- **Bổ sung tham số mới trong `config.py`:** `EMBARGO_BARS = 8`, `TUNE_FRACTION = 0.20`, `MAGNITUDE_MODE`, cửa sổ đặc trưng, lưới siêu tham số, lưới cooldown, định nghĩa Onset slice, registry tên file kết quả.
- **Quyết định phương pháp mới cần cả nhóm xác nhận ở Sync 1:**
  1. Calibration, $\theta^*$ và cooldown chọn trên **20% cuối của cửa sổ train** (trong CV) / trên `Val` (khi chấm Test) — không chọn trên chính lát đánh giá.
  2. Khi chấm Test, mô hình **fit trên Train, tune trên Val, không fit lại trên Train+Val**.
  3. Embargo 8 nến giữa train và đánh giá để nhãn tương lai của nến train cuối không nhìn vào vùng đánh giá.
- **Bộ test:** `tests/test_infra.py` (22 test, phải luôn xanh) + test nghiệm thu `test_tv1_*` … `test_tv4_*` (hiện SKIPPED cho tới khi từng hàm được cài).

---

## Ngày 2 — Hoàn thiện Tiền xử lý & Chốt công thức nhãn (TV1 + TV2)
- [ ] TV1 hoàn thiện `src/data/` (`pytest -m tv1` phần data xanh) và chạy `python -m src.pipeline data` để xuất `data/processed/xauusd_clean.csv`.
- [ ] TV2 chạy phân tích độ nhạy $H \in \{2, 4, 8\}$ và $\tau_M \in \{P_{95}, P_{97}\}$, $\tau_E$ trên `Train/Val`.
- [ ] Ghi lại giá trị $(\tau_M, \tau_E)$ chốt chính thức và tỷ lệ lớp dương `Train` / `Val` tại đây:
  - *Quyết định công thức $M_{t, H}$:* `TBD`
  - *Ngưỡng $(\tau_M, \tau_E)$ trên Train:* `TBD`
  - *Tỷ lệ positive (Train / Val):* `TBD`

---

## Ngày 3–4 — EDA, Khai phá không giám sát, Đặc trưng & Khung đánh giá (TV1–TV4)
- [ ] TV1: Kết quả kiểm định Mann–Whitney U + Effect Size + BH-FDR (top đặc trưng phân tách mạnh nhất): `TBD`
- [ ] TV2: Số cụm $K$ tối ưu cho Shock Morphology Clustering (`Silhouette`, `Davies–Bouldin`) & diễn giải từng cụm: `TBD`
- [ ] TV3: Danh sách cuối cùng các đặc trưng đã chọn lọc (sau Spearman/VIF/MI trên Train) và kết quả Level 0 Rule Baseline trên `Val`: `TBD`
- [ ] TV4: Xác nhận hàm đánh giá 2 cấp độ (`compute_candle_metrics`, `compute_event_metrics`) và `Expanding-Window CV` chạy đúng trên dữ liệu thực.

---

## Ngày 5–6 — Thang mô hình Cấp 2–4 & Đối chứng xử lý mất cân bằng (TV4 + TV2)
- [ ] So sánh chiến lược mất cân bằng (`none` vs `cost_sensitive` vs `undersample` vs `smote`) trên `Val` & CV: `TBD`
- [ ] So sánh hiệu chỉnh xác suất (Platt vs Isotonic) theo `Brier Score` và chọn $\theta^*$ tối ưu $F_2$: `TBD`
- [ ] Tham số hậu xử lý sự kiện (cooldown / dual-threshold) và mức giảm `False Alarms / Week` trên `Val`: `TBD`

---

## Ngày 7 — Kiểm toán chống rò rỉ chéo, Mở khóa `Test`, Ablation, SHAP & Error Analysis (Cả nhóm)
- [ ] Checklist kiểm toán rò rỉ 4/4 thành viên ký xác nhận trước khi chạy `Test`:
  - [ ] Không fit scaler/selector/thresholds/resampler trên `Val` hoặc `Test`.
  - [ ] Không có đặc trưng tương lai (`shift(-k)`) trong `features.csv`.
  - [ ] Mọi cửa sổ cắt qua `is_gap_boundary` đã bị loại khỏi nhãn.
- [ ] Kết quả đánh giá **1 lần duy nhất trên `Test`**: `TBD`
- [ ] Tóm tắt phát hiện từ `Ablation Study`, `Slice Analysis`, `SHAP` và `Error Analysis`: `TBD`

---

## Ngày 8–10 — Biểu đồ báo cáo, Demo (nếu đủ thời gian) & Phản biện chéo
- [ ] Danh sách hình vector `.pdf` đã xuất vào `results/figures/`: `TBD`
- [ ] Biên bản buổi hỏi vặn chéo giữa 4 thành viên: `TBD`
