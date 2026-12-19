# Nhật ký Nghiên cứu & Thực nghiệm (Research Log)

Mọi quyết định về dữ liệu, công thức nhãn, siêu tham số, phát hiện bất thường và kết quả chạy thực nghiệm đều phải ghi nhận có mốc thời gian tại đây để đảm bảo minh bạch và tái lập hoàn toàn.

---

## Ngày 1 (Khởi tạo Repo & Kiểm toán dữ liệu gốc Kaggle)

- **Người thực hiện kiểm toán:** TV1 — Đỗ Hoàng Minh (`24022399`) cùng hệ thống khởi tạo khung dự án.
- **Bộ dữ liệu đã chốt:** [`novandraanugrah/xauusd-gold-price-historical-data-2004present`](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004present) (License: `CC0-1.0`, nguồn MetaTrader 4).

### Kết quả kiểm toán 5 thông tin nền (từ thực thi trực tiếp trên `data/raw/XAU_1m_data.csv`)
1. **Cấu trúc file thực tế trong Kaggle archive (bản `2026-02-28`):**
   - Archive giải nén ra duy nhất 1 file: **`XAU_1m_data.csv`** (`377,724,839` bytes; `77,136,182` bytes zip).
   - **Điều chỉnh so với giả định ban đầu trong `project_spec.md`:** File thực tế dùng **dấu phẩy `,`** (không phải `;`), gồm 6 cột `Date,Open,High,Low,Close,Volume`, và là dữ liệu khung **M1** thay vì file `XAU_15m_data.csv` tách sẵn.
   - **Quyết định:** Xây dựng bước resample tất định **M1 → M15** trong `src/data_prep.py` (`resample('15min', label='left', closed='left')` với `Open=first, High=max, Low=min, Close=last, Volume=sum`, bỏ các khung rỗng, không forward-fill).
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
5. **Chốt mốc chia `Train / Validation / Test` và `Expanding-Window CV` (lưu cứng trong `src/config.py`, xác minh trên `xauusd_clean.csv` sau chuyển UTC và loại 1 nến cuối chưa khép đủ 15 phút):**
   - Tổng số nến M15 sạch: **`119,629`** nến (`11.14 MB`, từ `2021-01-03 23:00:00+00:00` đến `2026-02-27 03:15:00+00:00`; giá Close tăng 3.46× từ `$1,616.70` lên `$5,586.02`).
   - `Train`: `2021-01-01` → `2023-12-31` (`70,792` nến M15 — `59.18%`).
   - `Validation`: `2024-01-01` → `2024-12-31` (`23,738` nến M15 — `19.84%`).
   - `Test` (khóa kín): `2025-01-01` → `2026-02-27` (`25,099` nến M15 — `20.98%`, cân bằng sản lượng với `Val` sau khi trừ outage 09–10/2025).
   - `Expanding-Window CV`: 4 fold 6 tháng cân bằng (`2023H1`, `2023H2`, `2024H1`, `2024H2`) hoàn toàn nằm trong `Train + Val`.

---

## Ngày 1–2 (Hoàn tất TV1 — Tiền xử lý, EDA & Kiểm định thống kê)
- [x] TV1 hoàn thiện `src/data_prep.py` (6/6 unit tests pass trong `tests/test_data_prep.py`), xuất `data/processed/xauusd_clean.csv` (`119,629` nến, `11.14 MB`) và `results/metrics/data_prep_audit.json`.
- [x] TV1 hoàn thiện `src/eda_stats.py` (3/3 unit tests pass trong `tests/test_eda_stats.py`) và chạy trọn vẹn `notebooks/01_eda_and_stats.ipynb` (strictly `Train` cho suy luận thống kê, `Train+Val` cho Concept Drift, giữ kín `Test`):
  - **Đuôi dày (`Train`, $n=70{,}014$):** `Excess Kurtosis = 56.05`, `Skewness = -0.697`, $P(|z|>5) = 0.333\%$ (gấp ~5,800× Gaussian).
  - **Volatility Clustering:** `ACF(1)` của `log_return` = `-0.0102`, nhưng `|log_return|` = `+0.2572` và `Range/ATR_14` = `+0.4079` (Ljung–Box $Q_{96} = 107{,}360$, $p = 0$), lặp đỉnh chu kỳ 23h tại lag 92 (`+0.3423`).
  - **Phân bố theo phiên UTC (`Train`):** Kruskal–Wallis `tick volume` ($H = 32{,}085.1$, $\varepsilon^2 = 0.453$, $p = 0$) và Chi-square phiên vs proxy shock ($\chi^2(4) = 743.88$, $p = 1.09 \times 10^{-159}$): `London_NY_Overlap` cao nhất (`7.41%`), `Asian` (`5.29%`), `London` (`4.10%`), `Rollover_OffHours` (`2.45%`), `New_York` (`0.91%`).
  - **Mann–Whitney U + Cliff's Delta + BH-FDR (`Train`, 12 chỉ báo nhân quả):** Tín hiệu mạnh nhất phản ánh cơ chế *nén → bùng nổ*: `range_atr` ($\delta = +0.360$, *medium*), `vol_zscore_32` ($\delta = +0.307$), `vol_ratio_32` ($\delta = +0.281$), `atr_14_pct` ($\delta = -0.235$), `rolling_std_ret_32` ($\delta = -0.214$), `atr_ratio_4_32` ($\delta = +0.172$). Riêng `body_ratio` ($q = 0.142$) và `wick_asymmetry` ($q = 0.370$) không có ý nghĩa độc lập.
  - **5 hình vector chuẩn báo cáo đã xuất:** `eda_fat_tails_qq.pdf`, `eda_volatility_acf.pdf`, `eda_session_heatmap.pdf`, `eda_concept_drift_by_year.pdf`, `eda_effect_sizes.pdf`.
- [ ] TV2 chạy phân tích độ nhạy $H \in \{2, 4, 8\}$ và $\tau_M \in \{P_{95}, P_{97}\}$, $\tau_E$ trên `Train/Val` để chốt nhãn chính thức `xauusd_labeled.csv`:
  - *Quyết định công thức $M_{t, H}$:* `TBD`
  - *Ngưỡng $(\tau_M, \tau_E)$ trên Train:* `TBD`
  - *Tỷ lệ positive (Train / Val):* `TBD`

---

## Ngày 3–4 — Khai phá không giám sát, Đặc trưng & Khung đánh giá (TV2–TV4)
- [x] TV1: Hoàn tất EDA & kiểm định Mann–Whitney U + Effect Size + BH-FDR đợt 1 trên `Train` (sẽ chạy cập nhật 1 dòng trên toàn bộ `features.csv` ngay khi TV2+TV3 hoàn tất).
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
