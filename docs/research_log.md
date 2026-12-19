# Nhật ký Nghiên cứu & Thực nghiệm (Research Log)

Mọi quyết định về dữ liệu, công thức nhãn, siêu tham số, kiểm toán chống rò rỉ và kết quả chạy thực nghiệm được ghi nhận theo đúng mốc thực thi thực tế để đảm bảo tính trung thực và khả năng tái lập 100%.

---

## Ngày 1 — Khởi tạo Repo & Kiểm toán dữ liệu gốc Kaggle (TV1)
- **Bộ dữ liệu đã chốt:** [`novandraanugrah/xauusd-gold-price-historical-data-2004present`](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004present) (`CC0-1.0`, nguồn MetaTrader 4).
- **Kiểm toán trực tiếp `data/raw/XAU_1m_data.csv` (bản `2026-02-28`):**
  - Archive chứa duy nhất `XAU_1m_data.csv` (`377.7 MB`, `6,822,714` dòng M1, dấu phẩy `,`, 6 cột `Date,Open,High,Low,Close,Volume`; `0` null, `0` duplicate, `0` lỗi OHLC; `2004-06-11 07:18` → `2026-02-27 05:41`).
  - Xác minh múi giờ máy chủ MT4: **`Europe/Helsinki`** (EET/EEST = UTC+2/+3), quy đổi sạch sang **`UTC`** (0 timestamp mơ hồ).
  - Phát hiện khoảng đứt dữ liệu **776.0 giờ (~32 ngày)** từ `2025-09-12 20:45 UTC` → `2025-10-15 04:45 UTC` → dùng cờ tổng quát `is_gap_boundary` (`>= 45 phút`, `1,324` mốc).
- **Chốt chia tập tuần tự (`src/config.py`, sau resample `M1 → M15`, `119,629` nến sạch, `11.14 MB`):**
  - `Train`: `2021-01-03` → `2023-12-31` (`70,792` nến — `59.18%`)
  - `Validation`: `2024-01-01` → `2024-12-31` (`23,738` nến — `19.84%`)
  - `Test` (khóa kín): `2025-01-01` → `2026-02-27` (`25,099` nến — `20.98%`)
  - `Expanding-Window CV`: 4 fold 6 tháng cân bằng (`2023H1`, `2023H2`, `2024H1`, `2024H2`) nằm trọn trong `Train + Val`.

---

## Ngày 2 — Hoàn thiện Tiền xử lý, Chốt công thức nhãn & EDA (TV1 + TV2)
- [x] **TV1 (`src/data_prep.py`, `src/eda_stats.py`, `01_eda_and_stats.ipynb`):**
  - Đuôi dày (`Train`, $n=70{,}014$): `Excess Kurtosis = 56.05`, `Skewness = -0.697`, $P(|z|>5) = 0.333\%$ (~5,800× Gaussian).
  - Volatility Clustering: `ACF(1)` của `Range/ATR_14 = +0.4079` (Ljung–Box $Q_{96} = 107{,}360$, $p=0$), lặp đỉnh chu kỳ 23h tại lag 92 (`+0.3423`).
  - Phiên UTC: Kruskal–Wallis `tick volume` ($H = 32{,}085.1$, $\varepsilon^2 = 0.453$), Chi-square phiên vs shock ($\chi^2(4)=743.88$, $p=1.09\times 10^{-159}$): `London_NY_Overlap` cao nhất (`7.41%`).
- [x] **TV2 (`src/labeling.py`):** Chạy kiểm tra độ nhạy 18 cấu hình ($H \in \{2,4,8\}$, $\tau_M \in \{P_{95}, P_{97}\}$, $\tau_E \in \{0.45, 0.50, 0.55\}$) thuần trên `Train/Val` (`results/metrics/labeling_sensitivity.csv`):
  - **Công thức chốt:** $M_{t,4} = \max_{1 \le k \le 4} |C_{t+k} - C_t| / \mathrm{ATR}_{14}(t)$ và $E_{t,4} = |C_{t+4} - C_t| / \sum_{k=1}^4 |C_{t+k} - C_{t+k-1}|$.
  - **Ngưỡng fit thuần trên `Train`:** $\tau_M = 3.4738$ ($P_{95}$), $\tau_E = 0.50$.
  - **Tỷ lệ sustained shock:** `Train = 4.339%` (`1,438` sự kiện), `Val = 4.132%` (`470` sự kiện), `Test = 3.566%` (`425` sự kiện); độ dài trung vị `2.0` nến.

---

## Ngày 3–4 — Khai phá Không giám sát, Đặc trưng Nhân quả & Bộ chấm điểm 2 cấp độ (TV2 + TV3 + TV4)
- [x] **TV2 (`src/unsupervised.py`, `02_unsupervised_mining.ipynb`):**
  - Phân cụm `1,464` cơn cực đoan ($M \ge \tau_M$) trên `Train` qua K-Means, Ward HC, GMM ($K \in \{2..6\}$). **K-Means $K=3$** tối ưu (`Silhouette = 0.3602`, `Davies–Bouldin = 1.1054`, `Calinski–Harabasz = 598.73`, đồng thuận Ward HC `DB = 1.0782`):
    - `C_Sharp_Sustained` (`61.61%`, Eff `0.903`, Rev `0.029`)
    - `C_Spike_Reversion` (`20.56%`, Eff `0.514`, Rev `0.437`, `24.25%` trượt lọc sustained)
    - `C_Extended_Cascade` (`17.83%`, Range `11.59 ATR`, Peak `8.13 ATR`, duration `4.41` nến)
- [x] **TV3 (`src/features.py`):**
  - Xây dựng 23 biến nhân quả bất biến thang giá (unit test xác nhận 0 rò rỉ tương lai và bất biến khi nhân giá 3×).
  - Lọc đa cộng tuyến Spearman ($|\rho| > 0.90$) thuần trên `Train` loại 2 biến thừa (`vol_ratio_32`, `parkinson_vol_16`) → chốt **21 đặc trưng chính thức** (`Val PR-AUC`: `0.1365` vs `0.1367` ở 23 biến).
  - TV1 cập nhật bảng Mann–Whitney U + Cliff's Delta + BH-FDR trên đủ 21 đặc trưng (`eda_mann_whitney_official_features.csv`): dẫn đầu `range_atr_14` ($\delta=+0.360$), `vol_zscore_32` ($\delta=+0.307$), `atr_14_pct` ($\delta=-0.235$), `rolling_std_ret_32` ($\delta=-0.214$), `bb_width_20` ($\delta=-0.210$).
- [x] **TV4 (`src/evaluate.py`, `src/models.py`):** Hoàn tất bộ chấm điểm 2 cấp độ + 4-fold CV runner + 19/19 unit tests xanh.

---

## Ngày 5–6 — Thang mô hình Cấp 0–4, Đối chứng Mất cân bằng, Calibration & Hậu xử lý (TV4)
- [x] **4-fold Expanding-Window CV (13 cấu hình):**
  - `L0 Rule` (`0.0597`) → `L1 IForest/LOF` (`0.0544 / 0.0499`) → `L2 DT` (`0.0995`) → `L2 LogReg` (`0.1323`) → `L3 LightGBM (none)` (`0.1495`) → **`L3 RF (cost_sensitive)` (`0.1534 ± 0.0250`, hạng 1 CV!)**.
  - Đối chứng mất cân bằng: `SMOTE` làm giảm CV PR-AUC cho cả RF (`0.1483`) và LightGBM (`0.1445`).
  - Độ ổn định 5 seeds (`42–46`) trên `Val`: RF `0.1381 ± 0.0013`, LightGBM `0.1346 ± 0.0015`.
- [x] **Hiệu chỉnh xác suất Out-of-Sample (`Val-H1 → Val-H2`):**
  - Platt Scaling thắng tuyệt đối, giảm `Brier Score` của `RF (cost_sensitive)` từ `0.15406` → **`0.03866`** (`-74.9%`, `ECE: 0.2934 → 0.0076`).
- [x] **Quyết định sửa lỗi kỹ thuật Cấp 4 (phát hiện trên `Val-H2`):**
  - *Vấn đề gặp phải:* Cơ chế hard-cooldown ban đầu chia cắt chuỗi cảnh báo liền mạch thành nhiều đợt rời rạc làm tăng giả tạo `FA/Week` trên `Val-H2` (`16.24 → 42.11`).
  - *Giải pháp nhân quả:* Nâng cấp sang bộ lọc **EMA ($\alpha=0.40$) + Schmitt-trigger Hysteresis** ($\theta_{\text{high}}=0.0984$, $\theta_{\text{confirm}}=0.0686$, $\theta_{\text{exit}}=0.0418$ chốt trên `Val-H2`), cắt giảm `Val-H2 FA/Week` từ `12.03 → 5.74` (`-52.3%`) và giữ `96.0%` `Event Recall` (`0.623 → 0.598`).

---

## Ngày 7 — Kiểm toán chống rò rỉ, Mở khóa `Test` (1 lần), Ablation, Slice, SHAP & Error Analysis
- [x] **Checklist kiểm toán rò rỉ (100% đạt):**
  - [x] Toàn bộ ngưỡng nhãn, scaler, time-of-day volume profile, Spearman/VIF/MI, resampling, model fit cô lập hoàn toàn trong `Train`.
  - [x] Calibration fit thuần trên `Val-H1`, $\theta^*$ và Level 4 fit thuần trên `Val-H2`.
  - [x] `tests/test_features.py` xác nhận 0 rò rỉ tương lai và bất biến thang giá 3×.
- [x] **Kết quả Locked `Test` (`2025-01-01 → 2026-02-27`, `23,951` nến, `425` sự kiện):**
  - Champion `RF (cost_sensitive + Platt)`: `PR-AUC = 0.0983` (`2.57×` Cấp 0 `0.0383`, `Brier = 0.03341`, $p < 0.001$ vs L0/L1/L2-DT, $p = 0.008$ vs L2-LogReg, $p = 0.040$ vs L3-LightGBM `0.0912`).
  - Level 4 Hysteresis: cắt giảm **63.3%** `FA/Week` (`9.41 → 3.46`, giảm `92.1%` vs Cấp 0), giữ `96.3%` `Event Recall` (`38.35% → 36.94%`), `Median Lead Time = 4.0 nến (60.0 phút)`.
- [x] **Post-hoc Analyses (`src/posthoc_analysis.py`, `03_explainability_and_errors.ipynb`):**
  - **Ablation:** `temporal_session_context` (`-0.0399` CV / `-0.0269` Test) & `volatility_multiscale` (`-0.0188` CV / `-0.0160` Test) quan trọng nhất; `price_action_momentum` cận biên (`-0.0006` CV).
  - **Slice:** `London_NY_Overlap` (`PR-AUC=0.1269`, L4 `EvRec=72.3%`), *Onset Slice* (`PR-AUC=0.1312` vs L0 `0.073`, `+79.7%`), và cao nhất ở cụm rủi ro đuôi `C_Extended_Cascade` (`50.0%` L3 / `47.1%` L4).
  - **TreeSHAP & Error Analysis:** Top 5 `hour_sin`, `range_atr_14` ($\rho=+0.98$), `atr_14_pct` ($\rho=-0.90$), `hour_cos`, `vol_zscore_32` ($\rho=+0.94$); 4 ca cận cảnh trên `Test` (TP `2025-08-22`, TP `2025-12-22`, FN ngoại sinh `2026-02-12`, FP ngày FOMC `2025-01-29`).

---

## Ngày 8–10 — Biểu đồ Vector, Demo Ngoại tuyến, Báo cáo LaTeX & Slide Bảo vệ
- [x] 14 biểu đồ vector `.pdf` (+ `.png` 300 DPI) đã kiểm tra trực quan từng hình không đè chữ trong `results/figures/`.
- [x] Demo tương tác ngoại tuyến: `demo/shock_timeline_demo.html` (sinh tự động bởi `demo/build_demo.py`).
- [x] Báo cáo học thuật chuẩn Q1 LaTeX (`docs/report/main.tex` → `docs/report/report.pdf`) với 10 tài liệu tham khảo đã xác minh DOI qua OpenAlex.
- [x] Slide bảo vệ tối giản Beamer Metropolis (`docs/slides/slides.tex` → `docs/slides/slides.pdf`, 12 slides).
