# Kế hoạch Phân công 4 Thành viên & Hợp đồng Giao tiếp Pipeline (10 Ngày)

> **Dự án:** Khai phá dữ liệu, phân loại hình thái và phát hiện sớm biến động sốc (*Price Shock*) trên XAUUSD M15  
> **Repository:** https://github.com/dohoangminh-vn/xauusd-shock-mining  
> **Nguyên tắc phân chia:** Cân bằng khối lượng và độ sâu chuyên môn theo **4 trụ cột Khai phá dữ liệu**, tách rõ nhánh Git và hợp đồng dữ liệu đầu vào/đầu ra để cả 4 thành viên làm việc song song ít phụ thuộc nhất.

---

## 1. Bảng tổng hợp nhân sự & Trụ cột phụ trách

| Mã | MSSV | Họ và tên | Vai trò & Trụ cột | Nhánh Git riêng | File mã nguồn & Notebook sở hữu |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **TV1** | `24022399` | **Đỗ Hoàng Minh** | **Trưởng nhóm / Repo Lead** — Tiền xử lý dữ liệu (`M1 → M15`, UTC, gap/outage), EDA chuyên sâu & Kiểm định thống kê | `feat/tv1-data-eda-stats` | `src/config.py`, `src/data_prep.py`, `notebooks/01_eda_and_stats.ipynb` |
| **TV2** | `24022261` | **Vũ Thế Anh** | **Gắn nhãn chuẩn & Khai phá không giám sát** — Nhãn `Forward-Window Sustained Shock`, Phân cụm hình thái Shock (`K-Means`/`HC`), Anomaly Detection Cấp 1 (`IForest`/`LOF`) | `feat/tv2-labeling-unsupervised` | `src/labeling.py`, `src/unsupervised.py`, `notebooks/02_unsupervised_mining.ipynb` |
| **TV3** | `24022363` | **Nguyễn Tiến Ngọc Khánh** | **Kỹ thuật đặc trưng, Chọn lọc & Baseline luật** — 4 nhóm đặc trưng nhân quả đa cửa sổ (16–20 biến), Chọn lọc đặc trưng (`Spearman`/`VIF`/`MI`) & Cấp 0 Rule Baseline | `feat/tv3-features-rule-baseline` | `src/features.py` |
| **TV4** | `24022249` | **Hoàng Tuấn Anh** | **Mô hình mất cân bằng, Đánh giá 2 cấp độ & Giải thích** — Lộ trình Cấp 2–4 (`DT`, `LR`, `RF`, `LightGBM`, Imbalance, Calibration, Event Post-Processing), `Expanding-Window CV`, `Ablation`, `SHAP` & `Error Analysis` | `feat/tv4-models-eval-xai` | `src/models.py`, `src/evaluate.py`, `notebooks/03_explainability_and_errors.ipynb`, `results/` |

---

## 2. Hợp đồng dữ liệu & Cách làm việc song song không bị nghẽn

```text
[TV1: Đỗ Hoàng Minh]
  data/raw/XAU_1m_data.csv  ──►  data/processed/xauusd_clean.csv  (Chốt cuối Ngày 1 / sáng Ngày 2)
                                       │
                  ┌────────────────────┴─────────────────────┐
                  ▼                                          ▼
[TV2: Vũ Thế Anh]                                  [TV3: Nguyễn Tiến Ngọc Khánh]
  xauusd_clean.csv ─► xauusd_labeled.csv (Ngày 2)    Code sẵn 4 nhóm đặc trưng trên xauusd_clean.csv
                  └─► Morphology Clusters (Ngày 3–4)        │ (ghép nhãn ngay khi TV2 chốt Ngày 2)
                  └─► Level 1 Anomaly Scores (Ngày 4)       ▼
                                                    data/processed/features.csv + Level 0 Rule (Ngày 4)
                                                            │
                                                            ▼
                                            [TV4: Hoàng Tuấn Anh]
                                              Ngày 3–4: Viết sẵn evaluate.py + models.py (unit test bằng dữ liệu giả lập)
                                              Ngày 5–7: Chạy Cấp 0–4, CV, Test (1 lần), Ablation, Slice, SHAP, Error Analysis
```

### Quy ước tên cột bắt buộc giữa các bước (không tự ý đổi tên)
1. **`data/processed/xauusd_clean.csv` (TV1 bàn giao):**  
   `timestamp_utc`, `open`, `high`, `low`, `close`, `volume`, `prev_gap_min`, `is_gap_boundary`, `is_weekend_open`, `session`, `split` (`train` | `val` | `test`).
2. **`data/processed/xauusd_labeled.csv` (TV2 bàn giao):**  
   Toàn bộ cột của `xauusd_clean.csv` + `atr_causal`, `fwd_magnitude`, `fwd_efficiency`, `label_valid`, `y_shock`, `shock_event_id`.
3. **`data/processed/features.csv` (TV3 bàn giao):**  
   Các cột định danh/mục tiêu (`timestamp_utc`, `session`, `split`, `label_valid`, `y_shock`, `shock_event_id`) + 16–20 đặc trưng nhân quả, kèm hàm `get_feature_group_map()` trả về đúng 4 nhóm trong `src/config.py`.
4. **Bảng kết quả trong `results/metrics/` (TV1, TV2, TV3, TV4 cùng lưu chuẩn CSV):**
   - `eda_mann_whitney_stats.csv` (TV1)
   - `labeling_sensitivity.csv`, `shock_morphology_clusters.csv` (TV2)
   - `feature_selection_mi_vif.csv` (TV3)
   - `cv_expanding_window_results.csv`, `test_final_ladder.csv`, `ablation_feature_groups.csv`, `slice_analysis.csv` (TV4)

---

## 3. Chi tiết nhiệm vụ & Tiêu chí nghiệm thu từng thành viên

### TV1 — Đỗ Hoàng Minh (`24022399`) | Tiền xử lý, EDA & Kiểm định thống kê
- **Hạng mục kỹ thuật:**
  1. Hoàn thiện `src/data_prep.py`: đọc `XAU_1m_data.csv` (tự động nhận `,`/`;`), chuẩn hóa múi giờ `Europe/Helsinki → UTC`, lọc `2021-01-01 .. 2026-02-27`, resample tất định `M1 → M15` không forward-fill, gắn cờ `is_gap_boundary` (`>= 45 phút`, bắt trọn rollover, cuối tuần, ngày lễ và outage 32 ngày 09–10/2025), gắn nhãn 5 khung phiên UTC và gán `split`.
  2. Xây dựng `notebooks/01_eda_and_stats.ipynb`:
     - Phân tích đuôi dày: Skewness, Excess Kurtosis, mật độ và QQ-plot so với phân phối chuẩn.
     - Tự tương quan biến động: biểu đồ ACF của `|log_return|` và `Range/ATR`.
     - Heatmap tần suất biến động mạnh / shock theo **giờ UTC × thứ trong tuần**; biểu đồ tỷ lệ shock qua các năm minh họa Concept Drift.
     - Kiểm định phi tham số **Mann–Whitney U + Effect Size (Cliff's Delta / Rank-Biserial) + Benjamini–Hochberg FDR** trên `Train` (sau khi nhận `features.csv` hoặc trên nhóm biến cơ bản).
  3. Quản lý nhánh `main`, review PR chống rò rỉ dữ liệu, cập nhật `docs/research_log.md`.
- **Đầu ra bàn giao:** `src/data_prep.py`, `data/processed/xauusd_clean.csv`, `notebooks/01_eda_and_stats.ipynb`, `results/metrics/eda_mann_whitney_stats.csv`, hình vector EDA trong `results/figures/`.
- **Kiến thức phải tự giải thích chay khi bảo vệ:** Vì sao resample `M1 → M15` không được forward-fill; bằng chứng xác định múi giờ `Europe/Helsinki`; ý nghĩa Excess Kurtosis, ACF, Effect Size và vì sao phải hiệu chỉnh đa kiểm định (BH-FDR).

### TV2 — Vũ Thế Anh (`24022261`) | Gắn nhãn chuẩn & Khai phá không giám sát
- **Hạng mục kỹ thuật:**
  1. Hoàn thiện `src/labeling.py`:
     - Cài `ATR_N(t)` nhân quả, biên độ dịch chuyển tương lai $M_{t, H}$ và hiệu quả định hướng $E_{t, H}$ trên cửa sổ $[t+1, t+H]$.
     - Loại bỏ toàn bộ nến có cửa sổ $[t+1, t+H]$ cắt qua `is_gap_boundary`.
     - Fit ngưỡng $(\tau_M, \tau_E)$ **chỉ trên `Train`** rồi áp cố định cho `Val` và `Test`; gom cụm các nến shock liên tiếp thành `shock_event_id`.
     - Chạy kiểm tra độ nhạy với $H \in \{2, 4, 8\}$ và $\tau_M \in \{P_{95}, P_{97}\}$ trên `Train/Val` để cả nhóm chốt 1 bộ tham số chuẩn trong `docs/research_log.md`.
  2. Hoàn thiện `src/unsupervised.py` & `notebooks/02_unsupervised_mining.ipynb`:
     - **Phân cụm hình thái Shock:** Trích xuất vector hình thái hậu kiểm của các sự kiện shock trên `Train`, chạy `K-Means` + đối chứng `Hierarchical Clustering` / `GMM`, chọn $K$ bằng `Silhouette Score` và `Davies–Bouldin Index`, diễn giải từng cụm (ví dụ *Flash Spike*, *Sustained Trend Shock*, *Two-Sided Chop*) và đối chiếu tỷ lệ theo phiên UTC.
     - **Mốc không giám sát Cấp 1:** Huấn luyện `Isolation Forest` và `LOF` (`novelty=True`) trên `X_train` của `features.csv` (không dùng nhãn $y$) và xuất điểm bất thường cho TV4 tổng hợp bảng Cấp 0–4.
- **Đầu ra bàn giao:** `src/labeling.py`, `src/unsupervised.py`, `data/processed/xauusd_labeled.csv`, `notebooks/02_unsupervised_mining.ipynb`, bảng cụm hình thái & hình vector phân cụm.
- **Kiến thức phải tự giải thích chay khi bảo vệ:** Vì sao định nghĩa nhãn bằng cửa sổ tương lai $[t+1, t+H]$ tránh được lỗi "tự chứng minh" (*anti-tautology*); ý nghĩa hệ số hiệu quả định hướng $E_{t,H}$; cách đọc `Silhouette` và `Davies–Bouldin`; bản chất khác nhau giữa `Isolation Forest` và `LOF`.

### TV3 — Nguyễn Tiến Ngọc Khánh (`24022363`) | Đặc trưng đa cửa sổ, Chọn lọc & Rule Baseline
- **Hạng mục kỹ thuật:**
  1. Hoàn thiện `src/features.py` xây dựng **16–20 đặc trưng nhân quả 100%, bất biến thang giá**, tách rõ **4 nhóm** phục vụ `Ablation Study`:
     - *Nhóm 1 (`volatility_multiscale`):* `Range/ATR`, `ATR_short/ATR_long` (chuyển pha nén–nở), rolling std `log_return` đa cửa sổ, Bollinger Band width chuẩn hóa, biến động Parkinson/Garman–Klass.
     - *Nhóm 2 (`price_action_momentum`):* Z-score `log_return` trượt, tỷ lệ thân nến (`|Close-Open|/Range`), bất đối xứng râu trên/dưới, chuỗi nến liên tiếp cùng chiều, hiệu quả định hướng quá khứ (`Past Efficiency Ratio`).
     - *Nhóm 3 (`tick_volume_dynamics`):* Tỷ số volume so với trung bình trượt, tỷ số volume chuẩn hóa theo trung vị cùng khung giờ trong ngày (**chỉ fit trên `Train`**), volume Z-score, tương tác đột biến volume–thân nến.
     - *Nhóm 4 (`temporal_session_context`):* Mã hóa `sin/cos` giờ UTC, thứ trong tuần, biến chỉ báo phiên giao dịch.
  2. Viết hàm kiểm tra tự động đảm bảo **0 rò rỉ tương lai** (kiểm chứng biến đổi dữ liệu sau mốc $t$ không làm thay đổi đặc trưng tại $t$).
  3. Chọn lọc đặc trưng **chỉ trên `Train`**: loại đa cộng tuyến (`Spearman` / `VIF`), xếp hạng phi tuyến bằng `Mutual Information`, lưu bảng `results/metrics/feature_selection_mi_vif.csv`.
  4. Cài đặt **Cấp 0 — Statistical Rule Baseline** (`fit_predict_rule_baseline`), tối ưu ngưỡng đơn giản trên `Val` để làm mốc đáy so sánh cho toàn bộ thang mô hình.
- **Đầu ra bàn giao:** `src/features.py`, `data/processed/features.csv`, `results/metrics/feature_selection_mi_vif.csv`, kết quả Cấp 0 Rule Baseline.
- **Kiến thức phải tự giải thích chay khi bảo vệ:** Vì sao không được dùng chênh lệch giá USD tuyệt đối; ý nghĩa tỷ số nén–nở `ATR_short/ATR_long` và chuẩn hóa tick volume theo giờ; sự khác biệt giữa Spearman Correlation, VIF và Mutual Information.

### TV4 — Hoàng Tuấn Anh (`24022249`) | Mô hình mất cân bằng, Đánh giá 2 cấp độ & Giải thích
- **Hạng mục kỹ thuật:**
  1. Hoàn thiện `src/evaluate.py`:
     - Bộ chỉ số **Cấp 1 (Candle-level):** `PR-AUC`, `F2`, `Recall`, `Precision`, `Brier Score`, `Confusion Matrix`.
     - Bộ chỉ số **Cấp 2 (Event-level):** `Event Recall`, `False Alarms / Week`, `Detection Lead Time`.
     - Bộ chạy **`Expanding-Window Temporal CV`** trên 4 fold (`EXPANDING_CV_FOLDS`) xuất `Mean ± Std`, cùng hàm `run_ablation_study`.
  2. Hoàn thiện `src/models.py`:
     - **Cấp 2 (Dễ giải thích):** `Decision Tree` (nông để rút luật `IF–THEN`) và `Logistic Regression` (chuẩn hóa đặc trưng trong Pipeline).
     - **Cấp 3 (Phi tuyến & Mất cân bằng):** `Random Forest` và `LightGBM`; đối chứng có hệ thống 4 chiến lược (`none`, `cost_sensitive`, `undersample`, `smote` — **fit hoàn toàn trong tập train của từng fold**); hiệu chỉnh xác suất (Platt / Isotonic trên `Val`); tối ưu ngưỡng $\theta^*$ theo $F_2$.
     - **Cấp 4 (Hậu xử lý sự kiện):** Lọc cảnh báo theo cửa sổ `cooldown` / 2 mức ngưỡng xác nhận để giảm `False Alarms / Week`.
  3. Hoàn thiện `notebooks/03_explainability_and_errors.ipynb`:
     - Tổng hợp bảng thang mô hình **Cấp 0 → Cấp 4** (tích hợp kết quả Cấp 0 của TV3 và Cấp 1 của TV2).
     - Mở khóa đánh giá `Test` **đúng 1 lần** sau khi cả nhóm kiểm tra rò rỉ chéo ở Ngày 7.
     - Chạy **Ablation Study** (4 nhóm đặc trưng + các bước cải tiến), **Slice Analysis** (theo phiên UTC, *Onset Slice*, cụm hình thái shock của TV2), **Explainability** (luật `Decision Tree` + **SHAP** toàn cục/cục bộ) và **Error Analysis** (3–5 ca cận cảnh TP / FN / FP trên `Test`).
- **Đầu ra bàn giao:** `src/models.py`, `src/evaluate.py`, `notebooks/03_explainability_and_errors.ipynb`, toàn bộ bảng `.csv` trong `results/metrics/` và biểu đồ vector `.pdf` trong `results/figures/`.
- **Kiến thức phải tự giải thích chay khi bảo vệ:** Vì sao `PR-AUC` và `F2` phù hợp hơn `Accuracy`/`ROC-AUC` trên dữ liệu mất cân bằng; vì sao `SMOTE` không được fit trước khi chia fold; ý nghĩa `Brier Score`, `Event Recall`, `False Alarms / Week` và cách đọc biểu đồ `SHAP`.

---

## 4. Lộ trình 10 ngày & Mốc đồng bộ (Sync Checkpoints)

| Giai đoạn | TV1 (Đỗ Hoàng Minh) | TV2 (Vũ Thế Anh) | TV3 (Nguyễn Tiến Ngọc Khánh) | TV4 (Hoàng Tuấn Anh) | Mốc đồng bộ nhóm |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ngày 1–2** *(Nền móng & Chốt nhãn)* | Hoàn thiện `data_prep.py`, xuất `xauusd_clean.csv` (M15, UTC, gap, phiên) | Cài `labeling.py`, chạy độ nhạy $H \in \{2,4,8\}$ trên `Train/Val`, xuất `xauusd_labeled.csv` | Thiết kế & code nháp 4 nhóm đặc trưng nhân quả trên `xauusd_clean.csv` | Thiết kế `evaluate.py` (metrics 2 cấp độ + CV runner) và test bằng dữ liệu giả lập | **Sync 1 (Cuối Ngày 2):** Chốt `xauusd_clean.csv` & công thức nhãn vào `research_log.md` |
| **Ngày 3–4** *(EDA, Unsupervised & Features)* | Hoàn thiện `01_eda_and_stats.ipynb` (đuôi dày, ACF, heatmap phiên) | Chạy Clustering hình thái shock (`K-Means`/`HC`) & cài `IForest`/`LOF` | Hoàn thiện `features.py` (`features.csv`), chạy Spearman/VIF/MI & Cấp 0 Rule Baseline | Hoàn thiện `evaluate.py` + khung `models.py` Cấp 2–3, chạy thử trên `Train/Val` | **Sync 2 (Cuối Ngày 4):** Khóa bộ đặc trưng `features.csv` & ghép xong Cấp 0 + Cấp 1 |
| **Ngày 5–6** *(Mô hình & Cải tiến)* | Chạy Mann–Whitney U + Effect Size + FDR trên `features.csv` (`Train`) | Tinh chỉnh bảng hình thái shock & xuất mapping cụm sự kiện cho TV4 | Hỗ trợ kiểm tra rò rỉ đặc trưng & hoàn thiện bảng Cấp 0 trên CV | Chạy đủ Cấp 2–4, đối chứng mất cân bằng, Calibration, $F_2$ threshold & Event Post-Processing trên CV/`Val` | **Sync 3 (Cuối Ngày 6):** Chọn cấu hình mô hình tốt nhất dựa trên CV & `Val` |
| **Ngày 7** *(Kiểm toán & Chấm `Test`)* | **Họp rà soát rò rỉ 4 người** → Mở khóa `Test` đúng 1 lần | Hỗ trợ đối chiếu Slice theo cụm hình thái shock | Hỗ trợ phân tích kết quả Ablation 4 nhóm đặc trưng | Chạy chấm `Test`, **Ablation**, **Slice**, **SHAP** và **Error Analysis** (3–5 ca TP/FN/FP) | **Sync 4 (Cuối Ngày 7):** Khóa 100% số liệu trong `results/metrics/` |
| **Ngày 8** *(Hình vẽ & Demo tùy chọn)* | Chuẩn hóa biểu đồ vector EDA (`results/figures/`) | Chuẩn hóa biểu đồ Clustering & Anomaly (`results/figures/`) | Chuẩn hóa biểu đồ Feature Selection / Correlation | Chuẩn hóa biểu đồ PR Curve, Ablation, SHAP, Error Cases; làm `demo/` nếu lõi đã sạch 100% | **Sync 5 (Cuối Ngày 8):** Chốt toàn bộ bảng & hình đưa vào báo cáo |
| **Ngày 9–10** *(Báo cáo & Phản biện)* | Viết phần Dữ liệu, EDA, Thống kê & tổng biên tập `README.md` + Báo cáo | Viết phần Định nghĩa nhãn, Clustering hình thái & Anomaly Detection | Viết phần Kỹ thuật đặc trưng, Chọn lọc & Rule Baseline | Viết phần Lộ trình mô hình, Đánh giá 2 cấp độ, Ablation, SHAP & Error Analysis | **Sync 6 (Ngày 10):** Diễn tập thuyết trình & hỏi vặn chéo 4 thành viên |

---

## 5. Quy trình Git hằng ngày cho từng thành viên

```bash
# 1. Cập nhật main mới nhất và tạo nhánh của mình (chỉ tạo lần đầu)
git checkout main
git pull origin main
git checkout -b feat/tv2-labeling-unsupervised   # đổi theo nhánh của mình

# 2. Code -> kiểm tra -> commit gọn theo từng đầu việc
git status
git add src/labeling.py notebooks/02_unsupervised_mining.ipynb
git commit -m "feat(tv2): implement forward-window shock labeling and sensitivity check"

# 3. Push nhánh lên GitHub và tạo Pull Request vào main
git push -u origin feat/tv2-labeling-unsupervised
```

> **Quy tắc bảo vệ repo:** Không commit `data/raw/*` hoặc `data/processed/*` lên GitHub; mỗi thành viên chạy `python scripts/download_data.py` và chạy lại pipeline tại máy cục bộ để xác minh tính tái lập 100%.
