# XAUUSD Price Shock Mining & Early Detection

> **Môn học:** Phân tích và Khai phá dữ liệu (Data Analysis & Data Mining)  
> **Đề tài:** Khai phá dữ liệu, phân loại hình thái và phát hiện sớm biến động sốc (*Price Shock*) trên chuỗi thời gian XAUUSD (M15)  
> **Quy mô:** 4 thành viên | **Thời lượng:** 10 ngày | **Repository:** https://github.com/dohoangminh-vn/xauusd-shock-mining

---

## 1. Tổng quan & Câu hỏi nghiên cứu

Thị trường vàng giao ngay (**XAUUSD**) thường xuyên xuất hiện các cú **biến động sốc (Price Shock)** — những nhịp dịch chuyển giá cực đoan trong thời gian ngắn với phân phối đuôi dày (*fat-tailed*), mất cân bằng lớp nghiêm trọng (~2–5%), tự tương quan thời gian mạnh và dịch chuyển phân phối (*Concept Drift*) qua các chế độ thị trường.

Dự án xây dựng một hệ thống khai phá dữ liệu chuỗi thời gian đa tầng theo quy trình **CRISP-DM**, tập trung trả lời **3 câu hỏi nghiên cứu (Research Questions)**:

1. **RQ1 — Khai phá quy luật & Hình thái Shock (EDA & Unsupervised Discovery):**  
   Các sự kiện shock trên XAUUSD M15 phân bố ra sao theo phiên giao dịch UTC (*Á, Âu, Giao thoa Âu–Mỹ, Mỹ*) và thứ trong tuần? Khi phân cụm không giám sát (`K-Means`, `Hierarchical/GMM`), các cú shock có tách thành các **hình thái đặc trưng rõ rệt** (*Flash Spike*, *Sustained Trend Shock*, *Two-Sided Chop*) hay không? Những đặc trưng nhân quả nào khác biệt có ý nghĩa thống kê lớn nhất (`Mann–Whitney U` + *Effect Size* + hiệu chỉnh đa kiểm định)?
2. **RQ2 — Lộ trình mô hình hóa tăng tiến trên dữ liệu mất cân bằng:**  
   Khi tiến triển qua 5 cấp độ (*Cấp 0: Rule Baseline* → *Cấp 1: Unsupervised Anomaly `Isolation Forest` / `LOF`* → *Cấp 2: Interpretable `Decision Tree` / `Logistic Regression`* → *Cấp 3: Nonlinear `Random Forest` / `LightGBM` + đối chứng xử lý mất cân bằng + hiệu chỉnh xác suất + tối ưu ngưỡng $F_2$* → *Cấp 4: Hậu xử lý cảnh báo cấp sự kiện*), từng bước cải tiến mang lại mức tăng thực chất bao nhiêu trên cả chỉ số **cấp nến** (`PR-AUC`, `F2`) lẫn **cấp sự kiện** (`Event Recall`, `False Alarms / Week`, `Detection Lead Time`)?
3. **RQ3 — Độ bền theo thời gian, Giải thích mô hình & Phân tích lỗi:**  
   Hiệu năng mô hình biến động ra sao dưới cơ chế `Expanding-Window Temporal CV` trước hiện tượng Concept Drift? Nhóm đặc trưng nào thực sự đóng góp tín hiệu (`Ablation Study`, bộ luật `IF–THEN` từ `Decision Tree`, `SHAP`), và mô hình thất bại trong những kịch bản nào trên `Test` (`Slice Analysis` & `Error Analysis`)?

Chi tiết đề cương đầy đủ xem tại [`project_spec.md`](project_spec.md).

---

## 2. Bộ dữ liệu đã chốt & Kết quả kiểm toán Ngày 1

- **Nguồn dữ liệu (Kaggle):** [`novandraanugrah/xauusd-gold-price-historical-data-2004present`](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004present)  
- **Giấy phép:** `CC0-1.0` | **Nguồn gốc:** MetaTrader 4 (`OHLCV`, trong đó `Volume` là **tick volume**)

### Thông số xác minh trực tiếp từ file gốc (Day-1 Audit)
| Hạng mục | Kết quả kiểm tra thực tế | Ghi chú kỹ thuật bắt buộc |
| :--- | :--- | :--- |
| **File trong archive Kaggle** | `XAU_1m_data.csv` (377.7 MB, bản cập nhật `2026-02-28`) | Archive hiện tại chỉ cung cấp khung **M1** → resample tất định **M1 → M15** (`Open=first`, `High=max`, `Low=min`, `Close=last`, `Volume=sum`, `label='left'`, `closed='left'`, không forward-fill) |
| **Định dạng & Cột** | Dấu phân cách `,` (comma); `Date,Open,High,Low,Close,Volume` | `src/data/loader.py` tự động nhận diện dấu `,` hoặc `;` |
| **Khoảng thời gian gốc** | `2004-06-11 07:18:00` → `2026-02-27 05:41:00` (**6,822,714** dòng M1) | Giá tăng từ `384.0` USD (2004) lên `5,192.8` USD (2026) → **100% đặc trưng & nhãn phải bất biến thang giá** |
| **Chất lượng bản ghi gốc** | `0` giá trị null, `0` timestamp trùng, `0` lỗi OHLC/giá âm | Sắp xếp đơn điệu tăng chặt theo thời gian |
| **Múi giờ máy chủ MT4** | **`Europe/Helsinki`** (EET/EEST = UTC+2 mùa đông / UTC+3 mùa hè) | Quy đổi sạch sang **`UTC`** (0 timestamp mơ hồ); giờ bảo trì ngày rơi vào `00:00–00:59` server time (mở cửa tuần lúc `23:00 UTC` mùa đông / `22:00 UTC` mùa hè) |
| **Khoảng gián đoạn đáng chú ý** | Đứt dữ liệu **776.2 giờ (~32 ngày)** từ `2025-09-12 23:47` → `2025-10-15 07:59` (server time) | Gắn cờ tổng quát `is_gap_boundary` cho mọi khoảng cách `>= 45 phút` (rollover, cuối tuần, ngày lễ và outage) để **loại trừ khỏi cửa sổ nhãn tương lai `[t+1, t+H]`** |

### Lát cắt nghiên cứu & Chia tập tuần tự theo thời gian (Zero Data Leakage)
Lát cắt nghiên cứu gồm **5 năm gần nhất** (`2021-01-01` đến `2026-02-27`), tương ứng **119,630 nến M15** sau resample:

| Tập dữ liệu | Khoảng thời gian (UTC) | Số nến M15 | Tỷ lệ | Mục đích sử dụng |
| :--- | :--- | ---: | ---: | :--- |
| **`Train`** | `2021-01-01` → `2023-12-31` | 70,792 | 59.2% | Fit ngưỡng nhãn $(\tau_M, \tau_E)$, chọn lọc đặc trưng, Clustering, Anomaly Detection, huấn luyện mô hình & resampling |
| **`Validation`** | `2024-01-01` → `2024-12-31` | 23,738 | 19.8% | Chọn siêu tham số, hiệu chỉnh xác suất, chọn ngưỡng quyết định $\theta^*$ theo $F_2$ và tham số hậu xử lý sự kiện |
| **`Test` (Khóa kín)** | `2025-01-01` → `2026-02-27` | 25,100 | 21.0% | Giữ kín hoàn toàn (~13 tháng giao dịch thực sau khi trừ outage 09–10/2025); mở khóa **đúng 1 lần duy nhất** ở Ngày 7 |

**Expanding-Window Temporal CV** (nằm hoàn toàn trong `Train + Val`, 4 cửa sổ kiểm chứng cân bằng mỗi cửa sổ 6 tháng):
- `fold_1_2023H1`: Train `2021-01..2022-12` → Val `2023-01..2023-06`
- `fold_2_2023H2`: Train `2021-01..2023-06` → Val `2023-07..2023-12`
- `fold_3_2024H1`: Train `2021-01..2023-12` → Val `2024-01..2024-06`
- `fold_4_2024H2`: Train `2021-01..2024-06` → Val `2024-07..2024-12`

---

## 3. Quy trình Khai phá & Kiến trúc hệ thống

```text
[Stage 1: TV1] python -m src.pipeline data          src/data/      XAU_1m_data.csv -> UTC -> M15 -> gap/phiên/split -> xauusd_clean.csv
               notebooks/01_eda_and_stats.ipynb     src/eda/       E01–E04: đuôi dày, ACF, heatmap phiên, Mann–Whitney + Cliff's δ + BH-FDR
       │
       ▼
[Stage 2: TV2] python -m src.pipeline label         src/labeling/  ATR nhân quả -> M_{t,H}, E_{t,H} -> τ fit trên Train -> y_shock + sự kiện
               python -m src.pipeline unsupervised  src/unsupervised/  E05–E08: độ nhạy nhãn, phân cụm hình thái, Cấp 1 (IForest/LOF)
       │
       ▼
[Stage 3: TV3] python -m src.pipeline features      src/features/  19 đặc trưng / 4 nhóm (registry) -> Spearman/VIF/MI (Train) -> Cấp 0 Rule
       │
       ▼
[Stage 4: TV4] python -m src.pipeline models        src/models/    LADDER Cấp 0–4 × Expanding-Window CV (fit -> tune -> evaluate, embargo)
               python -m src.pipeline final-test    src/evaluation/  E11–E19: mất cân bằng, calibration, hậu xử lý, Test 1 lần, Ablation, Slice, SHAP, lỗi
```

Chi tiết khung code: [`docs/architecture.md`](docs/architecture.md) · Định dạng dữ liệu giữa các bước: [`docs/data_contracts.md`](docs/data_contracts.md) · 19 thí nghiệm & quy tắc quyết định: [`docs/experiment_protocol.md`](docs/experiment_protocol.md).

### Nguyên tắc bắt buộc (được code cưỡng chế, không chỉ ghi chú)
- **Chống nhãn tự chứng minh (*Anti-Tautology*):** $y_t$ xác định hoàn toàn từ cửa sổ tương lai $[t+1, t+H]$ ($M_{t,H} \ge \tau_M$ **và** $E_{t,H} \ge \tau_E$); chỉ `src/labeling/forward.py` được nhìn tương lai.
- **Đặc trưng nhân quả 100%:** mỗi builder phải qua `assert_causal` (nhiễu dữ liệu sau $t$ không đổi đặc trưng tại $t$) và test bất biến thang giá.
- **Khóa tập Test:** `split_mask(df, "test")` ném lỗi khi `TEST_UNLOCKED = False`; `final-test` từ chối chạy lần hai.
- **Fit → Tune → Evaluate:** calibration, ngưỡng $\theta^*$ và cooldown chọn trên lát *tune* riêng, không bao giờ trên lát đánh giá; embargo 8 nến giữa train và đánh giá.
- **Không dùng `Accuracy`:** đánh giá đồng thời **Candle-level** (`PR-AUC`, `F2`, `Recall`, `Precision`, `Brier`) và **Event-level** (`Event Recall`, `False Alarms / Week`, `Detection Lead Time`).
- **Tái lập tuyệt đối:** seed cố định (`RANDOM_SEED = 42`), mỗi stage ghi `results/runs/<stage>.json` (git revision, tham số, phiên bản thư viện).

---

## 4. Cấu trúc Repository

```text
xauusd-shock-mining/
├── data/
│   ├── raw/                     # File gốc Kaggle (.gitignore; tải bằng scripts/download_data.py)
│   ├── interim/                 # Ngưỡng nhãn, đặc trưng đã chọn, cụm sự kiện, điểm bất thường (.gitignore)
│   └── processed/               # xauusd_clean.csv, xauusd_labeled.csv, shock_events.csv, features.csv (.gitignore)
├── docs/
│   ├── architecture.md          # Bản đồ module, luồng dữ liệu, giao thức fit/tune/evaluate, quy ước code & test
│   ├── data_contracts.md        # Cột/dtype/bất biến của từng file + registry file kết quả
│   ├── experiment_protocol.md   # 19 thí nghiệm E01–E19, quy tắc chọn, điều kiện mở khóa Test, định nghĩa metric
│   ├── task_assignment.md       # Phân công + checklist cấp hàm cho từng thành viên + lịch 10 ngày
│   ├── report_outline.md        # Dàn ý báo cáo gắn với thí nghiệm/hình + câu hỏi hỏi vặn chéo
│   └── research_log.md          # Nhật ký quyết định & kết quả theo ngày
├── notebooks/
│   ├── 01_eda_and_stats.ipynb             # [TV1] E01–E04
│   ├── 02_unsupervised_mining.ipynb       # [TV2] E05–E08
│   ├── 02b_features_and_selection.ipynb   # [TV3] E09–E10
│   └── 03_explainability_and_errors.ipynb # [TV4] E11–E19
├── results/
│   ├── metrics/                 # Bảng kết quả .csv/.json (tên cố định trong config.METRIC_FILES)
│   ├── figures/                 # Hình .pdf (báo cáo) + .png (README/slide), tên tvX_<chủ_đề>
│   └── runs/                    # Metadata mỗi lần chạy stage
├── scripts/
│   ├── download_data.py         # Tải & giải nén dữ liệu Kaggle
│   └── todo_report.py           # Liệt kê hàm còn NotImplementedError theo từng TV
├── src/
│   ├── config.py                # Nguồn tham số duy nhất (split, fold, embargo, cửa sổ, lưới siêu tham số, tên file)
│   ├── pipeline.py              # CLI: python -m src.pipeline {data|label|features|unsupervised|models|final-test|all|audit}
│   ├── utils/                   # [chung, đã cài] splits, schemas, io, leakage, plotting, synthetic
│   ├── data/                    # [TV1] loader, quality, resample, calendar, pipeline
│   ├── eda/                     # [TV1] stats (đuôi dày, ACF, Cliff's δ, BH-FDR, Mann–Whitney)
│   ├── labeling/                # [TV2] atr, forward, thresholds, events, sensitivity, pipeline
│   ├── unsupervised/            # [TV2] morphology, clustering, anomaly, pipeline
│   ├── features/                # [TV3] registry, volatility, price_action, volume, temporal, selection, rule_baseline, pipeline
│   ├── models/                  # [TV4] interpretable, nonlinear, imbalance, calibration, threshold, postprocess, ladder, train
│   └── evaluation/              # [TV4] candle, event, scoring, cv, ablation, slices, explain, error_cases, reporting, final
├── tests/                       # test_infra.py (phải luôn xanh) + test nghiệm thu test_tv1_* … test_tv4_*
├── demo/                        # (Tùy chọn Ngày 8–10) timeline cảnh báo
├── Makefile                     # Lối tắt: make test / test-tv2 / todo / data / label / features / models / audit
├── pyproject.toml               # Cấu hình pytest (markers tv1..tv4, infra) & ruff
├── project_spec.md              # Đề cương gốc
├── requirements.txt
└── README.md
```

---

## 5. Phân công nhóm (4 thành viên)

> Checklist cấp hàm, test nghiệm thu, lịch 10 ngày và quy trình Git xem tại **[`docs/task_assignment.md`](docs/task_assignment.md)**.

| Vai trò | MSSV | Họ và tên | Trụ cột phụ trách | Nhánh Git | File chính sở hữu |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **TV1** *(Lead)* | `24022399` | **Đỗ Hoàng Minh** | Tiền xử lý (`M1 → M15`, UTC, gap/outage), EDA chuyên sâu & Kiểm định thống kê (`Mann–Whitney U` + Effect Size + FDR) | `feat/tv1-data-eda-stats` | `src/data/`, `src/eda/`, `notebooks/01_eda_and_stats.ipynb` |
| **TV2** | `24022261` | **Vũ Thế Anh** | Định nghĩa & kiểm tra độ nhạy nhãn `Forward-Window Shock`, Phân cụm hình thái Shock (`K-Means` / `HC`), Mốc không giám sát Cấp 1 (`IForest`, `LOF`) | `feat/tv2-labeling-unsupervised` | `src/labeling/`, `src/unsupervised/`, `notebooks/02_unsupervised_mining.ipynb` |
| **TV3** | `24022363` | **Nguyễn Tiến Ngọc Khánh** | Kỹ thuật 4 nhóm đặc trưng nhân quả đa cửa sổ (16–20 biến bất biến thang giá), Chọn lọc đặc trưng (`Spearman/VIF/MI`) & Baseline luật Cấp 0 | `feat/tv3-features-rule-baseline` | `src/features/`, `notebooks/02b_features_and_selection.ipynb` |
| **TV4** | `24022249` | **Hoàng Tuấn Anh** | Thang mô hình Cấp 2–4 (`DT`, `LR`, `RF`, `LightGBM`), đối chứng xử lý mất cân bằng + hiệu chỉnh xác suất + hậu xử lý sự kiện, `Expanding-Window CV`, `Ablation`, `SHAP` & `Error Analysis` | `feat/tv4-models-eval-xai` | `src/models/`, `src/evaluation/`, `notebooks/03_explainability_and_errors.ipynb` |

---

## 6. Hướng dẫn cài đặt & Tái lập (Quickstart)

### Bước 1: Clone repo & cài môi trường Python (khuyến nghị Python 3.12)
```bash
git clone https://github.com/dohoangminh-vn/xauusd-shock-mining.git
cd xauusd-shock-mining

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pytest -m infra          # kiểm tra hạ tầng chung: phải PASS 100%
```

### Bước 2: Tải dữ liệu Kaggle vào `data/raw/`
- **Cách 1 (Khuyến nghị — dùng Kaggle API):** Đặt file `kaggle.json` tại `~/.kaggle/kaggle.json`, sau đó chạy:
  ```bash
  python scripts/download_data.py
  ```
- **Cách 2 (Thủ công):** Tải file từ [Kaggle Dataset](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004present) và giải nén `XAU_1m_data.csv` vào thư mục `data/raw/`.

### Bước 3: Chạy pipeline
```bash
python -m src.pipeline data           # TV1 -> data/processed/xauusd_clean.csv
python -m src.pipeline label          # TV2 -> xauusd_labeled.csv, shock_events.csv, label_thresholds.json
python -m src.pipeline features       # TV3 -> features.csv, selected_features.json
python -m src.pipeline unsupervised   # TV2 -> cluster tables, anomaly_scores.csv
python -m src.pipeline models         # TV4 -> results/metrics/cv_expanding_window_results.csv
python -m src.pipeline audit          # quét mẫu code dễ rò rỉ tương lai
# Ngày 7, sau kiểm toán chéo: đặt TEST_UNLOCKED = True trong src/config.py rồi
python -m src.pipeline final-test     # chấm Test đúng 1 lần
```
Stage nào còn hàm chưa cài sẽ dừng với thông báo `blocked by an unimplemented function: [TVx] ...`.

### Bước 4: Theo dõi tiến độ & test
```bash
pytest                                # infra PASS; hàm chưa cài hiện SKIPPED "TODO chưa cài đặt"
pytest -m tv3                         # chỉ test nghiệm thu của TV3
python scripts/todo_report.py         # danh sách hàm còn lại theo từng thành viên
STRICT_TODO=1 pytest                  # trước Ngày 7: mọi TODO phải biến mất
```

---

## 7. Bảng kết quả thực nghiệm (Sinh tự động từ `results/metrics/`)

> **Lưu ý tính trung thực khoa học:** Bảng dưới đây được ghi đè bởi `src/evaluation/reporting.update_readme_results` sau thí nghiệm E15 (Ngày 7). Không sửa tay phần nằm giữa hai dấu `RESULTS`.

<!-- RESULTS:START -->
| Cấp độ | Mô hình / Cấu hình | Expanding-Window CV `PR-AUC` (`Mean ± Std`) ↑ | Test `PR-AUC` ↑ | Test `F2` ↑ | `Event Recall` ↑ | `False Alarms / Week` ↓ | `Median Lead Time` (nến) ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cấp 0 | Statistical Rule Baseline | TBD | TBD | TBD | TBD | TBD | TBD |
| Cấp 1 | Unsupervised — Isolation Forest | TBD | TBD | TBD | TBD | TBD | TBD |
| Cấp 1 | Unsupervised — Local Outlier Factor | TBD | TBD | TBD | TBD | TBD | TBD |
| Cấp 2 | Decision Tree (Interpretable) | TBD | TBD | TBD | TBD | TBD | TBD |
| Cấp 2 | Logistic Regression | TBD | TBD | TBD | TBD | TBD | TBD |
| Cấp 3 | Random Forest + Best Imbalance + $F_2$ | TBD | TBD | TBD | TBD | TBD | TBD |
| Cấp 3 | LightGBM + Best Imbalance + Calibration + $F_2$ | TBD | TBD | TBD | TBD | TBD | TBD |
| Cấp 4 | Best Model + Event Post-Processing | TBD | TBD | TBD | TBD | TBD | TBD |
<!-- RESULTS:END -->

---

## 8. Quy ước làm việc Git trong nhóm
1. **Không commit trực tiếp file dữ liệu lớn** (`data/raw/*`, `data/processed/*`) — đã cấu hình sẵn trong `.gitignore`.
2. **Mỗi thành viên làm việc trên nhánh riêng** (`feat/tv1-...` → `feat/tv4-...`), mở Pull Request vào `main`; điều kiện merge: `pytest` không FAIL và `python -m src.pipeline audit` sạch.
3. **Mọi quyết định thay đổi tham số / công thức nhãn / ngưỡng** phải ghi lại ngày giờ và lý do trong [`docs/research_log.md`](docs/research_log.md).
4. **Họp kiểm tra chéo chống lạm dụng AI:** Mỗi thành viên phải tự giải thích rõ đầu vào, công thức toán học và ý nghĩa kết quả phần mình phụ trách trước nhóm trước khi đưa vào báo cáo.
