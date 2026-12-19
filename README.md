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
| **Định dạng & Cột** | Dấu phân cách `,` (comma); `Date,Open,High,Low,Close,Volume` | `src/data_prep.py` tự động nhận diện dấu `,` hoặc `;` |
| **Khoảng thời gian gốc** | `2004-06-11 07:18:00` → `2026-02-27 05:41:00` (**6,822,714** dòng M1) | Giá tăng từ `384.0` USD (2004) lên `5,192.8` USD (2026) → **100% đặc trưng & nhãn phải bất biến thang giá** |
| **Chất lượng bản ghi gốc** | `0` giá trị null, `0` timestamp trùng, `0` lỗi OHLC/giá âm | Sắp xếp đơn điệu tăng chặt theo thời gian |
| **Múi giờ máy chủ MT4** | **`Europe/Helsinki`** (EET/EEST = UTC+2 mùa đông / UTC+3 mùa hè) | Quy đổi sạch sang **`UTC`** (0 timestamp mơ hồ); giờ bảo trì ngày rơi vào `00:00–00:59` server time (mở cửa tuần lúc `23:00 UTC` mùa đông / `22:00 UTC` mùa hè) |
| **Khoảng gián đoạn đáng chú ý** | Đứt dữ liệu **776.2 giờ (~32 ngày)** từ `2025-09-12 23:47` → `2025-10-15 07:59` (server time) | Gắn cờ tổng quát `is_gap_boundary` cho mọi khoảng cách `>= 45 phút` (rollover, cuối tuần, ngày lễ và outage) để **loại trừ khỏi cửa sổ nhãn tương lai `[t+1, t+H]`** |

### Lát cắt nghiên cứu & Chia tập tuần tự theo thời gian (Zero Data Leakage)
Lát cắt nghiên cứu gồm **5 năm gần nhất** (`2021-01-03 23:00 UTC` đến `2026-02-27 03:15 UTC`), tương ứng **`119,629` nến M15 hoàn chỉnh** (`11.14 MB` tại `data/processed/xauusd_clean.csv`, đã loại 1 nến cuối chưa đủ 15 phút):

| Tập dữ liệu | Khoảng thời gian (UTC) | Số nến M15 | Tỷ lệ | Mục đích sử dụng |
| :--- | :--- | ---: | ---: | :--- |
| **`Train`** | `2021-01-03` → `2023-12-31` | 70,792 | 59.18% | Fit ngưỡng nhãn $(\tau_M, \tau_E)$, EDA & kiểm định thống kê, chọn lọc đặc trưng, Clustering, Anomaly Detection, huấn luyện mô hình & resampling |
| **`Validation`** | `2024-01-01` → `2024-12-31` | 23,738 | 19.84% | Chọn siêu tham số, hiệu chỉnh xác suất, chọn ngưỡng quyết định $\theta^*$ theo $F_2$ và tham số hậu xử lý sự kiện |
| **`Test` (Khóa kín)** | `2025-01-01` → `2026-02-27` | 25,099 | 20.98% | Giữ kín hoàn toàn (~13 tháng giao dịch thực sau khi trừ outage 09–10/2025); mở khóa **đúng 1 lần duy nhất** ở Ngày 7 |

**Expanding-Window Temporal CV** (nằm hoàn toàn trong `Train + Val`, 4 cửa sổ kiểm chứng cân bằng mỗi cửa sổ 6 tháng):
- `fold_1_2023H1`: Train `2021-01..2022-12` → Val `2023-01..2023-06`
- `fold_2_2023H2`: Train `2021-01..2023-06` → Val `2023-07..2023-12`
- `fold_3_2024H1`: Train `2021-01..2023-12` → Val `2024-01..2024-06`
- `fold_4_2024H2`: Train `2021-01..2024-06` → Val `2024-07..2024-12`

---

## 3. Quy trình Khai phá & Kiến trúc hệ thống

```text
[Stage 1: TV1] data_prep.py       -> XAU_1m_data.csv -> UTC -> Resample M15 -> Gaps & Sessions -> xauusd_clean.csv
                                     + 01_eda_and_stats.ipynb (Fat-tails, ACF, Session Heatmap, Mann-Whitney U + FDR)
       │
       ▼
[Stage 2: TV2] labeling.py        -> Anti-tautology Forward-Window Sustained Shock [t+1, t+H] -> xauusd_labeled.csv
               unsupervised.py    -> Shock Morphology Clustering (K-Means / HC) & Level 1 Anomaly (IForest, LOF)
       │
       ▼
[Stage 3: TV3] features.py        -> 4 nhóm đặc trưng nhân quả (16–20 biến), Feature Selection (Train) & Level 0 Rule
                                     -> features.csv
       │
       ▼
[Stage 4: TV4] models.py          -> Lộ trình Cấp 0 -> Cấp 4 (Rule, Unsupervised, DT/LR, RF/LightGBM + Imbalance
               evaluate.py           + Calibration/F2 Threshold + Event Post-Processing)
                                     + Expanding-Window CV, Ablation, Slice, SHAP & Error Analysis -> results/
```

### Nguyên tắc bắt buộc
- **Chống nhãn tự chứng minh (*Anti-Tautology*):** Nhãn $y_t \in \{0, 1\}$ tại thời điểm đóng nến $t$ được xác định hoàn toàn từ cửa sổ tương lai $[t+1, t+H]$ (cường độ dịch chuyển chuẩn hóa $M_{t, H} \ge \tau_M$ **và** hiệu quả định hướng $E_{t, H} \ge \tau_E$).
- **Đặc trưng nhân quả 100%:** Mọi đặc trưng tại nến $t$ chỉ sử dụng thông tin $\le t$.
- **Không dùng `Accuracy` làm chỉ số chính:** Đánh giá đồng thời 2 cấp độ — **Candle-level** (`PR-AUC`, `F2`, `Recall`, `Precision`, `Brier Score`) và **Event-level** (`Event Recall`, `False Alarms / Week`, `Detection Lead Time`).
- **Tái lập tuyệt đối:** Seed cố định (`RANDOM_SEED = 42` trong `src/config.py`), mọi bảng và biểu đồ sinh tự động từ `results/metrics/`.

---

## 4. Cấu trúc Repository

```text
xauusd-shock-mining/
├── data/
│   ├── raw/                             # File gốc Kaggle (bị .gitignore; tải bằng scripts/download_data.py)
│   └── processed/                       # xauusd_clean.csv, xauusd_labeled.csv, features.csv (.gitignore)
├── docs/
│   ├── research_log.md                  # Nhật ký nghiên cứu, quyết định công thức & log kiểm toán mỗi ngày
│   └── task_assignment.md               # Bảng phân công chi tiết 4 thành viên, hợp đồng dữ liệu & lịch 10 ngày
├── notebooks/
│   ├── 01_eda_and_stats.ipynb           # [TV1] EDA, đuôi dày, ACF, heatmap theo phiên & kiểm định thống kê
│   ├── 02_unsupervised_mining.ipynb     # [TV2] Độ nhạy nhãn, phân cụm hình thái shock & Isolation Forest / LOF
│   └── 03_explainability_and_errors.ipynb # [TV4] Tổng hợp Cấp 0–4, Ablation, Slice, SHAP & Error Analysis
├── results/
│   ├── metrics/                         # Bảng kết quả thô (.csv / .json) sinh tự động từ mã nguồn
│   └── figures/                         # Biểu đồ vector (.pdf) & xem trước (.png) dùng trực tiếp cho báo cáo
├── scripts/
│   └── download_data.py                 # Tải & giải nén tự động bộ dữ liệu Kaggle vào data/raw/
├── src/
│   ├── config.py                        # Seed, đường dẫn, mốc chia thời gian, CV folds & tham số dùng chung
│   ├── data_prep.py                     # [TV1 - XONG] Tiền xử lý M1 -> M15, chuẩn hóa UTC, gắn cờ gap & phiên
│   ├── eda_stats.py                     # [TV1 - XONG] Thống kê đuôi dày, ACF, Kruskal-Wallis, Mann-Whitney U & hình vector
│   ├── labeling.py                      # [TV2] Gắn nhãn Forward-Window Shock & gom cụm sự kiện
│   ├── unsupervised.py                  # [TV2] Phân cụm hình thái shock & Level 1 Anomaly Detection
│   ├── features.py                      # [TV3] 4 nhóm đặc trưng nhân quả, chọn lọc đặc trưng & Level 0 Rule
│   ├── models.py                        # [TV4] Mô hình Cấp 2–4, xử lý mất cân bằng, hiệu chỉnh & hậu xử lý
│   └── evaluate.py                      # [TV4] Đánh giá 2 cấp độ, Expanding-Window CV, Ablation & xuất hình
├── tests/                               # Unit tests kiểm chứng tiền xử lý & chống rò rỉ dữ liệu (`pytest`)
├── demo/                                # (Tùy chọn Ngày 8–10) Giao diện mini xem lại timeline cảnh báo
├── project_spec.md                      # Đề cương gốc chi tiết của dự án
├── requirements.txt                     # Danh sách thư viện Python chuẩn
└── README.md                            # Tài liệu tổng quan & hướng dẫn tái lập
```

---

## 5. Phân công nhóm (4 thành viên)

> Chi tiết nhiệm vụ từng ngày, hợp đồng đầu vào/đầu ra, quy trình Git branch và tiêu chí nghiệm thu xem tại **[`docs/task_assignment.md`](docs/task_assignment.md)**.

| Vai trò | MSSV | Họ và tên | Trụ cột phụ trách | Nhánh Git | File chính sở hữu |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **TV1** *(Lead)* | `24022399` | **Đỗ Hoàng Minh** | Tiền xử lý (`M1 → M15`, UTC, gap/outage), EDA chuyên sâu & Kiểm định thống kê (`Mann–Whitney U` + Effect Size + FDR) | `feat/tv1-data-eda-stats` | `src/config.py`, `src/data_prep.py`, `notebooks/01_eda_and_stats.ipynb` |
| **TV2** | `24022261` | **Vũ Thế Anh** | Định nghĩa & kiểm tra độ nhạy nhãn `Forward-Window Shock`, Phân cụm hình thái Shock (`K-Means` / `HC`), Mốc không giám sát Cấp 1 (`IForest`, `LOF`) | `feat/tv2-labeling-unsupervised` | `src/labeling.py`, `src/unsupervised.py`, `notebooks/02_unsupervised_mining.ipynb` |
| **TV3** | `24022363` | **Nguyễn Tiến Ngọc Khánh** | Kỹ thuật 4 nhóm đặc trưng nhân quả đa cửa sổ (16–20 biến bất biến thang giá), Chọn lọc đặc trưng (`Spearman/VIF/MI`) & Baseline luật Cấp 0 | `feat/tv3-features-rule-baseline` | `src/features.py` |
| **TV4** | `24022249` | **Hoàng Tuấn Anh** | Thang mô hình Cấp 2–4 (`DT`, `LR`, `RF`, `LightGBM`), đối chứng xử lý mất cân bằng + hiệu chỉnh xác suất + hậu xử lý sự kiện, `Expanding-Window CV`, `Ablation`, `SHAP` & `Error Analysis` | `feat/tv4-models-eval-xai` | `src/models.py`, `src/evaluate.py`, `notebooks/03_explainability_and_errors.ipynb`, `results/` |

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
```

### Bước 2: Tải dữ liệu Kaggle vào `data/raw/`
- **Cách 1 (Khuyến nghị — dùng Kaggle API):** Đặt file `kaggle.json` tại `~/.kaggle/kaggle.json`, sau đó chạy:
  ```bash
  python scripts/download_data.py
  ```
- **Cách 2 (Thủ công):** Tải file từ [Kaggle Dataset](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004present) và giải nén `XAU_1m_data.csv` vào thư mục `data/raw/`.

### Bước 3: Chạy tuần tự pipeline
```bash
python -m src.data_prep     # [TV1 - Sẵn sàng] -> data/processed/xauusd_clean.csv (119,629 nến, 11.14 MB)
python -m src.eda_stats     # [TV1 - Sẵn sàng] -> results/metrics/eda_* & results/figures/eda_*.pdf
pytest tests/ -v            # Chạy unit tests kiểm chứng toàn vẹn dữ liệu & 0 rò rỉ tương lai

# Tiếp theo cho TV2 -> TV3 -> TV4:
python -m src.labeling      # TV2 -> data/processed/xauusd_labeled.csv
python -m src.features      # TV3 -> data/processed/features.csv
# TV2 & TV4 chạy notebooks/02_unsupervised_mining.ipynb và notebooks/03_explainability_and_errors.ipynb
```

---

## 7. Bảng kết quả thực nghiệm (Sẽ cập nhật tự động từ `results/metrics/`)

> **Lưu ý tính trung thực khoa học:** Toàn bộ chỉ số dưới đây đang để trống (`TBD`) và sẽ chỉ được điền tự động từ file kết quả chạy thực tế trong `results/metrics/` sau khi hoàn tất thực nghiệm và rà soát chống rò rỉ dữ liệu ở Ngày 7.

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

---

## 8. Quy ước làm việc Git trong nhóm
1. **Không commit trực tiếp file dữ liệu lớn** (`data/raw/*`, `data/processed/*`) — đã cấu hình sẵn trong `.gitignore`.
2. **Mỗi thành viên làm việc trên nhánh riêng** (`feat/tv1-...` → `feat/tv4-...`), mở Pull Request vào `main` kèm mô tả rõ kiểm tra đã chạy.
3. **Mọi quyết định thay đổi tham số / công thức nhãn / ngưỡng** phải ghi lại ngày giờ và lý do trong [`docs/research_log.md`](docs/research_log.md).
4. **Họp kiểm tra chéo chống lạm dụng AI:** Mỗi thành viên phải tự giải thích rõ đầu vào, công thức toán học và ý nghĩa kết quả phần mình phụ trách trước nhóm trước khi đưa vào báo cáo.
