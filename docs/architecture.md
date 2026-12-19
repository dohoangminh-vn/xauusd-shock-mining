# Kiến trúc mã nguồn & Quy ước làm việc

> Tài liệu này mô tả **khung code** (ai viết gì, ở đâu, nối với nhau thế nào). Nội dung nghiên cứu xem [`project_spec.md`](../project_spec.md); thiết kế thí nghiệm xem [`experiment_protocol.md`](experiment_protocol.md); định dạng dữ liệu giữa các bước xem [`data_contracts.md`](data_contracts.md).

---

## 1. Nguyên tắc thiết kế khung

| Nguyên tắc | Cách khung đảm bảo |
| :--- | :--- |
| **Một nguồn tham số duy nhất** | Mọi cửa sổ, ngưỡng, mốc ngày, tên file nằm trong [`src/config.py`](../src/config.py). Không hard-code trong module/notebook. |
| **Hợp đồng dữ liệu thực thi được** | Mỗi stage gọi `validate_clean / validate_labeled / validate_features` ([`src/utils/schemas.py`](../src/utils/schemas.py)) trước khi ghi và sau khi đọc. Sai là báo **toàn bộ** lỗi một lần. |
| **Chống rò rỉ bằng cấu trúc, không bằng trí nhớ** | Chỉ lấy mask Train/Val/Test/fold qua [`src/utils/splits.py`](../src/utils/splits.py) (có embargo + lát *tune* riêng); `split_mask(df, "test")` **ném lỗi** khi `TEST_UNLOCKED = False`; vòng CV ([`src/evaluation/cv.py`](../src/evaluation/cv.py)) tự kiểm tra `fit < tune < evaluate`. |
| **Stub có đặc tả + test nghiệm thu** | Mỗi hàm chuyên môn ghi rõ input/output/công thức/ví dụ tính tay và tên test nghiệm thu. Hàm chưa viết → test hiện **SKIPPED "TODO chưa cài đặt"**; viết xong → test tự chuyển thành PASS/FAIL. |
| **Ai viết, người đó giải thích được** | Phần chuyên môn (công thức, mô hình, metric) để trống cho đúng chủ sở hữu. Chỉ hạ tầng dùng chung (đọc/ghi, chia tập, kiểm tra hợp đồng, vòng CV, CLI) được cài sẵn. |

---

## 2. Bản đồ module

```text
src/
├── config.py                  [chung]  Seed, đường dẫn, split/fold, toàn bộ tham số, registry tên file kết quả
├── pipeline.py                [chung]  CLI: python -m src.pipeline {data|label|features|unsupervised|models|final-test|all|audit}
├── utils/                     [chung — ĐÃ CÀI ĐẶT]
│   ├── splits.py                       assign_split, split_mask (khóa Test), fold_protocol, holdout_protocol, embargo
│   ├── schemas.py                      Hợp đồng cột/dtype/bất biến cho 3 file processed
│   ├── io.py                           load_clean/labeled/features (khôi phục dtype), save_metrics, write_run_metadata
│   ├── leakage.py                      assert_causal (test nhân quả bằng nhiễu tương lai), scan_source_for_future_access
│   ├── plotting.py                     Style biểu đồ báo cáo, save_figure (.pdf + .png)
│   └── synthetic.py                    Dữ liệu giả lập M1 / M15 clean / labeled (ground-truth) để code trước khi có dữ liệu thật
├── data/                      [TV1]    loader → quality → resample → calendar → pipeline (đã nối)
├── eda/stats.py               [TV1]    log-return, đuôi dày, ACF, heatmap, Cliff's delta, BH-FDR, Mann–Whitney
├── labeling/                  [TV2]    atr → forward (DUY NHẤT được nhìn tương lai) → thresholds → events → sensitivity → pipeline
├── unsupervised/              [TV2]    morphology → clustering → anomaly (Cấp 1) → pipeline
├── features/                  [TV3]    registry (danh sách 19 đặc trưng) → volatility / price_action / volume / temporal
│                                        → selection → rule_baseline (Cấp 0) → pipeline
├── models/                    [TV4]    interpretable / nonlinear / imbalance / calibration / threshold / postprocess
│                                        → ladder (LADDER Cấp 0–4 + fit_predict) → train (CV, đã nối)
└── evaluation/                [TV4]    candle / event metrics → scoring (đã nối) → cv (đã cài) → ablation / slices
                                         / explain / error_cases → reporting → final (Test 1 lần, đã nối)
```

Chú thích: **[chung]** = đã cài đặt, mọi người dùng; **[TVx]** = stub do TVx viết. Các file `pipeline.py` / `train.py` / `final.py` / `scoring.py` / `cv.py` đã nối sẵn — chỉ cần các hàm bên trong được cài.

---

## 3. Luồng dữ liệu & lệnh chạy

```text
data/raw/XAU_1m_data.csv
   │  python -m src.pipeline data            (TV1)
   ▼
data/processed/xauusd_clean.csv  ───────────────────────────────┐
   │  python -m src.pipeline label           (TV2)                │
   ▼                                                              │
data/processed/xauusd_labeled.csv + shock_events.csv              │
data/interim/label_thresholds.json                                │
   │  python -m src.pipeline features        (TV3)                │
   ▼                                                              │
data/processed/features.csv + data/interim/selected_features.json │
   │  python -m src.pipeline unsupervised    (TV2)                │
   ▼                                                              │
data/interim/event_clusters.csv, anomaly_scores.csv               │
   │  python -m src.pipeline models          (TV4)                │
   ▼                                                              │
results/metrics/cv_expanding_window_results.csv                   │
   │  (Ngày 7, sau kiểm toán) TEST_UNLOCKED = True                │
   │  python -m src.pipeline final-test      (TV4)                │
   ▼                                                              │
results/metrics/test_final_ladder.csv  ──► notebooks ──► results/figures/*.pdf ──► báo cáo / README
```

Nguồn dữ liệu raw duy nhất được pipeline chấp nhận là `data/raw/XAU_1m_data.csv`. Stage `data` luôn resample M1 này thành M15; các hàm `make_synthetic_*` chỉ dành cho kiểm thử/phát triển và không được dùng để tạo kết quả nghiên cứu.

Mỗi stage ghi `results/runs/<stage>.json` (git revision, seed, phiên bản thư viện, số dòng, ngưỡng đã fit) để truy vết số liệu trong báo cáo.

---

## 4. Giao thức Fit → Tune → Evaluate

Mọi mô hình (kể cả Rule baseline và Anomaly) chạy qua đúng một trong 3 giao thức, lấy từ `src/utils/splits.py`:

| Giao thức | `fit` (học mô hình, scaler, selector, resampler) | `tune` (calibration, θ*, cooldown, chọn siêu tham số) | `evaluate` (chỉ báo cáo) |
| :--- | :--- | :--- | :--- |
| `fold_protocol(df, fold)` × 4 | 80% đầu cửa sổ train của fold (trừ embargo 8 nến) | 20% cuối cửa sổ train của fold | Cửa sổ val 6 tháng của fold |
| `holdout_protocol(df, "val")` | 80% đầu `Train` | 20% cuối `Train` | `Val` (2024) |
| `holdout_protocol(df, "test")` | Toàn bộ `Train` | Toàn bộ `Val` | `Test` — **1 lần duy nhất** |

- **Embargo** (`EMBARGO_BARS = 8 ≥ H_max`): bỏ các nến train cuối cùng vì nhãn của chúng nhìn vào $[t+1, t+H]$ — tức vào cửa sổ đánh giá.
- Ở giao thức Test, mô hình **không fit lại** trên Train+Val để calibration và θ* vẫn là ngoài mẫu.

---

## 5. Quy ước code

1. **Stub:** `raise NotImplementedError("[TVx] <tên hàm>: <việc cần làm>")`. Giữ nguyên tiền tố `[TVx]` — script `python scripts/todo_report.py` dựa vào đó để thống kê tiến độ.
2. **Không đổi chữ ký hàm** đã có test nghiệm thu mà không báo nhóm; nếu cần đổi, sửa test cùng PR và ghi `research_log.md`.
3. **Đặc trưng** phải: nhân quả (`assert_causal` pass), bất biến thang giá (×10 giá không đổi), không sinh `inf`.
4. **Chỉ `src/labeling/forward.py` được dùng `shift(-k)`**. `python -m src.pipeline audit` quét toàn bộ `src/` để bắt `shift(-k)`, `center=True`, `bfill`, chia ngẫu nhiên.
5. **Kết quả** chỉ ghi qua `save_metrics(df, METRIC_FILES[key])` và `save_figure(fig, "tvX_<chủ_đề>")`. Không chép số tay vào báo cáo.
6. **Thư viện nặng** (`lightgbm`, `imblearn`, `shap`, `statsmodels`) import **bên trong hàm** để phần còn lại vẫn chạy khi máy chưa cài.

---

## 6. Test

```bash
pytest                      # toàn bộ: infra phải PASS, phần chưa cài hiện SKIPPED "TODO chưa cài đặt"
pytest -m tv2               # chỉ test nghiệm thu của TV2
pytest -m infra             # hạ tầng chung
STRICT_TODO=1 pytest        # biến mọi TODO thành FAIL — chạy trước Sync 4 (Ngày 7)
python scripts/todo_report.py --owner TV3   # danh sách hàm còn lại của TV3
```

| File test | Chủ sở hữu | Nội dung chính |
| :--- | :--- | :--- |
| `tests/test_infra.py` | chung | Config nhất quán, chia tập, khóa Test, hợp đồng dữ liệu, round-trip CSV, `assert_causal`, quét rò rỉ, registry, vòng CV |
| `tests/test_tv1_data.py` | TV1 | Đọc CSV, kiểm toán, OHLC sanity, DST Helsinki→UTC, resample không ffill, gap/phiên, end-to-end |
| `tests/test_tv1_eda.py` | TV1 | Log-return theo đoạn, kurtosis, Cliff's delta, BH-FDR (ví dụ tính tay), Mann–Whitney |
| `tests/test_tv2_labeling.py` | TV2 | TR bỏ qua gap, ATR nhân quả, ví dụ tính tay $M_{t,H}$ / $E_{t,H}$, loại cửa sổ cắt gap, ngưỡng chỉ fit Train, gom sự kiện, ngưỡng không đổi khi sửa Test |
| `tests/test_tv2_unsupervised.py` | TV2 | Hình thái mỗi sự kiện, quét K (3 cụm → K=3), điểm bất thường xếp outlier cao nhất |
| `tests/test_tv3_features.py` | TV3 | Cột khớp registry, nhân quả, bất biến thang giá, không inf, profile volume chỉ dùng Train, chọn lọc bỏ cột trùng, rule baseline tìm đúng ngưỡng |
| `tests/test_tv4_models.py` | TV4 | 4 họ mô hình × 4 chiến lược mất cân bằng, θ* theo F2 (ví dụ tính tay), calibration, cooldown, dual-threshold, luật cây |
| `tests/test_tv4_evaluation.py` | TV4 | Metric cấp nến, metric cấp sự kiện (ví dụ tính tay), ablation, onset slice |
