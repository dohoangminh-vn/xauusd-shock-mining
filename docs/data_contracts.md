# Hợp đồng dữ liệu giữa các bước (Data Contracts)

> Phiên bản thực thi được của tài liệu này nằm ở [`src/utils/schemas.py`](../src/utils/schemas.py). Nếu hai nơi lệch nhau, **code là chuẩn** — sửa cả hai trong cùng một PR.
> Luôn đọc file processed bằng `src.utils.io.load_clean / load_labeled / load_features` (CSV làm mất dtype múi giờ và bool).

Nguồn đầu vào raw duy nhất: `data/raw/XAU_1m_data.csv` từ dataset Kaggle đã chốt. Pipeline không đọc file M15 hoặc nguồn giá thay thế; nó resample M1 sang M15. Dữ liệu giả lập chỉ dùng cho kiểm thử/phát triển.

---

## 1. `data/processed/xauusd_clean.csv` — TV1 bàn giao

| Cột | Kiểu | Null? | Ý nghĩa / Bất biến |
| :--- | :--- | :---: | :--- |
| `timestamp_utc` | datetime UTC | ✗ | Thời điểm **mở** nến M15 (label trái). Tăng chặt, không trùng. |
| `open, high, low, close` | float | ✗ | > 0; `high ≥ max(open, close)`; `low ≤ min(open, close)`. |
| `volume` | float | ✗ | Tick volume (tổng số tick M1 trong 15 phút), ≥ 0. |
| `prev_gap_min` | float | ✓ | Số phút tới nến trước; `NaN` ở dòng 0. |
| `is_gap_boundary` | bool | ✗ | `= prev_gap_min.isna() \| prev_gap_min ≥ 45` (rollover, cuối tuần, lễ, outage). |
| `is_weekend_open` | bool | ✗ | `prev_gap_min ≥ 1440`; luôn kéo theo `is_gap_boundary`. |
| `session` | str | ✗ | `Asian` [0,7) · `London` [7,12) · `London_NY_Overlap` [12,16) · `New_York` [16,21) · `Rollover_OffHours` [21,24) (giờ UTC). |
| `split` | str | ✗ | `train` → `val` → `test`, theo đúng thứ tự thời gian. |

## 2. `data/processed/xauusd_labeled.csv` — TV2 bàn giao

Toàn bộ cột của mục 1, cộng:

| Cột | Kiểu | Null? | Ý nghĩa / Bất biến |
| :--- | :--- | :---: | :--- |
| `atr_causal` | float | ✓ | $\text{ATR}_{14}(t)$ chỉ từ nến ≤ t (NaN trong warm-up). |
| `fwd_magnitude` | float | ✓ | $M_{t,H}$ — **biến mục tiêu, cấm dùng làm đặc trưng**. |
| `fwd_efficiency` | float | ✓ | $E_{t,H} \in [0,1]$ — **cấm dùng làm đặc trưng**. |
| `label_valid` | bool | ✗ | ATR hợp lệ, đủ H nến tương lai và cửa sổ $[t+1,t+H]$ không cắt `is_gap_boundary`. |
| `y_shock` | float | ✓ | `1.0 / 0.0` khi `label_valid`; `NaN` khi không. |
| `shock_event_id` | int | ✗ | `-1` nếu `y_shock ≠ 1`; mỗi chuỗi `1` liên tiếp (không cắt gap) là một sự kiện `0,1,2,…`. |

Kèm theo:
- `data/processed/shock_events.csv` — 1 dòng/sự kiện: `shock_event_id, start_idx, end_idx, start_ts, end_ts, n_bars, split, session_at_start, direction, peak_idx, peak_move_atr` (`*_idx` = vị trí dòng trong file labeled).
- `data/interim/label_thresholds.json` — `ShockThresholds` đã fit trên Train (`tau_m`, `tau_e`, `horizon`, …).

## 3. `data/processed/features.csv` — TV3 bàn giao

| Nhóm cột | Nội dung |
| :--- | :--- |
| Định danh / mục tiêu | `timestamp_utc, session, split, is_gap_boundary, label_valid, y_shock, shock_event_id` |
| Cờ | `is_warmup` — 64 dòng đầu, không dùng để fit |
| 19 đặc trưng | Đúng thứ tự trong `FEATURE_REGISTRY` ([`src/features/registry.py`](../src/features/registry.py)) |

Bất biến: số thực, không `±inf`, ≤ 5% NaN trên các dòng `label_valid`. Danh sách đặc trưng được chọn (fit trên Train) lưu ở `data/interim/selected_features.json`.

### Danh sách đặc trưng dự kiến (TV3 có quyền sửa trong registry)

| Nhóm (Ablation) | Đặc trưng |
| :--- | :--- |
| `volatility_multiscale` | `range_atr`, `atr_ratio_short_long`, `ret_std_8`, `ret_std_32`, `bb_width`, `parkinson_vol` |
| `price_action_momentum` | `abs_ret_z`, `body_ratio`, `wick_asymmetry`, `same_sign_run`, `past_efficiency` |
| `tick_volume_dynamics` | `volume_ratio`, `volume_tod_ratio`, `volume_z`, `volume_range_divergence` |
| `temporal_session_context` | `hour_sin`, `hour_cos`, `day_of_week`, `is_overlap_session` |

## 4. File trung gian `data/interim/`

| File | Người ghi | Nội dung |
| :--- | :--- | :--- |
| `label_thresholds.json` | TV2 | Ngưỡng nhãn đã fit trên Train |
| `selected_features.json` | TV3 | `{"selected": [...], "fitted_on": "train"}` |
| `event_clusters.csv` | TV2 | Vector hình thái + `cluster` cho mọi sự kiện (fit trên sự kiện Train) |
| `anomaly_scores.csv` | TV2 | `timestamp_utc, split, isolation_forest, lof` (fit trên Train) |
| `model_scores.csv` | TV4 | Điểm rủi ro theo mô hình (dùng cho slice / error analysis) |

## 5. Bảng kết quả `results/metrics/` (tên lấy từ `config.METRIC_FILES`)

| Key | File | Người ghi | Thí nghiệm |
| :--- | :--- | :--- | :--- |
| `eda_distribution` | `eda_distribution_summary.csv` | TV1 | E01 |
| `eda_acf` | `eda_acf.csv` | TV1 | E02 |
| `eda_session_rates`, `eda_yearly_rates` | `eda_session_shock_rates.csv`, `eda_yearly_shock_rates.csv` | TV1 | E03 |
| `eda_mann_whitney` | `eda_mann_whitney_stats.csv` | TV1 | E04 |
| `label_sensitivity` | `labeling_sensitivity.csv` | TV2 | E05 |
| `cluster_selection` | `cluster_model_selection.csv` | TV2 | E06 |
| `cluster_profiles` | `shock_morphology_clusters.csv` | TV2 | E07 |
| `anomaly_baselines` | `anomaly_baselines.csv` | TV2 | E08 |
| `feature_selection` | `feature_selection_mi_vif.csv` | TV3 | E09 |
| `rule_baseline` | `rule_baseline.csv` | TV3 | E10 |
| `cv_results` | `cv_expanding_window_results.csv` | TV4 | E11 |
| `imbalance_benchmark` | `imbalance_benchmark.csv` | TV4 | E12 |
| `calibration` | `calibration_comparison.csv` | TV4 | E13 |
| `postprocess` | `event_postprocessing.csv` | TV4 | E14 |
| `test_final_ladder` | `test_final_ladder.csv` | TV4 | E15 |
| `ablation` | `ablation_feature_groups.csv` | TV4 | E16 |
| `slices` | `slice_analysis.csv` | TV4 | E17 |
| `shap_global` | `shap_global_importance.csv` | TV4 | E18 |
| `error_cases` | `error_cases.csv` | TV4 | E19 |

Cột metric chuẩn (do `src/evaluation/scoring.evaluate_output` sinh): `candle_pr_auc, candle_roc_auc, candle_brier, candle_precision, candle_recall, candle_f_beta, candle_tp/fp/tn/fn, event_n_events, event_event_recall, event_false_alarms_per_week, event_median_lead_bars, …, threshold`.
