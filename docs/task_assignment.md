# Kế hoạch Phân công 4 Thành viên & Checklist cấp hàm (10 Ngày)

> **Dự án:** Khai phá dữ liệu, phân loại hình thái và phát hiện sớm biến động sốc (*Price Shock*) trên XAUUSD M15  
> **Repository:** https://github.com/dohoangminh-vn/xauusd-shock-mining  
> **Đọc kèm:** [`architecture.md`](architecture.md) (khung code) · [`data_contracts.md`](data_contracts.md) (định dạng dữ liệu) · [`experiment_protocol.md`](experiment_protocol.md) (thí nghiệm E01–E19)

---

## 1. Nhân sự & Trụ cột phụ trách

| Mã | MSSV | Họ và tên | Vai trò & Trụ cột | Nhánh Git | Package / Notebook sở hữu |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **TV1** | `24022399` | **Đỗ Hoàng Minh** | **Trưởng nhóm / Repo Lead** — Tiền xử lý (`M1 → M15`, UTC, gap/outage), EDA & Kiểm định thống kê | `feat/tv1-data-eda-stats` | `src/data/`, `src/eda/`, `notebooks/01_eda_and_stats.ipynb` |
| **TV2** | `24022261` | **Vũ Thế Anh** | **Gắn nhãn & Khai phá không giám sát** — Nhãn Forward-Window, sự kiện, phân cụm hình thái, Cấp 1 (`IForest`/`LOF`) | `feat/tv2-labeling-unsupervised` | `src/labeling/`, `src/unsupervised/`, `notebooks/02_unsupervised_mining.ipynb` |
| **TV3** | `24022363` | **Nguyễn Tiến Ngọc Khánh** | **Đặc trưng, Chọn lọc & Baseline luật** — 19 đặc trưng / 4 nhóm, Spearman/VIF/MI, Cấp 0 | `feat/tv3-features-rule-baseline` | `src/features/`, `notebooks/02b_features_and_selection.ipynb` |
| **TV4** | `24022249` | **Hoàng Tuấn Anh** | **Mô hình, Đánh giá 2 cấp & Giải thích** — Cấp 2–4, mất cân bằng, calibration, hậu xử lý, CV, Ablation, SHAP, Error Analysis | `feat/tv4-models-eval-xai` | `src/models/`, `src/evaluation/`, `notebooks/03_explainability_and_errors.ipynb` |

**Đã có sẵn cho cả nhóm** (không cần viết): `src/config.py`, `src/utils/*` (chia tập + khóa Test, hợp đồng dữ liệu, đọc/ghi, kiểm tra nhân quả, dữ liệu giả lập, style biểu đồ), các file nối pipeline, vòng CV, CLI `python -m src.pipeline`, bộ test nghiệm thu.

---

## 2. Làm việc song song không chờ nhau

```text
                 src/utils/synthetic.py  (dữ liệu giả lập đúng hợp đồng — dùng ngay từ Ngày 1)
                          │
   ┌──────────────────────┼───────────────────────┬────────────────────────┐
   ▼                      ▼                       ▼                        ▼
 TV1: test trên       TV2: test trên          TV3: test trên           TV4: test trên
 make_synthetic_m1    make_synthetic_clean    make_synthetic_labeled   make_synthetic_labeled
   │                      │                       │                        │
   ▼ (Ngày 2)             ▼ (Ngày 2)              ▼ (Ngày 4)               ▼ (Ngày 5–7)
 xauusd_clean.csv ──► xauusd_labeled.csv ──► features.csv ─────────► CV / Test / Ablation
```

`make_synthetic_labeled()` có nhãn **ground-truth** (cú sốc được "cấy" sẵn), nên TV3 và TV4 viết + kiểm thử toàn bộ code mà không cần chờ TV1/TV2 xong.

---

## 3. Checklist cấp hàm (đánh dấu khi test nghiệm thu PASS)

Kiểm tra tiến độ: `python scripts/todo_report.py --owner TVx` · Chạy test của mình: `pytest -m tvx`

### TV1 — Đỗ Hoàng Minh | Dữ liệu & EDA
| ☐ | Hàm | File | Test nghiệm thu |
| :---: | :--- | :--- | :--- |
| ☐ | `load_raw_ohlcv` | `src/data/loader.py` | `test_load_raw_ohlcv` |
| ☐ | `audit_raw_quality`, `enforce_ohlc_sanity` | `src/data/quality.py` | `test_audit_raw_quality_counts_violations`, `test_enforce_ohlc_sanity_drops_bad_rows` |
| ☐ | `localize_to_utc`, `filter_study_window`, `resample_m1_to_m15` | `src/data/resample.py` | `test_localize_to_utc_handles_dst`, `test_filter_study_window_inclusive`, `test_resample_m1_to_m15_ohlcv_and_no_ffill` |
| ☐ | `add_gap_columns`, `assign_session`, `summarise_gaps` | `src/data/calendar.py` | `test_add_gap_columns`, `test_assign_session_boundaries` |
| ☐ | *(tích hợp)* `build_clean_m15` | `src/data/pipeline.py` | `test_build_clean_m15_end_to_end` |
| ☐ | `log_returns`, `distribution_summary`, `acf_table` | `src/eda/stats.py` | `test_log_returns_nan_on_gap_boundary`, `test_distribution_summary_normal_vs_t` |
| ☐ | `shock_rate_heatmap`, `shock_rate_by` | `src/eda/stats.py` | (kiểm tra trực quan trong notebook 01) |
| ☐ | `cliffs_delta`, `benjamini_hochberg`, `mann_whitney_table` | `src/eda/stats.py` | `test_cliffs_delta_extremes`, `test_benjamini_hochberg_matches_reference`, `test_mann_whitney_table_ranks_shifted_feature_first` |

Thí nghiệm: **E01–E04**. Tự giải thích khi bảo vệ: vì sao resample không forward-fill; bằng chứng múi giờ Helsinki; Excess Kurtosis, ACF, Cliff's delta; vì sao cần BH-FDR.

### TV2 — Vũ Thế Anh | Nhãn & Không giám sát
| ☐ | Hàm | File | Test nghiệm thu |
| :---: | :--- | :--- | :--- |
| ☐ | `true_range`, `causal_atr` | `src/labeling/atr.py` | `test_true_range_ignores_gap_close`, `test_causal_atr_is_causal` |
| ☐ | `forward_magnitude`, `forward_efficiency`, `forward_window_valid` | `src/labeling/forward.py` | `test_forward_magnitude_worked_example`, `test_forward_efficiency_*`, `test_forward_window_valid_excludes_gap_crossing` |
| ☐ | `fit_shock_thresholds`, `apply_shock_labels` | `src/labeling/thresholds.py` | `test_fit_shock_thresholds_uses_only_fit_rows`, `test_apply_shock_labels_nan_when_invalid` |
| ☐ | `segment_events`, `build_event_table` | `src/labeling/events.py` | `test_segment_events_*`, `test_build_event_table_columns` |
| ☐ | *(tích hợp)* `build_labeled` | `src/labeling/pipeline.py` | `test_build_labeled_end_to_end_and_test_independent` |
| ☐ | `run_label_sensitivity` | `src/labeling/sensitivity.py` | `test_label_sensitivity_never_touches_test` |
| ☐ | `extract_event_morphology` | `src/unsupervised/morphology.py` | `test_extract_event_morphology_shape` |
| ☐ | `scan_cluster_models`, `fit_final_clustering`, `assign_clusters`, `cluster_agreement`, `profile_clusters` | `src/unsupervised/clustering.py` | `test_scan_cluster_models_table` |
| ☐ | `fit_score_anomaly_baselines` | `src/unsupervised/anomaly.py` | `test_anomaly_scores_rank_outlier_highest` |

Thí nghiệm: **E05–E08**. Tự giải thích: vì sao nhãn cửa sổ tương lai tránh "tự chứng minh"; ý nghĩa $E_{t,H}$; vì sao loại cửa sổ cắt gap; Silhouette vs Davies–Bouldin; IForest vs LOF.

### TV3 — Nguyễn Tiến Ngọc Khánh | Đặc trưng & Cấp 0
| ☐ | Hàm | File | Test nghiệm thu |
| :---: | :--- | :--- | :--- |
| ☐ | Rà soát / chỉnh `FEATURE_REGISTRY` (16–20 biến, 4 nhóm) | `src/features/registry.py` | `test_feature_registry_shape` (infra) |
| ☐ | `build_volatility_features` | `src/features/volatility.py` | `test_builder_*[volatility_multiscale]` (cột, nhân quả, bất biến thang giá, không inf) |
| ☐ | `build_price_action_features` | `src/features/price_action.py` | `test_builder_*[price_action_momentum]` |
| ☐ | `fit_volume_tod_profile`, `build_volume_features` | `src/features/volume.py` | `test_volume_tod_profile_uses_fit_rows_only`, `test_builder_*[tick_volume_dynamics]` |
| ☐ | `build_temporal_features` | `src/features/temporal.py` | `test_builder_*[temporal_session_context]` |
| ☐ | *(tích hợp)* `build_feature_frame` | `src/features/pipeline.py` | `test_build_feature_frame_end_to_end` |
| ☐ | `spearman_prune`, `compute_vif`, `mutual_info_ranking`, `select_features_on_train` | `src/features/selection.py` | `test_select_features_drops_duplicate_column` |
| ☐ | `tune_rule_baseline`, `rule_scores` | `src/features/rule_baseline.py` | `test_rule_baseline_finds_planted_threshold` |

Thí nghiệm: **E09–E10**. Tự giải thích: vì sao cấm chênh lệch USD tuyệt đối; tỷ số nén–nở ATR; chuẩn hóa volume theo giờ; Spearman vs VIF vs MI.

> ⚠️ Gợi ý kỹ thuật: dữ liệu thật có **rollover hằng ngày ≥ 45 phút** → mỗi ngày có 1 `is_gap_boundary`. Nếu log-return tại gap là NaN và dùng `rolling(w, min_periods=w)`, cửa sổ 32 nến sẽ NaN ~1/3 số dòng và vi phạm hợp đồng (≤ 5% NaN). Dùng `min_periods ≈ w // 2`.

### TV4 — Hoàng Tuấn Anh | Mô hình & Đánh giá
| ☐ | Hàm | File | Test nghiệm thu |
| :---: | :--- | :--- | :--- |
| ☐ | `compute_candle_metrics` | `src/evaluation/candle.py` | `test_candle_metrics_*` (3 test) |
| ☐ | `alert_episodes`, `compute_event_metrics`, `events_from_frame` | `src/evaluation/event.py` | `test_alert_episodes_example`, `test_event_metrics_worked_example` |
| ☐ | `build_decision_tree`, `build_logistic_regression`, `extract_tree_rules` | `src/models/interpretable.py` | `test_extract_tree_rules_mentions_features` |
| ☐ | `build_random_forest`, `build_lightgbm` | `src/models/nonlinear.py` | qua `test_build_model_strategies` |
| ☐ | `positive_weight`, `build_model` | `src/models/imbalance.py` | `test_positive_weight`, `test_build_model_strategies` (16 tổ hợp) |
| ☐ | `fit_calibrator`, `apply_calibrator`, `reliability_table` | `src/models/calibration.py` | `test_calibration_outputs_probabilities` |
| ☐ | `tune_threshold_fbeta` | `src/models/threshold.py` | `test_tune_threshold_fbeta_worked_example` |
| ☐ | `cooldown_filter`, `dual_threshold_alerts` | `src/models/postprocess.py` | `test_cooldown_filter_*`, `test_dual_threshold_alerts_worked_example` |
| ☐ | `fit_predict` (điều phối Cấp 0–4) | `src/models/ladder.py` | chạy `python -m src.pipeline models` trên dữ liệu thật |
| ☐ | `run_ablation_study` | `src/evaluation/ablation.py` | `test_ablation_rows_and_deltas` |
| ☐ | `onset_mask`, `slice_metrics` | `src/evaluation/slices.py` | `test_onset_mask_example` |
| ☐ | `shap_values_for`, `shap_global_importance` | `src/evaluation/explain.py` | (notebook 03) |
| ☐ | `select_error_cases`, `plot_error_case` | `src/evaluation/error_cases.py` | (notebook 03) |
| ☐ | `build_ladder_table` | `src/evaluation/reporting.py` | (README §7) |

Thí nghiệm: **E11–E19**. Tự giải thích: PR-AUC/F2 vs Accuracy/ROC-AUC; vì sao SMOTE phải nằm trong pipeline; embargo; Brier, Event Recall, False Alarms/Week; cách đọc SHAP.

---

## 4. Lộ trình 10 ngày & Mốc đồng bộ

| Giai đoạn | TV1 | TV2 | TV3 | TV4 | Mốc đồng bộ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ngày 1–2** | `src/data/*` pass `pytest -m tv1` (phần data); chạy `pipeline data` trên file thật | `atr`, `forward`, `thresholds`, `events` pass; chạy E05 | Code nháp 4 builder trên `make_synthetic_clean` | `candle`, `event`, `threshold`, `postprocess` pass trên dữ liệu giả lập | **Sync 1:** chốt `xauusd_clean.csv` + bộ tham số nhãn (E05) trong `research_log.md` |
| **Ngày 3–4** | E01–E03 (notebook 01) | E06 + `anomaly` pass | Builder + `selection` + `rule_baseline` pass; chạy `pipeline features`; E09–E10 | `interpretable`, `nonlinear`, `imbalance`, `calibration` pass; viết `fit_predict` Cấp 0–2 | **Sync 2:** khóa `features.csv` + `selected_features.json`; Cấp 0 + Cấp 1 chạy được trong CV |
| **Ngày 5–6** | E04 (Mann–Whitney trên `features.csv`) | E07 (đặt `FINAL_K`), xuất `event_clusters.csv` | Hỗ trợ kiểm tra nhân quả; bảng Cấp 0 trên CV | E11–E14; điền `TBD` trong `LADDER` | **Sync 3:** chọn cấu hình tốt nhất dựa trên CV (commit `cv_expanding_window_results.csv`) |
| **Ngày 7** | Chủ trì kiểm toán: `STRICT_TODO=1 pytest`, `pipeline audit`, ký checklist | Đối chiếu slice theo cụm | Đọc kết quả ablation nhóm đặc trưng | `TEST_UNLOCKED=True` → `pipeline final-test` (E15) → E16–E19 | **Sync 4:** khóa 100% số liệu `results/metrics/` |
| **Ngày 8** | Hình EDA (`tv1_*`) | Hình cụm/anomaly (`tv2_*`) | Hình chọn lọc (`tv3_*`) | Hình PR, ablation, SHAP, ca lỗi (`tv4_*`); `update_readme_results`; demo nếu dư thời gian | **Sync 5:** chốt bảng & hình cho báo cáo |
| **Ngày 9–10** | Dữ liệu, EDA, thống kê; tổng biên tập | Nhãn, phân cụm, anomaly | Đặc trưng, chọn lọc, rule | Mô hình, đánh giá, ablation, SHAP, lỗi | **Sync 6:** diễn tập + hỏi vặn chéo (dàn ý: [`report_outline.md`](report_outline.md)) |

---

## 5. Quy trình Git hằng ngày

```bash
git checkout main && git pull origin main
git checkout -b feat/tv2-labeling-unsupervised      # lần đầu; đổi theo nhánh của mình

pytest -m tv2                                       # test của mình
pytest -m infra                                     # không được làm hỏng hạ tầng chung
git add src/labeling/forward.py
git commit -m "feat(tv2): forward magnitude & efficiency (tests pass)"
git push -u origin feat/tv2-labeling-unsupervised   # mở PR vào main, ghi rõ test đã pass
```

**Điều kiện merge PR:** `pytest` xanh (không FAIL), `python -m src.pipeline audit` sạch, không commit `data/` hay file kết quả chưa được giao thức cho phép, có dòng tương ứng trong `research_log.md` nếu đổi tham số.
