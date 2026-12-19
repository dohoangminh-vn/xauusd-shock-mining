# Giao thức thực nghiệm (Experiment Protocol)

> Mỗi bảng / biểu đồ trong báo cáo phải truy được về **đúng một mã thí nghiệm** dưới đây, một file trong `results/metrics/` và một file `results/runs/*.json`.
> Giao thức `fit / tune / evaluate` xem [`architecture.md` §4](architecture.md#4-giao-thức-fit--tune--evaluate).

---

## 1. Tổng quan 19 thí nghiệm

| Mã | RQ | Người chạy | Ngày | Fit trên | Chọn/tune trên | Báo cáo trên | File kết quả | Hình chính |
| :---: | :---: | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| E01 | RQ1 | TV1 | 3 | — | — | Train (+ Val so sánh) | `eda_distribution_summary.csv` | `tv1_density_qq` |
| E02 | RQ1 | TV1 | 3 | — | — | Train | `eda_acf.csv` | `tv1_acf_abs_ret` |
| E03 | RQ1 | TV1 | 3–4 | — | — | Train + Val (không Test) | `eda_session_shock_rates.csv`, `eda_yearly_shock_rates.csv` | `tv1_heatmap_hour_dow`, `tv1_yearly_rate` |
| E04 | RQ1 | TV1 | 5 | — | — | Train | `eda_mann_whitney_stats.csv` | `tv1_effect_sizes` |
| E05 | RQ1/2 | TV2 | 2 | Train | — | Train + Val | `labeling_sensitivity.csv` | `tv2_label_sensitivity` |
| E06 | RQ1 | TV2 | 3–4 | Sự kiện Train | — | Sự kiện Train | `cluster_model_selection.csv` | `tv2_silhouette_db` |
| E07 | RQ1 | TV2 | 4–6 | Sự kiện Train | — | Sự kiện Train (+ gán cụm Val/Test) | `shock_morphology_clusters.csv` | `tv2_cluster_profiles`, `tv2_cluster_by_session` |
| E08 | RQ2 | TV2 + TV4 | 4–6 | Fold train | — | 4 fold CV + Val | `anomaly_baselines.csv` | — |
| E09 | RQ2/3 | TV3 | 4 | Train | — | Train | `feature_selection_mi_vif.csv` | `tv3_spearman_heatmap`, `tv3_mi_ranking` |
| E10 | RQ2 | TV3 | 4–6 | — | Fold train / Train | 4 fold CV + Val | `rule_baseline.csv` | — |
| E11 | RQ2/3 | TV4 | 5–6 | Fold fit | Fold tune | 4 fold CV | `cv_expanding_window_results.csv` | `tv4_pr_curves_cv`, `tv4_ladder_cv` |
| E12 | RQ2 | TV4 | 5 | Fold fit | Fold tune | 4 fold CV | `imbalance_benchmark.csv` | `tv4_imbalance_benchmark` |
| E13 | RQ2 | TV4 | 6 | Fold fit | Fold tune | 4 fold CV | `calibration_comparison.csv` | `tv4_reliability` |
| E14 | RQ2 | TV4 | 6 | Fold fit | Fold tune | 4 fold CV | `event_postprocessing.csv` | `tv4_cooldown_tradeoff` |
| E15 | RQ2/3 | TV4 (cả nhóm giám sát) | 7 | Train | Val | **Test — 1 lần** | `test_final_ladder.csv` | `tv4_ladder_test` |
| E16 | RQ3 | TV4 | 7 | Fold fit | Fold tune | 4 fold CV | `ablation_feature_groups.csv` | `tv4_ablation` |
| E17 | RQ3 | TV4 | 7 | Train | Val | Test (đã chấm ở E15) | `slice_analysis.csv` | `tv4_slices` |
| E18 | RQ3 | TV4 | 7 | Train | — | Test | `shap_global_importance.csv` | `tv4_shap_summary`, `tv4_tree_rules` |
| E19 | RQ3 | TV4 | 7 | Train | Val | Test | `error_cases.csv` | `tv4_case_<id>` |

---

## 2. Chi tiết & quy tắc quyết định

### E05 — Độ nhạy nhãn (chốt cuối Ngày 2)
- Lưới: $H \in \{2,4,8\}$ × $q \in \{0.95, 0.97\}$ × $\tau_E \in \{0.4, 0.5, 0.6\}$ = 18 cấu hình.
- **Quy tắc chọn:** tỷ lệ dương Train trong `TARGET_POSITIVE_RATE = [2%, 5%]`, chênh lệch tỷ lệ Train–Val nhỏ nhất, ưu tiên $H=4$ nếu hòa. Ghi bộ chọn + lý do vào `research_log.md`, cập nhật `config.py`.

### E06–E07 — Phân cụm hình thái
- Vector 7 chiều (`MORPHOLOGY_COLUMNS`), `StandardScaler` fit trên sự kiện Train.
- Quét K-Means / Hierarchical (Ward) / GMM, $K \in \{2..6\}$. **Chọn K:** Silhouette cao + Davies–Bouldin thấp + không cụm nào < 5% sự kiện; độ ổn định K-Means vs HC bằng ARI ≥ 0.5.
- Đặt tên cụm từ median của từng chiều (vd. `reversion_ratio` cao + `path_efficiency` thấp → *Flash Spike*). Ghi vào `research_log.md`, đặt `FINAL_K` trong `src/unsupervised/pipeline.py`.

### E08 / E10 — Mốc đáy Cấp 0 và Cấp 1
- Cấp 0: `tune_rule_baseline` chọn (đặc trưng, ngưỡng) trên lát *tune*; điểm PR-AUC = giá trị đặc trưng.
- Cấp 1: IsolationForest / LOF fit **lại trong từng fold** (không nhãn); θ* chọn trên lát *tune* như mọi mô hình khác.

### E11 — Thang mô hình trên CV
- Mỗi `ModelSpec` trong `LADDER` → `run_expanding_window_cv` → 4 dòng/mô hình.
- Siêu tham số: lưới `HYPERPARAM_GRIDS`, chọn theo **PR-AUC trên lát tune** của từng fold.
- Báo cáo `mean ± std` qua `summarize_cv`. **Chỉ số chính:** `candle_pr_auc`; phụ: `candle_f_beta`, `event_event_recall`, `event_false_alarms_per_week`.

### E12 — Đối chứng xử lý mất cân bằng
- RF và LightGBM × `none / cost_sensitive / undersample / smote` (8 cấu hình), cùng đặc trưng, cùng lưới.
- Resampler nằm **trong** pipeline → chỉ chạm dòng `fit`.
- **Quy tắc chọn:** PR-AUC trung bình CV cao nhất; nếu chênh < 1 std, chọn phương án đơn giản hơn (`cost_sensitive` > `undersample` > `smote`). Điền vào `LADDER` (`L3_*_best`).

### E13 — Hiệu chỉnh xác suất & θ*
- `none / sigmoid / isotonic` fit trên lát tune; so `candle_brier` và biểu đồ reliability.
- θ* = argmax $F_2$ trên lát tune (`tune_threshold_fbeta`), áp nguyên cho lát evaluate.

### E14 — Hậu xử lý cấp sự kiện (Cấp 4)
- Lưới `COOLDOWN_GRID = (0, 2, 4, 8)` × {cooldown, dual-threshold với `theta_confirm ∈ {0.6θ*, 0.8θ*}`}.
- **Quy tắc chọn:** giảm `false_alarms_per_week` nhiều nhất mà `event_recall` giảm ≤ 2 điểm % so với không hậu xử lý.

### E15 — Chấm Test một lần
Điều kiện trước khi đặt `TEST_UNLOCKED = True` (ghi vào `research_log.md`, đủ 4 chữ ký):
1. `STRICT_TODO=1 pytest` xanh 100%.
2. `python -m src.pipeline audit` không còn cảnh báo (hoặc mỗi cảnh báo có giải trình).
3. `LADDER` không còn `TBD`; mọi tham số đã chốt và commit.
4. `results/metrics/cv_expanding_window_results.csv` đã commit (bằng chứng chọn mô hình trước khi xem Test).

Sau đó chạy `python -m src.pipeline final-test` đúng **một lần** — hàm từ chối chạy nếu `test_final_ladder.csv` đã tồn tại.

### E16 — Ablation
- Mô hình tốt nhất (sau E12–E14), CV 4 fold, bỏ lần lượt từng nhóm trong 4 nhóm đặc trưng.
- Thêm ablation thành phần: bỏ xử lý mất cân bằng / bỏ calibration / bỏ hậu xử lý (so với cấu hình đầy đủ).

### E17 — Slice
- Theo `session`, theo `is_onset` (`onset_mask`: `range_atr ≥ 2` sau ≥ 4 nến yên tĩnh), theo `cluster_name` (sự kiện Test được gán cụm bằng mô hình fit trên Train).

### E18–E19 — Giải thích & phân tích lỗi
- Luật `IF–THEN` từ `L2_tree` (độ sâu ≤ 5) + SHAP toàn cục (mean |SHAP| theo đặc trưng và theo nhóm) + 2–3 waterfall cục bộ.
- 5 ca trên Test: ≥ 1 TP cảnh báo sớm nhất, ≥ 1 FN có `peak_move_atr` lớn nhất, ≥ 1 FP điểm cao nhất; mỗi ca 1 hình nến ± 32 nến + đường điểm rủi ro + θ*.

---

## 3. Định nghĩa metric (khóa lại, không đổi sau Ngày 4)

| Metric | Định nghĩa |
| :--- | :--- |
| `candle_pr_auc` | `average_precision_score` trên dòng `label_valid` của lát evaluate |
| `candle_f_beta` | $F_2 = 5PR / (4P + R)$ với cảnh báo `score ≥ θ*` (sau hậu xử lý) |
| `candle_brier` | Trung bình $(p - y)^2$; `NaN` nếu điểm không phải xác suất |
| `event_event_recall` | Tỷ lệ sự kiện có ≥ 1 cảnh báo trong $[start - 2, end]$ |
| `event_false_alarms_per_week` | Số đợt cảnh báo (chuỗi 1 liên tiếp) không chồng lên cửa sổ sự kiện nào ÷ số tuần lịch của lát evaluate |
| `event_median_lead_bars` | Trung vị `peak_idx − cảnh báo khớp đầu tiên` (nến M15) |

---

## 4. Quy tắc trung thực số liệu
1. Không chạy bất kỳ code nào đọc dòng `split == 'test'` trước E15 (được `split_mask` chặn).
2. Mọi lần đổi tham số sau khi đã xem kết quả CV phải ghi vào `research_log.md` (giá trị cũ → mới, lý do).
3. Bảng trong README §7 sinh bằng `src/evaluation/reporting.update_readme_results`, không gõ tay.
