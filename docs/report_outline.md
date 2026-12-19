# Dàn ý báo cáo cuối kỳ (gắn với thí nghiệm & hình)

> Mỗi mục ghi rõ người viết, thí nghiệm nguồn (xem [`experiment_protocol.md`](experiment_protocol.md)) và hình/bảng dùng. Không đưa con số nào không có trong `results/metrics/`.

| # | Chương / Mục | Người viết | Nguồn số liệu | Hình / Bảng |
| :---: | :--- | :---: | :--- | :--- |
| 1 | Giới thiệu: bối cảnh XAUUSD, 4 thách thức, 3 RQ | TV1 | — | — |
| 2.1 | Dữ liệu & kiểm toán Ngày 1 (múi giờ, outage 32 ngày, resample) | TV1 | `data_raw_audit.json`, `results/runs/data.json` | Bảng kiểm toán, `tv1_gap_timeline` |
| 2.2 | Chia tập theo thời gian, embargo, giao thức fit/tune/evaluate | TV1 | `config.py` | Sơ đồ chia tập |
| 3.1 | Định nghĩa nhãn chống tautology ($M_{t,H}$, $E_{t,H}$) | TV2 | `label_thresholds.json` | Công thức + ví dụ minh họa |
| 3.2 | Độ nhạy nhãn & lựa chọn tham số | TV2 | E05 | `tv2_label_sensitivity` |
| 4.1 | EDA: đuôi dày, tụ cụm biến động | TV1 | E01, E02 | `tv1_density_qq`, `tv1_acf_abs_ret` |
| 4.2 | Phân bố shock theo phiên / giờ / năm (Concept Drift) | TV1 | E03 | `tv1_heatmap_hour_dow`, `tv1_yearly_rate` |
| 4.3 | Kiểm định Mann–Whitney + Cliff's δ + BH-FDR | TV1 | E04 | Bảng top đặc trưng, `tv1_effect_sizes` |
| 5 | Hình thái shock (phân cụm) — **trả lời RQ1** | TV2 | E06, E07 | `tv2_silhouette_db`, `tv2_cluster_profiles`, `tv2_cluster_by_session` |
| 6 | Kỹ thuật đặc trưng & chọn lọc | TV3 | E09 | Bảng 19 đặc trưng (từ `FEATURE_REGISTRY`), `tv3_spearman_heatmap` |
| 7.1 | Thang mô hình Cấp 0 → 4 trên CV | TV4 (+TV3 Cấp 0, TV2 Cấp 1) | E08, E10, E11 | Bảng ladder `mean ± std`, `tv4_pr_curves_cv` |
| 7.2 | Đối chứng mất cân bằng, calibration, hậu xử lý | TV4 | E12–E14 | `tv4_imbalance_benchmark`, `tv4_reliability`, `tv4_cooldown_tradeoff` |
| 7.3 | Kết quả Test một lần — **trả lời RQ2** | TV4 | E15 | Bảng README §7, `tv4_ladder_test` |
| 8.1 | Ablation nhóm đặc trưng & thành phần | TV4 | E16 | `tv4_ablation` |
| 8.2 | Slice: phiên, onset, cụm hình thái | TV4 (+TV2) | E17 | `tv4_slices` |
| 8.3 | Giải thích: luật cây, SHAP | TV4 | E18 | `tv4_tree_rules`, `tv4_shap_summary` |
| 8.4 | Phân tích lỗi 5 ca — **trả lời RQ3** | TV4 | E19 | `tv4_case_*` |
| 9 | Hạn chế (chỉ OHLCV, thiếu lịch tin) & hướng mở rộng | Cả nhóm | — | — |
| Phụ lục | Hướng dẫn tái lập, phiên bản thư viện, `research_log.md` | TV1 | `results/runs/*.json` | — |

## Câu hỏi hỏi vặn chéo (Sync 6) — mỗi người phải trả lời không cần tài liệu
- **TV1:** Nếu forward-fill khi resample thì EDA và nhãn sai ở đâu? Vì sao Mann–Whitney mà không t-test?
- **TV2:** Lấy 1 nến ví dụ, tính tay $M_{t,4}$ và $E_{t,4}$. Vì sao $\tau_M$ fit trên Val là rò rỉ?
- **TV3:** Chứng minh `range_atr` bất biến khi giá ×10. Đặc trưng nào dễ vô tình nhìn tương lai nhất và test nào bắt được?
- **TV4:** Vì sao PR-AUC của mô hình ngẫu nhiên ≈ tỷ lệ dương? Embargo 8 nến để làm gì? Một ca FP trong error analysis nói gì về giới hạn của OHLCV?
