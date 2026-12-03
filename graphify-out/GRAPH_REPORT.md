# Graph Report - Idea3  (2026-12-03)

## Corpus Check
- 116 files · ~118,604 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 396 file(s) not represented in the graph (top: .csv 183, .tex 174, .parquet 24)
- WARNING: 396 of 781 files seen (51%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 1541 nodes · 4207 edges · 115 communities (65 shown, 50 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 121 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- ReportWriter
- pandas
- Làm sạch và tính lợi suất
- test_eda_stats_reporting.py
- Thực nghiệm và chẩn đoán EASE
- Hồ sơ chất lượng dữ liệu
- hill_path
- regular_variation.py
- Causal discovery in heavy-tailed models
- simulation.py
- Kiểm thử bộ phát hiện
- test_data_quality.py
- make_heatmap
- eda/report.py
- numpy
- plotting.py
- ease
- Tổng hợp bộ phát hiện biến thiên chính quy
- sid_order
- load_all_raw
- Báo cáo EDA HOSE và VN-Index
- benchmark.py
- rolling_mean_correlation
- step1_data_dictionary
- Series
- test_parallel.py
- warnings
- test_vectorized.py
- pipeline_ease.py
- steps_filters.py
- Ví dụ chẩn đoán đuôi
- describe_returns
- eda_stats.py
- steps_tail.py
- compare_tables.py
- test_cli.py
- test_ease_r_parity.py
- Phân phối mô men lợi suất theo mã (PDF)
- Thực nghiệm và chẩn đoán EASE
- Hiệu ứng lịch giao dịch
- get_logger
- Thực nghiệm và chẩn đoán EASE
- Thực nghiệm và chẩn đoán EASE
- Thực nghiệm và chẩn đoán EASE
- cli.py
- Ma trận tương quan Pearson của 110 mã
- TestCausalTailCoeff
- Thực nghiệm và chẩn đoán EASE
- Thực nghiệm và chẩn đoán EASE
- unicode_math_to_latex.py
- So khớp phân phối lợi suất VN-Index (PDF)
- eda_stats.py
- Xu hướng và biến động VN-Index (PDF)
- steps_robustness.py
- Phân rã STL theo tháng (PDF)
- coverage_by_symbol
- rolling_volatility
- market_beta
- warehouse/__init__.py
- TestEase
- diag_plots.py
- Verdict
- steps_limits.py
- Biểu đồ chẩn đoán (dự án Idea3)
- assumptions.py
- Chẩn đoán cụm biến động (PDF)
- step5_report
- So sánh chỉ số đuôi trái và đuôi phải
- idea3
- timed_step
- (4) Phân tích khám phá dữ liệu
- stl_decomposition
- report_dirs
- apply_settings
- pytest
- build_ease_notebooks.py
- diagnose_panel
- DataFrame

## God Nodes (most connected - your core abstractions)
1. `ReportWriter` - 69 edges
2. `create_subplots()` - 54 edges
3. `timed_step()` - 52 edges
4. `panel_label()` - 46 edges
5. `ease()` - 42 edges
6. `_w()` - 38 edges
7. `RegularVariationDetector` - 35 edges
8. `pmap()` - 35 edges
9. `step4e_extremal_dependence()` - 28 edges
10. `cached_frame()` - 26 edges

## Surprising Connections (you probably didn't know these)
- `Extremal Ancestral Search (EASE)` --semantically_similar_to--> `ease()`  [INFERRED] [semantically similar]
  Paper/1. Causal discovery in heavy-tailed models.pdf → src/causal/ease.py
- `Ước lượng Hill theo số thống kê thứ tự k` --conceptually_related_to--> `hill_path()`  [INFERRED]
  report/pdf/eda/04d_tail_examples.pdf → src/tail/regular_variation.py
- `EASE — khám phá thứ tự nhân quả đuôi nặng trên cổ phiếu HOSE` --references--> `ease()`  [INFERRED]
  notebook/EASE/README.md → src/causal/ease.py
- `Đồng pha thị trường theo thời gian` --conceptually_related_to--> `rolling_mean_correlation()`  [INFERRED]
  report/pdf/eda/04c_pca_beta_taildep.pdf → src/eda_stats.py
- `PCA và ngưỡng Marchenko–Pastur` --conceptually_related_to--> `pca_returns()`  [INFERRED]
  report/pdf/eda/04c_pca_beta_taildep.pdf → src/eda_stats.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Ba mặt của chẩn đoán biến thiên chính quy** — report_pdf_eda_eda_report_hill_tail_index, report_pdf_eda_eda_report_moment_tail_index, report_pdf_eda_eda_report_regular_variation_verdict [EXTRACTED 1.00]
- **Ba trường hợp chẩn đoán đuôi** — report_pdf_eda_04d_tail_examples_vnindex, report_pdf_eda_04d_tail_examples_gas, report_pdf_eda_04d_tail_examples_bid [EXTRACTED 1.00]
- **Ba dạng chuỗi cho bộ phát hiện đuôi** — report_pdf_eda_04d_verdict_summary_daily, report_pdf_eda_04d_verdict_summary_ewma, report_pdf_eda_04d_verdict_summary_weekly [EXTRACTED 1.00]

## Communities (115 total, 50 thin omitted)

### Community 0 - "ReportWriter"
Cohesion: 0.11
Nodes (11): make_writer(), _math_vars(), _w(), limit_thresholds(), _lingam_feasibility(), stepF1_clustering(), stepF2_timeseries(), stepF3_censored_garch() (+3 more)

### Community 1 - "pandas"
Cohesion: 0.06
Nodes (32): bootstrap_sid_path(), real_data_baselines(), tail_coeff_path(), _boot_order(), bootstrap_orders(), censored_tail_fraction(), default_block_length(), extremal_independence_test() (+24 more)

### Community 2 - "Làm sạch và tính lợi suất"
Cohesion: 0.11
Nodes (10): add_returns(), aggregate_returns(), clean_index(), clean_prices(), limit_tolerance(), merge_long_sources(), PreprocessLog, returns_wide() (+2 more)

### Community 3 - "test_eda_stats_reporting.py"
Cohesion: 0.09
Nodes (10): build_combined_pdf(), latex_escape(), table_page(), text_page(), _to_latex(), fmt(), _validate_name(), returns_wide() (+2 more)

### Community 4 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.07
Nodes (7): Tính nhất quán của EASE trong mô phỏng, Biên độ giá và đuôi lợi suất trên HOSE, Ma trận Ψ̂ và các bước EASE trên dữ liệu HOSE, Độ vững thứ tự EASE theo k và bootstrap khối, Chẩn đoán các giả định EASE trên ba dạng chuỗi, Thí nghiệm Monte Carlo khi vi phạm giả định EASE, Báo cáo EASE trên cổ phiếu HOSE

### Community 5 - "Hồ sơ chất lượng dữ liệu"
Cohesion: 0.18
Nodes (6): ohlc_violation_mask(), profile_all(), profile_long_table(), profile_wide_table(), return_magnitude_histogram(), _simple_returns()

### Community 6 - "hill_path"
Cohesion: 0.13
Nodes (6): Chỉ số cực trị γ và khoảng tin cậy 95% (PNG), Chỉ số cực trị γ và khoảng tin cậy 95%, _check_k(), hill_estimator(), moment_estimator(), TestEstimators

### Community 7 - "regular_variation.py"
Cohesion: 0.11
Nodes (13): _ell_slope(), _hill_cv(), hill_path(), _k_grid(), ks_pareto_distance(), _loglik_exponential(), _loglik_pareto(), _loglik_truncated_lognormal() (+5 more)

### Community 8 - "Causal discovery in heavy-tailed models"
Cohesion: 0.35
Nodes (11): EASE với nguyên nhân chung ẩn, Ứng dụng EASE cho lưu vực thượng nguồn Danube, Extremal Ancestral Search (EASE), Ước lượng phi tham số hệ số đuôi bằng hạng, Ứng dụng EASE cho EURCHF và cổ phiếu Thụy Sĩ, Hệ số đuôi nhân quả Γ, Causal discovery in heavy-tailed models, Hệ số đuôi nhân quả hai phía Ψ (+3 more)

### Community 9 - "simulation.py"
Cohesion: 0.10
Nodes (13): add_random_confounders(), broken_hockeystick(), garch_volatility(), linear_scm(), nonlinear_scm(), random_coeff(), random_dag(), sample_uniform_mirror() (+5 more)

### Community 10 - "Kiểm thử bộ phát hiện"
Cohesion: 0.14
Nodes (6): DetectorConfig, RegularVariationDetector, pareto(), TestDetector, TestReturnUtilities, truncated_pareto()

### Community 11 - "test_data_quality.py"
Cohesion: 0.17
Nodes (6): build_field_dictionary(), build_file_dictionary(), FieldSpec, _spec_for(), _summarize_column(), TestDataDictionary

### Community 12 - "make_heatmap"
Cohesion: 0.29
Nodes (3): _offsets(), stepE4_assumptions(), make_heatmap()

### Community 13 - "eda/report.py"
Cohesion: 0.19
Nodes (11): _writer(), _year_axis(), run_all(), load_processed(), save_processed(), step1_data_dictionary(), step2_profiling(), step3_preprocessing() (+3 more)

### Community 15 - "numpy"
Cohesion: 0.13
Nodes (16): common_order(), build_variants(), gamma_lower_matrix(), lower_ranks(), interim(), scm(), test_average_ties_hand_computed(), test_build_variants_drops_limit_days() (+8 more)

### Community 16 - "plotting.py"
Cohesion: 0.08
Nodes (13): annotate_bars(), _cmap(), FigureStyle, finalize_figure(), legend_panel(), make_grouped_bar(), make_scatter(), make_trend() (+5 more)

### Community 17 - "ease"
Cohesion: 0.10
Nodes (19): Bộ nhớ đệm Monte Carlo EASE, E0 — Lý thuyết, đối chiếu R và tính nhất quán, E1–E3 — Chọn mã HOSE, xếp EASE và độ vững, E4–E6 — Chẩn đoán, mô phỏng vi phạm và tổng hợp, EASE — khám phá thứ tự nhân quả đuôi nặng trên cổ phiếu HOSE, Quy trình EASE trên cổ phiếu HOSE, ancestral_inversion_rate(), causal_tail_coeff() (+11 more)

### Community 19 - "sid_order"
Cohesion: 0.17
Nodes (8): get_ancestors(), _check_dag(), complete_dag_from_order(), d_separated(), sid_order(), structural_intervention_distance(), _valid_adjustment(), TestSID

### Community 20 - "load_all_raw"
Cohesion: 0.15
Nodes (8): (1) Từ điển dữ liệu, (2) Hồ sơ dữ liệu (data profiling), (3) Tiền xử lý, (5) Tổng hợp & báo cáo PDF, ensure_output_dirs(), load_all_raw(), load_raw(), TestLoading

### Community 21 - "Báo cáo EDA HOSE và VN-Index"
Cohesion: 0.06
Nodes (33): Giao tập mã giữa bốn nguồn cổ phiếu (đồ thị), Phạm vi thời gian và quy mô của năm tệp (đồ thị), Tổng quan giao tập mã và phạm vi thời gian (PNG), Tỷ lệ phiên có dữ liệu của 110 mã (đồ thị), Độ phủ dữ liệu theo mã và năm (PNG), Giá không dương, vi phạm OHLC, khối lượng 0 và biến động lớn (đồ thị), Dồn tụ tại biên độ ±7% (đồ thị), Chất lượng dữ liệu và dồn tụ tại biên độ giá (PNG) (+25 more)

### Community 23 - "benchmark.py"
Cohesion: 0.11
Nodes (23): _all_methods_dags(), _benchmark_rep(), _boot_sid(), _boot_tail_matrices(), ease_tail(), _is_acyclic(), _k_exponent_rep(), k_from_exponent() (+15 more)

### Community 24 - "rolling_mean_correlation"
Cohesion: 0.18
Nodes (4): PCA, đồng pha thị trường và phụ thuộc đuôi (PNG), PCA, đồng pha thị trường và phụ thuộc đuôi, pca_returns(), rolling_mean_correlation()

### Community 25 - "step1_data_dictionary"
Cohesion: 0.20
Nodes (10): Quy trình EDA HOSE và VN-Index, Đầu ra EDA PNG, PDF, CSV và LaTeX, Từ điển dữ liệu, Hồ sơ dữ liệu, Tiền xử lý → Parquet, Thống kê mô tả và phân phối, Mùa vụ và xu hướng, Phân tích đa biến (+2 more)

### Community 26 - "Series"
Cohesion: 0.18
Nodes (4): calendar_effect(), drawdown(), event_window_returns(), TestSeasonalityTrend

### Community 27 - "test_parallel.py"
Cohesion: 0.05
Nodes (41): run_k_exponent_sweep(), run_method_benchmark(), apply_detection_rules(), detection_rates(), _flag(), run_consistency_experiment(), run_violation_experiment(), summarize_accuracy() (+33 more)

### Community 28 - "warnings"
Cohesion: 0.17
Nodes (5): gpd_fit(), _gpd_row(), gpd_table(), intervals_overlap(), tail_sample()

### Community 29 - "test_vectorized.py"
Cohesion: 0.23
Nodes (13): select_threshold(), _cases(), _same(), _select_threshold_reference(), _stationary_reference(), test_select_threshold_empty_grid_raises(), test_select_threshold_matches_reference(), test_select_threshold_matches_reference_random() (+5 more)

### Community 30 - "pipeline_ease.py"
Cohesion: 0.18
Nodes (7): build_datasets(), censoring_masks(), limit_masks(), lower_coexceedance(), select_universe(), stepE1_data(), stepE1_tail_shape()

### Community 32 - "steps_filters.py"
Cohesion: 0.06
Nodes (34): censored_garch_panel(), CensoredGarchResult, fit_censored_garch(), nll(), _fit_pair(), _log_t_std_pdf(), truncated_t_moments(), _unpack() (+26 more)

### Community 36 - "describe_returns"
Cohesion: 0.25
Nodes (3): describe_returns(), stationarity_tests(), TestDescriptive

### Community 37 - "eda_stats.py"
Cohesion: 0.18
Nodes (6): chi_curve(), fit_distributions(), _fit_student_t(), mann_kendall(), rolling_hill_alpha(), test_chi_curve_independence_and_comonotone()

### Community 38 - "steps_tail.py"
Cohesion: 0.13
Nodes (8): _vn_returns(), _pick_examples(), _plot_tail_examples(), _robust_ylim(), run_tail_detection(), step4d_tail(), step4e_extremal_dependence(), categorical_colors()

### Community 39 - "compare_tables.py"
Cohesion: 0.23
Nodes (6): compare_dirs(), compare_frames(), main(), parse_overrides(), _read(), _tolerance()

### Community 40 - "test_cli.py"
Cohesion: 0.16
Nodes (8): build_parser(), parse_args(), RunSettings, test_cli_rejects_nonpositive_reps(), test_defaults(), test_explicit_reps_override_quick_and_no_cache(), test_invalid_arguments_exit_with_error(), test_parse_n_jobs_and_quick()

### Community 41 - "test_ease_r_parity.py"
Cohesion: 0.22
Nodes (5): test_math_label_checker(), _rscript(), _run_r(), test_matches_r(), test_matches_r_with_ties()

### Community 42 - "Phân phối mô men lợi suất theo mã (PDF)"
Cohesion: 0.33
Nodes (6): Phân phối mô men lợi suất theo mã (PNG), Rủi ro và lợi suất năm hóa theo mã, Độ nhọn vượt chuẩn, Phân phối mô men lợi suất theo mã (PDF), Tỷ lệ chạm biên độ ±7%, Độ lệch lợi suất theo mã

### Community 44 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.40
Nodes (5): Cờ cắt cụt trên tập cực trị EASE, Chỉ số cực trị theo mã, Chẩn đoán giả định EASE trên HOSE, Chỉ số đuôi Hill của lợi suất tuyệt đối, Phụ thuộc đuôi phần dư theo cặp

### Community 45 - "Hiệu ứng lịch giao dịch"
Cohesion: 0.40
Nodes (5): Hiệu ứng lịch của lợi suất (PNG), Hiệu ứng lịch của lợi suất (PDF), Hiệu ứng tháng trong năm, Lợi suất lũy kế quanh Tết, Hiệu ứng ngày trong tuần

### Community 46 - "get_logger"
Cohesion: 0.16
Nodes (7): get_logger(), setup_logging(), decorate(), wrapper(), write_timings(), test_timed_step_logs_and_keeps_signature(), test_write_timings()

### Community 47 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.50
Nodes (4): Tính nhất quán hữu hạn mẫu của EASE, Tỷ lệ đảo chiều quan hệ tổ tiên, Cỡ mẫu mô phỏng EASE, Nhiễu Student–t với α khác nhau

### Community 48 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.50
Nodes (4): Thứ tự EASE theo cách biểu diễn lợi suất, Kết quả EASE trên ba chuỗi HOSE, Điểm và chênh lệch điểm theo bước EASE, Ma trận hệ số đuôi Ψ của phần dư EWMA

### Community 49 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.50
Nodes (4): Độ nhạy và tái lấy mẫu của thứ tự EASE, Độ nhạy EASE theo số mũ của k, Ma trận xác suất đứng trước qua bootstrap khối, Phân phối vị trí qua bootstrap khối

### Community 50 - "cli.py"
Cohesion: 0.18
Nodes (7): main(), _use_utf8_console(), main(), main(), test_help_lists_every_flag(), test_legacy_entry_points_forward_flags(), test_main_runs_both_pipelines_and_writes_timings()

### Community 54 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.67
Nodes (3): Biên giá và đuôi lợi suất HOSE, Tỷ lệ phiên gần trần hoặc sàn theo mã, Hàm sống sót của lợi suất tuyệt đối chuẩn hóa

### Community 55 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.67
Nodes (3): Mô phỏng EASE khi vi phạm giả định, Phân phối tỷ lệ đảo chiều theo kịch bản, Tỷ lệ bật cờ chẩn đoán theo kịch bản

### Community 56 - "unicode_math_to_latex.py"
Cohesion: 0.05
Nodes (40): bad_chars(), is_math(), main(), scan_ipynb(), scan_py(), fix_source(), main(), ascii_text() (+32 more)

### Community 57 - "So khớp phân phối lợi suất VN-Index (PDF)"
Cohesion: 0.33
Nodes (6): So khớp phân phối lợi suất VN-Index (PNG), So khớp phân phối lợi suất VN-Index (PDF), Phân phối Normal Inverse Gaussian (NIG), Đồ thị Q–Q, Phân phối Student-t, Lợi suất log ngày VN-Index

### Community 58 - "eda_stats.py"
Cohesion: 0.15
Nodes (4): chi_matrix(), coexceedance_counts(), extremogram(), test_chi_matrix_coexceedance_extremogram_rolling()

### Community 59 - "Xu hướng và biến động VN-Index (PDF)"
Cohesion: 0.40
Nodes (5): Xu hướng và biến động VN-Index (PNG), Sụt giảm VN-Index từ đỉnh, Xu hướng và biến động VN-Index (PDF), Trung bình động MA50 và MA200, Biến động năm hóa theo cửa sổ

### Community 60 - "steps_robustness.py"
Cohesion: 0.09
Nodes (20): EaseResult, _band(), _vn_returns(), assumption_synthesis(), run_all(), stepE6_report(), choose_pairs(), ica_lingam_order() (+12 more)

### Community 61 - "Phân rã STL theo tháng (PDF)"
Cohesion: 0.50
Nodes (4): Phân rã STL theo tháng (PNG), Phân rã STL theo tháng (PDF), Log VN-Index theo tháng, Log khối lượng theo tháng

### Community 62 - "coverage_by_symbol"
Cohesion: 0.18
Nodes (4): coverage_by_symbol(), cross_file_consistency(), wide_to_long(), TestProfiling

### Community 64 - "market_beta"
Cohesion: 0.25
Nodes (3): market_beta(), tail_codependence(), TestMultivariate

### Community 67 - "warehouse/__init__.py"
Cohesion: 0.10
Nodes (20): build_warehouse(), connect(), default_db_path(), ease_universe(), _is_stale(), load_processed(), price_limit_hits(), query() (+12 more)

### Community 76 - "diag_plots.py"
Cohesion: 0.12
Nodes (18): 2. Danh mục hình theo giả định → hàm có sẵn (`src/diag_plots.py`), 3. Bố cục, AssumptionSuite, _annotate_matrix(), _finish(), _logp(), plot_noise_independence(), plot_noise_regular_variation() (+10 more)

### Community 78 - "steps_limits.py"
Cohesion: 0.17
Nodes (9): ease_order_from_matrix(), order_agreement(), censor_floor(), _clip_rep(), simulate_clipping(), stepL1_limit_hits(), stepL3_estimation(), stepL4_results() (+1 more)

### Community 79 - "Biểu đồ chẩn đoán (dự án Idea3)"
Cohesion: 0.40
Nodes (4): 1. Quy tắc ký hiệu: luôn viết LaTeX, 4. Kiểm tra cuối, Biểu đồ chẩn đoán (dự án Idea3), Bước 0

### Community 80 - "assumptions.py"
Cohesion: 0.10
Nodes (20): assumption_suite(), cross_independence(), _default_ks(), extremal_index_lower(), hill_path(), _ks_exp_pvalue(), _ks_exp_stat(), _left_tail_desc() (+12 more)

### Community 81 - "Chẩn đoán cụm biến động (PDF)"
Cohesion: 0.50
Nodes (4): Chẩn đoán cụm biến động (PNG), Chẩn đoán cụm biến động (PDF), Ljung–Box trên bình phương lợi suất, Tự tương quan lợi suất VN-Index

### Community 95 - "timed_step"
Cohesion: 0.16
Nodes (7): summarize_sid(), timed_step(), diamond_example(), stepE0_configurations(), stepE0_k_exponent(), stepE0_methods(), stepE0_validation()

### Community 96 - "(4) Phân tích khám phá dữ liệu"
Cohesion: 0.40
Nodes (5): (4) Phân tích khám phá dữ liệu, (4a) Thống kê mô tả & phân phối xác suất, (4b) Mùa vụ & xu hướng, (4c) Phân tích đa biến, (4d) Bộ phát hiện phần đuôi không biến thiên chính quy

### Community 98 - "report_dirs"
Cohesion: 0.40
Nodes (3): log_dir(), report_dirs(), test_quick_reports_go_to_quick_root_only()

### Community 101 - "pytest"
Cohesion: 0.09
Nodes (16): lagged_matrix(), time_direction(), precedence_matrix(), test_censored_fraction_shape_check(), test_coeff_rejects_nan(), test_short_series_rejected(), TestGraph, test_filter_panel_applies_garch_only_with_clustering() (+8 more)

### Community 106 - "diagnose_panel"
Cohesion: 0.24
Nodes (5): compute(), _diagnose_one(), diagnose_panel(), TailDiagnosis, test_diagnose_panel_insufficient_rows_keep_position()

### Community 112 - "DataFrame"
Cohesion: 0.22
Nodes (4): cluster_order(), correlation_matrix(), dependence_tests(), volume_volatility_link()

## Knowledge Gaps
- **76 isolated node(s):** `idea3`, `Chỉ số cực trị γ và khoảng tin cậy 95% (PNG)`, `Tổng hợp bộ phát hiện biến thiên chính quy (PNG)`, `Beta và phụ thuộc đuôi`, `Tương quan lợi suất và phân cụm phân cấp` (+71 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 614 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **50 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ease()` connect `pandas` to `ReportWriter`, `pytest`, `Causal discovery in heavy-tailed models`, `diag_plots.py`, `steps_limits.py`, `numpy`, `assumptions.py`, `ease`, `benchmark.py`, `unicode_math_to_latex.py`, `test_parallel.py`, `steps_robustness.py`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Are the 35 inferred relationships involving `ReportWriter` (e.g. with `_w()` and `stepE6_report()`) actually correct?**
  _`ReportWriter` has 35 INFERRED edges - model-reasoned connections that need verification._
- **What connects `idea3`, `Chỉ số cực trị γ và khoảng tin cậy 95% (PNG)`, `Tổng hợp bộ phát hiện biến thiên chính quy (PNG)` to the rest of the system?**
  _76 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `ReportWriter` be split into smaller, more focused modules?**
  _Cohesion score 0.10512820512820513 - nodes in this community are weakly interconnected._
- **Why does `ReportWriter` connect `ReportWriter` to `test_eda_stats_reporting.py`, `steps_tail.py`, `make_heatmap`, `diag_plots.py`, `steps_limits.py`, `eda/report.py`, `step5_report`, `steps_robustness.py`, `pipeline_ease.py`, `timed_step`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **Should `pandas` be split into smaller, more focused modules?**
  _Cohesion score 0.05727848101265823 - nodes in this community are weakly interconnected._
- **Why does `RegularVariationDetector` connect `Kiểm thử bộ phát hiện` to `pandas`, `steps_tail.py`, `regular_variation.py`, `diagnose_panel`, `Verdict`, `assumptions.py`, `test_parallel.py`, `warnings`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._