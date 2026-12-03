# Graph Report - Idea3  (2026-12-03)

## Corpus Check
- 116 files · ~118,583 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 396 file(s) not represented in the graph (top: .csv 183, .tex 174, .parquet 24)
- WARNING: 396 of 781 files seen (51%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 1541 nodes · 4207 edges · 117 communities (68 shown, 49 thin omitted)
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
- run_all
- eda/report.py
- time_direction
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
- EaseResult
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
- run_method_benchmark
- Xu hướng và biến động VN-Index (PDF)
- steps_robustness.py
- Phân rã STL theo tháng (PDF)
- ndarray
- steps_explore.py
- .save_table
- warehouse/__init__.py
- test_api_compat.py
- diag_plots.py
- Verdict
- steps_limits.py
- Quy trình EASE trên cổ phiếu HOSE
- assumptions.py
- Chẩn đoán cụm biến động (PDF)
- real_data_baselines
- So sánh chỉ số đuôi trái và đuôi phải
- idea3
- create_subplots
- (4) Phân tích khám phá dữ liệu
- limit_tolerance
- report_dirs
- apply_settings
- _to_latex
- pytest
- build_ease_notebooks.py
- diagnose_panel
- DataFrame
- Chỉ số cực trị γ và khoảng tin cậy 95%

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
- `Ước lượng moment của γ đuôi trái` --conceptually_related_to--> `moment_estimator()`  [INFERRED]
  report/pdf/eda/04d_gamma_forest.pdf → src/tail/regular_variation.py
- `3. Bố cục` --references--> `apply_publication_style()`  [INFERRED]
  .claude/skills/bieu-do-chan-doan/SKILL.md → src/plotting.py
- `Đồng pha thị trường theo thời gian` --conceptually_related_to--> `rolling_mean_correlation()`  [INFERRED]
  report/pdf/eda/04c_pca_beta_taildep.pdf → src/eda_stats.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Ba mặt của chẩn đoán biến thiên chính quy** — report_pdf_eda_eda_report_hill_tail_index, report_pdf_eda_eda_report_moment_tail_index, report_pdf_eda_eda_report_regular_variation_verdict [EXTRACTED 1.00]
- **Ba trường hợp chẩn đoán đuôi** — report_pdf_eda_04d_tail_examples_vnindex, report_pdf_eda_04d_tail_examples_gas, report_pdf_eda_04d_tail_examples_bid [EXTRACTED 1.00]
- **Ba dạng chuỗi cho bộ phát hiện đuôi** — report_pdf_eda_04d_verdict_summary_daily, report_pdf_eda_04d_verdict_summary_ewma, report_pdf_eda_04d_verdict_summary_weekly [EXTRACTED 1.00]

## Communities (117 total, 49 thin omitted)

### Community 0 - "ReportWriter"
Cohesion: 0.13
Nodes (8): make_writer(), _math_vars(), _w(), stepE0_configurations(), stepE0_k_exponent(), stepE0_methods(), stepE0_validation(), ReportWriter

### Community 1 - "pandas"
Cohesion: 0.07
Nodes (24): _boot_order(), bootstrap_orders(), censored_tail_fraction(), extremal_independence_test(), extremal_index_intervals(), _extreme_rows(), gamma_matrix_from(), _hill_gamma_columns() (+16 more)

### Community 2 - "Làm sạch và tính lợi suất"
Cohesion: 0.14
Nodes (9): add_returns(), aggregate_returns(), clean_index(), clean_prices(), merge_long_sources(), PreprocessLog, returns_wide(), run_preprocessing() (+1 more)

### Community 3 - "test_eda_stats_reporting.py"
Cohesion: 0.20
Nodes (4): build_combined_pdf(), table_page(), text_page(), returns_wide()

### Community 4 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.07
Nodes (7): Tính nhất quán của EASE trong mô phỏng, Biên độ giá và đuôi lợi suất trên HOSE, Ma trận Ψ̂ và các bước EASE trên dữ liệu HOSE, Độ vững thứ tự EASE theo k và bootstrap khối, Chẩn đoán các giả định EASE trên ba dạng chuỗi, Thí nghiệm Monte Carlo khi vi phạm giả định EASE, Báo cáo EASE trên cổ phiếu HOSE

### Community 5 - "Hồ sơ chất lượng dữ liệu"
Cohesion: 0.11
Nodes (10): coverage_by_symbol(), cross_file_consistency(), ohlc_violation_mask(), profile_all(), profile_long_table(), profile_wide_table(), return_magnitude_histogram(), _simple_returns() (+2 more)

### Community 6 - "hill_path"
Cohesion: 0.16
Nodes (4): hill_estimator(), hill_path(), moment_asymptotic_variance(), TestEstimators

### Community 7 - "regular_variation.py"
Cohesion: 0.12
Nodes (13): _check_k(), _diagnose_one(), _ell_slope(), _hill_cv(), ks_pareto_distance(), _loglik_exponential(), _loglik_pareto(), _loglik_truncated_lognormal() (+5 more)

### Community 8 - "Causal discovery in heavy-tailed models"
Cohesion: 0.35
Nodes (11): EASE với nguyên nhân chung ẩn, Ứng dụng EASE cho lưu vực thượng nguồn Danube, Extremal Ancestral Search (EASE), Ước lượng phi tham số hệ số đuôi bằng hạng, Ứng dụng EASE cho EURCHF và cổ phiếu Thụy Sĩ, Hệ số đuôi nhân quả Γ, Causal discovery in heavy-tailed models, Hệ số đuôi nhân quả hai phía Ψ (+3 more)

### Community 9 - "simulation.py"
Cohesion: 0.12
Nodes (12): add_random_confounders(), broken_hockeystick(), garch_volatility(), linear_scm(), nonlinear_scm(), random_coeff(), sample_uniform_mirror(), Scenario (+4 more)

### Community 10 - "Kiểm thử bộ phát hiện"
Cohesion: 0.15
Nodes (5): RegularVariationDetector, pareto(), TestDetector, TestReturnUtilities, truncated_pareto()

### Community 11 - "test_data_quality.py"
Cohesion: 0.16
Nodes (6): build_field_dictionary(), build_file_dictionary(), FieldSpec, _spec_for(), _summarize_column(), TestDataDictionary

### Community 12 - "run_all"
Cohesion: 0.15
Nodes (8): assumption_synthesis(), run_all(), stepE6_report(), _offsets(), stepE4_assumptions(), stepE4_noise_suite(), stepE2_baselines(), make_heatmap()

### Community 13 - "eda/report.py"
Cohesion: 0.19
Nodes (10): _writer(), run_all(), step5_report(), summary_lines_from_tables(), load_processed(), save_processed(), step1_data_dictionary(), step2_profiling() (+2 more)

### Community 15 - "time_direction"
Cohesion: 0.28
Nodes (5): lagged_matrix(), simulate_ar(), time_direction(), test_lagged_matrix_does_not_bridge_gaps(), test_time_direction_ar_positive_control()

### Community 16 - "plotting.py"
Cohesion: 0.09
Nodes (12): annotate_bars(), _cmap(), finalize_figure(), legend_panel(), make_grouped_bar(), make_scatter(), make_trend(), _place_panel_labels() (+4 more)

### Community 17 - "ease"
Cohesion: 0.11
Nodes (18): EASE — khám phá thứ tự nhân quả đuôi nặng trên cổ phiếu HOSE, ancestral_inversion_rate(), causal_tail_coeff(), causal_tail_matrix(), _check_binary(), _check_k(), compute_ancestral_distance(), compute_caus_order() (+10 more)

### Community 19 - "sid_order"
Cohesion: 0.14
Nodes (9): _check_dag(), complete_dag_from_order(), d_separated(), sid_order(), structural_intervention_distance(), _valid_adjustment(), random_dag(), test_gpd_table_and_overlap() (+1 more)

### Community 20 - "load_all_raw"
Cohesion: 0.16
Nodes (8): (1) Từ điển dữ liệu, (2) Hồ sơ dữ liệu (data profiling), (3) Tiền xử lý, (5) Tổng hợp & báo cáo PDF, ensure_output_dirs(), load_all_raw(), load_raw(), TestLoading

### Community 21 - "Báo cáo EDA HOSE và VN-Index"
Cohesion: 0.06
Nodes (33): Giao tập mã giữa bốn nguồn cổ phiếu (đồ thị), Phạm vi thời gian và quy mô của năm tệp (đồ thị), Tổng quan giao tập mã và phạm vi thời gian (PNG), Tỷ lệ phiên có dữ liệu của 110 mã (đồ thị), Độ phủ dữ liệu theo mã và năm (PNG), Giá không dương, vi phạm OHLC, khối lượng 0 và biến động lớn (đồ thị), Dồn tụ tại biên độ ±7% (đồ thị), Chất lượng dữ liệu và dồn tụ tại biên độ giá (PNG) (+25 more)

### Community 23 - "benchmark.py"
Cohesion: 0.17
Nodes (12): _benchmark_rep(), _boot_sid(), bootstrap_sid_path(), ease_tail(), _k_exponent_rep(), k_from_exponent(), _pdag2dag(), simulate_setting() (+4 more)

### Community 24 - "rolling_mean_correlation"
Cohesion: 0.11
Nodes (7): PCA, đồng pha thị trường và phụ thuộc đuôi (PNG), PCA, đồng pha thị trường và phụ thuộc đuôi, market_beta(), pca_returns(), rolling_mean_correlation(), tail_codependence(), TestMultivariate

### Community 25 - "step1_data_dictionary"
Cohesion: 0.20
Nodes (10): Quy trình EDA HOSE và VN-Index, Đầu ra EDA PNG, PDF, CSV và LaTeX, Từ điển dữ liệu, Hồ sơ dữ liệu, Tiền xử lý → Parquet, Thống kê mô tả và phân phối, Mùa vụ và xu hướng, Phân tích đa biến (+2 more)

### Community 26 - "Series"
Cohesion: 0.14
Nodes (6): calendar_effect(), drawdown(), event_window_returns(), rolling_hill_alpha(), stl_decomposition(), TestSeasonalityTrend

### Community 27 - "test_parallel.py"
Cohesion: 0.06
Nodes (36): apply_detection_rules(), detection_rates(), _flag(), run_consistency_experiment(), run_violation_experiment(), summarize_accuracy(), _call(), pmap() (+28 more)

### Community 28 - "warnings"
Cohesion: 0.22
Nodes (4): gpd_fit(), _gpd_row(), gpd_table(), intervals_overlap()

### Community 29 - "test_vectorized.py"
Cohesion: 0.16
Nodes (16): DetectorConfig, _k_grid(), select_threshold(), _cases(), _same(), _select_threshold_reference(), _stationary_reference(), test_select_threshold_empty_grid_raises() (+8 more)

### Community 30 - "pipeline_ease.py"
Cohesion: 0.16
Nodes (8): build_datasets(), censoring_masks(), limit_masks(), lower_coexceedance(), stepE1_data(), stepE1_tail_shape(), diamond_example(), simulate_configuration()

### Community 32 - "steps_filters.py"
Cohesion: 0.06
Nodes (36): dependence_tests(), censored_garch_panel(), CensoredGarchResult, fit_censored_garch(), nll(), _fit_pair(), _log_t_std_pdf(), truncated_t_moments() (+28 more)

### Community 36 - "describe_returns"
Cohesion: 0.18
Nodes (4): describe_returns(), stationarity_tests(), TestDescriptive, TestReviewRegressions

### Community 37 - "eda_stats.py"
Cohesion: 0.14
Nodes (5): chi_curve(), fit_distributions(), _fit_student_t(), mann_kendall(), test_chi_curve_independence_and_comonotone()

### Community 38 - "steps_tail.py"
Cohesion: 0.11
Nodes (9): select_universe(), _vn_returns(), _pick_examples(), _plot_tail_examples(), _robust_ylim(), run_tail_detection(), step4d_tail(), step4e_extremal_dependence() (+1 more)

### Community 39 - "compare_tables.py"
Cohesion: 0.23
Nodes (6): compare_dirs(), compare_frames(), main(), parse_overrides(), _read(), _tolerance()

### Community 40 - "test_cli.py"
Cohesion: 0.14
Nodes (10): build_parser(), parse_args(), RunSettings, test_cli_rejects_nonpositive_reps(), test_defaults(), test_explicit_reps_override_quick_and_no_cache(), test_help_lists_every_flag(), test_invalid_arguments_exit_with_error() (+2 more)

### Community 41 - "test_ease_r_parity.py"
Cohesion: 0.13
Nodes (10): good_suite(), linear_scm(), test_clipping_breaks_von_mises(), test_hidden_factor_creates_cross_dependence(), test_hill_matches_pareto(), test_math_label_checker(), _rscript(), _run_r() (+2 more)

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
Cohesion: 0.17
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
Cohesion: 0.22
Nodes (5): main(), _use_utf8_console(), main(), main(), test_legacy_entry_points_forward_flags()

### Community 54 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.67
Nodes (3): Biên giá và đuôi lợi suất HOSE, Tỷ lệ phiên gần trần hoặc sàn theo mã, Hàm sống sót của lợi suất tuyệt đối chuẩn hóa

### Community 55 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.67
Nodes (3): Mô phỏng EASE khi vi phạm giả định, Phân phối tỷ lệ đảo chiều theo kịch bản, Tỷ lệ bật cờ chẩn đoán theo kịch bản

### Community 56 - "unicode_math_to_latex.py"
Cohesion: 0.05
Nodes (38): bad_chars(), is_math(), main(), scan_ipynb(), scan_py(), fix_source(), main(), ascii_text() (+30 more)

### Community 57 - "So khớp phân phối lợi suất VN-Index (PDF)"
Cohesion: 0.33
Nodes (6): So khớp phân phối lợi suất VN-Index (PNG), So khớp phân phối lợi suất VN-Index (PDF), Phân phối Normal Inverse Gaussian (NIG), Đồ thị Q–Q, Phân phối Student-t, Lợi suất log ngày VN-Index

### Community 58 - "run_method_benchmark"
Cohesion: 0.25
Nodes (6): run_k_exponent_sweep(), run_method_benchmark(), summarize_sid(), test_k_sweep_and_unknown_method(), test_method_benchmark_small_grid(), test_method_benchmark_independent_of_n_jobs()

### Community 59 - "Xu hướng và biến động VN-Index (PDF)"
Cohesion: 0.40
Nodes (5): Xu hướng và biến động VN-Index (PNG), Sụt giảm VN-Index từ đỉnh, Xu hướng và biến động VN-Index (PDF), Trung bình động MA50 và MA200, Biến động năm hóa theo cửa sổ

### Community 60 - "steps_robustness.py"
Cohesion: 0.11
Nodes (14): _band(), _vn_returns(), choose_pairs(), ica_lingam_order(), lingam_order(), real_data_orders(), run_ease_all(), stepE2_ease() (+6 more)

### Community 61 - "Phân rã STL theo tháng (PDF)"
Cohesion: 0.50
Nodes (4): Phân rã STL theo tháng (PNG), Phân rã STL theo tháng (PDF), Log VN-Index theo tháng, Log khối lượng theo tháng

### Community 62 - "ndarray"
Cohesion: 0.19
Nodes (10): _all_methods_dags(), _is_acyclic(), method_ease(), method_ica_lingam(), method_pairwise_lingam(), method_random(), method_rank_pc(), _order_dag() (+2 more)

### Community 63 - "steps_explore.py"
Cohesion: 0.31
Nodes (4): _year_axis(), rolling_volatility(), step4b_seasonality_trend(), step4c_multivariate()

### Community 67 - "warehouse/__init__.py"
Cohesion: 0.10
Nodes (20): build_warehouse(), connect(), default_db_path(), ease_universe(), _is_stale(), load_processed(), price_limit_hits(), query() (+12 more)

### Community 68 - "test_api_compat.py"
Cohesion: 0.39
Nodes (4): test_all_old_names_still_exported(), test_shims_reexport_the_package_objects(), test_signatures_only_extended_at_the_end(), test_step_functions_keep_name_through_decorators()

### Community 76 - "diag_plots.py"
Cohesion: 0.10
Nodes (19): 1. Quy tắc ký hiệu: luôn viết LaTeX, 2. Danh mục hình theo giả định → hàm có sẵn (`src/diag_plots.py`), 4. Kiểm tra cuối, Biểu đồ chẩn đoán (dự án Idea3), Bước 0, AssumptionSuite, _annotate_matrix(), _finish() (+11 more)

### Community 78 - "steps_limits.py"
Cohesion: 0.10
Nodes (18): order_agreement(), build_variants(), censor_floor(), _clip_rep(), gamma_lower_matrix(), lower_ranks(), simulate_clipping(), stepL3_estimation() (+10 more)

### Community 79 - "Quy trình EASE trên cổ phiếu HOSE"
Cohesion: 0.40
Nodes (5): Bộ nhớ đệm Monte Carlo EASE, E0 — Lý thuyết, đối chiếu R và tính nhất quán, E1–E3 — Chọn mã HOSE, xếp EASE và độ vững, E4–E6 — Chẩn đoán, mô phỏng vi phạm và tổng hợp, Quy trình EASE trên cổ phiếu HOSE

### Community 80 - "assumptions.py"
Cohesion: 0.15
Nodes (15): assumption_suite(), cross_independence(), _default_ks(), extremal_index_lower(), hill_path(), _ks_exp_pvalue(), _ks_exp_stat(), _left_tail_desc() (+7 more)

### Community 81 - "Chẩn đoán cụm biến động (PDF)"
Cohesion: 0.50
Nodes (4): Chẩn đoán cụm biến động (PNG), Chẩn đoán cụm biến động (PDF), Ljung–Box trên bình phương lợi suất, Tự tương quan lợi suất VN-Index

### Community 82 - "real_data_baselines"
Cohesion: 0.25
Nodes (6): _boot_tail_matrices(), real_data_baselines(), tail_coeff_path(), tail_matrix(), default_block_length(), test_tail_coeff_path_shape_and_ci()

### Community 95 - "create_subplots"
Cohesion: 0.12
Nodes (13): 3. Bố cục, timed_step(), limit_thresholds(), _lingam_feasibility(), stepF1_clustering(), stepF2_timeseries(), stepF3_censored_garch(), stepF4_factors() (+5 more)

### Community 96 - "(4) Phân tích khám phá dữ liệu"
Cohesion: 0.40
Nodes (5): (4) Phân tích khám phá dữ liệu, (4a) Thống kê mô tả & phân phối xác suất, (4b) Mùa vụ & xu hướng, (4c) Phân tích đa biến, (4d) Bộ phát hiện phần đuôi không biến thiên chính quy

### Community 98 - "report_dirs"
Cohesion: 0.40
Nodes (3): log_dir(), report_dirs(), test_quick_reports_go_to_quick_root_only()

### Community 100 - "_to_latex"
Cohesion: 0.67
Nodes (3): latex_escape(), _to_latex(), fmt()

### Community 101 - "pytest"
Cohesion: 0.09
Nodes (12): test_censored_fraction_shape_check(), test_coeff_rejects_nan(), test_short_series_rejected(), TestEase, TestGraph, test_average_ties_hand_computed(), test_common_order_drops_extra_nodes(), test_gamma_lower_rejects_bad_input() (+4 more)

### Community 106 - "diagnose_panel"
Cohesion: 0.18
Nodes (5): compute(), diagnose_panel(), scaling_exponent_path(), TailDiagnosis, test_diagnose_panel_insufficient_rows_keep_position()

### Community 112 - "DataFrame"
Cohesion: 0.16
Nodes (7): chi_matrix(), cluster_order(), coexceedance_counts(), correlation_matrix(), extremogram(), volume_volatility_link(), test_chi_matrix_coexceedance_extremogram_rolling()

## Knowledge Gaps
- **76 isolated node(s):** `idea3`, `Chỉ số cực trị γ và khoảng tin cậy 95% (PNG)`, `Tổng hợp bộ phát hiện biến thiên chính quy (PNG)`, `Beta và phụ thuộc đuôi`, `Tương quan lợi suất và phân cụm phân cấp` (+71 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 614 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **49 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ReportWriter` connect `ReportWriter` to `.save_table`, `test_eda_stats_reporting.py`, `describe_returns`, `steps_tail.py`, `diag_plots.py`, `run_all`, `steps_limits.py`, `eda/report.py`, `steps_robustness.py`, `steps_explore.py`, `pipeline_ease.py`, `create_subplots`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Are the 35 inferred relationships involving `ReportWriter` (e.g. with `_w()` and `stepE6_report()`) actually correct?**
  _`ReportWriter` has 35 INFERRED edges - model-reasoned connections that need verification._
- **What connects `idea3`, `Chỉ số cực trị γ và khoảng tin cậy 95% (PNG)`, `Tổng hợp bộ phát hiện biến thiên chính quy (PNG)` to the rest of the system?**
  _76 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `ReportWriter` be split into smaller, more focused modules?**
  _Cohesion score 0.1349206349206349 - nodes in this community are weakly interconnected._
- **Why does `ease()` connect `ease` to `ReportWriter`, `pandas`, `test_api_compat.py`, `Causal discovery in heavy-tailed models`, `EaseResult`, `diag_plots.py`, `time_direction`, `assumptions.py`, `benchmark.py`, `test_parallel.py`, `steps_robustness.py`, `ndarray`, `create_subplots`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Should `pandas` be split into smaller, more focused modules?**
  _Cohesion score 0.06853146853146853 - nodes in this community are weakly interconnected._
- **Why does `TestCausalTailCoeff` connect `TestCausalTailCoeff` to `pytest`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._