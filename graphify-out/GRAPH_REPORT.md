# Graph Report - Idea3  (2026-12-04)

## Corpus Check
- 145 files · ~170,904 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 490 file(s) not represented in the graph (top: .csv 220, .tex 211, .parquet 31)
- WARNING: 490 of 990 files seen (49%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 2138 nodes · 6278 edges · 156 communities (85 shown, 71 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 215 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `e531871f`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- sem_regression.py
- pandas
- Làm sạch và tính lợi suất
- 10. Kế hoạch TDD (viết test trước; `@pytest.mark.slow` cho test > 5 s)
- Thực nghiệm và chẩn đoán EASE
- Hồ sơ chất lượng dữ liệu
- hill_path
- regular_variation.py
- Causal discovery in heavy-tailed models
- run_violation_experiment
- Kiểm thử bộ phát hiện
- test_data_quality.py
- sid_order
- eda/report.py
- test_filtering.py
- steps_beta.py
- ease.py
- Tổng hợp bộ phát hiện biến thiên chính quy
- create_subplots
- load_all_raw
- Báo cáo EDA HOSE và VN-Index
- benchmark.py
- lambda_max
- step1_data_dictionary
- test_limits_filters.py
- cached_frame
- tail/__init__.py
- test_vectorized.py
- pathlib
- timed_step
- cli.py
- test_parallel.py
- censored_garch.py
- plotting.py
- compare_tables.py
- test_cli.py
- Phân phối mô men lợi suất theo mã (PDF)
- Verdict
- Thực nghiệm và chẩn đoán EASE
- Hiệu ứng lịch giao dịch
- get_logger
- Thực nghiệm và chẩn đoán EASE
- Thực nghiệm và chẩn đoán EASE
- Thực nghiệm và chẩn đoán EASE
- pytest
- Ma trận tương quan Pearson của 110 mã
- tail_recovery.py
- Thực nghiệm và chẩn đoán EASE
- Thực nghiệm và chẩn đoán EASE
- rolling_mean_correlation
- So khớp phân phối lợi suất VN-Index (PDF)
- test_ease_r_parity.py
- Xu hướng và biến động VN-Index (PDF)
- _mc_rep
- Phân rã STL theo tháng (PDF)
- latent_gamma_panel_simulation.py
- factors.py
- test_paper_methods.py
- steps_recover.py
- warehouse/__init__.py
- .save_table
- diag_plots.py
- stationary_bootstrap_indices
- steps_baselines.py
- config.py
- assumptions.py
- Chẩn đoán cụm biến động (PDF)
- numpy
- So sánh chỉ số đuôi trái và đuôi phải
- idea3
- fit_ordered_sem
- steps_tail.py
- fixture
- select_lambda_cv
- ease
- apply_settings
- sys
- TestCausalTailCoeff
- pandas
- test_cgease_pipeline.py
- run_method_benchmark
- causalxtreme_ease.R
- time_direction
- run_cgease_montecarlo
- 10_stg_ohlcv_long.sql
- 11_stg_vnindex.sql
- 10_dim_date.sql
- 11_dim_symbol.sql
- 20_fact_price_daily.sql
- 21_fact_return_daily.sql
- 22_fact_vnindex_daily.sql
- 10_mart_returns_daily.sql
- 20_mart_returns_weekly.sql
- 21_mart_returns_monthly.sql
- 30_mart_liquidity.sql
- 40_mart_price_limit_hits.sql
- left_tail_score
- Kế hoạch triển khai CGEASE — Censored GARCH (3 phân phối) + EASE + SEM tuyến tính + khôi phục $\Gamma$ của lợi suất gốc
- test_assumptions.py
- steps_filter.py
- test_tail_recovery.py
- describe_returns
- report_dirs
- merge_long_sources
- 7. Danh sách file và chữ ký
- TestEase
- (4) Phân tích khám phá dữ liệu
- simulation.py
- limit_tolerance
- TestGraph
- returns_wide
- FigureStyle
- test_c1_old_qq_assumption_would_misplace_floor_hits

## God Nodes (most connected - your core abstractions)
1. `ReportWriter` - 103 edges
2. `create_subplots()` - 79 edges
3. `timed_step()` - 78 edges
4. `panel_label()` - 69 edges
5. `ease()` - 51 edges
6. `pmap()` - 50 edges
7. `cached_frame()` - 38 edges
8. `_w()` - 38 edges
9. `causal_tail_matrix()` - 37 edges
10. `RegularVariationDetector` - 35 edges

## Surprising Connections (you probably didn't know these)
- `Extremal Ancestral Search (EASE)` --semantically_similar_to--> `ease()`  [INFERRED] [semantically similar]
  Paper/1. Causal discovery in heavy-tailed models.pdf → src/causal/ease.py
- `Mã nguồn` --references--> `simulate_censored_garch_scm()`  [INFERRED]
  notebook/CGEASE/README.md → src/causal/simulation.py
- `7.2 Mới — thuật toán thuần` --references--> `fit_ordered_sem()`  [INFERRED]
  .claude/plans/cgease_plan.md → src/causal/sem_regression.py
- `Đồng pha thị trường theo thời gian` --conceptually_related_to--> `rolling_mean_correlation()`  [INFERRED]
  report/pdf/eda/04c_pca_beta_taildep.pdf → src/eda_stats.py
- `ADR-3: Cách khôi phục $\beta^X$ và $\Gamma^X$ — **chỉnh đề xuất ban đầu**` --references--> `ease_order_from_matrix()`  [INFERRED]
  .claude/plans/cgease_plan.md → src/causal/ease.py

## Import Cycles
- 4-file cycle: `src/causal/__init__.py -> src/causal/tail_recovery.py -> src/causal/assumptions.py -> src/causal/experiments.py -> src/causal/__init__.py`

## Hyperedges (group relationships)
- **Ba mặt của chẩn đoán biến thiên chính quy** — report_pdf_eda_eda_report_hill_tail_index, report_pdf_eda_eda_report_moment_tail_index, report_pdf_eda_eda_report_regular_variation_verdict [EXTRACTED 1.00]
- **Ba trường hợp chẩn đoán đuôi** — report_pdf_eda_04d_tail_examples_vnindex, report_pdf_eda_04d_tail_examples_gas, report_pdf_eda_04d_tail_examples_bid [EXTRACTED 1.00]
- **Ba dạng chuỗi cho bộ phát hiện đuôi** — report_pdf_eda_04d_verdict_summary_daily, report_pdf_eda_04d_verdict_summary_ewma, report_pdf_eda_04d_verdict_summary_weekly [EXTRACTED 1.00]

## Communities (156 total, 71 thin omitted)

### Community 0 - "sem_regression.py"
Cohesion: 0.15
Nodes (11): lasso_admm(), lasso_cd(), lasso_fista(), lasso_ista(), lasso_lars(), lasso_sklearn_cd(), _Quad, _result() (+3 more)

### Community 1 - "pandas"
Cohesion: 0.08
Nodes (21): _boot_order(), bootstrap_orders(), censored_tail_fraction(), extremal_independence_test(), extremal_index_intervals(), _extreme_rows(), gamma_matrix_from(), _hill_gamma_columns() (+13 more)

### Community 2 - "Làm sạch và tính lợi suất"
Cohesion: 0.16
Nodes (7): add_returns(), aggregate_returns(), clean_index(), clean_prices(), PreprocessLog, returns_wide(), run_preprocessing()

### Community 3 - "10. Kế hoạch TDD (viết test trước; `@pytest.mark.slow` cho test > 5 s)"
Cohesion: 0.12
Nodes (18): 10. Kế hoạch TDD (viết test trước; `@pytest.mark.slow` cho test > 5 s), _check_side(), _ged_lambda(), _ged_upper_parts(), _log_t_std_pdf(), std_logcdf(), std_logpdf(), std_logsf() (+10 more)

### Community 4 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.07
Nodes (7): Tính nhất quán của EASE trong mô phỏng, Biên độ giá và đuôi lợi suất trên HOSE, Ma trận Ψ̂ và các bước EASE trên dữ liệu HOSE, Độ vững thứ tự EASE theo k và bootstrap khối, Chẩn đoán các giả định EASE trên ba dạng chuỗi, Thí nghiệm Monte Carlo khi vi phạm giả định EASE, Báo cáo EASE trên cổ phiếu HOSE

### Community 5 - "Hồ sơ chất lượng dữ liệu"
Cohesion: 0.11
Nodes (10): coverage_by_symbol(), cross_file_consistency(), ohlc_violation_mask(), profile_all(), profile_long_table(), profile_wide_table(), return_magnitude_histogram(), _simple_returns() (+2 more)

### Community 6 - "hill_path"
Cohesion: 0.10
Nodes (9): Chỉ số cực trị γ và khoảng tin cậy 95% (PNG), Chẩn đoán đuôi của VN-Index, GAS và BID (PNG), Chỉ số cực trị γ và khoảng tin cậy 95%, Chẩn đoán đuôi của VN-Index, GAS và BID, _check_k(), hill_estimator(), hill_path(), moment_estimator() (+1 more)

### Community 7 - "regular_variation.py"
Cohesion: 0.08
Nodes (14): _diagnose_one(), _ell_slope(), _hill_cv(), ks_pareto_distance(), _loglik_exponential(), _loglik_pareto(), _loglik_truncated_lognormal(), moment_asymptotic_variance() (+6 more)

### Community 8 - "Causal discovery in heavy-tailed models"
Cohesion: 0.35
Nodes (11): EASE với nguyên nhân chung ẩn, Ứng dụng EASE cho lưu vực thượng nguồn Danube, Extremal Ancestral Search (EASE), Ước lượng phi tham số hệ số đuôi bằng hạng, Ứng dụng EASE cho EURCHF và cổ phiếu Thụy Sĩ, Hệ số đuôi nhân quả Γ, Causal discovery in heavy-tailed models, Hệ số đuôi nhân quả hai phía Ψ (+3 more)

### Community 9 - "run_violation_experiment"
Cohesion: 0.11
Nodes (17): Bộ nhớ đệm Monte Carlo EASE, E0 — Lý thuyết, đối chiếu R và tính nhất quán, E1–E3 — Chọn mã HOSE, xếp EASE và độ vững, E4–E6 — Chẩn đoán, mô phỏng vi phạm và tổng hợp, Quy trình EASE trên cổ phiếu HOSE, ancestral_inversion_rate(), compute_ancestral_distance(), apply_detection_rules() (+9 more)

### Community 10 - "Kiểm thử bộ phát hiện"
Cohesion: 0.13
Nodes (6): DetectorConfig, RegularVariationDetector, pareto(), TestDetector, TestReturnUtilities, truncated_pareto()

### Community 11 - "test_data_quality.py"
Cohesion: 0.16
Nodes (6): build_field_dictionary(), build_file_dictionary(), FieldSpec, _spec_for(), _summarize_column(), TestDataDictionary

### Community 12 - "sid_order"
Cohesion: 0.15
Nodes (8): get_ancestors(), _check_dag(), d_separated(), sid_order(), structural_intervention_distance(), _valid_adjustment(), _order_metrics(), TestSID

### Community 13 - "eda/report.py"
Cohesion: 0.14
Nodes (16): _writer(), _year_axis(), run_all(), step5_report(), summary_lines_from_tables(), rolling_volatility(), load_processed(), save_processed() (+8 more)

### Community 15 - "test_filtering.py"
Cohesion: 0.12
Nodes (16): filter_panel(), FilteredPanel, _fit_arma(), _fit_column(), fit_univariate(), UnivariateFit, volatility_clustering_tests(), garch_series() (+8 more)

### Community 16 - "steps_beta.py"
Cohesion: 0.17
Nodes (12): demo_node(), fit_main_sem(), _fit_times(), _label_right_edge(), _log_gap(), _problem(), sr_name(), stepC3_paths() (+4 more)

### Community 17 - "ease.py"
Cohesion: 0.16
Nodes (9): EASE — khám phá thứ tự nhân quả đuôi nặng trên cổ phiếu HOSE, causal_tail_coeff(), causal_tail_matrix(), _check_binary(), _check_k(), compute_caus_order(), default_k(), rank_columns() (+1 more)

### Community 19 - "create_subplots"
Cohesion: 0.10
Nodes (15): stepC3_oos(), stepC3_sem(), _lingam_feasibility(), stepF1_clustering(), stepF2_timeseries(), stepF3_censored_garch(), stepF4_factors(), censor_floor() (+7 more)

### Community 20 - "load_all_raw"
Cohesion: 0.16
Nodes (8): (1) Từ điển dữ liệu, (2) Hồ sơ dữ liệu (data profiling), (3) Tiền xử lý, (5) Tổng hợp & báo cáo PDF, ensure_output_dirs(), load_all_raw(), load_raw(), TestLoading

### Community 21 - "Báo cáo EDA HOSE và VN-Index"
Cohesion: 0.06
Nodes (33): Giao tập mã giữa bốn nguồn cổ phiếu (đồ thị), Phạm vi thời gian và quy mô của năm tệp (đồ thị), Tổng quan giao tập mã và phạm vi thời gian (PNG), Tỷ lệ phiên có dữ liệu của 110 mã (đồ thị), Độ phủ dữ liệu theo mã và năm (PNG), Giá không dương, vi phạm OHLC, khối lượng 0 và biến động lớn (đồ thị), Dồn tụ tại biên độ ±7% (đồ thị), Chất lượng dữ liệu và dồn tụ tại biên độ giá (PNG) (+25 more)

### Community 23 - "benchmark.py"
Cohesion: 0.20
Nodes (12): _all_methods_dags(), _boot_sid(), _boot_tail_matrices(), ease_tail(), _is_acyclic(), method_ease(), method_ica_lingam(), method_pairwise_lingam() (+4 more)

### Community 24 - "lambda_max"
Cohesion: 0.16
Nodes (13): center(), compare_lasso_solvers(), lambda_max(), lasso_objective(), lipschitz(), penalized_path(), ridge_closed_form(), test_lipschitz_and_lambda_max() (+5 more)

### Community 25 - "step1_data_dictionary"
Cohesion: 0.20
Nodes (10): Quy trình EDA HOSE và VN-Index, Đầu ra EDA PNG, PDF, CSV và LaTeX, Từ điển dữ liệu, Hồ sơ dữ liệu, Tiền xử lý → Parquet, Thống kê mô tả và phân phối, Mùa vụ và xu hướng, Phân tích đa biến (+2 more)

### Community 26 - "test_limits_filters.py"
Cohesion: 0.09
Nodes (22): tail_constants(), _beta_and_gamma(), common_order(), build_variants(), _clip_rep(), gamma_lower_matrix(), lower_ranks(), simulate_clipping() (+14 more)

### Community 27 - "cached_frame"
Cohesion: 0.05
Nodes (34): CensoredPair, fit_gamma_panel(), _fit_pair_gamma(), fit_profiles(), constrained_fit(), constraint(), objective(), statistic() (+26 more)

### Community 28 - "tail/__init__.py"
Cohesion: 0.22
Nodes (3): gpd_fit(), _gpd_row(), intervals_overlap()

### Community 29 - "test_vectorized.py"
Cohesion: 0.18
Nodes (16): stationary_bootstrap_indices(), _k_grid(), select_threshold(), _cases(), _same(), _select_threshold_reference(), _stationary_reference(), test_select_threshold_empty_grid_raises() (+8 more)

### Community 31 - "pathlib"
Cohesion: 0.09
Nodes (20): fix_source(), main(), ascii_text(), _cmd(), convert_ipynb(), convert_py(), convert_string_literal(), lit() (+12 more)

### Community 32 - "timed_step"
Cohesion: 0.07
Nodes (30): timed_step(), _band(), make_writer(), _math_vars(), _w(), assumption_synthesis(), run_all(), stepE6_report() (+22 more)

### Community 35 - "cli.py"
Cohesion: 0.20
Nodes (6): main(), _use_utf8_console(), main(), main(), test_help_lists_every_flag(), test_legacy_entry_points_forward_flags()

### Community 36 - "test_parallel.py"
Cohesion: 0.08
Nodes (29): _call(), pmap(), resolve_n_jobs(), compute(), gpd_table(), diagnose_panel(), _real_like(), _returns() (+21 more)

### Community 37 - "censored_garch.py"
Cohesion: 0.10
Nodes (17): 12. Thứ tự triển khai (mỗi bước nhỏ, có test chạy được), 2. Phi chức năng, censored_garch_panel(), CensoredGarchResult, _check_dist(), fit_censored_garch(), nll(), fit_garch_panel() (+9 more)

### Community 38 - "plotting.py"
Cohesion: 0.11
Nodes (10): annotate_bars(), _cmap(), finalize_figure(), make_scatter(), make_trend(), _place_panel_labels(), _split_words(), _tidy_log_axes() (+2 more)

### Community 39 - "compare_tables.py"
Cohesion: 0.23
Nodes (6): compare_dirs(), compare_frames(), main(), parse_overrides(), _read(), _tolerance()

### Community 40 - "test_cli.py"
Cohesion: 0.14
Nodes (9): build_parser(), parse_args(), RunSettings, test_cli_rejects_nonpositive_reps(), test_defaults(), test_explicit_reps_override_quick_and_no_cache(), test_invalid_arguments_exit_with_error(), test_main_runs_both_pipelines_and_writes_timings() (+1 more)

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

### Community 50 - "pytest"
Cohesion: 0.12
Nodes (20): ged_scale(), _quad_moments(), recovery_fits(), reference_series(), simulate_garch(), test_bic_aic_raise_when_nobs_not_positive(), test_g01_t_regression_matches_pre_change_reference(), test_g02_truncated_ged_matches_quad() (+12 more)

### Community 53 - "tail_recovery.py"
Cohesion: 0.11
Nodes (16): beta_x_aggregate(), beta_x_path(), model_implied_gamma(), recovered_orders(), scale_ratios(), sem_noise(), simulate_x_from_sem(), total_effects() (+8 more)

### Community 54 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.67
Nodes (3): Biên giá và đuôi lợi suất HOSE, Tỷ lệ phiên gần trần hoặc sàn theo mã, Hàm sống sót của lợi suất tuyệt đối chuẩn hóa

### Community 55 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.67
Nodes (3): Mô phỏng EASE khi vi phạm giả định, Phân phối tỷ lệ đảo chiều theo kịch bản, Tỷ lệ bật cờ chẩn đoán theo kịch bản

### Community 56 - "rolling_mean_correlation"
Cohesion: 0.14
Nodes (5): PCA, đồng pha thị trường và phụ thuộc đuôi (PNG), PCA, đồng pha thị trường và phụ thuộc đuôi, cluster_order(), pca_returns(), TestMultivariate

### Community 57 - "So khớp phân phối lợi suất VN-Index (PDF)"
Cohesion: 0.33
Nodes (6): So khớp phân phối lợi suất VN-Index (PNG), So khớp phân phối lợi suất VN-Index (PDF), Phân phối Normal Inverse Gaussian (NIG), Đồ thị Q–Q, Phân phối Student-t, Lợi suất log ngày VN-Index

### Community 58 - "test_ease_r_parity.py"
Cohesion: 0.26
Nodes (4): _rscript(), _run_r(), test_matches_r(), test_matches_r_with_ties()

### Community 59 - "Xu hướng và biến động VN-Index (PDF)"
Cohesion: 0.40
Nodes (5): Xu hướng và biến động VN-Index (PNG), Sụt giảm VN-Index từ đỉnh, Xu hướng và biến động VN-Index (PDF), Trung bình động MA50 và MA200, Biến động năm hóa theo cửa sổ

### Community 60 - "_mc_rep"
Cohesion: 0.16
Nodes (9): ancestral_tau(), _mc_rep(), compute(), _std(), student_t_tail_constant(), true_noise_scales(), true_tail_constants(), test_c3_ancestral_tau_values() (+1 more)

### Community 61 - "Phân rã STL theo tháng (PDF)"
Cohesion: 0.50
Nodes (4): Phân rã STL theo tháng (PNG), Phân rã STL theo tháng (PDF), Log VN-Index theo tháng, Log khối lượng theo tháng

### Community 62 - "latent_gamma_panel_simulation.py"
Cohesion: 0.13
Nodes (15): ease_order_from_matrix(), _evaluate_order(), _fit_panel_pair(), _panel_lag(), run_panel_pilot(), compute(), clip_sample(), _pair_replication() (+7 more)

### Community 63 - "factors.py"
Cohesion: 0.24
Nodes (9): fa_residuals(), factor_residuals(), FactorResult, loo_market_residuals(), marchenko_pastur_count(), pca_residuals(), _result(), _standardize() (+1 more)

### Community 64 - "test_paper_methods.py"
Cohesion: 0.15
Nodes (12): method_rank_pc(), _pdag2dag(), simulate_setting(), to_uniform_margins(), test_consensus_dag_cycle_at_08_resolved_by_order(), test_consensus_dag_transitive_reduction(), test_gpd_recovers_shape(), test_gpd_table_and_overlap() (+4 more)

### Community 65 - "steps_recover.py"
Cohesion: 0.21
Nodes (6): SemFit, _edge_pairs(), _matched_variant(), stepC4_beta_x(), stepC4_gamma_x(), stepC4_orders()

### Community 67 - "warehouse/__init__.py"
Cohesion: 0.08
Nodes (26): CGEASE — Censored GARCH + EASE + SEM tuyến tính trên cổ phiếu HOSE, Dựng và chạy, Lưu ý diễn giải, Mã nguồn, So sánh các giai đoạn căng thẳng, Thời gian chạy (đo thật; đệm trống / đệm sẵn), build_warehouse(), connect() (+18 more)

### Community 68 - ".save_table"
Cohesion: 0.11
Nodes (10): build_combined_pdf(), latex_escape(), ReportWriter, table_page(), text_page(), _to_latex(), fmt(), _validate_name() (+2 more)

### Community 76 - "diag_plots.py"
Cohesion: 0.15
Nodes (12): AssumptionSuite, _annotate_matrix(), _finish(), _logp(), plot_noise_independence(), plot_noise_regular_variation(), plot_order_agreement(), plot_suite_comparison() (+4 more)

### Community 77 - "stationary_bootstrap_indices"
Cohesion: 0.16
Nodes (11): bootstrap_sid_path(), _k_exponent_rep(), k_from_exponent(), real_data_baselines(), run_k_exponent_sweep(), summarize_sid(), tail_coeff_path(), default_block_length() (+3 more)

### Community 78 - "steps_baselines.py"
Cohesion: 0.18
Nodes (9): _fit_z(), _grouped_box(), paired_scenario_effect(), paired_vs_method(), _real_orders(), stepC5_montecarlo(), stepC5_real_baselines(), stepC5_summary() (+1 more)

### Community 79 - "config.py"
Cohesion: 0.19
Nodes (3): calendar(), _isolated_interim(), tiny_raw()

### Community 80 - "assumptions.py"
Cohesion: 0.14
Nodes (14): assumption_suite(), cross_independence(), _default_ks(), extremal_index_lower(), hill_path(), _ks_exp_pvalue(), _ks_exp_stat(), _left_tail_desc() (+6 more)

### Community 81 - "Chẩn đoán cụm biến động (PDF)"
Cohesion: 0.50
Nodes (4): Chẩn đoán cụm biến động (PNG), Chẩn đoán cụm biến động (PDF), Ljung–Box trên bình phương lợi suất, Tự tương quan lợi suất VN-Index

### Community 82 - "numpy"
Cohesion: 0.12
Nodes (18): edge_metrics(), _edges(), make_problem(), problem(), test_constant_columns_raise_clear_error(), test_one_constant_column_among_others_still_runs(), test_s04_lambda_above_max_gives_zero(), test_s05_lasso_equals_sklearn() (+10 more)

### Community 95 - "fit_ordered_sem"
Cohesion: 0.16
Nodes (7): fit_ordered_sem(), _fit_penalized(), _ols_hc3(), oos_r2(), test_oos_r2_skips_folds_with_constant_target(), test_oos_r2_table(), test_s09_other_lasso_solvers_agree_with_sklearn()

### Community 96 - "steps_tail.py"
Cohesion: 0.14
Nodes (7): _vn_returns(), _pick_examples(), _plot_tail_examples(), _robust_ylim(), run_tail_detection(), step4e_extremal_dependence(), categorical_colors()

### Community 97 - "fixture"
Cohesion: 0.20
Nodes (7): bundle(), _garch_series_with_varying_threshold(), mini(), test_c7_zero_block_does_not_drive_tail_score(), varying_fit(), writer(), zmini()

### Community 98 - "select_lambda_cv"
Cohesion: 0.22
Nodes (5): LambdaSelection, select_lambda_bic(), select_lambda_cv(), time_series_folds(), test_s08_time_series_folds_have_no_leakage()

### Community 99 - "ease"
Cohesion: 0.08
Nodes (18): 6.3 $\Gamma^L$ và EASE, ease(), EaseResult, order_agreement(), precedence_matrix(), complete_dag_from_order(), ease_order(), stepC2_orders() (+10 more)

### Community 105 - "sys"
Cohesion: 0.21
Nodes (5): main(), md(), notebook(), main(), notebook()

### Community 112 - "pandas"
Cohesion: 0.06
Nodes (23): calendar_effect(), chi_curve(), chi_matrix(), coexceedance_counts(), correlation_matrix(), dependence_tests(), drawdown(), event_window_returns() (+15 more)

### Community 113 - "test_cgease_pipeline.py"
Cohesion: 0.11
Nodes (19): _has(), _sim(), test_c2_gamma_bootstrap_shapes_and_reproducible(), test_c2_z_variants_keys_alignment(), test_c3_demo_node_is_last_in_order(), test_g7_recover_steps_reject_fit_from_other_variant(), test_garch_scale_paths_unconditional_variance(), test_p01_b_true_matches_variance_standardisation() (+11 more)

### Community 115 - "run_method_benchmark"
Cohesion: 0.25
Nodes (4): _benchmark_rep(), run_method_benchmark(), test_method_benchmark_small_grid(), test_method_benchmark_replays_worker_warnings()

### Community 118 - "time_direction"
Cohesion: 0.28
Nodes (5): lagged_matrix(), simulate_ar(), time_direction(), test_lagged_matrix_does_not_bridge_gaps(), test_time_direction_ar_positive_control()

### Community 119 - "run_cgease_montecarlo"
Cohesion: 0.25
Nodes (5): run_cgease_montecarlo(), mc_censored(), test_c2_montecarlo_common_random_numbers_pair_scenarios(), test_c4_mc_cache_validate_rejects_wrong_reps(), test_p04_montecarlo_reproducible_by_seed_and_no_censor_skips_plain()

### Community 134 - "left_tail_score"
Cohesion: 0.19
Nodes (8): left_tail_score(), per_obs_loglik(), qq_points(), _shape(), tail_criteria(), test_c1_qq_uses_pit_and_matches_diagonal_with_time_varying_threshold(), test_c7_left_tail_score_and_selection(), test_c7_per_obs_loglik_sums_to_fit_loglik()

### Community 135 - "Kế hoạch triển khai CGEASE — Censored GARCH (3 phân phối) + EASE + SEM tuyến tính + khôi phục $\Gamma$ của lợi suất gốc"
Cohesion: 0.06
Nodes (32): 01_loc_censored_garch.ipynb (C1), 02_gamma_ease_tren_Z.ipynb (C2), 03_beta_Z_ols_ridge_lasso.ipynb (C3), 04_khoi_phuc_X.ipynb (C4), 05_baselines_montecarlo.ipynb (C5), 0. Giả định (ghi rõ vì không có số liệu chính xác), 11. Rủi ro (risk register), 13. Tiêu chí nghiệm thu (+24 more)

### Community 136 - "test_assumptions.py"
Cohesion: 0.21
Nodes (7): good_suite(), linear_scm(), test_clipping_breaks_von_mises(), test_garch_noise_flagged_serially_dependent(), test_hidden_factor_creates_cross_dependence(), test_hill_matches_pareto(), test_math_label_checker()

### Community 137 - "steps_filter.py"
Cohesion: 0.07
Nodes (33): limits(), load_cgease_data(), make_writer(), _w(), gamma_bootstrap(), _mat_axis(), stepC2_bootstrap(), stepC2_gamma() (+25 more)

### Community 138 - "test_tail_recovery.py"
Cohesion: 0.16
Nodes (18): random_dag(), theoretical_gamma(), _offdiag_maxerr(), _signed_b(), t_tail_const(), test_r04_dominant_only_drops_light_tail_terms(), test_r04_dominant_only_keeps_negative_term_when_right_tail_heavier(), test_r04_hand_example_positive_coefficient() (+10 more)

### Community 140 - "report_dirs"
Cohesion: 0.33
Nodes (4): log_dir(), report_dirs(), test_config_cgease_dirs_and_seed(), test_quick_reports_go_to_quick_root_only()

### Community 142 - "7. Danh sách file và chữ ký"
Cohesion: 0.40
Nodes (5): 7.1 Sửa, 7.2 Mới — thuật toán thuần, 7.3 Mới — package báo cáo `src/cgease/`, 7.4 Script và notebook, 7. Danh sách file và chữ ký

### Community 144 - "(4) Phân tích khám phá dữ liệu"
Cohesion: 0.40
Nodes (5): (4) Phân tích khám phá dữ liệu, (4a) Thống kê mô tả & phân phối xác suất, (4b) Mùa vụ & xu hướng, (4c) Phân tích đa biến, (4d) Bộ phát hiện phần đuôi không biến thiên chính quy

### Community 145 - "simulation.py"
Cohesion: 0.07
Nodes (21): 6.7 Monte Carlo có ground truth, add_random_confounders(), broken_hockeystick(), CensoredScmSample, garch_scale_paths(), garch_volatility(), linear_scm(), nonlinear_scm() (+13 more)

## Knowledge Gaps
- **76 isolated node(s):** `idea3`, `Bộ nhớ đệm Monte Carlo EASE`, `E0 — Lý thuyết, đối chiếu R và tính nhất quán`, `E1–E3 — Chọn mã HOSE, xếp EASE và độ vững`, `E4–E6 — Chẩn đoán, mô phỏng vi phạm và tổng hợp` (+71 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 838 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **71 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ReportWriter` connect `.save_table` to `timed_step`, `steps_recover.py`, `steps_tail.py`, `ease`, `fixture`, `censored_garch.py`, `steps_filter.py`, `diag_plots.py`, `eda/report.py`, `steps_baselines.py`, `steps_beta.py`, `test_cgease_pipeline.py`, `create_subplots`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._
- **Are the 31 inferred relationships involving `ReportWriter` (e.g. with `2. Phi chức năng` and `_w()`) actually correct?**
  _`ReportWriter` has 31 INFERRED edges - model-reasoned connections that need verification._
- **What connects `idea3`, `Bộ nhớ đệm Monte Carlo EASE`, `E0 — Lý thuyết, đối chiếu R và tính nhất quán` to the rest of the system?**
  _76 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `pandas` be split into smaller, more focused modules?**
  _Cohesion score 0.08245981830887492 - nodes in this community are weakly interconnected._
- **Why does `EaseResult` connect `ease` to `timed_step`, `ease.py`, `.position`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Should `10. Kế hoạch TDD (viết test trước; `@pytest.mark.slow` cho test > 5 s)` be split into smaller, more focused modules?**
  _Cohesion score 0.11576354679802955 - nodes in this community are weakly interconnected._
- **Why does `ease()` connect `ease` to `pandas`, `Kế hoạch triển khai CGEASE — Censored GARCH (3 phân phối) + EASE + SEM tuyến tính + khôi phục $\Gamma$ của lợi suất gốc`, `Causal discovery in heavy-tailed models`, `run_violation_experiment`, `steps_filter.py`, `ease.py`, `create_subplots`, `benchmark.py`, `test_limits_filters.py`, `pathlib`, `timed_step`, `test_parallel.py`, `_mc_rep`, `latent_gamma_panel_simulation.py`, `diag_plots.py`, `stationary_bootstrap_indices`, `steps_baselines.py`, `assumptions.py`, `time_direction`?**
  _High betweenness centrality (0.016) - this node is a cross-community bridge._