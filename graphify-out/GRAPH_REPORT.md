# Graph Report - Idea3  (2026-12-05)

## Corpus Check
- 163 files · ~198,939 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 520 file(s) not represented in the graph (top: .csv 230, .tex 221, .parquet 39)
- WARNING: 520 of 1060 files seen (49%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 2440 nodes · 7265 edges · 176 communities (98 shown, 78 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 341 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `0ea78cfc`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- sem_regression.py
- pandas
- Làm sạch và tính lợi suất
- 10. Kế hoạch TDD (viết test trước; `@pytest.mark.slow` cho test > 5 s)
- Thực nghiệm và chẩn đoán EASE
- Hồ sơ chất lượng dữ liệu
- Chẩn đoán đuôi của VN-Index, GAS và BID
- .diagnose
- Causal discovery in heavy-tailed models
- run_violation_experiment
- Kiểm thử bộ phát hiện
- test_data_quality.py
- sid_order
- eda/report.py
- test_filtering.py
- steps_beta.py
- pytest
- Tổng hợp bộ phát hiện biến thiên chính quy
- left_tail_score
- load_all_raw
- Báo cáo EDA HOSE và VN-Index
- test_sem_regression.py
- test_regime_power.py
- step1_data_dictionary
- numpy
- latent_gamma_profile.py
- parallel.py
- test_vectorized.py
- cache.py
- pathlib
- ease/__init__.py
- cli.py
- test_parallel.py
- CensoredGarchResult
- pandas
- compare_tables.py
- test_cli.py
- test_cgease_stress.py
- Phân phối mô men lợi suất theo mã (PDF)
- regular_variation.py
- Thực nghiệm và chẩn đoán EASE
- Hiệu ứng lịch giao dịch
- get_logger
- Thực nghiệm và chẩn đoán EASE
- Thực nghiệm và chẩn đoán EASE
- Thực nghiệm và chẩn đoán EASE
- pytest
- Ma trận tương quan Pearson của 110 mã
- ease
- Thực nghiệm và chẩn đoán EASE
- Thực nghiệm và chẩn đoán EASE
- Series
- So khớp phân phối lợi suất VN-Index (PDF)
- causal/__init__.py
- Xu hướng và biến động VN-Index (PDF)
- RegimeLabels
- Phân rã STL theo tháng (PDF)
- latent_gamma_panel_simulation.py
- factors.py
- Kế hoạch triển khai P0 - P2: chế độ thị trường cho EASE
- regime.py
- warehouse/__init__.py
- ReportWriter
- create_subplots
- compare_regimes
- eda_stats.py
- fit_filter_bundle
- report_dirs
- Chẩn đoán cụm biến động (PDF)
- fit_ordered_sem
- So sánh chỉ số đuôi trái và đuôi phải
- idea3
- regime_power.py
- ease
- test_ease_r_parity.py
- DataFrame
- rolling_mean_correlation
- cache_path
- sys
- TestCausalTailCoeff
- assumptions.py
- test_cgease_pipeline.py
- eda_stats.py
- causalxtreme_ease.R
- benchmark.py
- pmap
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
- select_lambda_cv
- Kế hoạch triển khai CGEASE — Censored GARCH (3 phân phối) + EASE + SEM tuyến tính + khôi phục $\Gamma$ của lợi suất gốc
- market_beta
- pandas
- run_cgease_montecarlo
- _NullWriter
- plotting.py
- oos_r2
- describe_returns
- std_cdf
- 6. Đặc tả toán học
- simulate_censored_garch_scm
- limit_tolerance
- (4) Phân tích khám phá dữ liệu
- fixture
- _tail_diagnostics
- experiments.py
- B. Đề xuất tự động hoá Claude Code
- _StubWriter
- test_limits_filters.py
- steps_stress.py
- 6. Chữ ký hàm (kiểu dữ liệu, biên, lỗi)
- make_problem
- benjamini_hochberg
- EaseResult
- logging.py
- TestGraph
- intervals_overlap
- moment_estimator
- _tau_h0_pvalues
- run

## God Nodes (most connected - your core abstractions)
1. `ReportWriter` - 109 edges
2. `create_subplots()` - 84 edges
3. `timed_step()` - 82 edges
4. `panel_label()` - 69 edges
5. `compare_regimes()` - 57 edges
6. `ease()` - 53 edges
7. `pmap()` - 53 edges
8. `causal_tail_matrix()` - 46 edges
9. `_w()` - 42 edges
10. `cached_frame()` - 40 edges

## Surprising Connections (you probably didn't know these)
- `Extremal Ancestral Search (EASE)` --semantically_similar_to--> `ease()`  [INFERRED] [semantically similar]
  Paper/1. Causal discovery in heavy-tailed models.pdf → src/causal/ease.py
- `ADR-3: Thống kê so sánh và cách ghép mẫu con` --references--> `spell_block_bootstrap()`  [INFERRED]
  .claude/plans/regime_plan.md → src/causal/regime.py
- `Mã nguồn` --references--> `simulate_censored_garch_scm()`  [INFERRED]
  notebook/CGEASE/README.md → src/causal/simulation.py
- `7.2 Mới — thuật toán thuần` --references--> `fit_ordered_sem()`  [INFERRED]
  .claude/plans/cgease_plan.md → src/causal/sem_regression.py
- `Lưu ý diễn giải` --references--> `limits()`  [INFERRED]
  notebook/CGEASE/README.md → src/cgease/common.py

## Import Cycles
- 4-file cycle: `src/causal/__init__.py -> src/causal/tail_recovery.py -> src/causal/assumptions.py -> src/causal/experiments.py -> src/causal/__init__.py`

## Hyperedges (group relationships)
- **Ba mặt của chẩn đoán biến thiên chính quy** — report_pdf_eda_eda_report_hill_tail_index, report_pdf_eda_eda_report_moment_tail_index, report_pdf_eda_eda_report_regular_variation_verdict [EXTRACTED 1.00]
- **Ba trường hợp chẩn đoán đuôi** — report_pdf_eda_04d_tail_examples_vnindex, report_pdf_eda_04d_tail_examples_gas, report_pdf_eda_04d_tail_examples_bid [EXTRACTED 1.00]
- **Ba dạng chuỗi cho bộ phát hiện đuôi** — report_pdf_eda_04d_verdict_summary_daily, report_pdf_eda_04d_verdict_summary_ewma, report_pdf_eda_04d_verdict_summary_weekly [EXTRACTED 1.00]

## Communities (176 total, 78 thin omitted)

### Community 0 - "sem_regression.py"
Cohesion: 0.15
Nodes (11): lasso_admm(), lasso_cd(), lasso_fista(), lasso_ista(), lasso_lars(), lasso_sklearn_cd(), _ols_hc3(), _Quad (+3 more)

### Community 1 - "pandas"
Cohesion: 0.08
Nodes (23): _boot_order(), bootstrap_orders(), censored_tail_fraction(), extremal_independence_test(), extremal_index_intervals(), _extreme_rows(), gamma_matrix_from(), _hill_gamma_columns() (+15 more)

### Community 2 - "Làm sạch và tính lợi suất"
Cohesion: 0.14
Nodes (9): add_returns(), aggregate_returns(), clean_index(), clean_prices(), merge_long_sources(), PreprocessLog, returns_wide(), run_preprocessing() (+1 more)

### Community 3 - "10. Kế hoạch TDD (viết test trước; `@pytest.mark.slow` cho test > 5 s)"
Cohesion: 0.13
Nodes (15): _check_side(), nll(), _ged_lambda(), _ged_upper_parts(), _log_t_std_pdf(), std_logcdf(), std_logpdf(), std_logsf() (+7 more)

### Community 4 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.07
Nodes (7): Tính nhất quán của EASE trong mô phỏng, Biên độ giá và đuôi lợi suất trên HOSE, Ma trận Ψ̂ và các bước EASE trên dữ liệu HOSE, Độ vững thứ tự EASE theo k và bootstrap khối, Chẩn đoán các giả định EASE trên ba dạng chuỗi, Thí nghiệm Monte Carlo khi vi phạm giả định EASE, Báo cáo EASE trên cổ phiếu HOSE

### Community 5 - "Hồ sơ chất lượng dữ liệu"
Cohesion: 0.11
Nodes (10): coverage_by_symbol(), cross_file_consistency(), ohlc_violation_mask(), profile_all(), profile_long_table(), profile_wide_table(), return_magnitude_histogram(), _simple_returns() (+2 more)

### Community 7 - ".diagnose"
Cohesion: 0.11
Nodes (10): _diagnose_one(), _ell_slope(), _hill_cv(), _k_grid(), _loglik_exponential(), _loglik_pareto(), _loglik_truncated_lognormal(), TailDiagnosis (+2 more)

### Community 8 - "Causal discovery in heavy-tailed models"
Cohesion: 0.35
Nodes (11): EASE với nguyên nhân chung ẩn, Ứng dụng EASE cho lưu vực thượng nguồn Danube, Extremal Ancestral Search (EASE), Ước lượng phi tham số hệ số đuôi bằng hạng, Ứng dụng EASE cho EURCHF và cổ phiếu Thụy Sĩ, Hệ số đuôi nhân quả Γ, Causal discovery in heavy-tailed models, Hệ số đuôi nhân quả hai phía Ψ (+3 more)

### Community 9 - "run_violation_experiment"
Cohesion: 0.19
Nodes (7): apply_detection_rules(), detection_rates(), _flag(), run_violation_experiment(), summarize_accuracy(), test_experiment_tables(), test_run_violation_experiment_independent_of_n_jobs()

### Community 10 - "Kiểm thử bộ phát hiện"
Cohesion: 0.17
Nodes (4): RegularVariationDetector, pareto(), TestDetector, truncated_pareto()

### Community 11 - "test_data_quality.py"
Cohesion: 0.16
Nodes (6): build_field_dictionary(), build_file_dictionary(), FieldSpec, _spec_for(), _summarize_column(), TestDataDictionary

### Community 12 - "sid_order"
Cohesion: 0.14
Nodes (9): 6.7 Monte Carlo có ground truth, get_ancestors(), _check_dag(), d_separated(), sid_order(), structural_intervention_distance(), _valid_adjustment(), random_dag() (+1 more)

### Community 13 - "eda/report.py"
Cohesion: 0.09
Nodes (24): timed_step(), _vn_returns(), _writer(), _year_axis(), run_all(), step5_report(), summary_lines_from_tables(), rolling_volatility() (+16 more)

### Community 15 - "test_filtering.py"
Cohesion: 0.12
Nodes (16): filter_panel(), FilteredPanel, _fit_arma(), _fit_column(), fit_univariate(), UnivariateFit, volatility_clustering_tests(), garch_series() (+8 more)

### Community 16 - "steps_beta.py"
Cohesion: 0.15
Nodes (14): demo_node(), fit_main_sem(), _fit_times(), _label_right_edge(), _log_gap(), _problem(), sr_name(), stepC3_oos() (+6 more)

### Community 17 - "pytest"
Cohesion: 0.13
Nodes (30): 7.2 P1 - `test/test_regime.py`, test_short_series_rejected(), _labels(), _member(), _rv_series(), _spells(), test_block_subsample_properties(), test_compare_delta_is_calibrated_under_h0() (+22 more)

### Community 19 - "left_tail_score"
Cohesion: 0.19
Nodes (8): left_tail_score(), per_obs_loglik(), qq_points(), _shape(), tail_criteria(), test_c1_qq_uses_pit_and_matches_diagonal_with_time_varying_threshold(), test_c7_left_tail_score_and_selection(), test_c7_per_obs_loglik_sums_to_fit_loglik()

### Community 20 - "load_all_raw"
Cohesion: 0.15
Nodes (8): (1) Từ điển dữ liệu, (2) Hồ sơ dữ liệu (data profiling), (3) Tiền xử lý, (5) Tổng hợp & báo cáo PDF, ensure_output_dirs(), load_all_raw(), load_raw(), TestLoading

### Community 21 - "Báo cáo EDA HOSE và VN-Index"
Cohesion: 0.06
Nodes (33): Giao tập mã giữa bốn nguồn cổ phiếu (đồ thị), Phạm vi thời gian và quy mô của năm tệp (đồ thị), Tổng quan giao tập mã và phạm vi thời gian (PNG), Tỷ lệ phiên có dữ liệu của 110 mã (đồ thị), Độ phủ dữ liệu theo mã và năm (PNG), Giá không dương, vi phạm OHLC, khối lượng 0 và biến động lớn (đồ thị), Dồn tụ tại biên độ ±7% (đồ thị), Chất lượng dữ liệu và dồn tụ tại biên độ giá (PNG) (+25 more)

### Community 23 - "test_sem_regression.py"
Cohesion: 0.12
Nodes (20): center(), compare_lasso_solvers(), lambda_max(), lasso_objective(), lipschitz(), penalized_path(), ridge_closed_form(), test_lipschitz_and_lambda_max() (+12 more)

### Community 24 - "test_regime_power.py"
Cohesion: 0.07
Nodes (32): 7.3 P2 - `test/test_regime_power.py`, 7.4 Kiểm nhãn toán - `test/test_regime_labels_math.py`, 7. Danh sách test (TDD), _power_rep(), run_power_preset(), run_regime_power(), compute(), summarize_power() (+24 more)

### Community 25 - "step1_data_dictionary"
Cohesion: 0.20
Nodes (10): Quy trình EDA HOSE và VN-Index, Đầu ra EDA PNG, PDF, CSV và LaTeX, Từ điển dữ liệu, Hồ sơ dữ liệu, Tiền xử lý → Parquet, Thống kê mô tả và phân phối, Mùa vụ và xu hướng, Phân tích đa biến (+2 more)

### Community 26 - "numpy"
Cohesion: 0.10
Nodes (35): edge_metrics(), linear_scm(), random_coeff(), simulate_censored_garch_scm(), simulate_noise(), theoretical_gamma(), _beta_and_gamma(), diamond_example() (+27 more)

### Community 27 - "latent_gamma_profile.py"
Cohesion: 0.10
Nodes (15): CensoredPair, fit_gamma_panel(), _fit_pair_gamma(), fit_profiles(), constrained_fit(), constraint(), objective(), statistic() (+7 more)

### Community 29 - "test_vectorized.py"
Cohesion: 0.18
Nodes (15): ks_pareto_distance(), select_threshold(), _cases(), _same(), _select_threshold_reference(), _stationary_reference(), test_select_threshold_empty_grid_raises(), test_select_threshold_matches_reference() (+7 more)

### Community 30 - "cache.py"
Cohesion: 0.11
Nodes (16): _atomic_write(), cache_key(), cached_frame(), data_fingerprint(), _jsonable(), _compute_factory(), test_cli_rejects_nonpositive_reps(), test_corrupt_cache_is_recomputed() (+8 more)

### Community 31 - "pathlib"
Cohesion: 0.08
Nodes (21): fix_source(), main(), ascii_text(), _cmd(), convert_ipynb(), convert_py(), convert_string_literal(), lit() (+13 more)

### Community 32 - "ease/__init__.py"
Cohesion: 0.08
Nodes (24): load_cgease_data(), make_writer(), _math_vars(), _w(), assumption_synthesis(), run_all(), stepE6_report(), _offsets() (+16 more)

### Community 35 - "cli.py"
Cohesion: 0.20
Nodes (6): main(), _use_utf8_console(), main(), main(), test_help_lists_every_flag(), test_legacy_entry_points_forward_flags()

### Community 36 - "test_parallel.py"
Cohesion: 0.11
Nodes (22): run_consistency_experiment(), resolve_n_jobs(), student_t_df_by_symbol(), gpd_table(), _real_like(), _returns(), test_bootstrap_orders_independent_of_n_jobs(), test_bootstrap_sid_path_independent_of_n_jobs() (+14 more)

### Community 37 - "CensoredGarchResult"
Cohesion: 0.12
Nodes (14): 10. Kế hoạch TDD (viết test trước; `@pytest.mark.slow` cho test > 5 s), 12. Thứ tự triển khai (mỗi bước nhỏ, có test chạy được), 2. Phi chức năng, ADR-1: Tổng quát hoá `censored_garch.py` theo tham số `dist`, censored_garch_panel(), CensoredGarchResult, _check_dist(), fit_censored_garch() (+6 more)

### Community 38 - "pandas"
Cohesion: 0.16
Nodes (9): build_variants(), censor_floor(), simulate_clipping(), stepL1_limit_hits(), stepL3_estimation(), stepL4_results(), returns_wide(), test_build_variants_drops_limit_days() (+1 more)

### Community 39 - "compare_tables.py"
Cohesion: 0.23
Nodes (6): compare_dirs(), compare_frames(), main(), parse_overrides(), _read(), _tolerance()

### Community 40 - "test_cli.py"
Cohesion: 0.15
Nodes (8): build_parser(), parse_args(), RunSettings, test_defaults(), test_explicit_reps_override_quick_and_no_cache(), test_invalid_arguments_exit_with_error(), test_main_runs_both_pipelines_and_writes_timings(), test_parse_n_jobs_and_quick()

### Community 41 - "test_cgease_stress.py"
Cohesion: 0.16
Nodes (15): 7.1 P0 - `test/test_cgease_stress.py`, test_c6_beta_delta_shape(), test_c6_comparisons_table_layout(), test_c6_delta_matches_direct_computation(), test_c6_equal_n_and_same_k(), test_c6_rejects_bad_inputs(), test_c6_rejects_sem_fitted_on_raw_x(), test_c6_reproducible_and_seed_sensitive() (+7 more)

### Community 42 - "Phân phối mô men lợi suất theo mã (PDF)"
Cohesion: 0.33
Nodes (6): Phân phối mô men lợi suất theo mã (PNG), Rủi ro và lợi suất năm hóa theo mã, Độ nhọn vượt chuẩn, Phân phối mô men lợi suất theo mã (PDF), Tỷ lệ chạm biên độ ±7%, Độ lệch lợi suất theo mã

### Community 43 - "regular_variation.py"
Cohesion: 0.12
Nodes (6): compute(), DetectorConfig, diagnose_panel(), tail_sample(), Verdict, TestReturnUtilities

### Community 44 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.40
Nodes (5): Cờ cắt cụt trên tập cực trị EASE, Chỉ số cực trị theo mã, Chẩn đoán giả định EASE trên HOSE, Chỉ số đuôi Hill của lợi suất tuyệt đối, Phụ thuộc đuôi phần dư theo cặp

### Community 45 - "Hiệu ứng lịch giao dịch"
Cohesion: 0.40
Nodes (5): Hiệu ứng lịch của lợi suất (PNG), Hiệu ứng lịch của lợi suất (PDF), Hiệu ứng tháng trong năm, Lợi suất lũy kế quanh Tết, Hiệu ứng ngày trong tuần

### Community 46 - "get_logger"
Cohesion: 0.12
Nodes (9): apply_settings(), get_logger(), setup_logging(), decorate(), wrapper(), write_timings(), restore_run(), test_timed_step_logs_and_keeps_signature() (+1 more)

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

### Community 53 - "ease"
Cohesion: 0.12
Nodes (13): 11. Rủi ro (risk register), 6.3 $\Gamma^L$ và EASE, 2. Phát hiện quan trọng khi đọc code (ảnh hưởng thiết kế), stationary_bootstrap_indices(), ease(), order_agreement(), ease_order(), gamma_bootstrap() (+5 more)

### Community 54 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.67
Nodes (3): Biên giá và đuôi lợi suất HOSE, Tỷ lệ phiên gần trần hoặc sàn theo mã, Hàm sống sót của lợi suất tuyệt đối chuẩn hóa

### Community 55 - "Thực nghiệm và chẩn đoán EASE"
Cohesion: 0.67
Nodes (3): Mô phỏng EASE khi vi phạm giả định, Phân phối tỷ lệ đảo chiều theo kịch bản, Tỷ lệ bật cờ chẩn đoán theo kịch bản

### Community 56 - "Series"
Cohesion: 0.14
Nodes (6): calendar_effect(), drawdown(), event_window_returns(), rolling_hill_alpha(), stl_decomposition(), TestSeasonalityTrend

### Community 57 - "So khớp phân phối lợi suất VN-Index (PDF)"
Cohesion: 0.33
Nodes (6): So khớp phân phối lợi suất VN-Index (PNG), So khớp phân phối lợi suất VN-Index (PDF), Phân phối Normal Inverse Gaussian (NIG), Đồ thị Q–Q, Phân phối Student-t, Lợi suất log ngày VN-Index

### Community 58 - "causal/__init__.py"
Cohesion: 0.07
Nodes (23): EASE — khám phá thứ tự nhân quả đuôi nặng trên cổ phiếu HOSE, causal_tail_coeff(), causal_tail_matrix(), _check_binary(), _check_k(), ease_order_from_matrix(), rank_columns(), resolve_tail() (+15 more)

### Community 59 - "Xu hướng và biến động VN-Index (PDF)"
Cohesion: 0.40
Nodes (5): Xu hướng và biến động VN-Index (PNG), Sụt giảm VN-Index từ đỉnh, Xu hướng và biến động VN-Index (PDF), Trung bình động MA50 và MA200, Biến động năm hóa theo cửa sổ

### Community 60 - "RegimeLabels"
Cohesion: 0.13
Nodes (16): 11. Thứ tự triển khai (TDD, mỗi bước: viết test đỏ -> code xanh -> ruff), align_labels(), _check_index(), drop_short_spells(), event_regimes(), _make(), markov_regimes(), RegimeLabels (+8 more)

### Community 61 - "Phân rã STL theo tháng (PDF)"
Cohesion: 0.50
Nodes (4): Phân rã STL theo tháng (PNG), Phân rã STL theo tháng (PDF), Log VN-Index theo tháng, Log khối lượng theo tháng

### Community 62 - "latent_gamma_panel_simulation.py"
Cohesion: 0.21
Nodes (10): _evaluate_order(), _fit_panel_pair(), _panel_lag(), run_panel_pilot(), compute(), clip_sample(), _pair_replication(), compute() (+2 more)

### Community 63 - "factors.py"
Cohesion: 0.23
Nodes (9): fa_residuals(), factor_residuals(), FactorResult, loo_market_residuals(), marchenko_pastur_count(), pca_residuals(), _result(), _standardize() (+1 more)

### Community 64 - "Kế hoạch triển khai P0 - P2: chế độ thị trường cho EASE"
Cohesion: 0.17
Nodes (11): 10. Quyết định mở (người dùng chốt; coder dùng mặc định trong ngoặc nếu chưa chốt), 12. Tiêu chí chấp nhận, 3. Phương án và quyết định (ADR rút gọn), 4. Kiến trúc, 9. Điểm KHÔNG chắc về statsmodels (coder phải kiểm bằng REPL trước khi code), ADR-1: Đặt code ở đâu, ADR-2: `_moving_block_indices`, ADR-3: Thống kê so sánh và cách ghép mẫu con (+3 more)

### Community 65 - "regime.py"
Cohesion: 0.11
Nodes (18): block_subsample(), _bounds(), _candidates(), _check_spells(), _chop(), estimate(), _cut_blocks(), _draw_blocks() (+10 more)

### Community 67 - "warehouse/__init__.py"
Cohesion: 0.08
Nodes (26): CGEASE — Censored GARCH + EASE + SEM tuyến tính trên cổ phiếu HOSE, Dựng và chạy, Lưu ý diễn giải, Mã nguồn, So sánh các giai đoạn căng thẳng, Thời gian chạy (đo thật; đệm trống / đệm sẵn), build_warehouse(), connect() (+18 more)

### Community 68 - "ReportWriter"
Cohesion: 0.11
Nodes (10): build_combined_pdf(), latex_escape(), ReportWriter, table_page(), text_page(), _to_latex(), fmt(), _validate_name() (+2 more)

### Community 76 - "create_subplots"
Cohesion: 0.09
Nodes (21): AssumptionSuite, stepC4_orders(), _annotate_matrix(), _finish(), _logp(), plot_noise_independence(), plot_noise_regular_variation(), plot_order_agreement() (+13 more)

### Community 77 - "compare_regimes"
Cohesion: 0.17
Nodes (22): compare_regimes(), _chain(), small(), test_bootstrap_mode_tau_unchanged_bit_by_bit(), test_both_regimes_subsampled_pvalues_seed_and_n_k(), test_compare_bh_columns_consistent(), test_compare_default_edges_count_and_speed(), test_compare_delta_ci_matches_reported_quantity() (+14 more)

### Community 78 - "eda_stats.py"
Cohesion: 0.20
Nodes (5): chi_curve(), fit_distributions(), _fit_student_t(), mann_kendall(), test_chi_curve_independence_and_comonotone()

### Community 79 - "fit_filter_bundle"
Cohesion: 0.18
Nodes (8): limits(), fit_filter_bundle(), _fit_long(), _fit_task(), pit_table(), _result_from_rows(), test_p02_cache_roundtrip_reproduces_bundle(), test_p02_pit_table_reproducible()

### Community 80 - "report_dirs"
Cohesion: 0.18
Nodes (9): 7.1 Sửa, 7.2 Mới — thuật toán thuần, 7.3 Mới — package báo cáo `src/cgease/`, 7.4 Script và notebook, 7. Danh sách file và chữ ký, log_dir(), report_dirs(), test_config_cgease_dirs_and_seed() (+1 more)

### Community 81 - "Chẩn đoán cụm biến động (PDF)"
Cohesion: 0.50
Nodes (4): Chẩn đoán cụm biến động (PNG), Chẩn đoán cụm biến động (PDF), Ljung–Box trên bình phương lợi suất, Tự tương quan lợi suất VN-Index

### Community 82 - "fit_ordered_sem"
Cohesion: 0.12
Nodes (13): 5. ADR, ADR-2: Solver Lasso tự cài nằm trong `src/causal/sem_regression.py`, sklearn làm tham chiếu, ADR-3: Cách khôi phục $\beta^X$ và $\Gamma^X$ — **chỉnh đề xuất ban đầu**, ADR-4: Chọn phân phối, fit_ordered_sem(), _fit_penalized(), test_g7_recover_steps_reject_fit_from_other_variant(), _edges() (+5 more)

### Community 95 - "regime_power.py"
Cohesion: 0.09
Nodes (14): compute_caus_order(), _regime_z(), RegimePair, _sigma_path(), _sim_defaults(), simulate_regime_pair(), _structure(), add_random_confounders() (+6 more)

### Community 96 - "ease"
Cohesion: 0.10
Nodes (16): complete_dag_from_order(), _band(), choose_pairs(), ica_lingam_order(), lingam_order(), real_data_orders(), run_ease_all(), stepE2_baselines() (+8 more)

### Community 97 - "test_ease_r_parity.py"
Cohesion: 0.22
Nodes (5): test_math_label_checker(), _rscript(), _run_r(), test_matches_r(), test_matches_r_with_ties()

### Community 98 - "DataFrame"
Cohesion: 0.20
Nodes (6): chi_matrix(), coexceedance_counts(), dependence_tests(), extremogram(), volume_volatility_link(), test_chi_matrix_coexceedance_extremogram_rolling()

### Community 99 - "rolling_mean_correlation"
Cohesion: 0.18
Nodes (4): PCA, đồng pha thị trường và phụ thuộc đuôi (PNG), PCA, đồng pha thị trường và phụ thuộc đuôi, pca_returns(), rolling_mean_correlation()

### Community 101 - "cache_path"
Cohesion: 0.23
Nodes (10): 8. Rủi ro (sổ rủi ro), power_spec(), mc_spec(), cache_path(), test_c4_mc_cache_key_depends_on_limits_scenario_and_sim_params(), path(), test_power_spec_cache_key_covers_module_constants(), path() (+2 more)

### Community 105 - "sys"
Cohesion: 0.18
Nodes (5): main(), md(), notebook(), main(), notebook()

### Community 112 - "assumptions.py"
Cohesion: 0.09
Nodes (21): assumption_suite(), cross_independence(), _default_ks(), extremal_index_lower(), hill_path(), _ks_exp_pvalue(), _ks_exp_stat(), _left_tail_desc() (+13 more)

### Community 113 - "test_cgease_pipeline.py"
Cohesion: 0.08
Nodes (28): bundle(), _garch_series_with_varying_threshold(), _has(), mc_censored(), mini(), _sim(), test_c1_old_qq_assumption_would_misplace_floor_hits(), test_c2_gamma_bootstrap_shapes_and_reproducible() (+20 more)

### Community 118 - "benchmark.py"
Cohesion: 0.06
Nodes (43): _all_methods_dags(), _benchmark_rep(), _boot_sid(), _boot_tail_matrices(), bootstrap_sid_path(), ease_tail(), _is_acyclic(), _k_exponent_rep() (+35 more)

### Community 119 - "pmap"
Cohesion: 0.09
Nodes (14): run_pair_pilot(), run_cgease_montecarlo(), compute(), _call(), pmap(), spawn_seeds(), test_c2_montecarlo_common_random_numbers_pair_scenarios(), test_c4_mc_cache_validate_rejects_wrong_reps() (+6 more)

### Community 134 - "select_lambda_cv"
Cohesion: 0.25
Nodes (5): LambdaSelection, select_lambda_bic(), select_lambda_cv(), test_select_lambda_cv_grid_extends_to_eps_lambda_max(), test_select_lambda_cv_rules_and_bic()

### Community 135 - "Kế hoạch triển khai CGEASE — Censored GARCH (3 phân phối) + EASE + SEM tuyến tính + khôi phục $\Gamma$ của lợi suất gốc"
Cohesion: 0.09
Nodes (20): 01_loc_censored_garch.ipynb (C1), 02_gamma_ease_tren_Z.ipynb (C2), 03_beta_Z_ols_ridge_lasso.ipynb (C3), 04_khoi_phuc_X.ipynb (C4), 05_baselines_montecarlo.ipynb (C5), 0. Giả định (ghi rõ vì không có số liệu chính xác), 13. Tiêu chí nghiệm thu, 14. Sơ đồ (+12 more)

### Community 136 - "market_beta"
Cohesion: 0.25
Nodes (3): market_beta(), tail_codependence(), TestMultivariate

### Community 137 - "pandas"
Cohesion: 0.14
Nodes (17): make_writer(), _w(), z_variants(), assemble(), bundle_key(), dist_criteria(), FilterBundle, _plain_log_ticks() (+9 more)

### Community 138 - "run_cgease_montecarlo"
Cohesion: 0.11
Nodes (17): ancestral_tau(), _fit_z(), _grouped_box(), _mc_rep(), _order_metrics(), paired_scenario_effect(), paired_vs_method(), _real_orders() (+9 more)

### Community 140 - "plotting.py"
Cohesion: 0.10
Nodes (11): annotate_bars(), _cmap(), FigureStyle, finalize_figure(), make_scatter(), make_trend(), _place_panel_labels(), _split_words() (+3 more)

### Community 141 - "oos_r2"
Cohesion: 0.29
Nodes (5): oos_r2(), time_series_folds(), test_oos_r2_skips_folds_with_constant_target(), test_oos_r2_table(), test_s08_time_series_folds_have_no_leakage()

### Community 142 - "describe_returns"
Cohesion: 0.25
Nodes (3): describe_returns(), stationarity_tests(), TestDescriptive

### Community 143 - "std_cdf"
Cohesion: 0.33
Nodes (4): _ged_scale(), std_cdf(), std_ppf(), test_g04_cdf_ppf_roundtrip()

### Community 144 - "6. Đặc tả toán học"
Cohesion: 0.18
Nodes (9): 6.1 Censored GARCH(1,1) tổng quát, 6.2 PIT và QQ, 6.4 SEM tuyến tính theo thứ tự, 6.5 $\beta^X$, 6.6 $\Gamma$ lý thuyết (single big jump, có dấu), 6. Đặc tả toán học, truncated_t_moments(), test_g05_t_moments_via_dispatch() (+1 more)

### Community 145 - "simulate_censored_garch_scm"
Cohesion: 0.20
Nodes (7): 5. Cấu trúc file, calendar(), cg_bundle(), cg_fit(), cg_mini(), _isolated_interim(), tiny_raw()

### Community 147 - "(4) Phân tích khám phá dữ liệu"
Cohesion: 0.40
Nodes (5): (4) Phân tích khám phá dữ liệu, (4a) Thống kê mô tả & phân phối xác suất, (4b) Mùa vụ & xu hướng, (4c) Phân tích đa biến, (4d) Bộ phát hiện phần đuôi không biến thiên chính quy

### Community 148 - "fixture"
Cohesion: 0.33
Nodes (4): interim(), scm(), ms_data(), synthetic_market()

### Community 149 - "_tail_diagnostics"
Cohesion: 0.33
Nodes (5): 1.1 Chức năng, 1.2 Phi chức năng (giả định ghi rõ), 1.3 Ước lượng nhanh chi phí tính, 1. Yêu cầu đã chốt, _tail_diagnostics()

### Community 150 - "experiments.py"
Cohesion: 0.08
Nodes (16): Bộ nhớ đệm Monte Carlo EASE, E0 — Lý thuyết, đối chiếu R và tính nhất quán, E1–E3 — Chọn mã HOSE, xếp EASE và độ vững, E4–E6 — Chẩn đoán, mô phỏng vi phạm và tổng hợp, Quy trình EASE trên cổ phiếu HOSE, ancestral_inversion_rate(), compute_ancestral_distance(), _consistency_rep() (+8 more)

### Community 152 - "B. Đề xuất tự động hoá Claude Code"
Cohesion: 0.33
Nodes (6): B. Đề xuất tự động hoá Claude Code, ⚡ Hooks (`.claude/settings.json`), 🔌 MCP, 🧹 Plugin, 🎯 Skills, 🤖 Subagents

### Community 154 - "test_limits_filters.py"
Cohesion: 0.13
Nodes (14): common_order(), _clip_rep(), gamma_lower_matrix(), lower_ranks(), tie_sensitivity(), test_average_ties_hand_computed(), test_clipping_simulation_shape(), test_common_order_drops_extra_nodes() (+6 more)

### Community 157 - "steps_stress.py"
Cohesion: 0.14
Nodes (10): 0. Những gì dự án đã có, 1. Câu hỏi nghiên cứu và giả thuyết, 2. Định nghĩa chế độ (dùng ba cách, mỗi cách để kiểm tra độ vững của cách kia), 3. Thiết kế ước lượng, 4. Mô phỏng để biết EASE có đủ lực phát hiện không (làm **trước** khi chạy dữ liệu thật), 5. Sản phẩm và vị trí trong repo, A. Kế hoạch nghiên cứu: EASE thay đổi thế nào khi thị trường đổi chế độ, precedence_matrix() (+2 more)

### Community 160 - "6. Chữ ký hàm (kiểu dữ liệu, biên, lỗi)"
Cohesion: 0.40
Nodes (5): 6.1 `src/causal/diagnostics.py`, 6.2 `src/causal/regime.py`, 6.3 `src/causal/regime_power.py`, 6.4 `src/ease/steps_regime.py`, 6. Chữ ký hàm (kiểu dữ liệu, biên, lỗi)

### Community 164 - "logging.py"
Cohesion: 0.13
Nodes (7): RegimeComparison, _vn_returns(), plot_delta_gamma(), plot_power_curves(), stepE7_compare(), stepE7_power(), stepE7_regimes()

### Community 167 - "moment_estimator"
Cohesion: 0.11
Nodes (10): Chỉ số cực trị γ và khoảng tin cậy 95% (PNG), Chỉ số cực trị γ và khoảng tin cậy 95%, _check_k(), hill_estimator(), hill_path(), moment_asymptotic_variance(), moment_estimator(), _positive_desc() (+2 more)

## Knowledge Gaps
- **76 isolated node(s):** `idea3`, `Chỉ số cực trị γ và khoảng tin cậy 95% (PNG)`, `Tổng hợp bộ phát hiện biến thiên chính quy (PNG)`, `Beta và phụ thuộc đuôi`, `Tương quan lợi suất và phân cụm phân cấp` (+71 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 941 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **78 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ReportWriter` connect `ReportWriter` to `ease/__init__.py`, `ease`, `logging.py`, `CensoredGarchResult`, `pandas`, `pandas`, `run_cgease_montecarlo`, `test_cgease_stress.py`, `create_subplots`, `eda/report.py`, `run`, `steps_beta.py`, `test_cgease_pipeline.py`, `ease`, `causal/__init__.py`, `steps_stress.py`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Are the 31 inferred relationships involving `ReportWriter` (e.g. with `2. Phi chức năng` and `_w()`) actually correct?**
  _`ReportWriter` has 31 INFERRED edges - model-reasoned connections that need verification._
- **What connects `idea3`, `Chỉ số cực trị γ và khoảng tin cậy 95% (PNG)`, `Tổng hợp bộ phát hiện biến thiên chính quy (PNG)` to the rest of the system?**
  _76 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `sem_regression.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14717741935483872 - nodes in this community are weakly interconnected._
- **Why does `CensoredGarchResult` connect `CensoredGarchResult` to `left_tail_score`, `factors.py`, `fit_filter_bundle`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Should `pandas` be split into smaller, more focused modules?**
  _Cohesion score 0.07769423558897243 - nodes in this community are weakly interconnected._
- **Why does `ease()` connect `ease` to `Kế hoạch triển khai P0 - P2: chế độ thị trường cho EASE`, `pandas`, `ease/__init__.py`, `numpy`, `EaseResult`, `ease`, `test_parallel.py`, `Causal discovery in heavy-tailed models`, `run_cgease_montecarlo`, `create_subplots`, `assumptions.py`, `benchmark.py`, `experiments.py`, `causal/__init__.py`, `pathlib`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._