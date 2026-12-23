# Graph Report - Đồ án II  (2026-12-24)

Sơ đồ gồm 29 tệp Python và 10 notebook. Graphify trích xuất AST cho mã Python. Mối liên hệ với notebook được lấy từ lệnh import và các ô nêu phương pháp. CSV, hình kết quả, bản mẫu LaTeX và tài liệu tham khảo nằm ngoài phạm vi sơ đồ.

Graphify sử dụng 0 token qua API. Phiên trích xuất ngữ nghĩa trong Codex không có số đo token riêng.


## Corpus Check
- 39 files · ~47,395 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 667 nodes · 2233 edges · 21 communities (19 shown, 2 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 55 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Biểu đồ thực nghiệm
- Kiểm tra cặp bị chặn
- Kiểm tra thứ tự nhân quả
- numpy
- Dữ liệu thị trường
- Bài toán nhân quả năm chiều
- test_price_limits.py
- Mô phỏng EASE
- Kiểm tra giả định
- market_data.py
- Chẩn đoán thống kê
- Kiểm tra giả định · test_five_dim.py
- 08. Áp dụng cho HOSE: có liên kết, chưa thấy hướng
- Ước lượng LiNGAM
- Mô hình nhân quả cấu trúc
- Phân phối lợi suất
- 09. Độ bất định và nhân tố thị trường chung
- Bài toán nhân quả năm chiều · five_series()
- Kiểm tra giả định · garch_shocks()
- Thực nghiệm nhân quả cục bộ
- Chẩn đoán thống kê · block_bootstrap()

## God Nodes (most connected - your core abstractions)
1. `_headline()` - 49 edges
2. `exceedance_coefficients()` - 44 edges
3. `tail_coefficients()` - 37 edges
4. `FiveSeries` - 30 edges
5. `clip_with_carry()` - 28 edges
6. `_decimal()` - 27 edges
7. `pair_scm()` - 27 edges
8. `ease_order()` - 25 edges
9. `ancestral_errors()` - 23 edges
10. `_number()` - 23 edges

## Surprising Connections (you probably didn't know these)
- `world_sample()` --uses--> `World`  [INFERRED]
  test/test_five_dim.py → src/five_dim.py
- `test_simulation_is_reproducible_and_finds_the_root()` --calls--> `simulation_study()`  [EXTRACTED]
  test/test_local_study.py → src/local_study.py
- `test_spillover_sees_carry_only_after_limit_days()` --calls--> `spillover()`  [EXTRACTED]
  test/test_five_dim.py → src/assumptions.py
- `test_kink_and_drift_break_linearity_and_constancy()` --calls--> `slopes()`  [EXTRACTED]
  test/test_five_dim.py → src/assumptions.py
- `test_all_tie_rules_agree_without_ties()` --calls--> `tail_coefficients()`  [EXTRACTED]
  test/test_causal_tail.py → src/causal_tail.py

## Import Cycles
- None detected.

## Communities (21 total, 2 thin omitted)

### Community 0 - "Biểu đồ thực nghiệm"
Cohesion: 0.07
Nodes (57): band_free_convergence(), by_period(), by_sample_size(), _compact_percent(), convergence(), _decimal(), _direct_labels(), estimator_by_k() (+49 more)

### Community 1 - "Kiểm tra cặp bị chặn"
Cohesion: 0.05
Nodes (49): FiveSeries, psi_draws(), band_experiment(), common_volatility(), halving_ratio(), heavier_than_market(), hit_origin(), index_pull() (+41 more)

### Community 2 - "Kiểm tra thứ tự nhân quả"
Cohesion: 0.05
Nodes (42): 07. Từ hệ số đến thứ tự nhân quả, Tách ảnh hưởng của lọc và đối chứng, EASE có đối chứng hai chiều, Mô phỏng khôi phục thứ tự trên DAG, ancestral_errors(), default_k(), ease_order(), order_positions() (+34 more)

### Community 3 - "numpy"
Cohesion: 0.09
Nodes (40): bootstrap_theta(), contrast_order(), exceedance_coefficients(), ExceedanceEstimate, fresh_days(), shared_shock_fraction(), _upper_quantiles(), adjusted_theta() (+32 more)

### Community 4 - "Dữ liệu thị trường"
Cohesion: 0.10
Nodes (17): _clean(), DataSourceError, load(), _fetch_with_retry(), RateLimited, RateLimiter, VnstockSource, FakeSource (+9 more)

### Community 5 - "Bài toán nhân quả năm chiều"
Cohesion: 0.12
Nodes (21): 10. Năm chiều: bốn cổ phiếu và nhân tố thị trường, Độ phủ và hiệu chuẩn bootstrap, Ghép chéo hệ số và thuật toán xếp thứ tự, Đối chứng chỉ số tổng hợp bị nhận nhầm là gốc, Độ ổn định khi xếp VN-Index làm gốc, Calibration, _coverage_one(), coverage_study() (+13 more)

### Community 6 - "test_price_limits.py"
Cohesion: 0.13
Nodes (15): aggregate(), carry_limit_coefficients(), carry_reversal_sigma(), clip_returns(), pair_scm(), test_aggregate_sums_blocks(), test_block_bootstrap_shape_and_continuity(), test_carry_formula_equals_direct_sum() (+7 more)

### Community 7 - "Mô phỏng EASE"
Cohesion: 0.12
Nodes (13): 04. Phản ví dụ: khi nào EASE hỏng?, bootstrap_tail(), carry_gap_map(), cell(), _coefficients(), factor_placebo(), market_loading(), order_recovery() (+5 more)

### Community 8 - "Kiểm tra giả định"
Cohesion: 0.13
Nodes (10): by_period(), gap(), equal_shapes(), innovation_table(), interval(), slopes(), spillover(), tail_table() (+2 more)

### Community 9 - "market_data.py"
Cohesion: 0.11
Nodes (5): _download_daily(), download_recent_data(), DnseSource, download_prices(), PriceSource

### Community 10 - "Chẩn đoán thống kê"
Cohesion: 0.15
Nodes (11): 01. Dữ liệu HOSE và phân tích khám phá, 02. Hệ số đuôi nhân quả có bị ảnh hưởng bởi biên độ không?, 03. Giả định nào bị vi phạm, và ước lượng có hội tụ về giá trị thật?, after_limit_filter(), detect_limits(), filtered_tail_coefficients(), limit_persistence(), LimitedReturns (+3 more)

### Community 11 - "Kiểm tra giả định · test_five_dim.py"
Cohesion: 0.14
Nodes (15): censored_gpd(), holm(), kpss(), pairwise_dependence(), structural_residuals(), threshold_check(), test_censored_gpd_recovers_shape(), test_control_worlds_have_no_edge_from_market() (+7 more)

### Community 12 - "08. Áp dụng cho HOSE: có liên kết, chưa thấy hướng"
Cohesion: 0.13
Nodes (18): 05. EDA: biên độ che mất gì, và còn lại gì?, Số lần vượt ngưỡng trong biên độ, Ma trận phản ứng theo ngành, Cú sốc co cụm theo thời gian, Ngưỡng cú sốc trong biên độ, 06. Hệ số vượt ngưỡng nhân quả $\Theta$, Giới hạn Θ và tổ tiên chung, Hội tụ với biên độ và tỷ lệ cú sốc cố định (+10 more)

### Community 13 - "Ước lượng LiNGAM"
Cohesion: 0.23
Nodes (9): direct_lingam_order(), _entropy(), _standardize(), var_lingam_order(), var_residuals(), acyclic(), test_batch_agrees_with_single_calls_and_scale_is_irrelevant(), test_recovers_order() (+1 more)

### Community 14 - "Mô hình nhân quả cấu trúc"
Cohesion: 0.14
Nodes (8): censored_pair_coefficients(), exceedance_pair_coefficients(), quantile2(), survival2(), PairCoefficients, _uniform_nodes(), test_quadrature_reaches_the_limit(), test_quadrature_stable_for_many_nodes()

### Community 15 - "Phân phối lợi suất"
Cohesion: 0.27
Nodes (3): _daily_returns(), plot_distribution_matrix(), show_distribution_matrix()

### Community 16 - "09. Độ bất định và nhân tố thị trường chung"
Cohesion: 0.29
Nodes (7): Tính bất biến của sự kiện vượt ngưỡng, 09. Độ bất định và nhân tố thị trường chung, Tính bất biến khi thêm VN-Index làm biến, Khử nhân tố thị trường trong biên độ còn lại, So sánh trên cùng mẫu bootstrap khối, Đối chứng khử nhân tố trên thị trường mô phỏng, Chọn bốn cổ phiếu đại diện

### Community 17 - "Bài toán nhân quả năm chiều · five_series()"
Cohesion: 0.29
Nodes (4): five_series(), screen(), test_five_series_filters_on_full_calendar_and_drops_unknown_days(), test_screen_takes_one_stock_per_sector_and_ignores_band_huggers()

### Community 18 - "Kiểm tra giả định · garch_shocks()"
Cohesion: 0.47
Nodes (5): garch_shocks(), filtered(), loss(), unpack(), test_garch_removes_volatility_clustering()

## Knowledge Gaps
- **13 isolated node(s):** `Số lần vượt ngưỡng trong biên độ`, `Ngưỡng cú sốc trong biên độ`, `Cú sốc co cụm theo thời gian`, `EASE có đối chứng hai chiều`, `Mô phỏng khôi phục thứ tự trên DAG` (+8 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 229 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `10. Năm chiều: bốn cổ phiếu và nhân tố thị trường` connect `Bài toán nhân quả năm chiều` to `Biểu đồ thực nghiệm`, `Kiểm tra cặp bị chặn`, `Kiểm tra thứ tự nhân quả`, `numpy`, `Kiểm tra giả định`, `market_data.py`, `Chẩn đoán thống kê`, `08. Áp dụng cho HOSE: có liên kết, chưa thấy hướng`, `09. Độ bất định và nhân tố thị trường chung`, `Bài toán nhân quả năm chiều · five_series()`, `Chẩn đoán thống kê · block_bootstrap()`?**
  _High betweenness centrality (0.042) - this node is a cross-community bridge._
- **What connects `Số lần vượt ngưỡng trong biên độ`, `Ngưỡng cú sốc trong biên độ`, `Cú sốc co cụm theo thời gian` to the rest of the system?**
  _13 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Biểu đồ thực nghiệm` be split into smaller, more focused modules?**
  _Cohesion score 0.06684981684981685 - nodes in this community are weakly interconnected._
- **Why does `09. Độ bất định và nhân tố thị trường chung` connect `09. Độ bất định và nhân tố thị trường chung` to `Biểu đồ thực nghiệm`, `Kiểm tra thứ tự nhân quả`, `numpy`, `Bài toán nhân quả năm chiều`, `Mô phỏng EASE`, `market_data.py`, `Chẩn đoán thống kê`, `08. Áp dụng cho HOSE: có liên kết, chưa thấy hướng`, `Chẩn đoán thống kê · block_bootstrap()`?**
  _High betweenness centrality (0.032) - this node is a cross-community bridge._
- **Should `Kiểm tra cặp bị chặn` be split into smaller, more focused modules?**
  _Cohesion score 0.053235653235653234 - nodes in this community are weakly interconnected._
- **Why does `08. Áp dụng cho HOSE: có liên kết, chưa thấy hướng` connect `08. Áp dụng cho HOSE: có liên kết, chưa thấy hướng` to `Biểu đồ thực nghiệm`, `Kiểm tra thứ tự nhân quả`, `numpy`, `Mô phỏng EASE`, `market_data.py`, `Chẩn đoán thống kê`, `Chẩn đoán thống kê · block_bootstrap()`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Should `Kiểm tra thứ tự nhân quả` be split into smaller, more focused modules?**
  _Cohesion score 0.050156739811912224 - nodes in this community are weakly interconnected._