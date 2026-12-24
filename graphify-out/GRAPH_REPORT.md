# Graph Report - Đồ án II  (2026-12-24)

## Corpus Check
- 45 files · ~0 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 707 nodes · 2265 edges · 18 communities (17 shown, 1 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 65 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Baseline và bài báo liên quan
- Mô hình nhân quả và so sánh thứ tự
- Tải dữ liệu
- Bài toán 5 chiều và kiểm tra giả định
- Đồng vượt ngưỡng và khử nhân tố
- Hệ số đuôi Ψ và EASE
- 11. Tổng hợp: hệ số đuôi cục bộ Λ với giả định nới
- five_dim.py
- pandas
- Chẩn đoán trần/sàn
- test_local_study.py
- Thực nghiệm phản ví dụ
- pytest
- local_study.py
- 10. Năm chiều: bốn cổ phiếu và nhân tố thị trường
- test_market_factor.py
- direct_lingam_order()
- five_series()

## God Nodes (most connected - your core abstractions)
1. `_headline()` - 49 edges
2. `tail_coefficients()` - 35 edges
3. `exceedance_coefficients()` - 34 edges
4. `FiveSeries` - 31 edges
5. `clip_with_carry()` - 28 edges
6. `pair_scm()` - 27 edges
7. `_decimal()` - 27 edges
8. `HeavyTailedSCM` - 23 edges
9. `_number()` - 23 edges
10. `ease_order()` - 23 edges

## Surprising Connections (you probably didn't know these)
- `Kiểm định hiệu hai chiều Δ` --semantically_similar_to--> `contrast_order()`  [INFERRED] [semantically similar]
  reference/Tài liệu tham khảo/CTC_duoi_khac_nhau_Leimenstoll_Schienle_2026.pdf → src/exceedance.py
- `CTC tham số với GPD phụ thuộc biến nhiễu` --semantically_similar_to--> `Khử nhân tố thị trường trong biên độ còn lại`  [INFERRED] [semantically similar]
  reference/Tài liệu tham khảo/CTC_bien_nhieu_Pasche_2023.pdf → notebooks/09_do_bat_dinh_va_nhan_to_thi_truong.ipynb
- `Mệnh đề 3.1: chiều nhận ra được khi đuôi nguyên nhân không nặng hơn đuôi kết quả` --conceptually_related_to--> `tail_coefficients()`  [INFERRED]
  reference/Tài liệu tham khảo/CTC_duoi_khac_nhau_Leimenstoll_Schienle_2026.pdf → src/causal_tail.py
- `local_coefficients()` --implements--> `Hệ số đuôi cục bộ Λ`  [EXTRACTED]
  src/local_tail.py → notebooks/11_tong_hop_he_so_cuc_bo.ipynb
- `CTC có biến nhiễu quan sát được (Pasche và cộng sự, 2023)` --cites--> `ease_order()`  [EXTRACTED]
  reference/Tài liệu tham khảo/CTC_bien_nhieu_Pasche_2023.pdf → src/causal_tail.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Các mở rộng của hệ số đuôi nhân quả** — reference_tài_liệu_tham_khảo_ctc_duoi_khac_nhau_leimenstoll_schienle_2026_paper, reference_tài_liệu_tham_khảo_emre_routh_2026_paper, reference_tài_liệu_tham_khảo_ctc_bien_nhieu_pasche_2023_paper, src_causal_tail_tail_coefficients [EXTRACTED 1.00]

## Communities (18 total, 1 thin omitted)

### Community 0 - "Baseline và bài báo liên quan"
Cohesion: 0.07
Nodes (57): band_free_convergence(), by_period(), by_sample_size(), _compact_percent(), convergence(), _decimal(), _direct_labels(), estimator_by_k() (+49 more)

### Community 1 - "Mô hình nhân quả và so sánh thứ tự"
Cohesion: 0.05
Nodes (34): 06. Hệ số vượt ngưỡng nhân quả $\Theta$, Giới hạn Θ và tổ tiên chung, Hội tụ với biên độ và tỷ lệ cú sốc cố định, 07. Từ hệ số đến thứ tự nhân quả, Tách ảnh hưởng của lọc và đối chứng, EASE có đối chứng hai chiều, Điều kiện khôi phục thứ tự nhân quả, Mô phỏng khôi phục thứ tự trên DAG (+26 more)

### Community 2 - "Tải dữ liệu"
Cohesion: 0.05
Nodes (22): _daily_returns(), plot_distribution_matrix(), show_distribution_matrix(), _download_daily(), download_recent_data(), _clean(), DataSourceError, DnseSource (+14 more)

### Community 3 - "Bài toán 5 chiều và kiểm tra giả định"
Cohesion: 0.07
Nodes (31): by_period(), censored_gpd(), equal_shapes(), garch_shocks(), filtered(), loss(), unpack(), holm() (+23 more)

### Community 4 - "Đồng vượt ngưỡng và khử nhân tố"
Cohesion: 0.11
Nodes (27): bootstrap_theta(), contrast_order(), exceedance_coefficients(), ExceedanceEstimate, fresh_days(), shared_shock_fraction(), _upper_quantiles(), clip_returns() (+19 more)

### Community 5 - "Hệ số đuôi Ψ và EASE"
Cohesion: 0.12
Nodes (21): ancestral_errors(), ease_order(), order_positions(), _ordinal_ranks(), rank_codes(), tail_coefficients(), _tie_bounds(), diamond() (+13 more)

### Community 6 - "11. Tổng hợp: hệ số đuôi cục bộ Λ với giả định nới"
Cohesion: 0.08
Nodes (35): Ma trận phản ứng theo ngành, Tính bất biến của sự kiện vượt ngưỡng, Giả thiết G1–G4 cho lợi suất tiềm ẩn, Định nghĩa hệ số vượt ngưỡng Θ, Khử nhân tố thị trường trong biên độ còn lại, Kiểm tra giả thiết trên năm chuỗi, Đối chứng chỉ số tổng hợp bị nhận nhầm là gốc, Độ ổn định khi xếp VN-Index làm gốc (+27 more)

### Community 7 - "five_dim.py"
Cohesion: 0.12
Nodes (18): Calibration, _coverage_one(), coverage_study(), estimates(), _gaps(), is_root(), _log_volatility(), psi_draws() (+10 more)

### Community 8 - "pandas"
Cohesion: 0.13
Nodes (12): threshold_path(), FiveSeries, band_experiment(), common_volatility(), halving_ratio(), heavier_than_market(), hit_origin(), index_pull() (+4 more)

### Community 9 - "Chẩn đoán trần/sàn"
Cohesion: 0.13
Nodes (15): 01. Dữ liệu HOSE và phân tích khám phá, 03. Giả định nào bị vi phạm, và ước lượng có hội tụ về giá trị thật?, after_limit_filter(), block_bootstrap(), detect_limits(), filtered_tail_coefficients(), limit_persistence(), LimitedReturns (+7 more)

### Community 10 - "test_local_study.py"
Cohesion: 0.10
Nodes (19): sign_gap(), _lagged_rows(), linear_with_visible_band(), simulation_study(), tighter_band(), sample(), slope_table(), test_a_silent_method_counts_as_wrong() (+11 more)

### Community 11 - "Thực nghiệm phản ví dụ"
Cohesion: 0.12
Nodes (17): 04. Phản ví dụ: khi nào EASE hỏng?, bootstrap_tail(), carry_gap_map(), cell(), _coefficients(), factor_placebo(), market_loading(), order_recovery() (+9 more)

### Community 12 - "pytest"
Cohesion: 0.15
Nodes (19): local_limit(), local_scores(), carry_limit_coefficients(), carry_reversal_sigma(), chain(), everything(), test_bad_input_is_rejected(), test_band_does_not_change_any_score() (+11 more)

### Community 13 - "local_study.py"
Cohesion: 0.16
Nodes (13): bootstrap_orders(), _has_shocks(), _one_market(), orders(), _outcome(), scores_of(), _tune_one(), local_coefficients() (+5 more)

### Community 14 - "10. Năm chiều: bốn cổ phiếu và nhân tố thị trường"
Cohesion: 0.10
Nodes (23): 02. Hệ số đuôi nhân quả có bị ảnh hưởng bởi biên độ không?, 05. EDA: biên độ che mất gì, và còn lại gì?, Số lần vượt ngưỡng trong biên độ, Cú sốc co cụm theo thời gian, Ngưỡng cú sốc trong biên độ, 08. Áp dụng cho HOSE: có liên kết, chưa thấy hướng, Liên kết đuôi và sự khác biệt hai chiều, Đối chứng bằng thị trường một nhân tố (+15 more)

### Community 15 - "test_market_factor.py"
Cohesion: 0.16
Nodes (14): adjusted_theta(), beta_within_band(), bootstrap_adjusted_theta(), market_beta(), MarketAdjusted, remove_market(), factor_sample(), test_beta_is_recovered_and_barely_moved_by_the_band() (+6 more)

### Community 16 - "direct_lingam_order()"
Cohesion: 0.23
Nodes (9): direct_lingam_order(), _entropy(), _standardize(), var_lingam_order(), var_residuals(), acyclic(), test_batch_agrees_with_single_calls_and_scale_is_irrelevant(), test_recovers_order() (+1 more)

## Knowledge Gaps
- **17 isolated node(s):** `So sánh trên cùng mẫu bootstrap khối`, `Đối chứng khử nhân tố trên thị trường mô phỏng`, `Số lần vượt ngưỡng trong biên độ`, `Cú sốc co cụm theo thời gian`, `Ngưỡng cú sốc trong biên độ` (+12 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 238 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `10. Năm chiều: bốn cổ phiếu và nhân tố thị trường` connect `10. Năm chiều: bốn cổ phiếu và nhân tố thị trường` to `Baseline và bài báo liên quan`, `Mô hình nhân quả và so sánh thứ tự`, `Tải dữ liệu`, `Bài toán 5 chiều và kiểm tra giả định`, `Đồng vượt ngưỡng và khử nhân tố`, `Hệ số đuôi Ψ và EASE`, `11. Tổng hợp: hệ số đuôi cục bộ Λ với giả định nới`, `five_dim.py`, `pandas`, `Chẩn đoán trần/sàn`, `test_market_factor.py`, `five_series()`?**
  _High betweenness centrality (0.051) - this node is a cross-community bridge._
- **What connects `So sánh trên cùng mẫu bootstrap khối`, `Đối chứng khử nhân tố trên thị trường mô phỏng`, `Số lần vượt ngưỡng trong biên độ` to the rest of the system?**
  _17 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Baseline và bài báo liên quan` be split into smaller, more focused modules?**
  _Cohesion score 0.06594788858939803 - nodes in this community are weakly interconnected._
- **Why does `ease_order()` connect `Hệ số đuôi Ψ và EASE` to `Mô hình nhân quả và so sánh thứ tự`, `Đồng vượt ngưỡng và khử nhân tố`, `11. Tổng hợp: hệ số đuôi cục bộ Λ với giả định nới`, `Chẩn đoán trần/sàn`, `Thực nghiệm phản ví dụ`, `10. Năm chiều: bốn cổ phiếu và nhân tố thị trường`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Should `Mô hình nhân quả và so sánh thứ tự` be split into smaller, more focused modules?**
  _Cohesion score 0.05403348554033485 - nodes in this community are weakly interconnected._
- **Should `Tải dữ liệu` be split into smaller, more focused modules?**
  _Cohesion score 0.05174825174825175 - nodes in this community are weakly interconnected._
- **Should `Bài toán 5 chiều và kiểm tra giả định` be split into smaller, more focused modules?**
  _Cohesion score 0.07205387205387205 - nodes in this community are weakly interconnected._