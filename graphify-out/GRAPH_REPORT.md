# Graph Report - Đồ án II  (2026-12-23)

Phạm vi: 13 tệp Python trong src và test, mã nguồn 4 notebook và 5 tệp LaTeX trong phần nội dung báo cáo. Năm tệp LaTeX hiện là mẫu hướng dẫn, vì vậy không sinh nút. Bộ dữ liệu, hình dựng sẵn và tài liệu tham khảo không thuộc phạm vi sơ đồ.

Chi phí token: 0 token qua API Graphify. Phiên trích xuất notebook dùng tác nhân trong phiên Codex và không cung cấp số đo token riêng.


## Corpus Check
- 22 files · ~15,914 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 275 nodes · 673 edges · 8 communities
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 9 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Dữ liệu thị trường và bộ đệm
- Mô phỏng và thực nghiệm
- Chẩn đoán giả định
- Biểu đồ thực nghiệm
- Hệ số nhân quả đuôi và EASE
- Notebook 04 · Phản ví dụ EASE
- Đồng vượt ngưỡng
- Mô hình nhân quả và biên độ

## God Nodes (most connected - your core abstractions)
1. `tail_coefficients()` - 24 edges
2. `pair_scm()` - 16 edges
3. `HeavyTailedSCM` - 12 edges
4. `ease_order()` - 11 edges
5. `DataSourceError` - 11 edges
6. `download_prices()` - 11 edges
7. `clip_returns()` - 11 edges
8. `clip_with_carry()` - 11 edges
9. `censored_pair_coefficients()` - 11 edges
10. `ancestral_errors()` - 10 edges

## Surprising Connections (you probably didn't know these)
- `test_all_tie_rules_agree_without_ties()` --calls--> `tail_coefficients()`  [EXTRACTED]
  test/test_causal_tail.py → src/causal_tail.py
- `test_rejects_non_positive_prices()` --uses--> `DataSourceError`  [INFERRED]
  test/test_market_data.py → src/market_data.py
- `diamond()` --calls--> `HeavyTailedSCM`  [EXTRACTED]
  test/test_causal_tail.py → src/scm.py
- `test_invariant_under_strictly_increasing_maps_but_not_clipping()` --calls--> `pair_scm()`  [EXTRACTED]
  test/test_causal_tail.py → src/scm.py
- `test_literal_estimator_collapses_to_zero_and_ease_returns_column_order()` --calls--> `pair_scm()`  [EXTRACTED]
  test/test_price_limits.py → src/scm.py

## Import Cycles
- None detected.

## Communities (8 total, 0 thin omitted)

### Community 0 - "Dữ liệu thị trường và bộ đệm"
Cohesion: 0.06
Nodes (21): _download_daily(), download_recent_data(), _clean(), DataSourceError, DnseSource, download_prices(), load(), _fetch_with_retry() (+13 more)

### Community 1 - "Mô phỏng và thực nghiệm"
Cohesion: 0.08
Nodes (19): default_k(), after_limit_filter(), bootstrap_tail(), carry_gap_map(), cell(), _coefficients(), market_loading(), order_recovery() (+11 more)

### Community 2 - "Chẩn đoán giả định"
Cohesion: 0.08
Nodes (20): block_bootstrap(), detect_limits(), filtered_tail_coefficients(), limit_persistence(), LimitedReturns, ljung_box(), tail_index(), factor_placebo() (+12 more)

### Community 3 - "Biểu đồ thực nghiệm"
Cohesion: 0.13
Nodes (21): _daily_returns(), plot_distribution_matrix(), show_distribution_matrix(), convergence(), _decimal(), _direct_labels(), estimator_by_k(), hit_rates() (+13 more)

### Community 4 - "Hệ số nhân quả đuôi và EASE"
Cohesion: 0.13
Nodes (19): ancestral_errors(), ease_order(), order_positions(), _ordinal_ranks(), tail_coefficients(), _tie_bounds(), diamond(), naive_literal() (+11 more)

### Community 5 - "Notebook 04 · Phản ví dụ EASE"
Cohesion: 0.15
Nodes (22): Dữ liệu OHLCV từ API biểu đồ DNSE, Nhân tố thị trường chung, Nhận diện phiên trần và sàn, Notebook 01 — Dữ liệu HOSE và phân tích khám phá, Quán tính sau khi chạm biên, Chặn tĩnh và hệ số xuôi dưới 1, Gộp nhóm hòa và lựa chọn k, Hệ số đuôi một phía Γ và hai phía Ψ (+14 more)

### Community 6 - "Đồng vượt ngưỡng"
Cohesion: 0.18
Nodes (7): bootstrap_theta(), contrast_order(), exceedance_coefficients(), ExceedanceEstimate, fresh_days(), shared_shock_fraction(), _upper_quantile()

### Community 7 - "Mô hình nhân quả và biên độ"
Cohesion: 0.18
Nodes (4): censored_pair_coefficients(), PairCoefficients, _uniform_nodes(), test_quadrature_stable_for_many_nodes()

## Knowledge Gaps
- **4 isolated node(s):** `Dữ liệu OHLCV từ API biểu đồ DNSE`, `Chặn tĩnh và hệ số xuôi dưới 1`, `Vi phạm giả định do biên độ giá`, `Kiểm tra phụ thuộc theo thời gian`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 88 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Notebook 04 — Phản ví dụ EASE và kiểm tra trên HOSE` connect `Notebook 04 · Phản ví dụ EASE` to `Dữ liệu thị trường và bộ đệm`, `Mô phỏng và thực nghiệm`, `Chẩn đoán giả định`, `Biểu đồ thực nghiệm`, `Hệ số nhân quả đuôi và EASE`, `Mô hình nhân quả và biên độ`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
- **What connects `Dữ liệu OHLCV từ API biểu đồ DNSE`, `Chặn tĩnh và hệ số xuôi dưới 1`, `Vi phạm giả định do biên độ giá` to the rest of the system?**
  _4 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Dữ liệu thị trường và bộ đệm` be split into smaller, more focused modules?**
  _Cohesion score 0.059907834101382486 - nodes in this community are weakly interconnected._
- **Why does `Notebook 03 — Giả định và tính hội tụ` connect `Notebook 04 · Phản ví dụ EASE` to `Dữ liệu thị trường và bộ đệm`, `Mô phỏng và thực nghiệm`, `Chẩn đoán giả định`, `Biểu đồ thực nghiệm`, `Mô hình nhân quả và biên độ`?**
  _High betweenness centrality (0.045) - this node is a cross-community bridge._
- **Should `Mô phỏng và thực nghiệm` be split into smaller, more focused modules?**
  _Cohesion score 0.08456659619450317 - nodes in this community are weakly interconnected._
- **Why does `tail_coefficients()` connect `Hệ số nhân quả đuôi và EASE` to `Mô phỏng và thực nghiệm`, `Chẩn đoán giả định`?**
  _High betweenness centrality (0.039) - this node is a cross-community bridge._
- **Should `Chẩn đoán giả định` be split into smaller, more focused modules?**
  _Cohesion score 0.08170731707317073 - nodes in this community are weakly interconnected._