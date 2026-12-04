# EASE — khám phá thứ tự nhân quả đuôi nặng trên cổ phiếu HOSE

Chạy theo thứ tự (notebook chỉ gọi hàm trong `src/`, không lặp code). Dữ liệu đọc từ kho DuckDB
`data/warehouse/hose.duckdb`, dựng tự động từ `sql/` (`01_staging` $\to$ `02_core` $\to$ `03_mart`) bằng
`src.warehouse.load_processed()` khi dữ liệu thô thay đổi.

Dự án chỉ dùng **hệ số đuôi nhân quả trái** $\Gamma^L$ (đuôi lỗ). Notebook 01–03 chạy EASE trên **biến gốc**;
notebook 04 so sánh với các bộ lọc; notebook 05 dành riêng cho biên độ giá $\pm 7\%$.

| Notebook | Bước | Đầu ra chính |
|---|---|---|
| `01_ease_thuat_toan` | (E0) $\Gamma^L$, đối chiếu mã R gốc, 6 cấu hình (Hình 1–2), tính nhất quán, chọn $k$ (Hình 3), so sánh phương pháp bằng SID (Hình 4) | `E0*` |
| `02_ease_du_lieu_hose` | (E1) chọn mã, $\hat\xi$ GPD đuôi trái (Mục 5.2) $\to$ (E2) EASE, phương pháp cơ sở trên dữ liệu thật (ICA-LiNGAM, Pairwise LiNGAM, Rank PC, DAG ngẫu nhiên), $\hat\Gamma^L$ theo $k$ (Hình 6) $\to$ (E3) độ vững, DAG đồng thuận, SID bootstrap, chiều thời gian | `E1*`, `E2*`, `E3*` |
| `03_kiem_dinh_gia_dinh` | (E4) chẩn đoán $\to$ (E4b) nhiễu $\varepsilon$ độc lập + cùng biến thiên chính quy, mật độ + điều kiện von Mises $\to$ (E5) Monte Carlo $\to$ (E6) tổng hợp | `E4*`, `E5_*`, `E6_*`, `EASE_report.pdf` |
| `04_ease_bo_loc` | (F) AR/ARMA/GARCH (chỉ mã có cụm biến động), GARCH-$t$ kiểm duyệt cho biên độ, PCA/FA/LOO + nhân tố như một nút; chẩn đoán đầy đủ cho từng bộ lọc | `F1*`–`F5*` |
| `05_bien_do_7pct` | (L) biên độ $\pm 7\%$: chạm sàn và tập cực trị, giả định bị phá, ước lượng $\hat\Gamma^L$ khi có hoà/kiểm duyệt (+ mô phỏng), kết quả dưới các cách xử lý | `L1*`–`L4*` |
| `06_che_do_thi_truong` | (E7) chế độ thị trường: nhãn Markov-switching/sự kiện/$RV_{21}$ trên VNINDEX, so sánh hai chế độ ($	au$, $\Delta\Gamma^L$ + BH, precedence), đồng thuận giữa các cách, mô phỏng lực phát hiện (preset quick; `NB_QUICK=1` để chạy nhẹ) | `E7*` |

Đầu ra: hình PNG `report/figure/ease/`, PDF `report/pdf/ease/`, bảng CSV + LaTeX `report/table/ease/`.
Notebook được sinh bởi `scripts/build_ease_notebooks.py` (sửa nội dung ở đó rồi chạy lại).

Mã nguồn:

| Module | Nội dung |
|---|---|
| `sql/`, `src/warehouse` | Kho dữ liệu DuckDB: staging $\to$ dim/fact $\to$ mart (lợi suất ngày/tuần/tháng, thanh khoản, chạm biên) |
| `src/causal/ease.py` | Port `causalXtreme` (GPL-3): `causal_tail_coeff`, `causal_tail_matrix`, `ease`; mặc định `tail="lower"` |
| `src/causal/simulation.py` | SCM đuôi nặng (hệ số dương) + kịch bản vi phạm giả định |
| `src/causal/sid.py` | SID (Peters & Bühlmann 2015) |
| `src/causal/benchmark.py` | Mục 5.1 bài báo, `real_data_baselines`, $\hat\Gamma^L$ theo $k$, SID bootstrap, chiều thời gian |
| `src/causal/diagnostics.py` | Chẩn đoán A1–A7 (đuôi trái) |
| `src/causal/assumptions.py` | Giả định nhiễu $\hat\varepsilon$ + von Mises (`assumption_suite`) |
| `src/diag_plots.py` | Hình chẩn đoán (skill `.claude/skills/bieu-do-chan-doan`) |
| `src/filtering/` | AR/ARMA/GARCH-$t$, GARCH-$t$ kiểm duyệt (Tobit), PCA/FA/LOO |
| `src/ease/steps_filters.py`, `steps_limits.py` | Các bước của notebook 04 và 05 |

Chạy toàn bộ bằng dòng lệnh (tại thư mục gốc): `python -m src.run_ease --reps 30`. Monte Carlo được lưu đệm
trong `data/interim/`. Test: `python -m pytest test -q -m "not slow"`.

**Lưu ý diễn giải.** Rank PC là biến thể dùng điểm chuẩn hoá của hạng. Các cặp trong E2b được chọn từ thứ tự EASE
trên chính mẫu đó nên có thiên lệch chọn. $\Gamma^L$ chỉ có tính chất "$=1$ khi và chỉ khi là tổ tiên" khi hệ số
trên đường đi dương (cú sụt truyền thành cú sụt).
