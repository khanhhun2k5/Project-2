# CGEASE — Censored GARCH + EASE + SEM tuyến tính trên cổ phiếu HOSE

Chạy theo thứ tự (notebook chỉ gọi hàm trong `src/`, không lặp code). Dữ liệu đọc từ kho DuckDB bằng
`src.warehouse.load_processed()`; 12 mã giống notebook EASE. Kế hoạch: `.claude/plans/cgease_plan.md`.

Ý tưởng: lọc lợi suất ngày bằng GARCH(1,1) có **kiểm duyệt** biên độ $\pm 6.75\%$ với nhiễu Normal / Student-$t$ / GED
$\to$ phần dư chuẩn hoá $Z$ $\to$ EASE ($\Gamma^L$) cho thứ tự $\hat\pi^Z$ $\to$ SEM tuyến tính theo thứ tự (OLS, Ridge, Lasso)
$\to$ khôi phục $\beta^X$, $\Gamma^X$, $\hat\pi^X$ của lợi suất gốc $\to$ so sánh với baselines và Monte Carlo có đáp án.

| Notebook | Nội dung | Tiền tố |
|---|---|---|
| `01_loc_censored_garch` | Lọc Normal/$t$/GED, loglik/AIC/BIC, chọn theo điểm đuôi trái (chính) / BIC, PIT–KS, QQ theo PIT, biến động, phần dư kiểm duyệt | `C1*` |
| `02_gamma_ease_tren_Z` | $\hat\Gamma^L(Z)$ và $\hat\Gamma^L(X)$, EASE $\to\hat\pi^Z$, bootstrap, thứ tự theo biến thể, độ nhạy theo $k$ | `C2*` |
| `03_beta_Z_ols_ridge_lasso` | OLS, Ridge, Lasso; 6 solver (ISTA, FISTA, ADMM, CD tự cài, CD sklearn, LARS): hội tụ, đường nghiệm, CV/1SE/BIC, $R^2$ ngoài mẫu | `C3*` |
| `04_khoi_phuc_X` | $\beta^X=\beta^Z\sigma_j/\sigma_i$; $\Gamma^X$ thực nghiệm / theo mô hình / lý thuyết; $\hat\pi^X$ | `C4*` |
| `05_baselines_montecarlo` | EASE trên $X$, GARCH thường, ICA-LiNGAM, Pairwise LiNGAM, Rank PC, ngẫu nhiên; Monte Carlo có đáp án, ghép cặp (30 lần lặp) | `C5*` |
| `06_cang_thang` | $\hat\Gamma^L(X)$ theo cửa sổ trượt, so sánh hai giai đoạn, mô phỏng tác động của biến động với SEM cố định, ước lượng lại $\beta^Z$ và bootstrap khối thăm dò | `C6*` |
| `07_che_do_thi_truong_Z` | (C7) cùng so sánh hai chế độ như EASE 06 trên $X$ và $Z$ (CGEASE, phân phối chọn theo đuôi trái), trả lời Q3: đổi do cấu trúc hay do $\sigma$; mô phỏng lực phát hiện ($X$ và $Z$ oracle) | `C7*`, `E7*` |

Đầu ra: hình PNG `report/figure/cgease/`, PDF `report/pdf/cgease/`, bảng CSV + LaTeX `report/table/cgease/`.

## Dựng và chạy

```
python scripts/build_cgease_notebooks.py
jupyter nbconvert --to notebook --execute --inplace notebook/CGEASE/0*.ipynb
```

Notebook được sinh bởi `scripts/build_cgease_notebooks.py` (sửa nội dung ở đó). Đặt `QUICK = True` ở ô đầu để chạy nhẹ
(`n_boot = 10`, `n_reps = 2`, `p = 4`). Kết quả lọc GARCH và Monte Carlo được đệm trong `data/interim/`.

## Mã nguồn

| Module | Nội dung |
|---|---|
| `src/filtering/censored_garch.py` | GARCH(1,1) Tobit Normal/$t$/GED, mômen cắt cụt, AIC/BIC, PIT |
| `src/causal/sem_regression.py` | Hồi quy phạt theo thứ tự, 6 solver L1, chọn $\lambda$, $R^2$ ngoài mẫu |
| `src/causal/tail_recovery.py` | $\beta^X$, $\Gamma$ lý thuyết có dấu, $\Gamma^X$ theo mô hình |
| `src/causal/simulation.py` | `simulate_censored_garch_scm` (SCM + GARCH + kiểm duyệt, có đáp án) |
| `src/cgease/` | `steps_filter` (C1), `steps_ease` (C2), `steps_beta` (C3), `steps_recover` (C4), `steps_baselines` (C5); mặt tiền `src/pipeline_cgease.py` |

## Thời gian chạy (đo thật; đệm trống / đệm sẵn)

| Notebook | Đệm trống | Đệm sẵn |
|---|---|---|
| 01 | ~44 s | ~26 s |
| 02 | ~27 s | cùng |
| 03 | ~37 s | cùng |
| 04 | ~25 s | cùng |
| 05 (30 lần lặp ghép cặp x 2 kịch bản) | ~277 s | xem báo cáo (đệm sẵn) |

Mục tiêu mỗi notebook $\le$ 5 phút: đạt.

## Lưu ý diễn giải

* Công thức $\Gamma$ lý thuyết **có dấu** là phần mở rộng do dự án tự suy (kiểm bằng mô phỏng), tiệm cận chậm khi $|A|$ nhỏ;
  quy tắc dominance (`dominant_only`) chỉ là hiệu chỉnh mẫu hữu hạn (heuristic).
* Lý thuyết giả định mọi cột cùng chỉ số đuôi; nếu đuôi hai phía khác chỉ số thì $\Gamma$ thực nghiệm lệch xa công thức.
* Bootstrap trên dữ liệu thật là **có điều kiện** theo bộ lọc; Monte Carlo lặp lại cả bộ lọc.
* $R^2$ ngoài mẫu không kiểm chứng chiều nhân quả. GED có đuôi nhẹ: chỉ dùng để lọc, EASE dùng $Z$ thực nghiệm.
* **Chọn phân phối lọc.** BIC toàn phần chọn GED cho gần mọi mã chủ yếu vì khối lợi suất đúng bằng 0 (~10% số phiên; $\hat\nu\approx0.93$,
  $\hat\mu\approx0$). Biến thể chính (`cg_tail`) chọn theo điểm log-likelihood có kiểm duyệt ở đuôi trái (10% thấp nhất, gồm cả phiên chạm sàn);
  BIC tính lại khi bỏ phiên lợi suất 0 (tham số giữ nguyên, không fit lại) chỉ là chẩn đoán. PIT-KS bác bỏ mọi mô hình ở mức 1%.
* **Monte Carlo ghép cặp.** Lần lặp $r$ dùng cùng hạt giống ở mọi kịch bản (cùng DAG, nhiễu, tham số GARCH); chỉ khác ngưỡng kiểm duyệt.
  $	au$ trong Monte Carlo chỉ tính trên các cặp tổ tiên của DAG thật. Khoá đệm gồm `limits()`, nội dung kịch bản, bậc tự do nhiễu, tham số mô phỏng.


## So sánh các giai đoạn căng thẳng

Chọn trước giai đoạn, các mã, cạnh cần xem và tỷ lệ đuôi. Notebook 06 dùng hai giai đoạn minh họa và bộ lọc ước lượng trên toàn mẫu để phân tích hồi cứu. Cửa sổ trượt dùng các phiên kết thúc tại ngày hiển thị, số phiên và tỷ lệ đuôi có thể cấu hình. Các cửa sổ chồng lấn dùng để mô tả diễn biến.

Đọc chênh lệch $\hat\Gamma^L(X)$ cùng với $\hat\Gamma^L(Z)$, hệ số $\hat\beta^Z$ ước lượng theo từng giai đoạn và chênh lệch mô phỏng khi giữ chung SEM và phân phối nhiễu. Khi $B^Z$ cố định, $\sigma_{jt}/\sigma_{it}>0$ giữ nguyên dấu và vị trí các hệ số bằng 0 của $B^X(t)$. Những thay đổi của mức $\Gamma$ tạo giả thuyết về cấu trúc. Kết luận về cạnh xuất hiện, biến mất hoặc đảo chiều còn cần mô hình cho phép các thay đổi đó và đánh giá bất định của thứ tự cùng các cạnh.
