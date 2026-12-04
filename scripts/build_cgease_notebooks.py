r"""Dựng (ghi đè) các notebook CGEASE 01–07 từ nội dung trong file này.

Notebook là sản phẩm sinh ra: sửa nội dung ở đây rồi chạy lại để giữ markdown (LaTeX) và mã thống nhất::

    python scripts/build_cgease_notebooks.py            # ghi 7 notebook (chưa chạy)
    jupyter nbconvert --to notebook --execute --inplace notebook/CGEASE/0*.ipynb
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "CGEASE"

SETUP = r'''import sys
from pathlib import Path

cwd = Path.cwd().resolve()
ROOT = next(path for path in (cwd, *cwd.parents) if (path / "src" / "pipeline_cgease.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from IPython.display import Image, display

from src import config, warehouse, pipeline_cgease as pc

QUICK = False     # True: cấu hình nhẹ (n_boot = 10, n_reps = 2, p = 4) để kiểm tra nhanh
N_JOBS = None     # None: theo config.RUN.n_jobs

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", "{:.4g}".format)
writer = pc.make_writer()


def show(name: str, width: int = 1000) -> None:
    """Hiển thị hình đã lưu trong report/figure/cgease."""
    display(Image(filename=str(config.report_dirs("cgease")[0] / f"{name}.png"), width=width))
'''

LOAD = r'''
# Dữ liệu đọc từ kho DuckDB (sql/ -> data/warehouse/hose.duckdb); tự dựng lại khi dữ liệu thô thay đổi
processed = warehouse.load_processed()
data = pc.load_cgease_data(processed)             # log-return ngày gốc, 12 mã
bundle = pc.fit_filter_bundle(data, n_jobs=N_JOBS)  # 3 phân phối x {kiểm duyệt, thường} x 12 mã (đệm parquet)
variants = pc.z_variants(bundle, data)
Z = variants["cg_tail"]          # biến thể CHÍNH: phân phối từng mã chọn theo điểm đuôi trái
'''

OUTPUTS = ("**Đầu ra**: hình PNG $\\to$ `report/figure/cgease/`, PDF vector $\\to$ `report/pdf/cgease/`, "
           "bảng CSV + LaTeX $\\to$ `report/table/cgease/`.")


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
    return nbf.v4.new_code_cell(text.strip("\n"))


def notebook(cells) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


# ===========================================================================
# 01 — lọc Censored GARCH (C1)
# ===========================================================================
NB01 = [
    md(r"""
# (C1) Lọc Censored GARCH(1,1): Normal, Student-$t$, GED

Lợi suất ngày HOSE bị chặn ở $\pm 6.75\%$ (biên độ $\pm 7\%$). Mô hình Tobit-GARCH:
$$r_t = \mu + \sigma_t z_t,\quad \sigma_t^2 = \omega + a\,\tilde\varepsilon_{t-1}^2 + b\,\sigma_{t-1}^2,\quad z_t \stackrel{iid}{\sim} D_\theta,\ \mathbb E z=0,\ \mathbb E z^2=1 .$$
Phiên thường đóng góp $\log f(z_t)-\log\sigma_t$; phiên chạm trần $\log S(a^{hi}_t)$, chạm sàn $\log F(a^{lo}_t)$, với
$a_t=(c-\mu)/\sigma_t$. Phần dư tại phiên chạm biên là kỳ vọng cắt cụt $\mathbb E[z\mid z\le a_t]$ (hoặc $\ge$).

* **Normal**, **Student-$t$** (bậc tự do $\nu$) và **GED** chuẩn hoá phương sai 1:
  $f(z)=\dfrac{\nu\,e^{-\frac12|z/\lambda|^\nu}}{\lambda\,2^{1+1/\nu}\Gamma(1/\nu)}$, $\lambda=\sqrt{2^{-2/\nu}\Gamma(1/\nu)/\Gamma(3/\nu)}$.
* Bảng loglik / AIC / BIC được giữ đầy đủ ($k=4$ cho Normal, $5$ cho $t$ và GED). Nhưng biến thể **chính** chọn phân phối theo
  **điểm log-likelihood có kiểm duyệt ở đuôi trái** (xem dưới): BIC toàn phần bị khối lợi suất đúng bằng 0 (cỡ 9% số phiên, giá không
  đổi) chi phối, mà EASE chỉ dùng đuôi trái.
* GED có đuôi nhẹ (không biến thiên chính quy): ở đây nó chỉ là giả định để **lọc** $\sigma_t$; EASE dùng $Z$ thực nghiệm.

""" + OUTPUTS),
    code(SETUP + LOAD),
    md("## Tham số và tiêu chí thông tin"),
    code("c1a = pc.stepC1_params(bundle, writer)\nc1a['table'].query(\"model == 'censored'\").head(12)"),
    code("c1b = pc.stepC1_criteria(bundle, writer)\nc1b['selection']"),
    code("pd.DataFrame({'BIC toàn phần': c1b['per_variable'].value_counts(), 'điểm đuôi trái (chính)': c1b['per_tail'].value_counts(),\n"
         "                  'BIC bỏ phiên lợi suất 0': c1b['per_nonzero'].value_counts()}).fillna(0).astype(int)"),
    md(r"""
## Tiêu chí chọn phân phối: điểm đuôi trái, và BIC khi bỏ khối lợi suất 0

* **Điểm đuôi trái** (điểm log-likelihood có kiểm duyệt, Diks et al. 2011): với $q$ = phân vị 10% của lợi suất từng mã,
  $S=\sum_t \mathbf 1(x_t\le q)\log f_t(x_t)+\mathbf 1(x_t>q)\log\bigl(1-F_t(q)\bigr)$. Phiên chạm sàn nằm trong phần $x\le q$ và đóng góp
  $\log F_t(\text{sàn})$; khối lợi suất bằng 0 nằm ở $x>q$ nên chỉ góp qua xác suất vượt $q$. Cùng $q$ cho cả ba phân phối nên so sánh được.
* **BIC bỏ phiên lợi suất 0**: cộng log-likelihood từng phiên (tham số **giữ nguyên** từ lần fit đầy đủ, không fit lại vì bỏ phiên phá cấu trúc
  chuỗi) rồi tính lại BIC trên các phiên $\ne 0$. Đây chỉ là chẩn đoán xếp hạng, **không** phải BIC của một mô hình mới. Hạn chế: GED có
  $\hat\nu\approx1$ và $\hat\mu\approx0$ kẹt trên khối 0 (xem cột `nu`, `mu`).
"""),
    code("tl = c1b['tail'].query(\"model == 'censored'\")\n"
         "wide = tl.pivot(index='variable', columns='dist', values=['tail_score', 'bic_nonzero'])\n"
         "wide.columns = [f'{a}_{b}' for a, b in wide.columns]\n"
         "wide.join(tl[tl['dist'] == 'ged'].set_index('variable')[['frac_zero', 'mu', 'nu']].add_suffix('_ged'))"),
    code('show("C1d_delta_bic", 1000)'),
    md(r"""
**Đọc hình.** $\Delta$BIC $=0$ là phân phối tốt nhất của mã. (a) có kiểm duyệt, (b) bỏ qua kiểm duyệt. Chênh lệch $>10$ là
bằng chứng mạnh.
"""),
    md("## QQ và PIT"),
    code("c1e = pc.stepC1_qq(bundle, writer)\nshow('C1e_qq', 900)"),
    code("c1f = pc.stepC1_pit(bundle, writer)\nc1f['table'].query(\"model == 'censored'\").pivot(index='variable', columns='dist', values='ks_p')"),
    code("(c1f['table'].query(\"model == 'censored'\").groupby('dist')['ks_p'].agg(lambda s: int((s < 0.01).sum())).rename('số mã bị bác bỏ ở mức 1%').to_frame())"),
    code('show("C1f_pit_hist", 1100)'),
    md(r"""
PIT ngẫu nhiên hoá: $u_t=F(z_t)$ (phiên thường), $u_t\sim U(F(a^{hi}_t),1)$ (chạm trần), $u_t\sim U(0,F(a^{lo}_t))$ (chạm sàn).
**QQ** vẽ $\Phi^{-1}(u_t)$ so với $N(0,1)$ (đúng cả khi ngưỡng $a_t$ đổi theo $t$). KS với $U(0,1)$ chỉ là **xấp xỉ** (bỏ qua sai số ước lượng
tham số). **Kết quả thẳng thắn: KS bác bỏ mọi mô hình ở mức 1%** (cột đếm ở trên). Nguyên nhân chính là giá rời rạc: lợi suất đúng bằng 0 và các
bước giá làm PIT dồn thành đỉnh quanh 0.5 và các bậc thang, không phải do một phân phối nào "đúng hơn". Vì vậy KS chỉ dùng để so sánh tương đối,
không để khẳng định mô hình đúng.
"""),
    md("## Biến động có điều kiện và phần dư gán cho phiên chạm biên"),
    code("c1h = pc.stepC1_volatility(bundle, writer)\nshow('C1h_bien_dong', 1100)"),
    code("c1i = pc.stepC1_imputation(bundle, writer)\nc1i['summary']"),
    code('show("C1i_phan_du_kiem_duyet", 1000)'),
    md(r"""
**Giới hạn.** Phần dư gán $\mathbb E[z\mid z\le a_t]$ co cực trị về gần ngưỡng: đuôi trái của $Z$ bị nén nên hạng giữa các mã
cùng chạm sàn một ngày gần như hoà (đây là rủi ro đã biết của cách gán kỳ vọng có điều kiện).
"""),
]

# ===========================================================================
# 02 — Gamma(Z) và EASE (C2)
# ===========================================================================
NB02 = [
    md(r"""
# (C2) $\hat\Gamma^L(Z)$ và EASE: thứ tự $\hat\pi^Z$

$$\Gamma^L_{ij}=\lim_{u\to0^+}\mathbb E\big[1-F_j(Z_j)\mid F_i(Z_i)<u\big],\qquad \hat\Gamma^L_{ij}=\frac{1}{kn}\sum_{t:\,r^t_i>n-k} r^t_j,\quad k=\lfloor n^{0.4}\rfloor .$$
Lọc GARCH trước giúp thoả giả định độc lập theo thời gian (không còn cụm biến động) và gỡ kiểm duyệt ở biên độ giá.
EASE chạy trên $Z$ của **CGEASE (đuôi trái từng mã)**; $\hat\pi^Z$ là thứ tự thu được.

""" + OUTPUTS),
    code(SETUP + LOAD),
    md("## $\\hat\\Gamma^L(Z)$ so với $\\hat\\Gamma^L(X)$"),
    code("c2 = pc.stepC2_gamma(variants['cg_tail'], variants['raw_X'], writer)\n"
         "print('pi^Z :', ' -> '.join(c2['ease_z'].labels))\nprint('EASE trên X:', ' -> '.join(c2['ease_x'].labels))"),
    code('show("C2a_gamma_Z_X", 1150)'),
    md("## Bất định bootstrap (có điều kiện theo bộ lọc)"),
    code("c2b = pc.stepC2_bootstrap(Z, writer, n_boot=10 if QUICK else 200)\nc2b['tau_summary'].to_frame('Kendall tau của thứ tự bootstrap vs đầy đủ').T"),
    code('show("C2c_gamma_se", 650)\nshow("C2d_precedence", 650)'),
    md(r"""
Bootstrap khối dừng trên $Z$ **không** ước lượng lại GARCH, nên bất định thực sự lớn hơn; mô phỏng ở notebook 05 lặp lại cả bộ lọc.
"""),
    md("## Thứ tự theo biến thể dữ liệu"),
    code("c2o = pc.stepC2_orders(variants, writer)\nc2o['orders'][['bien_the', 'thu_tu', 'kendall_tau_vs_cg_tail']]"),
    code('show("C2f_kendall_tau", 800)\nshow("C2g_margins", 1000)'),
    md("## Độ nhạy theo $k=\\lfloor n^\\nu\\rfloor$"),
    code("c2k = pc.stepC2_k_sensitivity(variants, writer)\nshow('C2h_k_sensitivity', 1000)"),
]

# ===========================================================================
# 03 — beta^Z (C3)
# ===========================================================================
NB03 = [
    md(r"""
# (C3) $\beta^Z$ theo $\hat\pi^Z$: OLS, Ridge, Lasso và 6 thuật toán L1

Với thứ tự $\pi$, nút $j=\pi_m$ hồi quy lên $\{\pi_1,\dots,\pi_{m-1}\}$: $Z_j=c_j+\sum_i\beta_{ij}Z_i+\varepsilon_j$ ($B$: hàng = nguyên
nhân). Mục tiêu thống nhất (dữ liệu đã trừ trung bình, chặn không phạt):
$$\text{Lasso: }F(b)=\tfrac{1}{2n}\lVert y-Xb\rVert^2+\lambda\lVert b\rVert_1,\qquad \text{Ridge: }\tfrac{1}{2n}\lVert y-Xb\rVert^2+\tfrac\lambda2\lVert b\rVert^2 .$$

| Solver | Bước lặp |
|---|---|
| ISTA | $b\leftarrow S_{\lambda/L}(b-\nabla f(b)/L)$, $L=\lVert X\rVert_2^2/n$ |
| FISTA | ISTA tại điểm ngoại suy $y^k$, $t_{k+1}=\frac{1+\sqrt{1+4t_k^2}}2$ (+ restart) |
| ADMM | $b=(G+\rho I)^{-1}(c+\rho(z-u))$, $z=S_{\lambda/\rho}(b+u)$, $u\mathrel{+}=b-z$ |
| CD (tự cài) | cập nhật từng toạ độ $b_j\leftarrow S_\lambda(\cdot)/G_{jj}$ |
| CD (sklearn) | `Lasso(alpha=lam)` |
| LARS | `lars_path`, nội suy theo $\lambda$ |

Không chuẩn hoá cột ($Z$ đã xấp xỉ phương sai 1) nên $\beta$ diễn giải được. $\lambda$: `TimeSeriesSplit(5)`, quy tắc min hoặc 1SE, hoặc BIC.

""" + OUTPUTS),
    code(SETUP + LOAD + "order = pc.ease_order(Z)\nprint('pi^Z:', ' -> '.join(Z.columns[order]))"),
    md("## Đối chiếu 6 solver trên nút cuối của thứ tự"),
    code("c3 = pc.stepC3_solvers(Z, order, writer)\nc3['table'][['ten', 'coef_maxdiff', 'obj_gap', 'n_iter', 'time_record', 'time_fit', 'converged']]"),
    code('show("C3a_hoi_tu", 1100)'),
    code('show("C3c_fista_restart", 1100)\nshow("C3d_admm_rho", 1100)'),
    md(r"""
**Thuật toán nào dùng cho pipeline chính?** **CD của sklearn** (`fit_ordered_sem(..., solver="sklearn_cd")`). Cả 6 thuật toán
cùng tối ưu một hàm $F$ và khớp nhau (cột `coef_maxdiff`). Theo cột `time_fit` (một lần fit, không ghi lịch sử) CD sklearn nhanh nhất, LARS sát nó;
hình C3a đo ở chế độ ghi lịch sử nên **không** dùng để so tốc độ. ISTA/FISTA/ADMM chậm hơn và nhạy với điều kiện của $G$ hoặc $\rho$
(xem hình ADMM); các solver tự cài chỉ để phân tích thuật toán.
"""),
    md("## Đường nghiệm và chọn $\\lambda$"),
    code("c3p = pc.stepC3_paths(Z, order, writer)\nshow('C3e_lasso_path', 1250)"),
    code("c3s = pc.stepC3_selection(Z, order, writer)\nc3s['table']"),
    code('show("C3f_cv_curve", 1100)'),
    md(r"""
Với nhiễu đuôi nặng, MSE-CV bị vài ngày cực trị chi phối nên $\lambda_{\mathrm{CV}}$ không ổn định; dùng quy tắc **1SE** (thưa hơn) làm mặc định,
BIC song song. Huber/LAD là hướng mở rộng, không làm ở đây.
"""),
    md("## $\\hat B$ và $R^2$ ngoài mẫu"),
    code("c3m = pc.stepC3_sem(Z, order, writer)\nc3m['edges']"),
    code('show("C3h_B_heatmap", 1150)'),
    code("c3o = pc.stepC3_oos(Z, order, writer)\nc3o['table']"),
    code('show("C3j_r2_oos", 1000)'),
    md(r"""
Tổng log-likelihood Gauss của SEM đầy đủ như nhau với **mọi** thứ tự, nên $R^2$ ngoài mẫu chỉ đánh giá độ thưa / điều chuẩn,
**không** kiểm chứng được chiều nhân quả.
"""),
]

# ===========================================================================
# 04 — khôi phục X (C4)
# ===========================================================================
NB04 = [
    md(r"""
# (C4) Khôi phục $\beta^X$, $\Gamma^X$ và $\hat\pi^X$ của lợi suất gốc

$X_{jt}-\mu_j=\sigma_{jt}Z_{jt}$ và $Z=\mathbf 1c^\top+ZB+\varepsilon$ nên
$$\beta^X_{ij,t}=\beta^Z_{ij}\,\sigma_{jt}/\sigma_{it},\qquad \bar\beta^X_{ij}=\beta^Z_{ij}\bar r_{ij}\ \ (\text{median, mean, geomean, ls}).$$

**$\Gamma^X$** (ba cách, cộng với $\hat\Gamma^L(Z)$ thực nghiệm):
1. thực nghiệm $\hat\Gamma^L(X)$;
2. **theo mô hình**: hoán vị độc lập từng cột $\hat\varepsilon$ (áp đặt nhiễu độc lập của SCM), dựng
   $\hat X^{(r)}=\mu+\sigma\odot\big((c+\varepsilon^*)(I-B)^{-1}\big)$ với $\sigma_t$ thật, cắt ở biên độ, trung bình $R=20$ lần
   (dựng lại bằng chính $\hat\varepsilon$ cho $\hat X\equiv X$, nên không dùng);
3. **lý thuyết** (single big jump, có dấu): $A=(I-B)^{-1}$, $w_{ih}\propto|A_{hi}|^\alpha\kappa_{hi}$,
   $\Gamma^L_{ij}=\frac12+\frac12\sum_h w_{ih}\,\mathrm{sgn}A_{hi}\,\mathrm{sgn}A_{hj}$.

**Giới hạn.** Công thức có dấu là **phần mở rộng do dự án tự suy** (kiểm bằng mô phỏng, không phải mệnh đề nguyên văn của
Gnecco et al.); tiệm cận **chậm** khi $|A|$ nhỏ; quy tắc dominance (`dominant_only`) chỉ là **heuristic** mẫu hữu hạn.
Phép đổi thang dương cố định theo từng biến giữ nguyên thứ hạng trước khi cắt biên. Khi $\sigma_t$ đổi theo thời gian, cấu trúc đuôi chung có thể đổi ngay cả khi các thang biến động có đuôi nhẹ hơn nhiễu.

""" + OUTPUTS),
    code(SETUP + LOAD + "order = pc.ease_order(Z)\nfit = pc.fit_main_sem(Z, order)      # Lasso, CD sklearn, lambda theo CV 1SE\n"
         "print('pi^Z:', ' -> '.join(Z.columns[order]), '| số cạnh Lasso:', int((fit.B != 0).sum().sum()))"),
    md("## $\\beta^X$"),
    code("c4a = pc.stepC4_beta_x(fit, bundle, writer)\nc4a['table']"),
    code('show("C4a_ty_so_sigma", 800)\nshow("C4b_beta_x_t", 1100)'),
    md("## $\\Gamma^X$: thực nghiệm, theo mô hình và lý thuyết"),
    code("c4g = pc.stepC4_gamma_x(fit, bundle, writer, n_rep=5 if QUICK else 20)\n"
         "pd.DataFrame(c4g['errors']).T.rename(index=lambda k: k + ' vs lý thuyết')"),
    code('show("C4d_gamma_4", 1000)'),
    code('show("C4e_gamma_scatter", 1200)\nc4g["tails"]'),
    md("## Thứ tự $\\hat\\pi^X$"),
    code("c4o = pc.stepC4_orders(c4g, writer)\npd.read_csv(config.report_dirs('cgease')[2] / 'C4g_thu_tu_X.csv')"),
    code('show("C4h_tau_orders", 700)\nc4o'),
]

# ===========================================================================
# 05 — baselines + Monte Carlo (C5)
# ===========================================================================
NB05 = [
    md(r"""
# (C5) So sánh với các phương pháp cơ sở và Monte Carlo có đáp án

**Dữ liệu thật** (không có DAG đúng): EASE trên $Z$ (CGEASE đuôi trái), EASE trên GARCH-$t$ thường (không kiểm duyệt), EASE trên $X$ gốc,
ICA-LiNGAM, Pairwise/Direct LiNGAM (`measure="pwling"` là mặc định của `DirectLiNGAM`), Rank PC và DAG ngẫu nhiên (trên $\hat Z$).
Đánh giá bằng Kendall $\tau$, SID, độ ổn định bootstrap và $R^2$ ngoài mẫu.

**Monte Carlo có đáp án**: SCM nhiễu $t_3$ $\times$ GARCH(1,1) $\times$ kiểm duyệt $\pm6.75\%$; mỗi lần lặp **lọc lại** toàn bộ GARCH.
Thước đo: SID chuẩn hoá, ancestral distance, MSE / F1 của $\hat B$, sai số $\Gamma$ và thời gian.

""" + OUTPUTS),
    code(SETUP + LOAD),
    md("## Dữ liệu thật"),
    code("real = pc.stepC5_real_baselines(variants, writer, n_boot=10 if QUICK else 30, n_jobs=N_JOBS)\nreal['table']"),
    code('show("C5a_sid_giua_phuong_phap", 1200)\nshow("C5b_on_dinh_bootstrap", 1100)'),
    md(r"""
$R^2$ ngoài mẫu của hồi quy theo thứ tự **không** kiểm chứng chiều nhân quả (log-likelihood Gauss của SEM đầy đủ như nhau với mọi thứ tự);
nó chỉ cho biết mức thưa / điều chuẩn của từng thứ tự.
"""),
    md("## Monte Carlo"),
    code("mc = pc.stepC5_montecarlo(writer, n_reps=2 if QUICK else 30, p=4 if QUICK else 6, n=2000,\n"
         "                         scenarios=('no_censor', 'censor_7pct'), n_jobs=N_JOBS)\n"
         "mc['summary'].pivot_table(index='ten', columns='scenario', values=['sid_mean', 'ancestral_mean', 'anc_tau_mean'])"),
    code('show("C5d_mc_sid", 1100)\nshow("C5e_mc_ancestral", 1100)'),
    md(r"""
**Ghép cặp (common random numbers).** Lần lặp $r$ dùng cùng hạt giống ở mọi kịch bản: cùng DAG, hệ số, nhiễu và tham số GARCH; chỉ khác
ngưỡng kiểm duyệt / biến động. Hiệu theo từng cặp loại bỏ phương sai do DAG ngẫu nhiên, nên đo được tác động của kiểm duyệt chính xác hơn
so sánh hai mẫu độc lập. $\tau$ trong Monte Carlo chỉ tính trên các **cặp tổ tiên** của DAG thật (không phụ thuộc một thứ tự topo cụ thể).
"""),
    code("pd.read_csv(config.report_dirs('cgease')[2] / 'C5k_mc_ghep_cap.csv').query(\"metric == 'ancestral'\")"),
    code('show("C5k_mc_ghep_cap", 1200)'),
    code('show("C5f_mc_beta", 1100)\nshow("C5g_mc_gamma_err", 700)'),
    code("mc['time']"),
    md("## Tổng hợp"),
    code("summary = pc.stepC5_summary(real, mc, writer)\nsummary"),
]


# ===========================================================================
# 06 — hệ số đuôi theo giai đoạn (C6)
# ===========================================================================
NB06 = [
    md(r"""
# (C6) Hệ số đuôi trong giai đoạn căng thẳng

Chọn hai khoảng ngày rời nhau trước khi đọc ma trận. Ví dụ dưới dùng các ngày trước năm 2020 làm tham chiếu
và những tháng đầu năm 2020 làm giai đoạn căng thẳng minh họa. Mỗi khoảng được lấy cùng số phiên $n$,
ưu tiên cuối khoảng tham chiếu và đầu khoảng căng thẳng. Hai khoảng dùng cùng $k$ quan sát đuôi trái.
Thử thêm các mốc, $k$ và độ dài khối hợp lý để đánh giá độ nhạy.

Với quy ước hàng $i$ là biến điều kiện, cột $j$ là biến đích, so sánh
$\Delta\Gamma_{ij}=\Gamma_{ij,\mathrm{căng\ thẳng}}-\Gamma_{ij,\mathrm{tham\ chiếu}}$.

* **$X$ thực nghiệm:** cho biết mức đồng biến ở đuôi trên thang lợi suất quan sát đã chịu biên giá.
* **$Z$ thực nghiệm:** cho biết mức đồng biến ở đuôi sau khi lọc; $Z$ tại điểm kiểm duyệt chứa phần dư nội suy.
* **Đối chứng biến động:** cố định $\hat B^Z$, chặn, $\mu$, phân phối biên nhiễu SEM gộp mẫu và cùng ngưỡng cắt của dự án.
  Trong mỗi lần mô phỏng, dùng cùng các lượt rút nhiễu độc lập theo cột cho cả hai khoảng; chỉ thay đường $\sigma_t$.
  Ước lượng này cho biết mức thay đổi mà cơ chế biến động và cắt biên cố định có thể tạo ra theo mô hình.
  Chênh lệch với thực nghiệm cũng có thể phản ánh sai mô hình, thay đổi nhiễu hay trạng thái thị trường khác.
* **So sánh hệ số:** ước lượng OLS theo từng giai đoạn với cùng thứ tự $\hat\pi^Z$ toàn mẫu.
  Với một $\hat B^Z$ cố định, $\hat\beta^X_{ij,t}=\hat\beta^Z_{ij}\sigma_{jt}/\sigma_{it}$ giữ nguyên dấu và vị trí các số 0.
  Biến động riêng của $\Gamma$ hoặc $\beta^X_t$ khi đó chưa cho thấy DAG đã đổi.
""" + OUTPUTS),
    code(SETUP + LOAD + r"""
REFERENCE = ('2019-06-01', '2019-12-31')
STRESS = ('2020-02-03', '2020-07-31')
EDGES = (('HPG', 'SSI'), ('SSI', 'HPG'), ('VNM', 'HPG'))
K = 12
BLOCK_SIZE = 10

order = pc.ease_order(Z)
fit = pc.fit_main_sem(Z, order)
c6 = pc.stepC6_stress(
    fit, bundle, REFERENCE, STRESS, EDGES, writer,
    k=K, block_size=BLOCK_SIZE, n_boot=40 if QUICK else 400, n_sim=20 if QUICK else 200,
)
display(c6['sample'])
"""),
    md(r"""
## Kiểm tra đồng hạng ở ngưỡng

Bộ ước lượng của dự án xếp hạng theo thứ tự quan sát khi có đồng hạng. Nếu nhiều giá trị đúng bằng điểm thứ $k$
và nhóm đó cắt qua vị trí $k$, việc chọn phiên đuôi phụ thuộc vào cách phá đồng hạng. Đọc bảng này cùng tỷ lệ
chạm biên và thử độ nhạy theo $k$, nhất là với $X$.
"""),
    code("display(c6['ties'].query('tie_cat_qua_k'))\nshow('C6f_heatmap_delta_gamma', 1200)"),
    md(r"""
## Khoảng bất định và diễn biến theo thời gian

Khoảng 95% percentile là khoảng **từng cặp, thăm dò**. Bootstrap lấy cùng khối ngày cho các mã và cho $X$,
$Z$ trong từng khoảng. Nó giữ cố định bộ lọc đã ước lượng toàn mẫu và mốc chế độ, chưa phản ánh bất định của
bước lọc hay việc chọn mốc sau quan sát. Các khoảng này chưa hiệu chỉnh cho nhiều cặp và chỉ áp dụng cho hiệu
thực nghiệm. Với các cặp được chọn sau khi xem kết quả, diễn giải các khoảng như thống kê mô tả.

Chuỗi dưới dùng cửa sổ 126 phiên có chồng lấn nên các điểm gần nhau phụ thuộc. Đây là phân tích hồi cứu.
Để xác nhận đổi cấu trúc, cần mô hình cho phép $B^Z$ hoặc tập cha thay đổi, bất định của thứ tự, kiểm tra
độ ổn định và so sánh với đối chứng giữ nguyên cấu trúc. Nếu mục tiêu là ảnh hưởng trễ theo nghĩa Granger,
cần định nghĩa sự kiện đuôi theo thời gian và đưa lịch sử vào mô hình dự báo.
"""),
    code("display(c6['comparisons'])\nshow('C6g_gamma_truot', 1100)"),
    code("display(c6['delta_beta_z'])\n"
         "c6['names'], c6['rolling_gamma'].shape  # (ngày cuối cửa sổ, mã điều kiện, mã đích)"),
]



# ===========================================================================
# Ô "Đọc kết quả" (viết theo số liệu thật của lần chạy gần nhất; sửa lại nếu dữ liệu / tham số đổi)
# ===========================================================================
READ_NB01 = r"""
## Đọc kết quả

* **Chọn phân phối.** BIC toàn phần chọn GED cho 11/12 mã (Student-$t$ chỉ cho CTG). Đây phần lớn là hiệu ứng của khối lợi suất đúng bằng 0
  (trung bình 10.4% số phiên, tối đa 21.9%): GED kẹt $\hat\mu\approx10^{-8}$ và $\hat\nu\approx0.93$ (khoảng 0.6--1.14; 0.6 là biên dưới của bộ tối ưu, tức ước lượng chạm biên), tức đỉnh nhọn tại 0,
  không phải đuôi phù hợp hơn. Điểm đuôi trái chọn Student-$t$ cho 11/12 mã (GED chỉ cho SSI); BIC tính lại khi bỏ phiên lợi suất 0
  (tham số giữ nguyên, chỉ là chẩn đoán) chọn $t$ cho 11/12 mã. Vì vậy biến thể chính của CGEASE dùng **tiêu chí đuôi trái** (`cg_tail`);
  các biến thể BIC / chung vẫn được giữ để đối chiếu ở notebook 02.
* **PIT-KS bác bỏ cả ba phân phối ở mức 1% với cả 12 mã** (p lớn nhất $\approx5\cdot10^{-4}$). Nguyên nhân chủ yếu là giá rời rạc và khối 0,
  nên không có phân phối nào "đúng"; KS chỉ để so sánh tương đối.
* **QQ theo PIT.** Student-$t$ và GED bám đường chéo cả hai đuôi (các mã đại diện), Normal lệch rõ ở cả hai đuôi (đuôi dày hơn Normal).
  Chỗ phẳng ở giữa là khối lợi suất 0.
"""

READ_NB02 = r"""
## Đọc kết quả

* $\hat\pi^Z$ (biến thể đuôi trái): VNM $\to$ SHB $\to$ HAG $\to$ VCB $\to$ DXG $\to$ MSN $\to$ HPG $\to$ MBB $\to$ SSI $\to$ CTG $\to$ STB $\to$ KBC.
  Các biến thể lọc khác cho thứ tự khá gần ($\tau$ từ 0.64 đến 1 so với biến thể chính), còn EASE trên $X$ gốc chỉ đạt $\tau\approx0.52$:
  lọc GARCH làm đổi thứ tự một cách đáng kể.
* **Thứ tự kém ổn định.** Bootstrap khối dừng (có điều kiện theo bộ lọc, 200 mẫu): $\tau$ của thứ tự bootstrap so với thứ tự đầy đủ có trung bình
  0.59 (khoảng 0.27--0.91). Xác suất $P(i\prec j)$ ở hình trên cho biết cặp nào đáng tin hơn; đừng đọc $\hat\pi^Z$ như một thứ tự chắc chắn.
* Độ nhạy theo $k$ xem hình cuối: $\tau$ giữa các $\nu$ khác nhau cho biết mức phụ thuộc vào lựa chọn $k=\lfloor n^{\nu}\rfloor$.
"""

READ_NB03 = r"""
## Đọc kết quả

* 6 solver cùng nghiệm: sai khác hệ số lớn nhất $\le 4\cdot10^{-7}$. Thời gian ở hình **C3a** đo ở chế độ *ghi lịch sử* (mỗi vòng một lần
  `fit` để ghi mục tiêu) nên CD của sklearn trông chậm nhất (cỡ vài chục ms); **không** dùng để so tốc độ thực tế. Bảng đối chiếu có thêm cột
  `time_fit` (một lần fit duy nhất, trung vị 5 lần; số cụ thể đổi theo lần chạy): CD sklearn và LARS cỡ 2 ms, nhanh nhất; CD tự cài kế tiếp;
  ISTA, FISTA, ADMM cỡ 8--10 ms. Pipeline chính dùng CD sklearn theo số liệu `time_fit` (nhanh nhất, chênh LARS nhỏ).
* **Lưới $\lambda$.** Đã kéo xuống $10^{-4}\lambda_{\max}$ (trước là $10^{-3}$); dù vậy $\lambda_{\mathrm{CV}}$ vẫn chạm biên dưới ở 8/11 nút
  (cột `cv_cham_bien_duoi`): CV theo MSE gần như không muốn phạt, nên $\hat\beta$ ở mức "min" gần OLS. Quy tắc **1SE** cho $\lambda$ lớn hơn nhiều
  nhưng vẫn giữ 51/66 cạnh khác 0 (đồ thị dày), nên $\hat B$ không nên đọc là đồ thị thưa.
* $R^2$ ngoài mẫu: thứ tự $\hat\pi^Z$ và bộ lọc GARCH ước lượng trên **toàn mẫu**, nên đây không phải đánh giá dự báo thật sự, và không kiểm chứng
  chiều nhân quả.
"""

READ_NB04 = r"""
## Đọc kết quả

* **$\Gamma^{\mathrm{theory}}$ gần như nhị phân** (0.5 hoặc 1): do quy tắc dominance (`dominant_only`, heuristic mẫu hữu hạn) chọn một nguyên nhân "áp đảo"
  cho mỗi cặp. So với các ma trận thực nghiệm (khoảng 0.7--0.95) lệch xa: MAE theo $\Gamma^{\mathrm{theory}}$ là
  0.18 ($Z$), 0.19 ($X$), 0.27 (mô hình); tương quan chỉ 0.38, 0.28, 0.49.
* **$\hat\pi^X$ lý thuyết khớp kém $\hat\pi^Z$**: $\tau\approx0.06$ (thực nghiệm trên $X$: 0.52; theo mô hình: 0.61). Do đó không dùng
  $\Gamma^{\mathrm{theory}}$ để suy ra thứ tự thật, chỉ như một đối chiếu tiệm cận.
* $\Gamma^X$ theo mô hình ($\approx0.5$--$0.8$) thấp hơn $\Gamma^L(X)$ thực nghiệm: mô hình áp đặt nhiễu độc lập nên có thể mất phần phụ thuộc đuôi
  còn lại trong dữ liệu (chưa kiểm chứng nguyên nhân).
* Lý thuyết giả định cùng chỉ số đuôi; $\hat\alpha^{\mp}$ ước lượng khác nhau giữa các mã và hai phía (bảng C4f), nên công thức chỉ gần đúng.
"""

READ_NB05 = r"""
## Đọc kết quả

* **Dữ liệu thật.** Thứ tự của CGEASE (đuôi trái) khác xa các baseline: $\tau$ so với EASE trên $X$ gốc là 0.52 và âm so với ICA-LiNGAM / Pairwise
  LiNGAM ($-0.12$ và $-0.21$); Rank PC không cho thứ tự (có chu trình). Không có đáp án nên chưa thể nói phương pháp nào đúng hơn. $R^2$ ngoài mẫu
  gần như bằng nhau giữa các thứ tự ($\approx0.19$--$0.20$).
* **Monte Carlo (30 lần lặp ghép cặp, $p=6$, $n=2000$): LiNGAM mạnh nhất** trên SCM tuyến tính nhiễu không Gauss ($t_3$): SID và ancestral distance
  bằng 0 ở cả hai kịch bản. CGEASE (đuôi trái) có SID trung bình 0.044 (SE 0.017); hiệu ghép cặp (CGEASE $-$ ICA-LiNGAM) về ancestral distance là
  $+0.027\pm0.010$ (SE), tức LiNGAM tốt hơn khoảng 2.7 SE. EASE trên $X$ kém CGEASE: (EASE-$X$ $-$ CGEASE) $=+0.027\pm0.011$; Rank PC và ngẫu nhiên kém rõ rệt.
  Các biến thể CGEASE (Normal, $t$, GED, BIC, đuôi trái) khó phân biệt (hiệu ghép cặp $\le0.004$ về ancestral).
* **Kiểm duyệt $\pm6.75\%$ ở mô phỏng gần như không đổi kết quả** (hiệu ghép cặp kịch bản $-$ không kiểm duyệt: $0.000\pm0.006$ với CGEASE),
  vì chỉ khoảng 0.9% quan sát chạm biên. Không kết luận được "CGEASE tốt hơn" từ các số liệu này; chỉ thấy nó không kém EASE trên $X$.
* $\tau$ ở Monte Carlo chỉ tính trên các cặp tổ tiên của DAG thật. Thời gian: CGEASE cần khoảng 56 s mỗi lần lặp ở kịch bản kiểm duyệt (7.5 s khi không kiểm duyệt; gần như toàn bộ do lọc GARCH-$t$ kiểm duyệt; GED chỉ vài giây),
  LiNGAM dưới 0.3 s.
"""


# ===========================================================================
# 07 — chế độ thị trường trên Z (E7 trên CGEASE)
# ===========================================================================
SETUP07 = (SETUP.replace("import sys\n", "import os\nimport sys\n", 1)
           .replace("QUICK = False     # True: cấu hình nhẹ (n_boot = 10, n_reps = 2, p = 4) để kiểm tra nhanh",
                    "QUICK = os.environ.get(\"NB_QUICK\") == \"1\"   # NB_QUICK=1: cấu hình nhẹ; kết quả ghi vào report/_quick")
           .replace("writer = pc.make_writer()", "config.RUN.quick = QUICK\nwriter = pc.make_writer()"))

NB07 = [
    md(r"""
# (C7) Chế độ thị trường: $X$ hay $Z$ — đổi do cấu trúc hay do $\sigma$? (Q3)

Cùng phép so sánh hai chế độ (bình ổn / căng thẳng) như `notebook/EASE/06_che_do_thi_truong.ipynb` nhưng chạy song song
trên $X$ (lợi suất gốc) và $Z$ (phần dư chuẩn hoá của bộ lọc GARCH kiểm duyệt, biến thể **chính**: phân phối từng mã
chọn theo điểm đuôi trái, `select_dist(bundle, "tail")`). Cùng nhãn, cùng $n$, cùng $k=\lfloor n^{0.4}\rfloor$, """
r"""cùng hạt giống.

**Cách đọc.** $\Gamma^L$ chỉ dùng hạng, nên đổi mức $\sigma$ không đổi hằng số không làm $\Gamma^L$ đổi; nhưng """
r"""$\sigma_t$
biến thiên và chung giữa các mã tạo cực trị đồng thời, làm $\Gamma^L(X)$ tăng ở chế độ căng thẳng dù cấu trúc không đổi.
Bộ lọc gỡ phần này khỏi $Z$. Vì vậy:

* $\Delta\Gamma^L(X)$ lớn mà $\Delta\Gamma^L(Z)$ không có ý nghĩa: **phù hợp với** giả thuyết thay đổi do $\sigma$, chưa
  chứng minh nó. "Không có ý nghĩa" không đồng nghĩa $\Delta\Gamma^L(Z)\approx 0$ (có thể do thiếu lực, hoặc bộ lọc
  ước lượng toàn mẫu). Cần thêm: khoảng tin cậy của $\Delta\Gamma^L(Z)$ hẹp và chứa 0, **hoặc** kiểm định trực tiếp hiệu
  $\Delta\Gamma^L(X)-\Delta\Gamma^L(Z)$ theo cạnh. Kiểm định này chưa có trong `src/`; đây là bước còn phải làm.
* $\Delta\Gamma^L(Z)$ vẫn có cạnh vượt BH: gợi ý thay đổi cấu trúc (hoặc sai mô hình lọc).
* Không bên nào có ý nghĩa, kể cả khi $\Delta\Gamma^L(Z)\ge\Delta\Gamma^L(X)$: **không kết luận**; lực phát hiện thấp
  (xem phần mô phỏng).

Điều kiện: bộ lọc ước lượng trên **toàn mẫu** (không theo chế độ); $Z$ tại điểm kiểm duyệt chứa phần dư nội suy.
Mọi phép lọc nằm ở `src/cgease/`; không dùng biên $\pm 7\%$ như một biến thể riêng (xem EASE 05).

""" + OUTPUTS),
    code(SETUP07 + LOAD + r'''
from src.causal.regime import compare_regimes
from src.ease import plot_delta_gamma, stepE7_power, stepE7_regimes
from src.plotting import create_subplots, make_heatmap

KW = dict(n_sub=10, n_boot=19, n_perm=19) if QUICK else dict(n_sub=50, n_boot=200, n_perm=200)
KW["block_size"] = 10
assert Z.index.equals(data.index) and list(Z.columns) == list(data.columns)
print(data.shape, Z.shape, "| QUICK =", QUICK)
'''),
    md(r"""
## (E7a) Nhãn chế độ trên VNINDEX

Ba cách: Markov-switching theo phương sai, sự kiện (khoảng tạm), $RV_{21}$ trễ 1 phiên. Bảng và hình lưu ở thư mục
cgease dưới tên `E7a`, `E7b`.
"""),
    code("regimes = stepE7_regimes(processed, writer)\npd.read_csv(writer.table_dir / 'E7a_che_do.csv')"),
    code('show("E7b_che_do_vnindex", 1100)'),
    md(r"""
## (C7a) So sánh hai chế độ trên $X$ và $Z$

Bảng C7a: $\tau$ (Kendall giữa hai thứ tự EASE, p hoán vị một phía) và tóm tắt $\Delta\Gamma^L$ (căng thẳng trừ bình ổn)
theo chuỗi. `delta_tb` là trung bình $\Delta\Gamma^L$ trên 132 cạnh; `rho_xz` là tương quan hạng của """
r"""$\Delta\Gamma^L(X)$ và
$\Delta\Gamma^L(Z)$ theo cạnh.
"""),
    code(r'''
cmp = {s: {m: compare_regimes(D, reg, series=s, **KW) for m, reg in regimes.items()} for s, D in (("X", data), '''
r'''("Z", Z))}
rows = []
for m in regimes:
    dx, dz = (cmp[s][m].delta.set_index(["nguyen_nhan", "ket_qua"]) for s in ("X", "Z"))
    rho = float(dx["chenh_lech"].corr(dz["chenh_lech"].reindex(dx.index), method="spearman"))
    for s, d in (("X", dx), ("Z", dz)):
        c = cmp[s][m]
        rows.append({"phuong_phap": m, "chuoi": s, "n": c.n, "k": c.k, "tau_stat": c.tau_summary["tau_stat"],
                     "p_tau": c.tau_summary["p_tau"], "delta_tb": d["chenh_lech"].mean(),
                     "delta_abs_tb": d["chenh_lech"].abs().mean(), "n_p_nho": int((d["p"] < 0.05).sum()),
                     "n_bh": int(d["co_y_nghia"].sum()), "rho_xz": rho})
q3 = pd.DataFrame(rows)
writer.save_table(q3, "C7a_X_vs_Z", r"So sánh hai chế độ trên $X$ và $Z$: $\tau$, $\Delta\Gamma^L$ trung bình và số '''
r'''cạnh vượt BH")
writer.save_table(pd.concat([cmp[s][m].delta.assign(phuong_phap=m, chuoi=s) for s in cmp for m in regimes], '''
r'''ignore_index=True),
                  "C7b_delta_gamma", r"$\Delta\Gamma^L$ theo cạnh trên $X$ và $Z$ (căng thẳng trừ bình ổn), kèm BH")
q3
'''),
    md("Heatmap $\\Delta\\Gamma^L$ (hàng trên: $X$; hàng dưới: $Z$; chấm = vượt BH) và phân tán $\\Delta\\Gamma^L(Z)$ theo $\\Delta\\Gamma^L(X)$."),
    code(r'''
fig, axes = create_subplots(2, len(regimes), figsize=(6 * len(regimes), 10))
for r, s in enumerate(("X", "Z")):
    for c_, m in enumerate(regimes):
        ax = axes[r * len(regimes) + c_]
        plot_delta_gamma(cmp[s][m], ax=ax)
        ax.set_title(rf"${s}$: {m}")
writer.save_figure(fig, "C7c_heatmap_delta", r"$\Delta\Gamma^L$ giữa hai chế độ trên $X$ (trên) và $Z$ (dưới)")
show("C7c_heatmap_delta", 1250)

fig, axes = create_subplots(1, len(regimes), figsize=(5 * len(regimes), 4.6))
for ax, m in zip(axes, regimes, strict=True):
    dx, dz = (cmp[s][m].delta.set_index(["nguyen_nhan", "ket_qua"])["chenh_lech"] for s in ("X", "Z"))
    ax.scatter(dx, dz.reindex(dx.index), s=10, alpha=0.7)
    lim = float(max(dx.abs().max(), dz.abs().max())) * 1.05
    ax.plot([-lim, lim], [-lim, lim], ls=":", color="grey", lw=1)
    ax.axhline(0, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
    ax.set(title=m, xlabel=r"$\Delta\Gamma^L(X)$", ylabel=r"$\Delta\Gamma^L(Z)$")
writer.save_figure(fig, "C7d_scatter_delta", r"$\Delta\Gamma^L(Z)$ theo $\Delta\Gamma^L(X)$ từng cạnh")
show("C7d_scatter_delta", 1200)
'''),
    md(r"""
Điểm nằm dưới đường $y=x$ và gần trục hoành: phần tăng $\Gamma^L$ của $X$ biến mất sau lọc (do $\sigma$). Điểm bám đường
$y=x$: phần thay đổi còn nguyên trên $Z$. Cạnh nào vượt BH đọc ở `C7b_delta_gamma`.
"""),
    code("d_z = pd.read_csv(writer.table_dir / 'C7b_delta_gamma.csv')\nd_z.sort_values('p').groupby('chuoi').head(8)[['chuoi', 'phuong_phap', 'nguyen_nhan', 'ket_qua', 'gamma_a', 'gamma_b', 'chenh_lech', 'p', 'q_bh', 'co_y_nghia']]"),
    md(r"""
## (C7b) Ma trận ưu tiên (precedence) theo chế độ, $X$ và $Z$ (Markov-switching)

$P_{ij}$ = tỷ lệ mẫu con mà $i$ đứng trước $j$ trong thứ tự EASE. Hiệu căng thẳng trừ bình ổn, hàng trên $X$, hàng """
r"""dưới $Z$.
"""),
    code(r'''
fig, axes = create_subplots(1, 2, figsize=(11, 4.8))
for ax, s in zip(axes, ("X", "Z"), strict=True):
    c = cmp[s]["markov"]
    pa, pb = (c.precedence[r].to_numpy() for r in c.regimes)
    names = list(c.precedence[c.regimes[0]].index)
    make_heatmap(ax, pb - pa, names, vmin=-1, vmax=1, cbar_label=r"$\Delta P_{ij}$", tick_fontsize=8)
    ax.set(title=rf"${s}$: $P^{{CT}}-P^{{BO}}$", xlabel="Mã j", ylabel="Mã i")
writer.save_figure(fig, "C7e_precedence", "Thay đổi ma trận ưu tiên giữa hai chế độ trên $X$ và $Z$ (Markov-switching)")
show("C7e_precedence", 1100)
'''),
    md(r"""
## (C7c) Lực phát hiện (mô phỏng P2): $X$ và $Z$ oracle

Kịch bản `null_sigma` (cấu trúc cố định, chỉ $\sigma_t$ đổi): với $Z$ oracle kỳ vọng tỷ lệ $pprox 0{,}05$; với $X$ """
r"""có thể
vượt xa, đó là hiệu ứng $\sigma$ (báo động giả về cấu trúc), không phải lỗi hiệu chuẩn. `flip_edge`, `reorder` đo """
r"""lực phát hiện.
$Z$ ở đây là $X/\sigma_t$ với $\sigma_t$ **thật** (cận trên của điều bộ lọc làm được), không phải $Z$ của bộ lọc """
r"""ước lượng.
Preset `quick` (2 lần lặp) chỉ kiểm tra chạy được; đặt `POWER_PRESET = "full"` (và `N_JOBS = -1`) cho kết quả đọc được.
"""),
    code(r'''
POWER_PRESET = "quick"
power = stepE7_power(writer, preset=POWER_PRESET, n_jobs=N_JOBS)
power["summary"]
'''),
    code('show("E7g_power_tau", 1250)\nshow("E7h_power_delta", 1250)'),
    md(r"""
## Cảnh báo

1. **Lực thấp.** $n\approx 250$–$500$ mỗi chế độ cho $k$ cỡ 10–13; "không khác biệt" trên $Z$ có thể chỉ là thiếu lực.
   So bảng power ($X$ và $Z$ oracle) trước khi diễn giải Q3.
2. **Bộ lọc cố định toàn mẫu.** Nếu cấu trúc động lực của $\sigma_t$ khác theo chế độ, $Z$ có thể còn dư biến động; """
r"""bootstrap
   ở đây không ước lượng lại bộ lọc nên bất định thực sự lớn hơn.
3. **Chọn mẫu và nhiều so sánh.** Nhãn Markov dùng xác suất làm trơn; 132 cạnh hiệu chỉnh BH; cạnh chọn sau khi xem """
r"""kết quả
   chỉ đọc mô tả.
"""),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    books = {"01_loc_censored_garch.ipynb": NB01, "02_gamma_ease_tren_Z.ipynb": NB02,
             "03_beta_Z_ols_ridge_lasso.ipynb": NB03, "04_khoi_phuc_X.ipynb": NB04,
             "05_baselines_montecarlo.ipynb": NB05, "06_cang_thang.ipynb": NB06,
             "07_che_do_thi_truong_Z.ipynb": NB07}
    READS = {"01_loc_censored_garch.ipynb": READ_NB01, "02_gamma_ease_tren_Z.ipynb": READ_NB02,
             "03_beta_Z_ols_ridge_lasso.ipynb": READ_NB03, "04_khoi_phuc_X.ipynb": READ_NB04,
             "05_baselines_montecarlo.ipynb": READ_NB05}
    only = set(sys.argv[1:])
    for name, cells in books.items():
        if only and name not in only:
            continue
        read = [md(READS[name])] if name in READS else []
        nbf.write(notebook(cells + read), OUT / name)
        print("ghi", (OUT / name).relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
