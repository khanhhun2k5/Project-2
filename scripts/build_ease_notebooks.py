r"""Dựng (ghi đè) các notebook EASE 01–06 từ nội dung trong file này.

Notebook là sản phẩm sinh ra: sửa nội dung ở đây rồi chạy lại để giữ markdown (LaTeX) và mã thống nhất::

    python scripts/build_ease_notebooks.py            # ghi 6 notebook (chưa chạy)
    jupyter nbconvert --to notebook --execute --inplace notebook/EASE/0*.ipynb
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "EASE"

SETUP = r'''import sys
from pathlib import Path

cwd = Path.cwd().resolve()
ROOT = next(path for path in (cwd, *cwd.parents) if (path / "src" / "pipeline_ease.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from IPython.display import Image, display

from src import config, warehouse, pipeline_ease as pe

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", "{:.4g}".format)
writer = pe.make_writer()


def show(name: str, width: int = 1000) -> None:
    """Hiển thị hình đã lưu trong report/figure/ease."""
    display(Image(filename=str(config.REPORT_FIGURE_EASE / f"{name}.png"), width=width))
'''

LOAD = r'''
# Dữ liệu đọc từ kho DuckDB (sql/ -> data/warehouse/hose.duckdb); tự dựng lại khi dữ liệu thô thay đổi
processed = warehouse.load_processed()
'''

OUTPUTS = ("**Đầu ra**: hình PNG $\\to$ `report/figure/ease/`, PDF vector $\\to$ `report/pdf/ease/`, "
           "bảng CSV + LaTeX $\\to$ `report/table/ease/`.")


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
# 01 — thuật toán
# ===========================================================================
NB01 = [
    md(r"""
# (E0) EASE — thuật toán, cài đặt và kiểm chứng

**EASE** (*Extremal Ancestral SEarch*, Gnecco, Meinshausen, Peters & Engelke, *JRSS-B* 2021) ước lượng
**thứ tự nhân quả** của một mô hình cấu trúc nhân quả (SCM) tuyến tính đuôi nặng chỉ từ các quan sát cực trị.
Cài đặt ở `src/causal/ease.py` là bản port từ gói R [`causalXtreme`](https://github.com/nicolagnecco/causalXtreme)
(GPL-3) và được **đối chiếu số với mã R gốc** (mục 2).

Dự án chỉ dùng **hệ số đuôi nhân quả bên trái** $\Gamma^L$ (đuôi lỗ): câu hỏi là *cú sụt mạnh của mã nào lan sang
mã nào*.

""" + OUTPUTS),
    md(r"""
## 1. Mô hình, hệ số đuôi nhân quả trái và thuật toán

**Mô hình.** $X_j = \sum_{i \in \mathrm{pa}(j)} \beta_{ij} X_i + \varepsilon_j$ trên một DAG, nhiễu $\varepsilon_j$
độc lập, biến thiên chính quy ở đuôi trái với cùng chỉ số $\alpha$:
$$P(-\varepsilon_j > x) = c_j\, \ell(x)\, x^{-\alpha}, \qquad \ell \text{ biến thiên chậm}.$$

**Hệ số đuôi nhân quả trái.** Với $F_j$ là hàm phân phối của $X_j$,
$$\Gamma^L_{ij} = \lim_{u \to 0^+} \mathbb E\big[\, 1 - F_j(X_j) \;\big|\; F_i(X_i) < u \,\big],$$
tức là $\Gamma^L_{ij} = \Gamma_{ij}(-X)$: hệ số đuôi trên của bài báo áp dụng cho $-X$. Định lý của bài báo
(với hệ số $\beta > 0$ trên đường đi, như lợi suất cổ phiếu cùng chiều) cho $\Gamma^L_{ij} = 1$ nếu $i$ là tổ tiên
của $j$ và $\Gamma^L_{ij} < 1$ nếu không.

Ước lượng dùng hạng $r^t_j$ của $-X_j$ (hạng lớn = lỗ lớn) và $k$ quan sát lỗ nặng nhất của $X_i$:
$$\hat\Gamma^L_{ij} = \frac{1}{k\,n}\sum_{t:\; r_i^t > n-k} r_j^t, \qquad k = \lfloor n^{0.4} \rfloor .$$

**Thuật toán.** Lặp $p$ lần: chọn nút $j$ có $\max_i \hat\Gamma^L_{ij}$ **nhỏ nhất** trong các nút còn lại
(ít "bị gây ra" nhất), đưa vào thứ tự, rồi xoá hàng $j$ khỏi ma trận.

**Giả định cần kiểm tra** (chẩn đoán trong `src/causal/diagnostics.py` và `src/causal/assumptions.py`):

| Mã | Giả định | Chẩn đoán |
|---|---|---|
| A1 | Nhiễu đuôi trái nặng, biến thiên chính quy | Bộ phát hiện RV (moment $\hat\gamma$, Vuong); đường Hill của $\hat\varepsilon$ |
| A1b | Mật độ $f_j = F_j'$ tồn tại và thoả **điều kiện von Mises** $\lim_{x\to\infty} x f(x)/\bar F(x) = \alpha$ | Khoảng cách Rényi $W_i$: xu hướng (Spearman), KS so với $\mathrm{Exp}(1)$, tỷ lệ hoà |
| A2 | Cùng chỉ số đuôi $\alpha$ | Wald + $I^2$ trên Hill, bootstrap khối dừng |
| A3/A4 | Nhiễu độc lập, không có biến ẩn | $\hat\chi^L(0.95)$ của phần dư, kiểm định hoán vị dịch vòng + BH |
| A5 | Quan sát i.i.d. | Chỉ số cực trị $\hat\theta$ (Ferro–Segers), Ljung–Box trên $\hat\varepsilon$, $\hat\varepsilon^{2}$, ARCH-LM |
| A6 | Tuyến tính | RESET (HC3) cho hồi quy tuần tự |
| A7 | Cấu trúc dừng | Hai nửa mẫu, độ nhạy theo $k$, bootstrap |
"""),
    code(SETUP),
    md(r"""
## 2. Đối chiếu với mã R gốc của causalXtreme

`test/test_ease_r_parity.py` chạy chính các hàm R `causal_tail_coeff`, `causal_tail_matrix`, `ease`
(trích nguyên văn vào `test/fixtures/causalxtreme_ease.R`) bằng `Rscript` và so với bản Python ở chế độ hai đuôi
$\Psi$ của gói R: ma trận phải trùng tới sai số $10^{-12}$ và thứ tự giống hệt, kể cả khi dữ liệu có hoà
(`ties.method = "first"`). $\Gamma^L$ là cùng công thức áp dụng cho $-X$ (kiểm tra trong `test/test_ease.py`).
Test tự bỏ qua nếu máy không có R.
"""),
    code(r'''
import subprocess
out = subprocess.run([sys.executable, "-m", "pytest", "test/test_ease_r_parity.py", "test/test_ease.py", "-q",
                      "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
print(out.stdout[-600:])
'''),
    md(r"""
## 3. Ví dụ nhỏ có đáp án: chuỗi $c \to a \to d \to b$

Nhiễu Student-$t(2)$ ($\alpha = 2$), hệ số dương. Hàng = nguyên nhân, cột = kết quả: ô ứng với cặp tổ tiên
$\to$ hậu duệ có $\hat\Gamma^L \approx 1$.
"""),
    code(r'''
from src.causal import ease

rng = np.random.default_rng(0)
e = rng.standard_t(2, (5000, 4))
x = np.empty_like(e)
x[:, 2] = e[:, 2]                     # c
x[:, 0] = 0.8 * x[:, 2] + e[:, 0]     # a = 0.8 c + eps
x[:, 3] = 0.6 * x[:, 0] + e[:, 3]     # d = 0.6 a + eps
x[:, 1] = 0.5 * x[:, 3] + e[:, 1]     # b = 0.5 d + eps
toy = ease(pd.DataFrame(x, columns=["a", "b", "c", "d"]))
print("Thứ tự EASE (Gamma^L):", " -> ".join(toy.labels))
toy.matrix_frame().round(3)
'''),
    code("toy.steps_frame()"),
    md(r"""
**Vì sao chỉ đuôi trái cần hệ số dương?** Nếu $d = -0.6\,a + \varepsilon$, cú sụt của $a$ thành cú tăng của $d$:
đuôi trái của $a$ truyền sang đuôi **phải** của $d$ và $\Gamma^L_{ad} < 1$. Với lợi suất cổ phiếu, các mã cùng
chiều thị trường nên giả định hệ số dương là hợp lý; mô phỏng trong dự án dùng hệ số dương.

## 3b. Sáu cấu hình hai biến và ví dụ hình thoi (Hình 1–2 bài báo)

$\hat\Gamma^L_{12} \approx 1$ khi $X_1$ là tổ tiên của $X_2$; biến ẩn chung làm cả hai hệ số $< 1$.
"""),
    code("pe.stepE0_configurations(writer)"),
    code('show("E0a_configurations", 1100)'),
    md(r"""
## 4. Tính nhất quán khi mọi giả định thoả (Monte Carlo)

DAG ngẫu nhiên $p = 12$ nút (xác suất nối 0.3), hệ số đều trên $[0.1, 0.9]$, nhiễu $t(\alpha)$. Thước đo:
**tỷ lệ quan hệ tổ tiên–hậu duệ bị đảo chiều** (0 = thứ tự đúng; thứ tự ngẫu nhiên $\approx 0.5$) và SID chuẩn hoá.
"""),
    code("consistency = pe.stepE0_validation(writer)\nconsistency"),
    code('show("E0_consistency", 650)'),
    md(r"""
**Đọc kết quả.** Sai số giảm khi $n$ tăng ở mọi $\alpha$ nhưng chậm hơn nhiều khi đuôi nhẹ dần. Ở $\alpha$ lớn
($\hat\alpha$ Hill đuôi trái của lợi suất ngày HOSE, notebook 03), ngay cả khi mọi giả định thoả vẫn còn một phần
quan hệ tổ tiên bị đảo ở $n \approx 3000$: đây là mức chính xác tốt nhất có thể kỳ vọng trên dữ liệu thật.
"""),
    md(r"""
## 5. Chọn $k = \lfloor n^{\nu} \rfloor$ (Hình 3 bài báo)

SID chuẩn hoá của EASE theo $\nu$, tách theo $\alpha$, $n$, $p$. Đường đứt: $\nu = 0.4$ (mặc định).
"""),
    code('kexp = pe.stepE0_k_exponent(writer)\npd.read_csv(config.REPORT_TABLE_EASE / "E0b_best_exponent.csv")'),
    code('show("E0b_k_exponent", 1100)'),
    md(r"""
## 6. So với các phương pháp cơ sở của bài báo (Hình 4)

**ICA-LiNGAM**, **Pairwise LiNGAM**, **Rank PC** và **DAG ngẫu nhiên** (mức cơ sở dưới cùng) trên bốn thiết lập:
tuyến tính, biến ẩn, phi tuyến, biên đều. EASE chỉ dùng hạng nên bất biến khi đổi biên. So sánh trên dữ liệu
thật ở notebook 02, mục (E2c).
"""),
    code("bench = pe.stepE0_methods(writer, n_reps=20)\n"
         "bench.pivot_table(index=['setting', 'n', 'p'], columns='method', values='sid_mean').round(3)"),
    code('show("E0c_methods", 1100)'),
]

# ===========================================================================
# 02 — dữ liệu HOSE
# ===========================================================================
NB02 = [
    md(r"""
# (E1–E3) EASE ($\Gamma^L$) trên cổ phiếu HOSE: dữ liệu, thứ tự nhân quả, phương pháp cơ sở và độ vững

Dữ liệu đọc từ **kho DuckDB** (`sql/01_staging` $\to$ `02_core` $\to$ `03_mart`, xem `src/warehouse`).
Notebook dựng dữ liệu, chạy EASE với hệ số đuôi nhân quả trái, so sánh với các phương pháp cơ sở của bài báo và
đánh giá mức tin cậy của thứ tự. Giả định ở [03_kiem_dinh_gia_dinh.ipynb](03_kiem_dinh_gia_dinh.ipynb), các bộ
lọc ở [04_ease_bo_loc.ipynb](04_ease_bo_loc.ipynb).

""" + OUTPUTS),
    code(SETUP + LOAD),
    md(r"""
## (E1) Chọn mã và dựng dữ liệu

12 mã có lợi suất từ 06/01/2015, thiếu $\leq 3\%$ số phiên, giá trị giao dịch trung vị cao nhất (bản SQL:
`warehouse.ease_universe`). EASE chạy trên **biến gốc**, không lọc phần dư.

| Bộ dữ liệu | Xây dựng | Ghi chú |
|---|---|---|
| `daily_raw` (**chính**) | log-return ngày | $n \approx 2900$ |
| `weekly` | log-return tuần (mart tuần trong kho) | $n \approx 600$ |
"""),
    code("e1 = pe.stepE1_data(processed, writer)\ne1['universe']"),
    code("e1['overview']"),
    code('show("E1_data_overview", 1050)'),
    md(r"""
### (E1b) Tham số hình dạng $\hat\xi$ GPD của đuôi trái (Mục 5.2 bài báo)

$\hat\xi > 0$: đuôi nặng, $\alpha = 1/\hat\xi$. Các khoảng $\hat\xi \pm 2\,\mathrm{SE}$ giao nhau là dấu hiệu
cùng chỉ số đuôi.
"""),
    code("gpd = pe.stepE1_tail_shape(e1['datasets'], writer)\n"
         "pd.read_csv(config.REPORT_TABLE_EASE / 'E1b_gpd_overlap.csv')"),
    code('show("E1b_gpd_shape", 1000)'),
    md(r"""
## (E2) Kết quả EASE

Bảng bước EASE: `max_gamma` là $\max_i \hat\Gamma^L_{ij}$ được cực tiểu hoá ở mỗi bước; `margin` là khoảng cách
tới ứng viên tốt thứ hai (margin nhỏ $\Rightarrow$ chỉ cần nhiễu nhỏ là thứ tự đổi).
"""),
    code("e2 = pe.stepE2_ease(e1['datasets'], writer)\ne2['results'][pe.MAIN_DATASET].steps_frame()"),
    code("e2['positions']"),
    code("e2['orders_table']"),
    code('show("E2_ease_result", 1150)'),
    md(r"""
### (E2c) Các phương pháp cơ sở của bài báo trên dữ liệu thật

EASE ($\Gamma^L$), ICA-LiNGAM, Pairwise LiNGAM, Rank PC và DAG ngẫu nhiên. Không có DAG đúng nên so sánh:

* **(a)** SID chuẩn hoá giữa các DAG ước lượng (hàng = tham chiếu): mức khác biệt giữa các phương pháp;
* **(b)** độ ổn định: SID giữa DAG trên mẫu bootstrap khối dừng và DAG trên mẫu đầy đủ của **chính** phương pháp
  đó. Một phương pháp tốt phải ổn định hơn hẳn DAG ngẫu nhiên.

Rank PC có thể trả CPDAG không mở rộng được thành DAG; lần bootstrap đó bị bỏ (cột `so_lan`).
"""),
    code("e2c = pe.stepE2_baselines(e1['datasets'], writer, n_boot=30)\ne2c['stability_summary']"),
    code("e2c[pe.MAIN_DATASET]['sid_between'].round(3)"),
    code('show("E2c_baselines", 1150)'),
    md(r"""
### (E2b) $\hat\Gamma^L$ theo $\nu$ với KTC bootstrap 90% (Hình 6 bài báo)

Ba cặp (gốc, mã thứ 2 / giữa / cuối) theo thứ tự EASE. Đen: $\hat\Gamma^L_{ij}$ (chiều EASE chọn), xanh:
$\hat\Gamma^L_{ji}$. Cặp được chọn trên chính mẫu này nên KTC hơi lạc quan.
"""),
    code("gpath = pe.stepE2_tail_coeff_path(e1['datasets'], writer)"),
    code('show("E2b_gamma_vs_k", 1100)'),
    md(r"""
## (E3) Độ vững của thứ tự

* **Bootstrap khối dừng** (Politis–Romano, độ dài khối trung bình $n^{1/3}$): giữ phụ thuộc chuỗi, 200 lần.
* **Hai nửa mẫu**: cấu trúc có dừng không (A7).
* **Độ nhạy theo $k$**: $k = n^{e}$, $e \in [0.25, 0.7]$.
* **Đối chứng VN-Index**: chỉ số là tổng có trọng số của mọi mã $\Rightarrow$ không nên đứng đầu.
"""),
    code("e3 = pe.stepE3_robustness(e1['datasets'], processed, writer)\ne3['summary']"),
    code("e3['orders']"),
    code("e3['k_sensitivity']"),
    code('show("E3_robustness", 1150)'),
    md(r"""
### (E3b) DAG đồng thuận (Hình 5, 7 bài báo)

$i \to j$ nếu $i$ đứng trước $j$ ở $\geq 80\%$ bootstrap và khớp thứ tự mẫu đầy đủ; đã rút gọn bắc cầu.
"""),
    code('show("E3b_consensus_dag", 800)'),
    md(r"""
### (E3c) SID bootstrap theo $\nu$ (Hình 8 bài báo)

(a) dữ liệu thật: độ ổn định so với mẫu đầy đủ; (b) mô phỏng cùng $n, p, \hat\alpha$: độ đúng so với DAG thật.
"""),
    code("sid_boot = pe.stepE3_bootstrap_sid(e1['datasets'], writer)"),
    code('show("E3c_bootstrap_sid", 1000)'),
    md(r"""
### (E3d) Chiều thời gian (Mục 5.3 bài báo)

Chạy trên $(X_t, X_{t-1}, \ldots, X_{t-6})$ của từng chuỗi. $\tau = 1$: khôi phục đúng chiều thời gian.
AR(2) mô phỏng là đối chứng dương.
"""),
    code("td = pe.stepE3_time_direction(e1['datasets'], processed, writer)\n"
         "pd.read_csv(config.REPORT_TABLE_EASE / 'E3d_time_direction_summary.csv')"),
    code('show("E3d_time_direction", 1100)'),
]

# ===========================================================================
# 03 — giả định
# ===========================================================================
NB03 = [
    md(r"""
# (E4–E6) Giả định của EASE trên dữ liệu thật + thí nghiệm có đáp án

**Thiết kế.** Một chẩn đoán chỉ đáng tin nếu biết (i) nó báo động sai bao nhiêu khi giả định đúng và (ii) nó phát
hiện được vi phạm bao nhiêu lần. Vì vậy:

1. **(E4)** Chẩn đoán trên hai bộ dữ liệu gốc (ngày, tuần) — mọi kiểm định đuôi là **đuôi trái**.
2. **(E4b)** Giả định của bài báo kiểm tra trực tiếp trên dữ liệu thật:
   * nhiễu $\varepsilon$ **độc lập** (theo thời gian và giữa các mã) và **cùng biến thiên chính quy**;
   * mật độ $f_j = F_j'$ **tồn tại** và thoả **điều kiện von Mises**.
3. **(E5)** Monte Carlo **hiệu chỉnh theo dữ liệu thật** (cùng $n$, $p = 12$, $\alpha$ = trung vị $\hat\alpha$
   Hill đuôi trái): mỗi kịch bản vi phạm đúng **một** giả định.
4. **(E6)** Đặt kết luận trên dữ liệu thật cạnh báo động sai và độ mạnh từ mô phỏng.

""" + OUTPUTS),
    code(SETUP + LOAD + "e1 = pe.stepE1_data(processed, writer)\ndatasets = e1['datasets']"),
    md(r"""
## (E4) Chẩn đoán trên dữ liệu thật

* **A2** — Hill có chệch bậc hai khác nhau giữa các biến nên quy tắc dùng $I^2$ với ngưỡng hiệu chỉnh bằng E5.
* **A3/A4** — độc lập đuôi trái trên phần dư hồi quy tuần tự. Đây là **chẩn đoán** giả định, không phải bước lọc
  dữ liệu đầu vào; bác bỏ khi giả định sai *hoặc* thứ tự EASE sai.
* **A5** — $\hat\theta < 1$: cực trị trái xuất hiện theo cụm.
"""),
    code("e4 = pe.stepE4_assumptions(datasets, writer)\ne4['summary'].round(3)"),
    code("e4['flags']"),
    code("e4['rv'].groupby(['series', 'verdict']).size().unstack(fill_value=0)"),
    code("e4['alpha'].query('dataset == @pe.MAIN_DATASET').round(2)"),
    code("e4['serial'].pivot(index='variable', columns='dataset', values=['extremal_index', 'tie_fraction']).round(3)"),
    code("e4['pairs'].query('dataset == @pe.MAIN_DATASET').sort_values('chi_u', ascending=False).head(10)"),
    code('show("E4_assumption_checks", 1100)'),
    md(r"""
## (E4b) Giả định của bài báo: nhiễu $\varepsilon$ và điều kiện von Mises

**Nhiễu.** $\hat\varepsilon_j$ = phần dư hồi quy OLS của $X_j$ lên các biến đứng trước nó trong thứ tự EASE.

* *Độc lập theo thời gian*: Ljung–Box trên $\hat\varepsilon$ và $\hat\varepsilon^{2}$, ARCH-LM, chỉ số cực trị
  đuôi trái $\hat\theta$ (độc lập $\Rightarrow \theta = 1$).
* *Độc lập giữa các mã*: $\hat\chi^L_{ij}(0.95) = P(\hat\varepsilon_j < q_j \mid \hat\varepsilon_i < q_i)$ so với mức
  độc lập $0.05$; kiểm định hoán vị dịch vòng, hiệu chỉnh BH.
* *Cùng biến thiên chính quy*: đường Hill $\hat\alpha(k)$ của $-\hat\varepsilon$ phải phẳng; forest $\hat\alpha$
  kèm Cochran $Q$ và $I^2$.

**Mật độ và von Mises** (trên biến quan sát $X_j$, với $Y = -X_j$). Điều kiện von Mises
$\lim_{y\to\infty} y\,f(y)/\bar F(y) = \alpha$ nghĩa là hàm nguy cơ $h(y) = f(y)/\bar F(y) \approx \alpha / y$.
Với các thống kê thứ tự giảm dần $Y_{(1)} \geq Y_{(2)} \geq \cdots$, khoảng cách Rényi
$$W_i = i\,\big(\log Y_{(i)} - \log Y_{(i+1)}\big), \qquad i = 1, \ldots, k,$$
xấp xỉ i.i.d. $\mathrm{Exp}(\alpha)$ khi điều kiện thoả. Ta kiểm tra (i) không có xu hướng theo $i$ (Spearman),
(ii) $W_i / \bar W$ khớp $\mathrm{Exp}(1)$ (KS, p-value Monte Carlo vì $\alpha$ được ước lượng), (iii) không có
$W_i = 0$ (giá trị hoà: khối lượng điểm $\Rightarrow$ mật độ không tồn tại).
"""),
    code("e4b = pe.stepE4_noise_suite(datasets, writer)\ne4b['summary'].T"),
    code("e4b['suites'][pe.MAIN_DATASET].serial.round(3)"),
    code('show("E4b_noise_independence_daily_raw", 1150)'),
    code('show("E4b_noise_rv_daily_raw", 1150)'),
    code("e4b['suites'][pe.MAIN_DATASET].von_mises.round(3)"),
    code('show("E4b_von_mises_daily_raw", 1150)'),
    md(r"""
**Lợi suất tuần** (cùng ba nhóm hình) — $n$ nhỏ hơn nhiều nên các kiểm định yếu hơn.
"""),
    code('show("E4b_noise_independence_weekly", 1150)\nshow("E4b_noise_rv_weekly", 1150)\nshow("E4b_von_mises_weekly", 1150)'),
    md(r"""
## (E5) Thí nghiệm vi phạm giả định (Monte Carlo, 30 lần mỗi kịch bản)

Kết quả được lưu đệm trong `data/interim/ease_mc_<hash>.parquet` (hash gồm tham số, kịch bản, quy tắc, cấu hình
chẩn đoán): chạy lại notebook không tính lại nếu không có gì thay đổi.
"""),
    code(r'''
main = datasets[pe.MAIN_DATASET]
alpha_hat = float(e4["alpha"].query("dataset == @pe.MAIN_DATASET")["alpha_hill"].median())
print(f"Hiệu chỉnh: n = {len(main)}, p = {main.shape[1]}, alpha = {alpha_hat:.2f}")
e5 = pe.stepE5_simulation(len(main), main.shape[1], alpha_hat, writer, n_reps=30)
e5['accuracy'].round(3)
'''),
    code("(e5['detection_rates'] * 100).round(0)"),
    code('show("E5_violation_experiments", 1150)'),
    md(r"""
## (E6) Tổng hợp và báo cáo PDF

`bao_dong_sai_mo_phong` = tỷ lệ báo vi phạm ở kịch bản baseline (sai lầm loại I thực nghiệm);
`do_manh_mo_phong` = tỷ lệ phát hiện ở kịch bản vi phạm tương ứng; `tang_sai_thu_tu` = tỷ lệ đảo chiều tăng thêm
so với baseline khi giả định đó bị vi phạm (mức độ nghiêm trọng đối với EASE).
"""),
    code(r'''
e2 = pe.stepE2_ease(datasets, writer)
e3 = pe.stepE3_robustness(datasets, processed, writer)
report = pe.stepE6_report(e2, e3, e4, e5, writer)
print("Báo cáo:", report.relative_to(ROOT))
pd.read_csv(config.REPORT_TABLE_EASE / "E6_assumption_synthesis.csv")
'''),
]

# ===========================================================================
# 04 — các bộ lọc
# ===========================================================================
NB04 = [
    md(r"""
# (F) EASE ($\Gamma^L$) phản ứng thế nào với các cách lọc dữ liệu?

Bài báo chạy EASE trên biến gốc. Notebook này hỏi: nếu lọc trước phụ thuộc theo thời gian hoặc nhân tố chung
thì thứ tự nhân quả và các giả định thay đổi ra sao? Mỗi bộ lọc trả **phần dư chuẩn hoá** $\hat z_{j,t}$ rồi
chạy EASE và cùng một bộ chẩn đoán (chỉ trên dữ liệu thật):

1. **Chuỗi thời gian**: AR, ARMA, AR-GARCH-$t$, ARMA-GARCH-$t$. GARCH chỉ áp cho mã **có cụm biến động**,
   kiểm định đúng như EDA (Ljung–Box của $r^2$) kết hợp ARCH-LM.
2. **GARCH xử lý biên độ $\pm 7\%$**: GARCH-$t$ có kiểm duyệt (Tobit).
3. **Nhân tố ẩn / giảm chiều**: PCA, FA, LOO (thị trường bỏ-một), và phương án giữ nhân tố như một nút.

Chẩn đoán ở mỗi phương pháp: (1) nhiễu $\hat\varepsilon$ độc lập, cùng biến thiên chính quy;
(2) mật độ $f_j$ tồn tại và thoả điều kiện von Mises (xem notebook 03, mục E4b).

""" + OUTPUTS),
    code(SETUP + LOAD + r'''
from src import diag_plots as dp
from src.ease import steps_filters as sf

e1 = pe.stepE1_data(processed, writer)
data = e1["datasets"][pe.MAIN_DATASET]
print(data.shape)
'''),
    md(r"""
## (F1) Kiểm định cụm biến động (như EDA)

Mã $j$ có cụm biến động $\Leftrightarrow$ Ljung–Box($r_j^{2}$, 10 trễ) **và** ARCH-LM(10) cùng bác bỏ ở mức 5%.
Chỉ những mã này được lọc GARCH; mã còn lại chỉ lọc trung bình (AR/ARMA).
"""),
    code("clus = sf.stepF1_clustering(data, writer)\nclus"),
    code('show("F1_clustering", 800)'),
    md(r"""
## (F2) AR, ARMA, AR-GARCH-$t$, ARMA-GARCH-$t$

* Trung bình: $r_t = \mu + \sum_{l=1}^{p}\phi_l r_{t-l} + \sum_{l=1}^{q}\theta_l e_{t-l} + e_t$, bậc chọn theo BIC
  với $p, q \leq 2$ (AR: $q = 0$).
* Phương sai (mã có cụm): $e_t = \sigma_t z_t$, $\sigma_t^{2} = \omega + \alpha_1 e_{t-1}^{2} + \beta_1 \sigma_{t-1}^{2}$,
  $z_t \sim t_\nu$ chuẩn hoá.
* Đầu vào EASE: $\hat z_t = \hat e_t / \hat\sigma_t$ (không GARCH: $\hat e_t / \mathrm{sd}(\hat e)$).

Lọc theo từng mã nên chỉ bỏ phụ thuộc **trong** từng chuỗi; phụ thuộc đồng thời giữa các mã (tín hiệu mà EASE
cần) được giữ, trừ phần biến động chung.
"""),
    code("f2 = sf.stepF2_timeseries(data, clus, writer)\nf2['table'].round(3)"),
    code('show("F2_garch_params", 1000)'),
    md(r"""
## (F3) GARCH-$t$ xử lý biên độ $\pm 7\%$

Biên độ giá HOSE chặn lợi suất ngày trong $[\ln(1 - 7\%), \ln(1 + 7\%)]$. Với ngưỡng $L, U$ (dùng $\pm 6.75\%$
để tính sai số làm tròn bước giá), hợp lý Tobit của GARCH-$t$:
$$\ell_t = \begin{cases} \log F_\nu\!\big((L - \mu)/\sigma_t\big) & r_t \leq L \ \text{(chạm sàn)}\\
\log \bar F_\nu\!\big((U - \mu)/\sigma_t\big) & r_t \geq U \ \text{(chạm trần)}\\
\log f_\nu\!\big((r_t - \mu)/\sigma_t\big) - \log\sigma_t & \text{còn lại.}\end{cases}$$
Trong đệ quy phương sai, $e_{t}^{2}$ của phiên bị kiểm duyệt được thay bằng kỳ vọng có điều kiện
$\sigma_t^{2}\,\mathbb E[z^{2} \mid z \leq a_t]$ (mô men cắt cụt dạng đóng của phân phối $t$). Phần dư tại phiên
chạm biên là $\mathbb E[z \mid z \leq a_t]$.

**So sánh**: GARCH-$t$ thường (bỏ qua kiểm duyệt) và bản kiểm duyệt, trên toàn bộ 12 mã.
"""),
    code("f3 = sf.stepF3_censored_garch(data, writer)\n"
         "f3['table'].pivot(index='variable', columns='model', values=['nu', 'persistence', 'n_floor']).round(3)"),
    code('show("F3_censored_garch", 1000)'),
    md(r"""
## (F4) Nhân tố ẩn / giảm chiều: PCA, FA, LOO

Mô hình $x_t = \Lambda f_t + u_t$ (chuẩn hoá từng mã). Số nhân tố $m$ = số giá trị riêng của ma trận tương quan
vượt cận Marchenko–Pastur $(1 + \sqrt{p/n})^{2}$.

* **PCA**: $\hat u_t = x_t - \hat\Lambda\hat f_t$ với $\hat\Lambda$ là $m$ véc tơ riêng đầu.
* **FA** (hợp lý cực đại): $\hat f_t$ theo điểm Bartlett/hồi quy.
* **LOO**: nhân tố thị trường của mã $j$ là trung bình các mã **khác** $j$; $\hat u_{j,t}$ = phần dư hồi quy
  $x_{j,t}$ lên nhân tố đó (tránh việc mã $j$ tự giải thích chính nó).
* **Giữ nhân tố như một nút** (`pca_aug`): không trừ gì, thêm $\hat f_{1,t}$ vào làm biến thứ $p + 1$.

**Phần dư phải làm gì và gặp khó khăn gì?**

1. *Hạng suy biến*: phần dư PCA có hạng $p - m$, ma trận hiệp phương sai suy biến; ICA/LiNGAM vẫn "chạy" nhưng
   trên một ma trận gần suy biến (số điều kiện rất lớn), kết quả không có nghĩa thống kê.
2. *Tương quan âm cưỡng bức*: nhân tố ước lượng từ chính $x$ (chứa nhiễu riêng) nên phần dư bị ép tương quan âm
   cỡ $-1/(p-1)$, vi phạm giả định nhiễu độc lập theo hướng mới.
3. *Nhân tố có thể chính là tín hiệu nhân quả*: nếu mã gốc $i$ gây ra các mã khác, nhân tố thứ nhất gần như là
   $X_i$; trừ nó đi là xoá chính quan hệ cần tìm. Ngược lại, nếu nhân tố là biến ẩn thật (tin vĩ mô), không trừ thì
   vi phạm A4. Hai trường hợp không phân biệt được chỉ từ $\Lambda$.
4. *Đuôi phần dư*: phép trừ tuyến tính trộn đuôi các mã; $\alpha$ của phần dư có thể khác $\alpha$ của nhiễu thật.

**Giải quyết được gì?** Giảm phụ thuộc đuôi chéo do nhân tố chung (A4) khi nhân tố thật sự là biến ẩn ngoại sinh.
Phương án `pca_aug` giữ nguyên thông tin và để EASE tự xếp nhân tố vào thứ tự: nhân tố đứng đầu $\Rightarrow$
tương thích với biến ẩn chung; nhân tố đứng sau một mã $\Rightarrow$ mã đó dẫn dắt thị trường.
"""),
    code("f4 = sf.stepF4_factors(data, writer)\nf4['table']"),
    code('show("F4_factors", 1150)'),
    md(r"""
## (F5) So sánh phản ứng của EASE

Mọi tập phần dư cùng chạy EASE ($\Gamma^L$) và bộ chẩn đoán đầy đủ (199 hoán vị, 199 lần Monte Carlo).
Kendall $\tau$ và SID so với thứ tự trên dữ liệu gốc; với `pca_aug` bỏ nút $F_1$ trước khi so sánh.
"""),
    code(r'''
sets = {"raw": data, **f2["residuals"], **f3["residuals"], **f4["residuals"]}
f5 = sf.stepF5_compare(sets, writer)
cols = ["ten", "kendall_tau_vs_goc", "sid_vs_goc", "share_lb_sq_pass", "mean_theta", "share_pairs_dependent",
        "share_rv", "alpha_i2", "share_von_mises_pass", "share_ties"]
f5["table"][cols].round(3)
'''),
    code("f5['table'][['ten', 'thu_tu']]"),
    code('show("F5_assumptions", 1150)'),
    code('show("F5_order_agreement", 900)'),
    md(r"""
### Chẩn đoán chi tiết theo từng phương pháp

Ba nhóm hình cho mỗi bộ lọc: (i) độc lập của $\hat\varepsilon$, (ii) biến thiên chính quy đuôi trái,
(iii) mật độ + von Mises.
"""),
    code(r'''
for key in sets:
    print("=" * 30, sf.FILTER_VI.get(key, key))
    show(f"F5_noise_independence_{key}", 1150)
    show(f"F5_noise_rv_{key}", 1150)
    show(f"F5_von_mises_{key}", 1150)
'''),
    md(r"""
## Kết luận (đọc cùng bảng F5)

* **AR/ARMA** gần như không đổi thứ tự: tự tương quan bậc thấp của lợi suất ngày nhỏ, không ảnh hưởng đuôi.
* **GARCH** làm cực trị gần độc lập theo thời gian ($\hat\theta \to 1$, Ljung–Box $\hat\varepsilon^{2}$ đạt) và xoá
  phần phụ thuộc đuôi chéo do biến động chung, nhưng thay đổi đáng kể thứ tự: cực trị của $\hat z$ là "sụt bất
  thường so với biến động hiện tại", không còn là cú sụt lớn nhất tuyệt đối.
* **GARCH kiểm duyệt** cho $\hat\nu$ nhỏ hơn (đuôi nặng hơn) và loại khối lượng điểm; nhưng phần dư tại phiên chạm
  sàn đồng loạt nhận giá trị kỳ vọng gần nhau nên phụ thuộc đuôi chéo xuất hiện trở lại.
* **PCA/FA/LOO** đổi thứ tự mạnh nhất: chúng xoá phần lớn tín hiệu đồng thời mà EASE dựa vào, và phần dư không thoả
  giả định độc lập (tương quan âm cưỡng bức). Phương án giữ nhân tố như một nút minh bạch hơn.
"""),
]

# ===========================================================================
# 05 — biên độ ±7%
# ===========================================================================
NB05 = [
    md(r"""
# (L) Ảnh hưởng của biên độ giá $\pm 7\%$ của HOSE lên suy luận nhân quả đuôi nặng

Trên HOSE, giá mỗi phiên chỉ được dao động trong $\pm 7\%$ so với giá tham chiếu. Log-return ngày vì vậy bị **chặn
dưới** tại $\ln(1 - 7\%) \approx -7.26\%$: mọi cú sụt lớn hơn bị "dồn" về sàn. Notebook trả lời ba câu hỏi:

1. **Ước lượng $\hat\Gamma^L$ thế nào** khi đuôi trái bị cắt cụt và có hoà?
2. **Giả định nào của bài toán bị phá**: biến thiên chính quy, mật độ $f_j$ + von Mises, i.i.d.?
3. **Kết quả suy luận nhân quả** thay đổi ra sao giữa các cách xử lý?

""" + OUTPUTS),
    code(SETUP + LOAD + r'''
from src import diag_plots as dp
from src.ease import steps_filters as sf
from src.ease import steps_limits as sl

e1 = pe.stepE1_data(processed, writer)
data, weekly = e1["datasets"]["daily_raw"], e1["datasets"]["weekly"]
'''),
    md(r"""
## (L1) Hiện tượng: chạm sàn chiếm tập cực trị trái mà EASE dùng

EASE dùng $k = \lfloor n^{0.4} \rfloor$ phiên lỗ nặng nhất của mỗi mã. Nếu mã chạm sàn nhiều hơn $k$ lần, **toàn
bộ** tập cực trị là phiên chạm sàn: thứ tự giữa chúng do làm tròn bước giá quyết định, không phản ánh mức lỗ thật.
Phiên chạm sàn còn tập trung thành **cụm theo thời gian** và **đồng loạt** giữa các mã.
"""),
    code("l1 = sl.stepL1_limit_hits(processed, data, writer)\nl1['table'].round(3)"),
    code("l1['cohits'].round(4)"),
    code('show("L1_limit_hits", 1150)'),
    md(r"""
## (L2) Các giả định của bài toán

| Giả định | Vì sao biên độ phá nó |
|---|---|
| Biến thiên chính quy đuôi trái $P(-X > x) = x^{-\alpha}\ell(x)$ | Giá đỡ bị chặn: $P(-X > x) = 0$ với $x > -\ln 0.93$, nên $\alpha$ "vô hạn" ở thang gốc. Thực nghiệm: $\hat\xi$ GPD $\leq 0$ ở nhiều mã. |
| Mật độ $f_j = F_j'$ tồn tại | Khối lượng điểm tại sàn: $F_j$ nhảy bậc nên không khả vi. |
| Điều kiện von Mises $y f(y)/\bar F(y) \to \alpha$ | Hàm nguy cơ nổ tại sàn; khoảng cách Rényi $W_i = 0$ khi hoà. |
| Nhiễu i.i.d. | Chạm sàn theo chuỗi (phiên sau tiếp tục sàn) và đồng loạt, làm $\hat\theta < 1$ và tăng $\hat\chi^L$ chéo. |

So sánh bốn cách xử lý: ngày gốc; ngày bỏ mọi phiên có mã chạm biên; tuần (cộng dồn 5 phiên, không bị chặn); phần dư
GARCH-$t$ kiểm duyệt.
"""),
    code(r'''
f3 = sf.stepF3_censored_garch(data, writer)
variants = sl.build_variants(data, weekly, l1["floor_mask"], l1["ceiling_mask"], f3["residuals"]["garch_censored"])
{k: v.shape for k, v in variants.items()}
'''),
    code("l2 = sl.stepL2_assumptions(variants, writer)\nl2['summary'].round(3)"),
    code('show("L2_assumptions", 1150)'),
    code(r'''
for key in variants:
    print("=" * 30, sl.VARIANT_VI[key])
    show(f"L2_von_mises_{key}", 1150)
    show(f"L2_noise_independence_{key}", 1150)
'''),
    md(r"""
## (L3) Ước lượng $\hat\Gamma^L$ khi đuôi trái có hoà

Lợi suất chạm sàn thật lệch nhau rất ít (do làm tròn bước giá), nên trên dữ liệu thô gần như không có hoà tuyệt
đối, nhưng **thứ tự giữa chúng vô nghĩa**. Cách đúng là coi mọi phiên chạm sàn là **quan sát bị kiểm duyệt cùng giá
trị** $c = \ln(1 - 6.75\%)$, rồi hỏi $\hat\Gamma^L$ có phụ thuộc vào quy tắc xếp hạng hoà không:

* **first** (như R `ties.method = "first"`): hoà xếp theo thời gian; $\hat\Gamma^L$ phụ thuộc thứ tự dòng.
* **hạng trung bình**: mọi quan sát hoà nhận cùng hạng $\bar r$; khối hoà (hạng từ $r^{\min}$ tới $r^{\max}$) vắt
  qua ngưỡng top $k$ được tính theo phần, để tổng trọng số luôn bằng $k$:
  $$\hat\Gamma^L_{ij} = \frac{1}{k\,n}\sum_{t} w^t_i\, \bar r^t_j, \qquad
  w^t_i = \min\Big\{1, \frac{\max(r^{t,\max}_i - (n-k), 0)}{r^{t,\max}_i - r^{t,\min}_i + 1}\Big\}.$$
* **ngẫu nhiên**: phá hoà ngẫu nhiên **độc lập cho từng mã**, lặp 200 lần $\Rightarrow$ phân phối của thứ tự EASE.
  (Dùng chung một hoán vị cho mọi mã sẽ làm khối hoà đồng biến giữa các mã và thổi phồng $\hat\Gamma^L$ như *first*.)

**Mô phỏng**: SCM tuyến tính cùng $n, p$, nhiễu $t(\alpha)$, mỗi biến bị chặn dưới tại phân vị $q$; đo SID theo
$q$ và quy tắc hoà.
"""),
    code(r'''
from src.causal import diagnostics as dg

a_tbl, _ = dg.tail_index_homogeneity(data, n_boot=50)
alpha_hat = float(a_tbl["alpha_hill"].median())
l3 = sl.stepL3_estimation(data, l1["floor_mask"], writer, alpha=alpha_hat)
l3["summary"]
'''),
    code("pd.DataFrame(l3['orders']).T"),
    code("l3['simulation_summary'].pivot(index='clip_prob', columns='ties', values='sid_mean').round(3)"),
    code('show("L3_estimation", 1150)'),
    md(r"""
## (L4) Kết quả suy luận nhân quả đuôi nặng dưới các cách xử lý

Với mỗi cách xử lý: thứ tự EASE ($\Gamma^L$), nút gốc, độ ổn định bootstrap khối (100 lần), và đồng thuận
Kendall $\tau$ giữa các cách (gồm cả bản sàn kiểm duyệt + hạng trung bình).

*Lưu ý:* biến thể "bỏ phiên có mã chạm biên" là **mẫu cắt cụt**: nó loại đúng những ngày sụt chung mà $\Gamma^L$
cần đo, nên chỉ dùng để kiểm tra độ nhạy, không phải một cách khắc phục (thiên lệch chọn mẫu).
"""),
    code("l4 = sl.stepL4_results(variants, writer, floor_mask=l1['floor_mask'])\nl4['table']"),
    code('show("L4_order_agreement", 900)'),
    code('show("L4_stability", 800)'),
    md(r"""
## Tóm tắt

1. **Ước lượng.** Biên độ không tạo hoà tuyệt đối nhưng biến tập cực trị trái của nhiều mã thành toàn phiên chạm
   sàn. Khi kiểm duyệt đúng (cùng giá trị), $\hat\Gamma^L$ và thứ tự EASE phụ thuộc quy tắc phá hoà; hạng trung bình
   là lựa chọn không tuỳ ý. Mô phỏng cho thấy sai số tăng nhanh khi tỷ lệ bị chặn vượt cỡ $k/n$.
2. **Giả định.** Ở lợi suất ngày: mật độ không tồn tại tại sàn, von Mises không đạt, đuôi trái bị chặn (không biến
   thiên chính quy), cực trị theo cụm. Lợi suất tuần và phần dư GARCH kiểm duyệt khôi phục phần lớn điều kiện đuôi.
3. **Kết quả.** Đọc bảng L4: phần thứ tự giữ được qua mọi cách xử lý là kết luận vững; phần thay đổi theo cách xử
   lý biên độ cần báo cáo kèm độ bất định.
"""),
]


# ===========================================================================
# 06 — chế độ thị trường (E7)
# ===========================================================================
SETUP06 = (SETUP.replace("import sys\n", "import os\nimport sys\n", 1)
           .replace("writer = pe.make_writer()",
                    "# QUICK: cấu hình nhẹ để kiểm tra nhanh (đặt biến môi trường NB_QUICK=1); kết quả ghi vào report/_quick\n"
                    "QUICK = os.environ.get(\"NB_QUICK\") == \"1\"\n"
                    "N_JOBS = None       # None: theo config.RUN.n_jobs\n"
                    "config.RUN.quick = QUICK\n"
                    "writer = pe.make_writer()")
           .replace("config.REPORT_FIGURE_EASE / f", "writer.figure_dir / f")
           .replace("từ report/figure/ease", "từ thư mục hình của writer"))

NB06 = [
    md(r"""
# (E7) EASE theo chế độ thị trường: biến gốc $X$

Câu hỏi: thứ tự nhân quả đuôi trái của EASE có khác nhau giữa **chế độ bình ổn** và **chế độ căng thẳng** không,
và cạnh $\Gamma^L_{ij}$ nào đổi? Notebook chạy trên **biến gốc** $X$ (lợi suất ngày 12 mã, đúng quy ước EASE), không
lọc phần dư và không đặt biên $\pm 7\%$ (xem [05_bien_do_7pct.ipynb](05_bien_do_7pct.ipynb)). Câu hỏi "đổi do cấu trúc
hay do $\sigma$" (Q3) cần đặt kết quả này cạnh $Z$ của CGEASE: `notebook/CGEASE/07_che_do_thi_truong_Z.ipynb`.

**Thiết kế.**

* Nhãn chế độ gán trên lợi suất VNINDEX theo ba cách: Markov-switching theo **phương sai** (không chuyển trung bình),
  khoảng **sự kiện** chọn tay (tạm, cần xác nhận), và $RV_{21}$ **trễ 1 phiên** so với phân vị 75%.
* Hai chế độ so sánh cùng $n$ (số phiên của chế độ ngắn hơn) và cùng $k=\lfloor n^{0.4}\rfloor$; mẫu con lấy theo
  khối trong từng đoạn liên tục, không nối khối qua hai đoạn khác nhau.
* $\tau$: Kendall giữa hai thứ tự EASE; null hoán vị nhãn theo khối. $\Delta\Gamma^L_{ij}=\Gamma^L_{ij}(\text{căng """
r"""thẳng})
  -\Gamma^L_{ij}(\text{bình ổn})$ theo cạnh, hiệu chỉnh nhiều so sánh bằng Benjamini–Hochberg (BH) trên 132 cạnh.

**Lưu ý thiên lệch chọn mẫu.** VNINDEX chứa chính 12 mã đang xét. Nhãn theo phương sai (không theo dấu lợi suất) và
nhãn trễ giảm nhưng không loại bỏ thiên lệch này.

""" + OUTPUTS),
    code(SETUP06 + r'''
from itertools import combinations

from src.ease import plot_delta_gamma, stepE7_compare, stepE7_power, stepE7_regimes
from src.plotting import create_subplots, make_heatmap

processed = warehouse.load_processed()
symbols = pe.select_universe(processed)["symbol"].tolist()
X = pe.build_datasets(processed, symbols)["daily_raw"]       # log-return ngày gốc, 12 mã
print(X.shape, X.index.min().date(), X.index.max().date(), "| QUICK =", QUICK)
KW = dict(n_sub=10, n_boot=19, n_perm=19) if QUICK else dict(n_sub=50, n_boot=200, n_perm=200)
KW["block_size"] = 10
'''),
    md(r"""
## (E7a) Gán nhãn chế độ trên VNINDEX

Bảng E7a: số phiên và số đoạn liên tục theo chế độ; `threshold_mode` (RV) và `prob` (Markov-switching: xác suất làm
trơn hay lọc) cho biết quy tắc đã dùng. Phiên có xác suất lưng chừng (Markov) hoặc chưa đủ lịch sử (RV) không được
gán nhãn và không đi vào so sánh. Nhãn Markov dùng xác suất **làm trơn** (nhìn cả mẫu) nên chỉ phù hợp phân tích """
r"""hồi cứu.
"""),
    code("regimes = stepE7_regimes(processed, writer)\npd.read_csv(writer.table_dir / 'E7a_che_do.csv')"),
    code('show("E7b_che_do_vnindex", 1100)'),
    md(r"""
## (E7b) So sánh hai chế độ: $\tau$, $\Delta\Gamma^L$ và BH

Bảng E7c: `tau_stat` là trung bình $\tau$ trên vài mẫu con đầu, `p_tau` là p hoán vị một phía ($\tau$ thấp = thứ tự
khác nhau); `n_a`, `n_b` là số phiên có nhãn của từng chế độ, `n` là cỡ mẫu chung. Số mẫu con và số hoán vị/bootstrap
ở `KW`; cấu hình quick chỉ để kiểm tra chạy được, **không** dùng để đọc kết quả.
"""),
    code("cmps = stepE7_compare(X, regimes, writer, **KW)\npd.read_csv(writer.table_dir / 'E7c_tau.csv')"),
    code('show("E7e_heatmap_delta_gamma", 1250)'),
    code(r'''
d_all = pd.concat([c.delta.assign(phuong_phap=m) for m, c in cmps.items()], ignore_index=True)
summary = (d_all.groupby("phuong_phap")
           .agg(n_canh=("chenh_lech", "size"), delta_tb=("chenh_lech", "mean"), delta_abs_tb=("chenh_lech", lambda '''
r'''s: s.abs().mean()),
                n_p_nho=("p", lambda s: int((s < 0.05).sum())), n_bh=("co_y_nghia", "sum")).reset_index())
writer.save_table(summary, "E7i_tom_tat_delta", r"Tóm tắt $\Delta\Gamma^L$ theo phương pháp: số cạnh có $p<0{,}05$ '''
r'''và số cạnh sống sót sau BH")
summary
'''),
    md(r"""
`delta_tb` $>0$ nghĩa là $\Gamma^L$ trung bình tăng khi sang chế độ căng thẳng (các mã cùng sụt mạnh một lúc nhiều hơn).
Mức tăng chung này **chưa** cho biết cấu trúc nhân quả đổi: biến động chung tăng cũng tạo ra nó (xem phần mô phỏng).
Cạnh nào vượt BH thì đọc tiếp ở bảng E7d.
"""),
    code("d_all.sort_values('p').head(12)[['phuong_phap', 'nguyen_nhan', 'ket_qua', 'gamma_a', 'gamma_b', "
         "'chenh_lech', 'p', 'q_bh', 'co_y_nghia']]"),
    md(r"""
## (E7c) Ma trận ưu tiên (precedence) theo chế độ

$P_{ij}$ = tỷ lệ mẫu con mà mã $i$ đứng trước $j$ trong thứ tự EASE (gần 1: $i$ thiên về nguồn). Hình: chế độ bình ổn,
chế độ căng thẳng và hiệu $P^{\text{căng thẳng}}-P^{\text{bình ổn}}$ cho phương pháp Markov-switching.
"""),
    code(r'''
main = cmps["markov"]
pa, pb = (main.precedence[r].to_numpy() for r in main.regimes)
names = list(main.precedence[main.regimes[0]].index)
fig, axes = create_subplots(1, 3, figsize=(15, 4.8))
for ax, mat, title, lim in zip(axes, (pa, pb, pb - pa), (r"Bình ổn", r"Căng thẳng", r"Hiệu $P^{CT}-P^{BO}$"), ((0, '''
r'''1), (0, 1), (-1, 1)), strict=True):
    make_heatmap(ax, mat, names, vmin=lim[0], vmax=lim[1], cbar_label=r"$P_{ij}$" if lim[0] == 0 else r"$\Delta '''
r'''P_{ij}$", tick_fontsize=8)
    ax.set(title=title, xlabel="Mã j", ylabel="Mã i")
writer.save_figure(fig, "E7j_precedence", "Ma trận ưu tiên theo chế độ (Markov-switching)")
show("E7j_precedence", 1250)
diff = pd.DataFrame(pb - pa, index=names, columns=names).stack().rename("chenh_lech").rename_axis(["i", '''
r'''"j"]).reset_index()
diff = diff[diff["i"] < diff["j"]].assign(abs_cl=lambda f: f["chenh_lech"].abs()).nlargest(8, '''
r'''"abs_cl").drop(columns="abs_cl")
diff
'''),
    md(r"""
## (E7d) Đồng thuận giữa ba cách định nghĩa chế độ

* **Nhãn**: trên các phiên cả hai cách đều có nhãn: tỷ lệ trùng, hệ số $\kappa$ Cohen và Jaccard của tập phiên căng """
r"""thẳng.
* **Kết quả**: tương quan hạng Spearman của $\Delta\Gamma^L_{ij}$ trên 132 cạnh giữa hai cách, và số cạnh BH chung.

Hai cách đồng thuận cao ở nhãn nhưng bất đồng ở $\Delta\Gamma^L$ nghĩa là kết quả nhạy với phần phiên lệch nhau.
$\rho$ của $\Delta\Gamma^L$ giữa các cách chỉ mang tính **mô tả**: mỗi cách có $n$ và $k$ khác nhau nên $\Delta\Gamma^L$
không so trực tiếp được.
"""),
    code(r'''
rows = []
for a, b in combinations(regimes, 2):
    la, lb = regimes[a].labels, regimes[b].labels
    both = la.notna() & lb.notna()
    sa, sb = (la[both] == "cang_thang"), (lb[both] == "cang_thang")
    po = float((sa == sb).mean())
    pe_ = float(sa.mean() * sb.mean() + (1 - sa.mean()) * (1 - sb.mean()))
    da = cmps[a].delta.set_index(["nguyen_nhan", "ket_qua"])
    db = cmps[b].delta.set_index(["nguyen_nhan", "ket_qua"])
    rows.append({"cach_a": a, "cach_b": b, "n_phien_chung": int(both.sum()), "ty_le_trung": po,
                 "kappa": (po - pe_) / (1 - pe_) if pe_ < 1 else np.nan,
                 "jaccard_cang_thang": float((sa & sb).sum() / max((sa | sb).sum(), 1)),
                 "rho_delta": float(da["chenh_lech"].corr(db["chenh_lech"].reindex(da.index), method="spearman")),
                 "n_bh_chung": int((da["co_y_nghia"] & db["co_y_nghia"].reindex(da.index).fillna(False)).sum())})
agree = pd.DataFrame(rows)
writer.save_table(agree, "E7k_dong_thuan", "Đồng thuận giữa các cách định nghĩa chế độ: nhãn và $\\Delta\\Gamma^L$")
agree
'''),
    md(r"""
## (E7e) Lực phát hiện: mô phỏng P2

Mô phỏng sinh hai chế độ từ một SEM tuyến tính đuôi nặng; $\sigma_t$ **chung** cho mọi mã, thay đổi theo GARCH trong
từng chế độ, chế độ căng thẳng có mức cao hơn `sigma_ratio` lần. Ba kịch bản: `null_sigma` (cấu trúc không đổi, chỉ
$\sigma_t$ đổi), `flip_edge` (đảo một cạnh giữa hai nút kề nhau) và `reorder` (hoán vị thứ tự nhân quả). Cột `series`:
$X$ (quan sát) và $Z$ ($X/\sigma_t$ với $\sigma_t$ **thật**, tức cận trên của điều bộ lọc làm được). Ở `null_sigma` """
r"""(cấu trúc không
đổi) chỉ $Z$ oracle được kỳ vọng $\approx 0{,}05$; $X$ có thể vượt xa, đó là hiệu ứng $\sigma$ (báo động giả về cấu """
r"""trúc),
không phải lỗi hiệu chuẩn. Ở hai kịch bản còn lại tỷ lệ là **lực phát hiện**.

* Notebook dùng preset `quick` (2 lần lặp, $p=4$, $n=250$): **chỉ kiểm tra chạy được**, tỷ lệ chỉ nhận giá trị 0, """
r"""0,5, 1.
* Preset `full` (200 lần lặp, $p=12$, $n \in \{250, 500, 1000\}$) đặt `POWER_PRESET = "full"` (chạy lâu, nên đặt
  `N_JOBS = -1`); kết quả được đệm trong `data/interim/` nên lần sau đọc lại ngay.
"""),
    code(r'''
POWER_PRESET = "quick"       # "full" cho kết quả đọc được (xem ghi chú ở trên)
power = stepE7_power(writer, preset=POWER_PRESET, n_jobs=N_JOBS)
power["summary"].drop(columns=[c for c in ("tau_true_tb",) if c in power["summary"]])
'''),
    code('show("E7g_power_tau", 1250)\nshow("E7h_power_delta", 1250)'),
    md(r"""
## Cảnh báo và đọc kết quả

1. **Lực phát hiện thấp.** Với $n \approx 250$–$500$ mỗi chế độ, $k=\lfloor n^{0.4}\rfloor$ chỉ cỡ 10–13 quan sát đuôi;
   $\hat\Gamma^L_{ij}$ có sai số mẫu lớn. Một kết quả "không khác biệt" nhiều khả năng là **không đủ lực**, không phải
   bằng chứng cấu trúc ổn định. Chỉ khẳng định khi bảng power (preset `full`) cho lực đủ cao ở cỡ $n$ tương ứng.
2. **Vai trò của $\sigma$.** $\Gamma^L$ chỉ dùng **hạng** theo cột nên nhân cả chế độ với một hằng số không đổi gì.
   Báo động giả trên $X$ chỉ xảy ra khi $\sigma_t$ **biến thiên theo thời gian và chung giữa các mã** (cực trị đồng """
r"""thời)
   hoặc khi kiểm định trộn hai chế độ có thang đo khác nhau. Vì vậy $\Delta\Gamma^L$ trên $X$ chưa đủ để kết luận cấu
   trúc nhân quả đổi; đối chiếu với $Z$ ở notebook CGEASE 07.
3. **Chọn mẫu.** Nhãn Markov dùng xác suất làm trơn (nhìn trước); khoảng sự kiện là mặc định tạm. So sánh đa cách
   định nghĩa (E7d) là kiểm tra độ vững, không thay cho việc xác nhận khoảng sự kiện theo lịch HOSE.
4. **Nhiều so sánh.** 132 cạnh được hiệu chỉnh bằng BH; các cạnh được chọn sau khi xem kết quả chỉ nên đọc mô tả.
"""),
]


def main() -> int:
    books = {"01_ease_thuat_toan.ipynb": NB01, "02_ease_du_lieu_hose.ipynb": NB02,
             "03_kiem_dinh_gia_dinh.ipynb": NB03, "04_ease_bo_loc.ipynb": NB04, "05_bien_do_7pct.ipynb": NB05,
             "06_che_do_thi_truong.ipynb": NB06}
    only = set(sys.argv[1:])
    for name, cells in books.items():
        if only and name not in only:
            continue
        nbf.write(notebook(cells), OUT / name)
        print("ghi", OUT / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
