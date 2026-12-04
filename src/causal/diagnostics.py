r"""Kiểm tra các giả định của EASE trên dữ liệu (mọi chẩn đoán đuôi xét **đuôi trái**).

Giả định (Gnecco và cộng sự, 2021) và kiểm định tương ứng:

* **A1 — đuôi nặng, biến thiên chính quy**: bộ phát hiện RV của dự án
  (``src.tail.RegularVariationDetector``) + tỷ lệ hoà trong $k$ quan sát nhỏ nhất mà
  $\Gamma^L$ dùng (hoà làm hạng không xác định, mật độ không tồn tại).
* **A2 — cùng chỉ số đuôi $\alpha$**: trong SCM tuyến tính mọi $X_j$ là tổ hợp của các nhiễu cùng
  $\alpha$ nên phải cùng $\alpha$. Kiểm định Wald $H_0: \gamma_1 = \dots = \gamma_p$ ($\gamma = 1/\alpha$,
  Hill trên $-X$) với ma trận hiệp phương sai ước lượng bằng bootstrap khối dừng theo hàng.
* **A3/A4 — nhiễu độc lập, không có biến ẩn**: nếu thứ tự đúng và mô hình đúng thì phần dư
  hồi quy tuần tự xấp xỉ các nhiễu độc lập, nên không phụ thuộc đuôi trái. Kiểm định số lần
  cùng vượt ngưỡng với phân phối null tạo bằng dịch vòng ngẫu nhiên, hiệu chỉnh Benjamini–Hochberg.
* **A5 — quan sát i.i.d.**: Ljung–Box trên $X^2$ và chỉ số cực trị $\theta$ của đuôi trái
  (Ferro–Segers 2003); $\theta < 1$ nghĩa là cực trị xuất hiện theo cụm.
* **A6 — tuyến tính**: kiểm định RESET (sai số chuẩn HC3) cho hồi quy tuần tự.
* **A7 — dừng (cấu trúc ổn định)**: so sánh thứ tự và ma trận $\Gamma^L$ giữa hai nửa mẫu.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import acorr_ljungbox, linear_reset
from statsmodels.stats.multitest import multipletests
from statsmodels.tools import add_constant

from ..core.parallel import pmap
from .ease import causal_tail_matrix, default_k, ease, order_agreement


def _names(data: np.ndarray | pd.DataFrame) -> list[str]:
    if isinstance(data, pd.DataFrame):
        return list(map(str, data.columns))
    return [f"X{j + 1}" for j in range(np.asarray(data).shape[1])]


# ---------------------------------------------------------------------------
# Bootstrap khối dừng (Politis & Romano 1994)
# ---------------------------------------------------------------------------

def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Chỉ số hàng cho một mẫu bootstrap khối dừng (độ dài khối ~ Geometric(1/mean_block), vòng tròn)."""
    if mean_block < 1:
        raise ValueError(r"mean_block phải >= 1")
    starts = rng.integers(0, n, n)
    new_block = rng.random(n) < 1.0 / mean_block
    t = np.arange(n)
    new_block[0] = True
    first = np.maximum.accumulate(np.where(new_block, t, 0))      # vị trí bắt đầu khối chứa t
    return (starts[first] + t - first) % n


def moving_block_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Chỉ số hàng cho bootstrap khối liên tiếp: khối lấy có hoàn lại, KHÔNG quấn qua ranh giới (khác bootstrap dừng).

    Chuyển nguyên thân từ ``cgease.steps_stress`` (thuật toán, thứ tự gọi RNG giữ nguyên).
    Cần ``1 <= block_size <= n``."""
    if not 1 <= block_size <= n:
        raise ValueError("block_size phải thuộc [1, n]")
    starts = rng.integers(0, n - block_size + 1, size=(n + block_size - 1) // block_size)
    return (starts[:, None] + np.arange(block_size)).ravel()[:n]


def default_block_length(n: int) -> float:
    return float(max(1.0, round(n ** (1 / 3))))


# ---------------------------------------------------------------------------
# A1 — hoà ở đuôi
# ---------------------------------------------------------------------------

def _extreme_rows(col: np.ndarray, k: int, tail: str) -> np.ndarray:
    """Chỉ số các quan sát cực trị mà hệ số đuôi phía ``tail`` dùng."""
    order = np.argsort(col, kind="stable")
    if tail == "lower":
        return order[:k]
    if tail == "upper":
        return order[-k:]
    half = max(1, k // 2)
    return np.concatenate([order[:half], order[-half:]])


def _tail_side(arr: np.ndarray, tail: str) -> np.ndarray:
    """Đưa đuôi cần xét về đuôi trên: trái $\to -x$, phải $\to x$, hai đuôi $\to |x|$."""
    if tail == "lower":
        return -arr
    if tail == "upper":
        return arr
    if tail == "both":
        return np.abs(arr)
    raise ValueError("tail phải là 'lower', 'upper' hoặc 'both'")


def tail_tie_fraction(data: np.ndarray | pd.DataFrame, k: int | None = None, tail: str = "lower") -> pd.Series:
    r"""Tỷ lệ quan sát trong tập cực trị mà EASE dùng (mặc định: $k$ nhỏ nhất) có giá trị bị trùng.

    Với hoà, hạng ``ties.method = "first"`` xếp theo thời gian nên $\Gamma^L$ phụ thuộc thứ tự dòng
    chứ không phụ thuộc dữ liệu. Tỷ lệ $> 0$ cho thấy phân phối có khối lượng điểm ở đuôi.
    """
    arr = np.asarray(data, dtype=float)
    n, p = arr.shape
    k = default_k(n) if k is None else int(k)
    out = np.empty(p)
    for j in range(p):
        col = arr[:, j]
        sel = _extreme_rows(col, k, tail)
        _, inv, counts = np.unique(col, return_inverse=True, return_counts=True)
        out[j] = np.mean(counts[inv[sel]] > 1)
    return pd.Series(out, index=_names(data), name="tail_tie_fraction")


def censored_tail_fraction(data: np.ndarray | pd.DataFrame, censored: np.ndarray | pd.DataFrame,
                           k: int | None = None, tail: str = "lower") -> pd.Series:
    """Tỷ lệ quan sát trong tập cực trị EASE dùng (mặc định: $k$ nhỏ nhất của ``data``)
    mà giá trị gốc bị cắt cụt theo mặt nạ ``censored`` (cùng kích thước, căn theo hàng).

    Khác ``tail_tie_fraction``: đếm đúng cả khi các giá trị bị cắt không trùng nhau tuyệt đối.
    """
    arr = np.asarray(data, dtype=float)
    mask = np.asarray(censored, dtype=bool)
    if mask.shape != arr.shape:
        raise ValueError("censored phải cùng kích thước với data")
    n, p = arr.shape
    k = default_k(n) if k is None else int(k)
    out = np.empty(p)
    for j in range(p):
        sel = _extreme_rows(arr[:, j], k, tail)
        out[j] = mask[sel, j].mean()
    return pd.Series(out, index=_names(data), name="censored_tail_fraction")


# ---------------------------------------------------------------------------
# A2 — cùng chỉ số đuôi
# ---------------------------------------------------------------------------

def _hill_gamma_columns(abs_data: np.ndarray, k: int) -> np.ndarray:
    xs = -np.sort(-abs_data, axis=0)                 # giảm dần theo cột
    logs = np.log(np.maximum(xs[:k + 1], 1e-300))
    return logs[:k].mean(axis=0) - logs[k]


def tail_index_homogeneity(data: np.ndarray | pd.DataFrame, k_frac: float = 0.02,
                           n_boot: int = 300, mean_block: float | None = None,
                           seed: int | None = 0, tail: str = "lower") -> tuple[pd.DataFrame, dict[str, float]]:
    r"""Kiểm định Wald $H_0$: mọi biến có cùng chỉ số đuôi (mặc định đuôi trái, Hill trên $-X$).

    Trả (bảng theo biến, tóm tắt). Thống kê $W = (C\hat\gamma)^\top (C \hat\Sigma C^\top)^{+} (C\hat\gamma)$
    với $C$ là ma trận tương phản trừ trung bình; $\hat\Sigma$ từ bootstrap khối dừng;
    $W \sim \chi^2_{p-1}$ dưới $H_0$.
    """
    arr = _tail_side(np.asarray(data, dtype=float), tail)
    n, p = arr.shape
    k = max(10, int(round(k_frac * n)))
    if k >= n - 1:
        raise ValueError("k_frac quá lớn so với n")
    gamma = _hill_gamma_columns(arr, k)
    rng = np.random.default_rng(seed)
    block = default_block_length(n) if mean_block is None else mean_block
    boot = np.empty((n_boot, p))
    for b in range(n_boot):
        boot[b] = _hill_gamma_columns(arr[stationary_bootstrap_indices(n, block, rng)], k)
    cov = np.cov(boot, rowvar=False)
    contrast = np.eye(p) - np.full((p, p), 1.0 / p)
    diff = contrast @ gamma
    wald = float(diff @ np.linalg.pinv(contrast @ cov @ contrast.T) @ diff)
    pval = float(stats.chi2.sf(wald, p - 1))
    # I² (Higgins & Thompson 2002): phần dị biệt vượt quá sai số lấy mẫu — thước đo độ lớn,
    # ít nhạy với n hơn p-value (Hill có chệch bậc hai nên Wald dễ bác bỏ khi n lớn).
    i2 = float(max(0.0, (wald - (p - 1)) / wald)) if wald > 0 else 0.0
    se = np.sqrt(np.diag(cov))
    g_lo, g_hi = np.quantile(boot, [0.025, 0.975], axis=0)   # α = 1/γ giảm theo γ
    with np.errstate(divide="ignore"):
        a_lo, a_hi = 1 / g_hi, np.where(g_lo > 0, 1 / np.maximum(g_lo, 1e-300), np.inf)
    table = pd.DataFrame({"variable": _names(data), "gamma_hill": gamma, "gamma_se": se,
                          "alpha_hill": 1 / gamma, "alpha_ci_low": a_lo, "alpha_ci_high": a_hi})
    summary = {"k": float(k), "wald": wald, "df": float(p - 1), "p_value": pval, "i2": i2,
               "alpha_min": float(np.min(1 / gamma)), "alpha_max": float(np.max(1 / gamma))}
    return table, summary


# ---------------------------------------------------------------------------
# A5 — phụ thuộc theo thời gian
# ---------------------------------------------------------------------------

def extremal_index_intervals(x: np.ndarray, u_quantile: float = 0.95, tail: str = "lower") -> float:
    r"""Ước lượng chỉ số cực trị $\theta$ bằng phương pháp khoảng (Ferro & Segers 2003), mặc định đuôi trái.

    $\theta = 1$ khi cực trị không theo cụm (i.i.d.); $1/\theta$ xấp xỉ kích thước cụm trung bình.
    """
    a = _tail_side(np.asarray(x, dtype=float), tail)
    a = a[np.isfinite(a)]
    exceed = np.flatnonzero(a > np.quantile(a, u_quantile))
    if exceed.size < 3:
        return float("nan")
    t = np.diff(exceed).astype(float)
    m = t.size + 1                                        # số lần vượt
    if t.max() <= 2:
        theta = 2 * t.sum() ** 2 / ((m - 1) * np.sum(t ** 2))
    else:
        theta = 2 * np.sum(t - 1) ** 2 / ((m - 1) * np.sum((t - 1) * (t - 2)))
    return float(min(1.0, theta))


def serial_dependence_table(data: np.ndarray | pd.DataFrame, lags: int = 10,
                            u_quantile: float = 0.95, tail: str = "lower") -> pd.DataFrame:
    r"""Ljung–Box trên $X$ và $X^2$ + chỉ số cực trị $\theta$ (đuôi ``tail``) cho từng biến."""
    arr = np.asarray(data, dtype=float)
    rows = []
    for j, name in enumerate(_names(data)):
        x = arr[:, j]
        lb = acorr_ljungbox(x, lags=[lags], return_df=True)
        lb2 = acorr_ljungbox((x - x.mean()) ** 2, lags=[lags], return_df=True)
        rows.append({"variable": name, "lb_p": float(lb["lb_pvalue"].iloc[0]),
                     "lb_sq_p": float(lb2["lb_pvalue"].iloc[0]),
                     "extremal_index": extremal_index_intervals(x, u_quantile, tail)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# A3/A4 — độc lập đuôi của phần dư
# ---------------------------------------------------------------------------

def sequential_residuals(data: np.ndarray | pd.DataFrame, order: np.ndarray) -> np.ndarray:
    """Phần dư OLS của mỗi biến trên mọi biến đứng trước nó theo ``order`` (biến gốc: trừ trung bình)."""
    arr = np.asarray(data, dtype=float)
    res = np.empty_like(arr)
    order = np.asarray(order, dtype=int)
    for pos, j in enumerate(order):
        y = arr[:, j]
        if pos == 0:
            res[:, j] = y - y.mean()
            continue
        X = add_constant(arr[:, order[:pos]])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res[:, j] = y - X @ beta
    return res


def extremal_independence_test(residuals: np.ndarray | pd.DataFrame, u_quantile: float = 0.95,
                               n_perm: int = 199, seed: int | None = 0,
                               names: list[str] | None = None,
                               tail: str = "lower") -> tuple[pd.DataFrame, dict[str, float]]:
    r"""Kiểm định độc lập đuôi từng cặp bằng số lần cùng vượt ngưỡng (mặc định đuôi trái: $-e > q_u$).

    Null: dịch vòng ngẫu nhiên một biến (độ dịch tránh vùng gần 0), phá phụ thuộc chéo
    nhưng giữ phụ thuộc chuỗi của từng biến. Trả bảng cặp với $\hat\chi(u) = P(\text{cùng vượt})/(1-u)$,
    p-value một phía, p-value BH, và tóm tắt (tỷ lệ cặp bị bác bỏ ở mức 5%).
    """
    arr = _tail_side(np.asarray(residuals, dtype=float), tail)
    names = names or _names(residuals)
    n, p = arr.shape
    margin = max(20, n // 20)
    if n < 4 * margin:
        raise ValueError(f"Chuỗi quá ngắn cho kiểm định dịch vòng (n = {n} < {4 * margin})")
    exc = (arr > np.quantile(arr, u_quantile, axis=0)).astype(float)
    observed = exc.T @ exc
    rng = np.random.default_rng(seed)
    shifts = rng.integers(margin, n - margin, n_perm)
    exceed_count = np.zeros((p, p))
    for s in shifts:
        exceed_count += (exc.T @ np.roll(exc, s, axis=0)) >= observed - 1e-9
    pvals = (1 + exceed_count) / (1 + n_perm)
    iu = np.triu_indices(p, k=1)
    # Kiểm định toàn cục (độc lập tương hỗ): T = Σ_{i<j} số lần cùng vượt; null = dịch vòng
    # độc lập TỪNG biến. Một kiểm định duy nhất ⇒ không mất lực vì hiệu chỉnh bội.
    t_obs = observed[iu].sum()
    rows_idx = np.arange(n)[:, None]
    t_null = np.empty(n_perm)
    for b in range(n_perm):
        sh = rng.integers(margin, n - margin, p)
        sh[0] = 0
        rolled = exc[(rows_idx - sh[None, :]) % n, np.arange(p)[None, :]]
        t_null[b] = (rolled.T @ rolled)[iu].sum()
    global_p = float((1 + np.sum(t_null >= t_obs - 1e-9)) / (1 + n_perm))
    # đối xứng hoá: dịch biến j hay biến i đều hợp lệ — lấy trung bình hai hướng
    pv = 0.5 * (pvals[iu] + pvals.T[iu])
    p_bh = multipletests(pv, method="fdr_bh")[1]
    base = exc.sum(axis=0)
    chi = observed[iu] / np.sqrt(base[iu[0]] * base[iu[1]])
    table = pd.DataFrame({"var_i": [names[i] for i in iu[0]], "var_j": [names[j] for j in iu[1]],
                          "chi_u": chi, "p_value": pv, "p_bh": p_bh})
    summary = {"n_pairs": float(pv.size), "global_p": global_p,
               "global_excess": float(t_obs / t_null.mean() - 1),
               "reject_rate_5pct": float(np.mean(pv < 0.05)),
               "reject_rate_bh": float(np.mean(p_bh < 0.05)), "mean_chi_u": float(chi.mean()),
               "independence_chi_u": float(1 - u_quantile)}
    return table, summary


# ---------------------------------------------------------------------------
# A6 — tuyến tính
# ---------------------------------------------------------------------------

def reset_linearity(data: np.ndarray | pd.DataFrame, order: np.ndarray,
                    power: int = 3) -> pd.DataFrame:
    """RESET (Ramsey) với HC3 cho hồi quy mỗi biến trên các biến đứng trước theo ``order``."""
    arr = np.asarray(data, dtype=float)
    names = _names(data)
    order = np.asarray(order, dtype=int)
    rows = []
    for pos in range(1, order.size):
        j = order[pos]
        fit = OLS(arr[:, j], add_constant(arr[:, order[:pos]])).fit()
        test = linear_reset(fit, power=power, test_type="fitted", use_f=False, cov_type="HC3")
        rows.append({"variable": names[j], "n_predecessors": pos,
                     "reset_stat": float(np.squeeze(test.statistic)),
                     "p_value": float(test.pvalue)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_bh"] = multipletests(out["p_value"], method="fdr_bh")[1]
    return out


# ---------------------------------------------------------------------------
# A7 + độ ổn định của thứ tự
# ---------------------------------------------------------------------------

def split_sample_stability(data: np.ndarray | pd.DataFrame, k_exponent: float = 0.4) -> dict[str, float]:
    r"""EASE trên hai nửa mẫu: Kendall $\tau$ giữa hai thứ tự, tương quan giữa hai ma trận $\Gamma^L$."""
    arr = np.asarray(data, dtype=float)
    half = arr.shape[0] // 2
    parts = (arr[:half], arr[half:])
    res = [ease(x, k=int(np.floor(x.shape[0] ** k_exponent))) for x in parts]
    off = ~np.eye(arr.shape[1], dtype=bool)
    corr = np.corrcoef(res[0].tail_matrix[off], res[1].tail_matrix[off])[0, 1]
    return {"kendall_tau_halves": order_agreement(res[0].order, res[1].order),
            "gamma_corr_halves": float(corr)}


def k_sensitivity(data: np.ndarray | pd.DataFrame, exponents: np.ndarray | None = None) -> pd.DataFrame:
    r"""Thứ tự EASE khi $k = n^e$ với nhiều số mũ $e$; Kendall $\tau$ so với $k$ mặc định ($e = 0.4$)."""
    arr = np.asarray(data, dtype=float)
    n = arr.shape[0]
    exponents = np.round(np.arange(0.25, 0.71, 0.05), 2) if exponents is None else exponents
    ref = ease(arr).order
    names = _names(data)
    rows = []
    for e in exponents:
        k = int(np.floor(n ** e))
        if k <= 2 or k >= n:
            continue
        r = ease(arr, k=k)
        rows.append({"exponent": float(e), "k": r.k, "kendall_tau_vs_default": order_agreement(r.order, ref),
                     "root": names[r.order[0]], "order": r" $\to$ ".join(names[i] for i in r.order)})
    return pd.DataFrame(rows)


def _boot_order(arr: np.ndarray, idx: np.ndarray, k: int | None) -> np.ndarray:
    return ease(arr[idx], k=k).order


def bootstrap_orders(data: np.ndarray | pd.DataFrame, n_boot: int = 200, k: int | None = None,
                     mean_block: float | None = None, seed: int | None = 0,
                     n_jobs: int | None = None) -> np.ndarray:
    r"""Thứ tự EASE trên các mẫu bootstrap khối dừng (hàng = lần lặp).

    Chỉ số bootstrap được rút tuần tự ở tiến trình cha, EASE chạy song song $\Rightarrow$ không phụ thuộc ``n_jobs``."""
    arr = np.asarray(data, dtype=float)
    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    block = default_block_length(n) if mean_block is None else mean_block
    samples = [stationary_bootstrap_indices(n, block, rng) for _ in range(n_boot)]
    return np.vstack(pmap(_boot_order, [(arr, s, k) for s in samples], n_jobs))


def gamma_matrix_from(data: np.ndarray | pd.DataFrame, k: int | None = None) -> pd.DataFrame:
    r"""Ma trận $\Gamma^L$ dạng DataFrame (hàng = nguyên nhân, cột = kết quả)."""
    names = _names(data)
    return pd.DataFrame(causal_tail_matrix(np.asarray(data, dtype=float), k), index=names, columns=names)


psi_matrix_from = gamma_matrix_from      # tên cũ
