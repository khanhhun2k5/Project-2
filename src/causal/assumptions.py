r"""Bộ chẩn đoán giả định của EASE trên dữ liệu thật, dùng cho nhiều phương pháp lọc khác nhau.

Dự án chỉ dùng hệ số đuôi nhân quả bên trái (đuôi lỗ) $\Gamma^L$, nên mọi kiểm định đuôi
ở đây là cho ĐUÔI TRÁI: với biến $x$ đặt $Y = -x$ rồi xét đuôi trên của $Y$.

Hai nhóm giả định (Gnecco và cộng sự, 2021):

1. Nhiễu $\varepsilon$: độc lập (theo thời gian và giữa các biến) và cùng biến thiên chính quy
   với cùng chỉ số đuôi $\alpha$. Kiểm tra trên $\hat\varepsilon$ = phần dư hồi quy tuần tự
   theo thứ tự EASE (``noise_estimates``).
2. Giả định A1 của Định lý 2: mật độ $f_j = F_j'$ tồn tại và thoả điều kiện von Mises
   $\lim_{x\to\infty} x f_j(x)/(1-F_j(x)) = 1/\gamma$. Kiểm tra trên chính biến quan sát
   $X_j$ (``von_mises_check``), với $Y = -X_j$.

Cơ sở của kiểm tra von Mises: hàm nguy cơ của $T=\log Y$ là $h(t) = y f_Y(y)/\bar F_Y(y)$
(với $y=e^t$) và tiến tới $\alpha$. Theo biểu diễn Rényi, các khoảng cách log chuẩn hoá
$W_i = i\,(\log Y_{(i)} - \log Y_{(i+1)})$, $i=1,\dots,k$ (thống kê thứ tự giảm dần), xấp xỉ
i.i.d. mũ với trung bình $1/\alpha$ khi điều kiện đúng; trung bình của $W_i$ chính là ước
lượng Hill.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.multitest import multipletests

from ..tail.regular_variation import RegularVariationDetector
from .diagnostics import sequential_residuals
from .ease import ease
from .experiments import FAST_RV

ALPHA_LEVEL = 0.05          # mức ý nghĩa cho các cột pass_*
THETA_MIN = 0.8             # chỉ số cực trị tối thiểu coi là "không theo cụm"


def _names(data: pd.DataFrame) -> list[str]:
    return list(map(str, data.columns))


# ---------------------------------------------------------------------------
# Ước lượng nhiễu và Hill đuôi trái
# ---------------------------------------------------------------------------

def noise_estimates(data: pd.DataFrame, order: np.ndarray | None = None) -> pd.DataFrame:
    r"""Ước lượng nhiễu $\hat\varepsilon$ = phần dư hồi quy tuần tự theo thứ tự EASE.

    ``order=None`` => dùng ``ease(data).order`` (đuôi trái mặc định). Giữ nguyên index và cột.
    """
    if order is None:
        order = ease(data).order
    res = sequential_residuals(data, np.asarray(order, dtype=int))
    return pd.DataFrame(res, index=data.index, columns=data.columns)


def _left_tail_desc(x: np.ndarray) -> np.ndarray:
    r"""Phần dương của $Y=-x$ sắp giảm dần (bỏ giá trị không hữu hạn)."""
    y = -np.asarray(x, dtype=float).ravel()
    y = y[np.isfinite(y) & (y > 0)]
    return np.sort(y)[::-1]


def hill_path(x: np.ndarray, ks: np.ndarray) -> np.ndarray:
    r"""Đường Hill $\hat\alpha(k)$ của đuôi trái: ước lượng trên $Y=-x$, chỉ phần dương.

    Với $k$ không hợp lệ (ngoài $[1, m-1]$, $m$ là số quan sát dương của $Y$) trả NaN.
    """
    ks = np.asarray(ks, dtype=int)
    ys = _left_tail_desc(x)
    out = np.full(ks.shape, np.nan)
    m = ys.size
    if m < 2:
        return out
    logs = np.log(ys)
    csum = np.cumsum(logs)
    ok = (ks >= 1) & (ks <= m - 1)
    gamma = csum[ks[ok] - 1] / ks[ok] - logs[ks[ok]]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[ok] = np.where(gamma > 0, 1.0 / gamma, np.nan)
    return out


def lower_tail_hill(x: np.ndarray, k: int) -> float:
    r"""Ước lượng Hill $\hat\alpha$ của đuôi trái dùng $k$ quan sát lớn nhất của $Y=-x$."""
    return float(hill_path(x, np.array([int(k)]))[0])


# ---------------------------------------------------------------------------
# (1a) Độc lập theo thời gian
# ---------------------------------------------------------------------------

def extremal_index_lower(x: np.ndarray, u_quantile: float = 0.95) -> float:
    r"""Chỉ số cực trị $\hat\theta$ của ĐUÔI TRÁI bằng phương pháp khoảng (Ferro và Segers 2003).

    Dùng $-x$ (không lấy trị tuyệt đối): các lần vượt ngưỡng $u$ = phân vị ``u_quantile`` của $-x$.
    $\theta = 1$ khi cực trị không theo cụm; $1/\theta$ xấp xỉ kích thước cụm trung bình.
    """
    a = -np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    exceed = np.flatnonzero(a > np.quantile(a, u_quantile))
    if exceed.size < 3:
        return float("nan")
    t = np.diff(exceed).astype(float)
    m = t.size + 1
    if t.max() <= 2:
        theta = 2 * t.sum() ** 2 / ((m - 1) * np.sum(t ** 2))
    else:
        theta = 2 * np.sum(t - 1) ** 2 / ((m - 1) * np.sum((t - 1) * (t - 2)))
    return float(min(1.0, theta))


def serial_independence(eps: pd.DataFrame, lags: int = 10, u_quantile: float = 0.95) -> pd.DataFrame:
    r"""Độc lập theo thời gian của từng $\hat\varepsilon_j$.

    Cột: ``lb_p`` (Ljung–Box trên $\hat\varepsilon$), ``lb_sq_p`` (trên $\hat\varepsilon^2$),
    ``arch_lm_p`` (ARCH-LM), ``extremal_index`` ($\hat\theta$ đuôi trái) và ``pass_*``
    (p > 0.05; $\hat\theta \geq 0.8$).
    """
    rows = []
    for name in _names(eps):
        x = eps[name].to_numpy(dtype=float)
        xc = x - x.mean()
        lb = float(acorr_ljungbox(xc, lags=[lags], return_df=True)["lb_pvalue"].iloc[0])
        lb2 = float(acorr_ljungbox(xc ** 2, lags=[lags], return_df=True)["lb_pvalue"].iloc[0])
        with warnings.catch_warnings():              # statsmodels báo FutureWarning về kiểu trả về
            warnings.simplefilter("ignore", FutureWarning)
            arch = float(het_arch(xc, nlags=lags)[1])
        theta = extremal_index_lower(x, u_quantile)
        rows.append({"variable": name, "lb_p": lb, "lb_sq_p": lb2, "arch_lm_p": arch,
                     "extremal_index": theta,
                     "pass_lb": lb > ALPHA_LEVEL, "pass_lb_sq": lb2 > ALPHA_LEVEL,
                     "pass_arch": arch > ALPHA_LEVEL, "pass_theta": bool(theta >= THETA_MIN)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# (1b) Độc lập chéo ở đuôi trái
# ---------------------------------------------------------------------------

def cross_independence(eps: pd.DataFrame, u_quantile: float = 0.95, n_perm: int = 199,
                       seed: int = 0) -> tuple[pd.DataFrame, dict]:
    r"""Kiểm định độc lập đuôi trái từng cặp phần dư.

    $\hat\chi^L_{ij}(u)$ = (số lần cùng vượt ngưỡng) / (số lần vượt), vượt = $-\hat\varepsilon$ lớn hơn
    phân vị $u$. Dưới độc lập, kỳ vọng $1-u$. P-value một phía bằng hoán vị dịch vòng ngẫu nhiên một
    chuỗi (giữ cấu trúc chuỗi, giống ``diagnostics.extremal_independence_test`` nhưng cho đuôi trái),
    hiệu chỉnh Benjamini–Hochberg. Trả (bảng cặp, tóm tắt).
    """
    arr = -eps.to_numpy(dtype=float)
    names = _names(eps)
    n, p = arr.shape
    margin = max(20, n // 20)
    if n < 4 * margin:
        raise ValueError(f"Chuỗi quá ngắn cho kiểm định dịch vòng (n = {n} < {4 * margin})")
    exc = (arr > np.quantile(arr, u_quantile, axis=0)).astype(float)
    observed = exc.T @ exc
    rng = np.random.default_rng(seed)
    count = np.zeros((p, p))
    for s in rng.integers(margin, n - margin, n_perm):
        count += (exc.T @ np.roll(exc, int(s), axis=0)) >= observed - 1e-9
    pvals = (1 + count) / (1 + n_perm)
    iu = np.triu_indices(p, k=1)
    pv = 0.5 * (pvals[iu] + pvals.T[iu])          # đối xứng hoá hai hướng dịch
    p_bh = multipletests(pv, method="fdr_bh")[1] if pv.size else pv
    base = exc.sum(axis=0)
    chi = observed[iu] / np.maximum(0.5 * (base[iu[0]] + base[iu[1]]), 1.0)
    table = pd.DataFrame({"var_i": [names[i] for i in iu[0]], "var_j": [names[j] for j in iu[1]],
                          "chi_u": chi, "p_value": pv, "p_bh": p_bh})
    summary = {"n_pairs": float(pv.size), "share_significant": float(np.mean(p_bh < ALPHA_LEVEL)),
               "mean_chi": float(chi.mean()), "max_chi": float(chi.max()),
               "expected_independent": float(1 - u_quantile), "u_quantile": float(u_quantile)}
    return table, summary


# ---------------------------------------------------------------------------
# (1c) Biến thiên chính quy, cùng chỉ số đuôi
# ---------------------------------------------------------------------------

def _default_ks(n: int) -> np.ndarray:
    hi = max(11, int(0.2 * n))
    return np.unique(np.round(np.geomspace(10, hi, 60)).astype(int))


def regular_variation_lower(eps: pd.DataFrame, k_frac: float = 0.05,
                            detector: RegularVariationDetector | None = None,
                            ks: np.ndarray | None = None) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    r"""Biến thiên chính quy của đuôi trái $\hat\varepsilon$ và kiểm định đồng nhất chỉ số đuôi.

    Trả (bảng theo biến, tóm tắt, đường Hill). Bảng: ``alpha_hill`` tại $k=\mathrm{round}(k_{frac} n)$,
    ``se`` $=\hat\alpha/\sqrt{k}$, khoảng Wald 95%, ``verdict`` của bộ phát hiện RV cho đuôi
    ``"left"`` và ``is_rv``. Tóm tắt: Cochran $Q$ với trọng số $1/se^2$, p-value $\chi^2_{p-1}$,
    $I^2=\max(0,(Q-(p-1))/Q)$, ``alpha_pooled``. Đường Hill: index = $k$, cột = biến.
    """
    detector = detector or FAST_RV
    n, p = eps.shape
    k = max(2, int(round(k_frac * n)))
    ks = _default_ks(n) if ks is None else np.asarray(ks, dtype=int)
    rows, paths = [], {}
    for name in _names(eps):
        x = eps[name].to_numpy(dtype=float)
        a = lower_tail_hill(x, k)
        se = a / np.sqrt(k)
        diag = detector.diagnose_returns(x, "left")
        rows.append({"variable": name, "k": k, "alpha_hill": a, "se": se,
                     "ci_low": a - 1.96 * se, "ci_high": a + 1.96 * se,
                     "verdict": diag.verdict.value, "is_rv": bool(diag.verdict.is_regularly_varying)})
        paths[name] = hill_path(x, ks)
    table = pd.DataFrame(rows)
    ok = np.isfinite(table["alpha_hill"]) & np.isfinite(table["se"]) & (table["se"] > 0)
    summary = {"k": float(k), "q": np.nan, "df": float(max(ok.sum() - 1, 0)), "q_p": np.nan,
               "i2": np.nan, "alpha_pooled": np.nan}
    if ok.sum() >= 2:
        a, w = table.loc[ok, "alpha_hill"].to_numpy(), 1.0 / table.loc[ok, "se"].to_numpy() ** 2
        pooled = float(np.sum(w * a) / np.sum(w))
        q = float(np.sum(w * (a - pooled) ** 2))
        df = int(ok.sum() - 1)
        summary.update(q=q, df=float(df), q_p=float(stats.chi2.sf(q, df)), alpha_pooled=pooled,
                       i2=float(max(0.0, (q - df) / q)) if q > 0 else 0.0)
    return table, summary, pd.DataFrame(paths, index=pd.Index(ks, name="k"))


# ---------------------------------------------------------------------------
# (2) Điều kiện von Mises cho đuôi trái của biến quan sát
# ---------------------------------------------------------------------------

def _ks_exp_stat(z: np.ndarray) -> np.ndarray:
    r"""Thống kê KS giữa mẫu $z$ (mỗi hàng một mẫu, đã chuẩn hoá trung bình 1) và Exp(1)."""
    zs = np.sort(z, axis=-1)
    m = zs.shape[-1]
    cdf = 1.0 - np.exp(-zs)
    i = np.arange(1, m + 1)
    return np.maximum((i / m - cdf).max(axis=-1), (cdf - (i - 1) / m).max(axis=-1))


def _ks_exp_pvalue(w: np.ndarray, n_mc: int, rng: np.random.Generator) -> tuple[float, float]:
    r"""KS của $W$ so với mũ có tham số ước lượng (kiểu Lilliefors): p-value bằng Monte Carlo.

    Tương đương ``scipy.stats.goodness_of_fit(expon, W, known_params={"loc": 0}, statistic="ks")``
    nhưng vector hoá (nhanh hơn nhiều khi chạy cho nhiều biến).
    """
    stat = float(_ks_exp_stat((w / w.mean())[None, :])[0])
    sims = rng.exponential(size=(n_mc, w.size))
    null = _ks_exp_stat(sims / sims.mean(axis=1, keepdims=True))
    return stat, float((1 + np.sum(null >= stat)) / (1 + n_mc))


def von_mises_check(data: pd.DataFrame, k_frac: float = 0.05, n_mc: int = 199, seed: int = 0,
                    window: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    r"""Kiểm tra điều kiện von Mises cho đuôi trái của từng biến quan sát $X_j$ (với $Y=-X_j$).

    Bảng theo biến: ``tie_fraction`` (tỷ lệ trong $k$ quan sát đuôi trái có giá trị trùng — mật độ
    không tồn tại nếu có khối lượng điểm), ``alpha_spacings`` $=1/\overline{W}$, ``trend_rho`` và
    ``trend_p`` (Spearman giữa $i$ và $W_i$; bác bỏ => hàm nguy cơ không hằng), ``ks_stat`` và ``ks_p``
    (KS so với mũ, tham số ước lượng), ``cv_W`` (hệ số biến thiên, xấp xỉ 1 nếu mũ) và
    ``pass_von_mises`` (không hoà, ``trend_p`` > 0.05, ``ks_p`` > 0.05).

    Bảng thứ hai (đường cong để vẽ): ``variable, i, y, log_y, w, hazard_local, alpha_hat`` với
    ``hazard_local`` $=1/\overline{W}$ trong cửa sổ trượt cỡ ``window`` (mặc định $\max(10,\lfloor k/8\rfloor)$).
    Biến có ít hơn $k+1$ quan sát âm => NaN.
    """
    n = len(data)
    k = max(3, int(round(k_frac * n)))
    window = max(10, k // 8) if window is None else int(window)
    rng = np.random.default_rng(seed)
    rows, curves = [], []
    for name in _names(data):
        ys = _left_tail_desc(data[name].to_numpy(dtype=float))
        row = {"variable": name, "k": k, "tie_fraction": np.nan, "alpha_spacings": np.nan,
               "trend_rho": np.nan, "trend_p": np.nan, "ks_stat": np.nan, "ks_p": np.nan,
               "cv_W": np.nan, "pass_von_mises": False}
        if ys.size >= k + 1:
            _, inv, cnt = np.unique(ys, return_inverse=True, return_counts=True)
            row["tie_fraction"] = float(np.mean(cnt[inv][:k] > 1))
            logs = np.log(ys[:k + 1])
            idx = np.arange(1, k + 1)
            w = idx * (logs[:-1] - logs[1:])
            row["alpha_spacings"] = float(1.0 / w.mean()) if w.mean() > 0 else np.nan
            if np.ptp(w) > 0:
                rho, pval = stats.spearmanr(idx, w)
                row["trend_rho"], row["trend_p"] = float(rho), float(pval)
                row["ks_stat"], row["ks_p"] = _ks_exp_pvalue(w, n_mc, rng)
            row["cv_W"] = float(w.std(ddof=1) / w.mean()) if w.mean() > 0 else np.nan
            row["pass_von_mises"] = bool(row["tie_fraction"] == 0 and row["trend_p"] > ALPHA_LEVEL
                                         and row["ks_p"] > ALPHA_LEVEL)
            roll = pd.Series(w).rolling(window, center=True, min_periods=1).mean().to_numpy()
            with np.errstate(divide="ignore"):
                hazard = np.where(roll > 0, 1.0 / roll, np.nan)
            curves.append(pd.DataFrame({"variable": name, "i": idx, "y": ys[:k], "log_y": np.log(ys[:k]),
                                        "w": w, "hazard_local": hazard,
                                        "alpha_hat": row["alpha_spacings"]}))
        rows.append(row)
    cols = ["variable", "i", "y", "log_y", "w", "hazard_local", "alpha_hat"]
    return pd.DataFrame(rows), (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=cols))


# ---------------------------------------------------------------------------
# Gói tổng hợp
# ---------------------------------------------------------------------------

@dataclass
class AssumptionSuite:
    r"""Kết quả mọi kiểm tra giả định cho MỘT phương pháp lọc dữ liệu.

    ``eps`` là $\hat\varepsilon$; ``order`` là nhãn biến theo thứ tự EASE; các bảng còn lại là đầu ra
    của hàm cùng tên trong module này.
    """

    name: str
    eps: pd.DataFrame
    serial: pd.DataFrame
    cross_pairs: pd.DataFrame
    cross_summary: dict
    rv_table: pd.DataFrame
    rv_summary: dict
    hill_paths: pd.DataFrame
    von_mises: pd.DataFrame
    von_mises_curves: pd.DataFrame
    order: list[str]

    def summary_row(self) -> dict:
        r"""Một dòng tóm tắt các tỷ lệ đạt (dùng cho ``diag_plots.plot_suite_comparison``)."""
        s, vm = self.serial, self.von_mises
        return {
            "name": self.name,
            "share_lb_pass": float(s["pass_lb"].mean()),
            "share_lb_sq_pass": float(s["pass_lb_sq"].mean()),
            "share_arch_pass": float(s["pass_arch"].mean()),
            "mean_theta": float(s["extremal_index"].mean()),
            "share_theta_pass": float(s["pass_theta"].mean()),
            "share_pairs_dependent": float(self.cross_summary["share_significant"]),
            "share_rv": float(self.rv_table["is_rv"].mean()),
            "alpha_i2": float(self.rv_summary["i2"]),
            "alpha_q_p": float(self.rv_summary["q_p"]),
            "share_von_mises_pass": float(vm["pass_von_mises"].mean()),
            "share_ties": float((vm["tie_fraction"] > 0).mean()),
        }


def assumption_suite(data: pd.DataFrame, name: str, order: np.ndarray | None = None, seed: int = 0,
                     n_perm: int = 199, n_mc: int = 199, k_frac: float = 0.05) -> AssumptionSuite:
    r"""Chạy toàn bộ kiểm tra giả định cho ``data`` (n x p, DataFrame đã dropna).

    Nhóm (1) chạy trên $\hat\varepsilon$ (phần dư theo ``order``, mặc định thứ tự EASE); nhóm (2)
    (von Mises) chạy trên chính các biến quan sát ``data``, đúng như phát biểu của định lý.
    """
    if order is None:
        order = ease(data).order
    order = np.asarray(order, dtype=int)
    eps = noise_estimates(data, order)
    serial = serial_independence(eps)
    cross_pairs, cross_summary = cross_independence(eps, n_perm=n_perm, seed=seed)
    rv_table, rv_summary, hill_paths = regular_variation_lower(eps, k_frac=k_frac)
    vm, curves = von_mises_check(data, k_frac=k_frac, n_mc=n_mc, seed=seed)
    labels = [str(data.columns[i]) for i in order]
    return AssumptionSuite(name=name, eps=eps, serial=serial, cross_pairs=cross_pairs,
                           cross_summary=cross_summary, rv_table=rv_table, rv_summary=rv_summary,
                           hill_paths=hill_paths, von_mises=vm, von_mises_curves=curves, order=labels)
