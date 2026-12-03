"""Bước (4) — Khám phá dữ liệu: thống kê mô tả, phân phối, mùa vụ, xu hướng, đa biến."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss

from . import config
from .core.parallel import pmap

# ---------------------------------------------------------------------------
# Thống kê mô tả
# ---------------------------------------------------------------------------


def describe_returns(wide: pd.DataFrame, min_obs: int = config.MIN_OBS_DESCRIPTIVE,
                     periods_per_year: int = config.TRADING_DAYS_PER_YEAR) -> pd.DataFrame:
    """Thống kê mô tả lợi suất log cho từng mã (cột).

    Gồm moment, phân vị, kiểm định Jarque–Bera và tỷ lệ phiên chạm biên độ.
    """
    rows = []
    # Ngưỡng log-return tương ứng thay đổi giá ±6.75% (không đối xứng trong thang log)
    near_up = np.log1p(config.NEAR_LIMIT_RETURN)
    near_down = np.log1p(-config.NEAR_LIMIT_RETURN)
    for sym in wide.columns:
        r = wide[sym].dropna().to_numpy()
        if r.size < min_obs:
            continue
        jb = stats.jarque_bera(r)
        rows.append({
            "symbol": sym, "n": r.size, "mean": r.mean(), "std": r.std(ddof=1),
            "ann_return": r.mean() * periods_per_year,
            "ann_vol": r.std(ddof=1) * np.sqrt(periods_per_year),
            "skew": stats.skew(r), "excess_kurtosis": stats.kurtosis(r),
            "min": r.min(), "q01": np.quantile(r, 0.01), "q05": np.quantile(r, 0.05),
            "median": np.median(r), "q95": np.quantile(r, 0.95), "q99": np.quantile(r, 0.99),
            "max": r.max(), "share_zero": float(np.mean(r == 0)),
            "share_limit_down": float(np.mean(r <= near_down)),
            "share_limit_up": float(np.mean(r >= near_up)),
            "jb_stat": float(jb.statistic), "jb_pvalue": float(jb.pvalue),
        })
    return pd.DataFrame(rows)


def stationarity_tests(series: pd.Series, name: str) -> dict[str, object]:
    """ADF (H0: có nghiệm đơn vị) và KPSS (H0: dừng) cho một chuỗi."""
    x = pd.Series(series).dropna().to_numpy()
    adf_stat, adf_p, *_ = adfuller(x, autolag="AIC", result_object=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS cảnh báo khi p nằm ngoài bảng tra
        kpss_stat, kpss_p, *_ = kpss(x, regression="c", nlags="auto")
    return {"series": name, "n": x.size, "adf_stat": adf_stat, "adf_pvalue": adf_p,
            "kpss_stat": kpss_stat, "kpss_pvalue": kpss_p,
            "conclusion": "Dừng" if (adf_p < 0.05 and kpss_p > 0.05)
            else ("Không dừng" if (adf_p >= 0.05 and kpss_p <= 0.05) else "Mâu thuẫn")}


# ---------------------------------------------------------------------------
# Phân phối xác suất
# ---------------------------------------------------------------------------

def fit_distributions(x: np.ndarray | pd.Series) -> pd.DataFrame:
    """Khớp MLE các phân phối ứng viên, so sánh AIC/BIC và KS.

    Ứng viên: chuẩn, Student-t, Laplace, logistic, hyperbolic tổng quát dạng NIG.
    """
    data = np.asarray(pd.Series(x).dropna(), dtype=float)
    candidates = {"normal": stats.norm, "student_t": stats.t, "laplace": stats.laplace,
                  "logistic": stats.logistic, "nig": stats.norminvgauss}
    rows = []
    for name, dist in candidates.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            params = dist.fit(data)
        ll = float(np.sum(dist.logpdf(data, *params)))
        k = len(params)
        ks = stats.kstest(data, dist.cdf, args=params)
        rows.append({"distribution": name, "params": tuple(np.round(params, 6)), "loglik": ll,
                     "aic": 2 * k - 2 * ll, "bic": k * np.log(data.size) - 2 * ll,
                     "ks_stat": ks.statistic, "ks_pvalue": ks.pvalue})
    out = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    out["delta_aic"] = out["aic"] - out["aic"].min()
    return out


def _fit_student_t(sym: str, r: np.ndarray) -> dict[str, float | str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nu, loc, scale = stats.t.fit(r)
    return {"symbol": sym, "t_df": nu, "t_loc": loc, "t_scale": scale}


def student_t_df_by_symbol(wide: pd.DataFrame, min_obs: int = config.MIN_OBS_DESCRIPTIVE,
                           n_jobs: int | None = None) -> pd.DataFrame:
    r"""Bậc tự do $\nu$ của Student-t khớp MLE cho từng mã ($\nu$ nhỏ $\Rightarrow$ đuôi dày)."""
    tasks = [(sym, r) for sym in wide.columns if (r := wide[sym].dropna().to_numpy()).size >= min_obs]
    return pd.DataFrame(pmap(_fit_student_t, tasks, n_jobs))


# ---------------------------------------------------------------------------
# Mùa vụ / hiệu ứng lịch
# ---------------------------------------------------------------------------

WEEKDAY_VI = {0: "Thứ 2", 1: "Thứ 3", 2: "Thứ 4", 3: "Thứ 5", 4: "Thứ 6"}


def calendar_effect(returns: pd.Series, by: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Trung bình lợi suất theo nhóm lịch (``'weekday'`` hoặc ``'month'``).

    Trả về bảng theo nhóm (trung bình, sai số chuẩn, t-stat) và kết quả kiểm định
    Kruskal–Wallis (phi tham số) + ANOVA một yếu tố.
    """
    r = pd.Series(returns).dropna()
    if by == "weekday":
        key = r.index.day_of_week
    elif by == "month":
        key = r.index.month
    else:
        raise ValueError("by phải là 'weekday' hoặc 'month'")
    grouped = r.groupby(key)
    table = grouped.agg(["count", "mean", "std", "median"])
    table["se"] = table["std"] / np.sqrt(table["count"])
    table["t_stat"] = table["mean"] / table["se"]
    table["share_positive"] = grouped.apply(lambda s: float((s > 0).mean()))
    table.index.name = by
    groups = [g.to_numpy() for _, g in grouped]
    kw = stats.kruskal(*groups)
    an = stats.f_oneway(*groups)
    return table.reset_index(), {"kruskal_stat": float(kw.statistic), "kruskal_pvalue": float(kw.pvalue),
                                 "anova_f": float(an.statistic), "anova_pvalue": float(an.pvalue)}


def event_window_returns(returns: pd.Series, events: tuple[pd.Timestamp, ...] | list[pd.Timestamp],
                         before: int = 10, after: int = 10) -> pd.DataFrame:
    """Lợi suất theo phiên tương đối quanh các sự kiện (ví dụ Tết).

    Phiên 0 là phiên giao dịch ĐẦU TIÊN sau ngày sự kiện. Trả về bảng dài
    (event, rel_day, ret) để tính trung bình/lũy kế.
    """
    r = pd.Series(returns).dropna().sort_index()
    idx = r.index
    rows = []
    for ev in events:
        pos0 = idx.searchsorted(pd.Timestamp(ev), side="right")
        for rel in range(-before, after + 1):
            p = pos0 + rel
            if 0 <= p < len(idx):
                rows.append({"event": pd.Timestamp(ev).date(), "rel_day": rel, "ret": r.iloc[p]})
    return pd.DataFrame(rows)


def stl_decomposition(series: pd.Series, period: int = 12) -> tuple[pd.DataFrame, dict[str, float]]:
    r"""Phân rã STL (xu hướng + mùa vụ + phần dư) và độ mạnh xu hướng/mùa vụ (Wang–Smith–Hyndman).

    F_T = max(0, 1 - Var(R)/Var(T+R)),  F_S = max(0, 1 - Var(R)/Var(S+R)).
    """
    s = pd.Series(series).dropna()
    res = STL(s, period=period, robust=True).fit()
    comp = pd.DataFrame({"observed": s, "trend": res.trend, "seasonal": res.seasonal,
                         "resid": res.resid})
    var_r = np.var(res.resid)
    strength = {"trend_strength": max(0.0, 1 - var_r / np.var(res.trend + res.resid)),
                "seasonal_strength": max(0.0, 1 - var_r / np.var(res.seasonal + res.resid))}
    return comp, strength


# ---------------------------------------------------------------------------
# Xu hướng & phụ thuộc thời gian
# ---------------------------------------------------------------------------

def mann_kendall(x: np.ndarray | pd.Series) -> dict[str, float]:
    """Kiểm định xu hướng Mann–Kendall (không hiệu chỉnh tự tương quan) + độ dốc Sen."""
    y = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = y.size
    if n < 3:
        raise ValueError("Cần ít nhất 3 quan sát")
    diff = np.sign(y[None, :] - y[:, None])
    s = np.triu(diff, 1).sum()
    _, counts = np.unique(y, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - np.sum(counts * (counts - 1) * (2 * counts + 5))) / 18
    z = 0.0 if s == 0 else (s - np.sign(s)) / np.sqrt(var_s)
    i, j = np.triu_indices(n, 1)
    sen = float(np.median((y[j] - y[i]) / (j - i)))
    return {"S": float(s), "z": float(z), "pvalue": float(2 * stats.norm.sf(abs(z))),
            "sen_slope": sen, "tau": float(s / (n * (n - 1) / 2))}


def rolling_volatility(returns: pd.Series, window: int = 21,
                       periods_per_year: int = config.TRADING_DAYS_PER_YEAR) -> pd.Series:
    """Độ biến động trượt năm hoá."""
    return pd.Series(returns).rolling(window, min_periods=window // 2).std() * np.sqrt(periods_per_year)


def drawdown(close: pd.Series) -> pd.Series:
    r"""Mức sụt giảm so với đỉnh trước đó ($\leq$ 0)."""
    c = pd.Series(close).dropna()
    return c / c.cummax() - 1


def dependence_tests(wide: pd.DataFrame, lags: int = 10,
                     min_obs: int = config.MIN_OBS_DESCRIPTIVE) -> pd.DataFrame:
    r"""Ljung–Box cho r (tự tương quan tuyến tính) và $r^2$ (cụm biến động) theo mã."""
    rows = []
    for sym in wide.columns:
        r = wide[sym].dropna()
        if r.size < min_obs:
            continue
        lb_r = acorr_ljungbox(r, lags=[lags])
        lb_r2 = acorr_ljungbox(r ** 2, lags=[lags])
        rows.append({"symbol": sym, "acf1_r": float(acf(r, nlags=1, fft=True)[1]),
                     "acf1_abs_r": float(acf(r.abs(), nlags=1, fft=True)[1]),
                     "lb_r_stat": float(lb_r["lb_stat"].iloc[0]), "lb_r_pvalue": float(lb_r["lb_pvalue"].iloc[0]),
                     "lb_r2_stat": float(lb_r2["lb_stat"].iloc[0]),
                     "lb_r2_pvalue": float(lb_r2["lb_pvalue"].iloc[0])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Đa biến
# ---------------------------------------------------------------------------

def correlation_matrix(wide: pd.DataFrame, min_periods: int = 250, method: str = "pearson") -> pd.DataFrame:
    """Ma trận tương quan theo cặp (chỉ dùng phiên cả hai mã cùng có dữ liệu)."""
    return wide.corr(method=method, min_periods=min_periods)


def cluster_order(corr: pd.DataFrame, method: str = "average") -> list[str]:
    r"""Thứ tự mã theo phân cụm phân cấp với khoảng cách d = $sqrt(2(1-\rho))$."""
    c = corr.dropna(how="all").dropna(axis=1, how="all")
    c = c.loc[c.index.intersection(c.columns), c.index.intersection(c.columns)].fillna(0.0)
    if c.shape[0] < 3:
        return list(c.index)
    dist = np.sqrt(np.clip(2 * (1 - c.to_numpy()), 0, None))
    np.fill_diagonal(dist, 0.0)
    link = hierarchy.linkage(squareform(dist, checks=False), method=method)
    return list(c.index[hierarchy.leaves_list(link)])


def pca_returns(wide: pd.DataFrame, min_coverage: float = 0.98) -> dict[str, object]:
    r"""PCA trên lợi suất chuẩn hoá (giai đoạn chung, mã có đủ dữ liệu).

    So sánh trị riêng với cận Marchenko–Pastur $\lambda$+ = (1 + $sqrt(N/T))^2$ để tách tín hiệu
    khỏi nhiễu ngẫu nhiên.
    """
    # Giai đoạn chung: bắt đầu từ ngày ≥ 90% số mã có dữ liệu; giữ mã phủ ≥ min_coverage
    coverage = wide.notna().mean(axis=1)
    start = coverage[coverage >= 0.9].index.min()
    sub = wide.loc[start:]
    keep = sub.columns[sub.notna().mean() >= min_coverage]
    x = sub[keep].dropna()
    if x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("Không đủ dữ liệu chung để chạy PCA")
    z = (x - x.mean()) / x.std(ddof=1)
    corr = np.corrcoef(z.to_numpy(), rowvar=False)
    eigval, eigvec = np.linalg.eigh(corr)
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    t_len, n_assets = z.shape
    lam_plus = (1 + np.sqrt(n_assets / t_len)) ** 2
    pc1 = pd.Series(eigvec[:, 0] * np.sign(eigvec[:, 0].sum()), index=keep, name="pc1_loading")
    return {"eigenvalues": eigval, "explained": eigval / eigval.sum(), "mp_upper": lam_plus,
            "n_assets": n_assets, "n_obs": t_len, "start": x.index.min(), "end": x.index.max(),
            "pc1_loading": pc1, "n_signal": int(np.sum(eigval > lam_plus))}


def market_beta(wide: pd.DataFrame, market: pd.Series,
                min_obs: int = config.MIN_OBS_DESCRIPTIVE) -> pd.DataFrame:
    r"""Beta, alpha (năm hoá) và $R^2$ của hồi quy r_i = a + $b\cdot r_m$ + e theo mã."""
    rows = []
    m = pd.Series(market).rename("_m")
    for sym in wide.columns:
        df = pd.concat([wide[sym].rename("_r"), m], axis=1).dropna()
        if len(df) < min_obs:
            continue
        res = stats.linregress(df["_m"], df["_r"])
        rows.append({"symbol": sym, "n": len(df), "beta": res.slope,
                     "alpha_ann": res.intercept * config.TRADING_DAYS_PER_YEAR,
                     "r2": res.rvalue ** 2, "beta_se": res.stderr})
    return pd.DataFrame(rows)


def rolling_mean_correlation(wide: pd.DataFrame, window: int = 126, step: int = 21,
                             min_assets: int = 10) -> pd.Series:
    """Tương quan trung bình giữa các cặp mã trên cửa sổ trượt (đo mức độ đồng pha)."""
    values = {}
    idx = wide.index
    for end in range(window, len(idx) + 1, step):
        block = wide.iloc[end - window:end]
        block = block.loc[:, block.notna().mean() >= 0.9]
        if block.shape[1] < min_assets:
            continue
        c = block.corr(min_periods=window // 2).to_numpy()
        iu = np.triu_indices_from(c, 1)
        values[idx[end - 1]] = np.nanmean(c[iu])
    return pd.Series(values, name="mean_corr")


def tail_codependence(wide: pd.DataFrame, market: pd.Series, q: float = 0.05,
                      min_obs: int = config.MIN_OBS_DESCRIPTIVE) -> pd.DataFrame:
    r"""Hệ số phụ thuộc đuôi thực nghiệm với thị trường: P(r_i $\leq$ Q_i(q) | r_m $\leq$ Q_m(q)).

    So với mức độc lập (= q). Tương tự cho đuôi trên.
    """
    rows = []
    for sym in wide.columns:
        df = pd.concat([wide[sym].rename("r"), market.rename("m")], axis=1).dropna()
        if len(df) < min_obs:
            continue
        lo_r, lo_m = df["r"].quantile(q), df["m"].quantile(q)
        hi_r, hi_m = df["r"].quantile(1 - q), df["m"].quantile(1 - q)
        lower = float(((df["r"] <= lo_r) & (df["m"] <= lo_m)).sum() / max((df["m"] <= lo_m).sum(), 1))
        upper = float(((df["r"] >= hi_r) & (df["m"] >= hi_m)).sum() / max((df["m"] >= hi_m).sum(), 1))
        rows.append({"symbol": sym, "lower_tail_dep": lower, "upper_tail_dep": upper,
                     "asymmetry": lower - upper})
    return pd.DataFrame(rows)


def volume_volatility_link(panel: pd.DataFrame, min_obs: int = config.MIN_OBS_DESCRIPTIVE) -> pd.DataFrame:
    """Tương quan Spearman giữa |lợi suất| và log khối lượng theo mã."""
    rows = []
    for sym, g in panel.groupby("symbol"):
        df = g[["logret", "volume"]].dropna()
        df = df[df["volume"] > 0]
        if len(df) < min_obs:
            continue
        rho, p = stats.spearmanr(df["logret"].abs(), np.log(df["volume"]))
        rows.append({"symbol": sym, "spearman_absret_logvol": rho, "pvalue": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Phụ thuộc cực trị (chuẩn bị cho phân tích nhân quả đuôi nặng)
# ---------------------------------------------------------------------------

def chi_curve(x: pd.Series, y: pd.Series, us: np.ndarray, tail: str = "lower") -> pd.DataFrame:
    r"""$\chi(u)$ = P(F_y(Y) > u | F_x(X) > u) theo u (đuôi dưới: dùng -X, -Y); $\bar{\chi}(u)$ của Coles và cộng sự.

    Độc lập $\Rightarrow$ $\chi(u)$ = 1 - u; phụ thuộc tiệm cận $\Rightarrow$ $\chi(u)$ $\to$ $\chi$ > 0 khi u $\to$ 1.
    """
    if tail not in ("lower", "upper"):
        raise ValueError("tail phải là 'lower' hoặc 'upper'")
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    sign = -1.0 if tail == "lower" else 1.0
    ux = (sign * df["x"]).rank(method="first").to_numpy() / (len(df) + 1)
    uy = (sign * df["y"]).rank(method="first").to_numpy() / (len(df) + 1)
    rows = []
    for u in us:
        joint = np.mean((ux > u) & (uy > u))
        marg = np.mean(ux > u)
        chi = joint / marg if marg > 0 else np.nan
        chibar = (2 * np.log(1 - u) / np.log(joint) - 1) if 0 < joint < 1 else np.nan
        rows.append({"u": float(u), "chi": chi, "chibar": chibar, "n_joint": int(round(joint * len(df)))})
    return pd.DataFrame(rows)


def chi_matrix(wide: pd.DataFrame, u: float = 0.95, absolute: bool = True) -> pd.DataFrame:
    r"""Ma trận $\hat{\chi}(u)$ từng cặp (mặc định trên |r|, tức cực trị cả hai phía)."""
    data = wide.abs() if absolute else wide
    exc = data.rank(pct=True) > u
    valid = data.notna().astype(float)
    e = exc.astype(float)
    joint = e.T @ e
    base = e.T @ valid                                     # số lần cột hàng vượt khi cột kia có dữ liệu
    vals = (joint / base).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(vals, np.nan)
    return pd.DataFrame(vals, index=data.columns, columns=data.columns)


def coexceedance_counts(wide: pd.DataFrame, q: float = 0.05, min_coverage: float = 0.9) -> pd.DataFrame:
    """Số mã cùng nằm trong đuôi dưới q (theo phân vị riêng) mỗi phiên, so với nhị thức độc lập."""
    data = wide.loc[:, wide.notna().mean() >= min_coverage]
    data = data.dropna(how="any")
    exc = data.le(data.quantile(q))
    counts = exc.sum(axis=1)
    m = data.shape[1]
    ks = np.arange(m + 1)
    obs = counts.value_counts().reindex(ks, fill_value=0) / len(counts)
    return pd.DataFrame({"so_ma": ks, "ty_le_quan_sat": obs.to_numpy(),
                         "ty_le_doc_lap": stats.binom.pmf(ks, m, q)}).assign(n_ma=m, n_phien=len(counts))


def extremogram(x: pd.Series, lags: int = 20, q: float = 0.95) -> pd.DataFrame:
    r"""$\rho(h)$ = P(|X_{t+h}| > c | |X_t| > c), c = phân vị q của |X| (Davis & Mikosch 2009)."""
    a = np.abs(pd.Series(x).dropna().to_numpy(dtype=float))
    exc = a > np.quantile(a, q)
    rows = [{"lag": h, "rho": float(exc[h:][exc[:-h]].mean()) if exc[:-h].any() else np.nan}
            for h in range(1, lags + 1)]
    return pd.DataFrame(rows).assign(independence=1 - q)


def rolling_hill_alpha(x: pd.Series, window: int = 504, step: int = 21, k_frac: float = 0.05) -> pd.Series:
    r"""$\hat{\alpha}$ Hill của |r| trên cửa sổ trượt (k = k_frac $\cdot$ số quan sát khác 0 trong cửa sổ)."""
    s = pd.Series(x).dropna()
    vals = {}
    for end in range(window, len(s) + 1, step):
        a = np.abs(s.iloc[end - window:end].to_numpy())
        a = np.sort(a[a > 0])[::-1]
        k = max(10, int(k_frac * a.size))
        if a.size <= k + 1:
            continue
        logs = np.log(a[:k + 1])
        g = logs[:k].mean() - logs[k]
        vals[s.index[end - 1]] = 1 / g if g > 0 else np.nan
    return pd.Series(vals, name="alpha_hill", dtype=float)
