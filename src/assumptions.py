"""Kiểm tra từng giả định của phương pháp đề xuất (G1–G4, notebook 06) trên dữ liệu thật.

Mỗi hàm nhận mảng ``(n, p)`` hoặc ``FiveSeries`` và trả về số đo; việc diễn giải nằm trong notebook.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.signal import lfilter

from .diagnostics import block_bootstrap, ljung_box
from .exceedance import exceedance_coefficients
from .five_dim import FiveSeries
from .market_factor import beta_within_band, market_beta


def interval(statistic: Callable[[np.ndarray], np.ndarray], indices: np.ndarray, level: float = 0.95) -> np.ndarray:
    """Khoảng phân vị bootstrap của ``statistic(hàng)``; trả về mảng ``(2, ...)``."""
    with ThreadPoolExecutor(4) as pool:
        draws = np.stack(list(pool.map(statistic, indices)))
    return np.nanquantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)


# ---------------------------------------------------------------- G4 và tính liên tục

def threshold_check(data: FiveSeries) -> pd.DataFrame:
    """Ngưỡng của từng biến so với biên độ, số cú sốc, và tỷ lệ quan sát trùng đúng ngưỡng."""
    fit = exceedance_coefficients(data.y, data.limits, fresh=data.fresh)
    size = np.abs(data.y)
    same = lambda threshold: [(np.isclose(size[:, j], threshold[j], rtol=0, atol=1e-12)).mean() for j in range(size.shape[1])]
    return pd.DataFrame({
        "ngưỡng phản ứng m": fit.moderate, "ngưỡng cú sốc s": fit.high, "biên độ c": data.limits,
        "s/c": fit.high / data.limits, "chạm biên": (size >= data.limits * (1 - 1e-9)).mean(axis=0),
        "cú sốc ít nhất mỗi cặp": np.nanmin(np.where(np.eye(size.shape[1], dtype=bool), np.nan, fit.shocks), axis=1),
        "trùng đúng m": same(fit.moderate), "trùng đúng s": same(fit.high),
    }, index=data.names)


# ---------------------------------------------------------------- Cơ chế dồn cú sốc

def spillover(data: FiveSeries, indices: np.ndarray, tail: float = 0.05) -> pd.DataFrame:
    """Lợi suất phiên sau, tính theo chiều của phiên trước, sau ba loại phiên.

    Mô hình nói: sau phiên chạm biên phải dương (phần dồn), sau phiên biến động mạnh *không* chạm biên
    phải gần 0. ``indices`` lấy mẫu các cặp (phiên t, phiên t+1).
    """
    y, size = data.y, np.abs(data.y)
    hit = size >= data.limits * (1 - 1e-9)
    large = (size >= np.quantile(size, 1 - tail, axis=0)) & ~hit
    signed = np.sign(y[:-1]) * y[1:]
    rows = {}
    for name, event in {"sau phiên chạm biên": hit[:-1], "sau cú sốc trong biên": large[:-1], "sau phiên khác": ~(hit | large)[:-1]}.items():
        def mean(rows_, event=event):
            chosen = event[rows_]
            count = chosen.sum(axis=0)
            return np.where(count > 0, (signed[rows_] * chosen).sum(axis=0) / np.maximum(count, 1), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # cột toàn NaN: biến không bao giờ chạm biên
            low, high = interval(mean, indices)
        value = mean(np.arange(len(signed)))
        for j, symbol in enumerate(data.names):
            if not event[:, j].any():  # nhân tố thị trường không có biên độ
                continue
            rows[name, symbol] = {"số phiên": int(event[:, j].sum()), "trung bình": value[j], "cận dưới": low[j], "cận trên": high[j]}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- G2: đuôi

def censored_gpd(sample: np.ndarray, count: int, limit: float = np.inf) -> tuple[float, float]:
    """(ξ̂, sai số chuẩn) của phân phối Pareto tổng quát trên ``count`` giá trị lớn nhất, kiểm duyệt phải tại ``limit``."""
    ordered = np.sort(sample)[::-1]
    threshold = ordered[count]
    excess, exact = ordered[:count] - threshold, ordered[:count] < limit * (1 - 1e-9)
    unit = excess.mean()

    def loss(parameters):
        shape, scale = parameters[0], np.exp(parameters[1]) * unit
        inside = 1 + shape * excess / scale
        if (inside <= 0).any():
            return np.inf
        log_survival = -np.log(inside) / shape if abs(shape) > 1e-8 else -excess / scale
        return -(log_survival.sum() - (np.log(scale) + np.log(inside))[exact].sum())

    best = optimize.minimize(loss, [0.15, 0.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000}).x
    step = 1e-3
    hessian = np.empty((2, 2))
    for a in range(2):
        for b in range(2):
            ea, eb = np.eye(2)[a] * step, np.eye(2)[b] * step
            hessian[a, b] = (loss(best + ea + eb) - loss(best + ea - eb) - loss(best - ea + eb) + loss(best - ea - eb)) / (4 * step**2)
    return float(best[0]), float(np.sqrt(np.linalg.inv(hessian)[0, 0]))


def tail_table(data: FiveSeries, count: int = 200) -> pd.DataFrame:
    """ξ của đuôi trên và đuôi dưới, chỉ dùng phiên không bị dồn; bài báo gốc cũng dùng 200 quan sát mỗi đuôi."""
    rows = {}
    for j, name in enumerate(data.names):
        sample = data.y[data.fresh[:, j], j]
        for side, sign in (("trên", 1), ("dưới", -1)):
            rows[name, side] = dict(zip(("ξ", "sai số chuẩn"), censored_gpd(sign * sample, count, data.limits[j])))
    return pd.DataFrame(rows).T


def equal_shapes(table: pd.DataFrame) -> tuple[float, float]:
    """(ξ chung, p-value) của kiểm định Q: mọi ξ bằng nhau. Coi các ước lượng là độc lập nên hơi thận trọng."""
    weight = 1 / table["sai số chuẩn"] ** 2
    common = (weight * table["ξ"]).sum() / weight.sum()
    return float(common), float(stats.chi2.sf((weight * (table["ξ"] - common) ** 2).sum(), len(table) - 1))


# ---------------------------------------------------------------- G2: cú sốc mới

def garch_shocks(x: np.ndarray) -> np.ndarray:
    """η̂ của AR(1)–GARCH(1,1) với nhiễu Student-t: một dạng cụ thể của μ_t, v_t trong (G2)."""
    x = np.asarray(x, dtype=float)
    scale = x.std()
    z = x / scale

    def unpack(q):
        phi, omega = np.tanh(q[0]), np.exp(q[1])
        total = 1 / (1 + np.exp(-q[2]))       # a + b < 1
        a = total / (1 + np.exp(-q[3]))
        return phi, omega, a, total - a, 2.05 + np.exp(q[4]), q[5]

    def filtered(q):
        phi, omega, a, b, nu, mean = unpack(q)
        e = z - mean
        e[1:] -= phi * (z[:-1] - mean)
        drive = np.r_[1.0, omega + a * e[:-1] ** 2]
        return e, lfilter([1.0], [1.0, -b], drive), nu

    def loss(q):
        e, variance, nu = filtered(q)
        return -np.sum(stats.t.logpdf(e / np.sqrt(variance * (nu - 2) / nu), nu) - 0.5 * np.log(variance * (nu - 2) / nu))

    best = optimize.minimize(loss, [0.05, np.log(0.05), 3.0, -2.0, 1.0, 0.0], method="L-BFGS-B")
    e, variance, _ = filtered(best.x)
    return e / np.sqrt(variance)


def innovation_table(x: np.ndarray, names, lags: int = 10) -> tuple[pd.DataFrame, np.ndarray]:
    """p-value Ljung–Box của lợi suất gốc và của cú sốc mới η̂. Dùng hạng để đuôi nặng không làm hỏng kiểm định."""
    shocks = np.column_stack([garch_shocks(column) for column in x.T])
    rank = lambda v: stats.rankdata(v, axis=0)
    parts = {"lợi suất": rank(x), "|lợi suất|": rank(np.abs(x)), "η̂": rank(shocks), "|η̂|": rank(np.abs(shocks))}
    return pd.DataFrame({k: [ljung_box(v[:, j], lags) for j in range(x.shape[1])] for k, v in parts.items()}, index=names), shocks


def structural_residuals(y: np.ndarray, order: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """ε̂ khi hồi quy trung vị từng biến theo các biến đứng trước trong ``order``."""
    residual = y.copy()
    for step in range(1, len(order)):
        k, before = order[step], order[:step]
        rows = usable[:, order[: step + 1]].all(axis=1)
        design = y[rows][:, before]
        start = np.linalg.lstsq(design, y[rows, k], rcond=None)[0]
        weight = np.ones(rows.sum())
        for _ in range(60):  # bình phương tối thiểu có trọng số lặp lại, hội tụ về hồi quy trung vị
            start = np.linalg.lstsq(design * weight[:, None], y[rows, k] * weight, rcond=None)[0]
            weight = 1 / np.sqrt(np.maximum(np.abs(y[rows, k] - design @ start), 1e-6))
        residual[:, k] = y[:, k] - y[:, before] @ start
    return residual


def pairwise_dependence(shocks: np.ndarray, names) -> pd.DataFrame:
    """Tương quan hạng giữa các cú sốc và giữa độ lớn của chúng, kèm p-value hiệu chỉnh Holm."""
    rows = []
    for a, b in zip(*np.triu_indices(shocks.shape[1], 1)):
        level, size = stats.spearmanr(shocks[:, a], shocks[:, b]), stats.spearmanr(np.abs(shocks[:, a]), np.abs(shocks[:, b]))
        rows.append({"cặp": f"{names[a]} – {names[b]}", "chiều": level.statistic, "p chiều": level.pvalue,
                     "độ lớn": size.statistic, "p độ lớn": size.pvalue})
    table = pd.DataFrame(rows).set_index("cặp")
    for column in ("p chiều", "p độ lớn"):
        table[column] = holm(table[column].to_numpy())
    return table


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)
    return result


# ---------------------------------------------------------------- G1: tuyến tính

def slopes(data: FiveSeries, indices: np.ndarray, tail: float = 0.05, *, within_band: bool = False) -> pd.DataFrame:
    """Độ nhạy của từng mã với thị trường, ước lượng riêng trên các nhóm phiên. Nếu quan hệ tuyến tính thì chúng bằng nhau.

    ``within_band`` bỏ các phiên mà riêng phần thị trường đã đẩy mã tới biên; nếu giữ chúng, biên độ kéo độ nhạy
    ngày sốc về 0. Notebook 10 dùng mã hiếm khi chạm biên nên để mặc định.
    """
    limits = data.limits[:-1]
    fit = (lambda y, x, use: beta_within_band(y, x, use, limits)) if within_band else market_beta
    stocks, m = data.y[:, :-1], data.y[:, -1]
    usable, size = data.fresh[:, :-1], np.abs(m)
    calm, shock = size <= np.quantile(size, 0.5), size >= np.quantile(size, 1 - tail)
    groups = {"ngày thường": calm, "ngày thị trường sốc": shock, "sốc tăng": shock & (m > 0), "sốc giảm": shock & (m < 0)}
    rows = {}
    for name, days in groups.items():
        estimate = lambda r, days=days: fit(stocks[r], m[r], usable[r] & days[r, None])
        value, (low, high) = estimate(np.arange(len(m))), interval(estimate, indices)
        for j, symbol in enumerate(data.names[:-1]):
            rows[symbol, name] = {"b": value[j], "cận dưới": low[j], "cận trên": high[j]}
    change = lambda r: (fit(stocks[r], m[r], usable[r] & shock[r, None]) - fit(stocks[r], m[r], usable[r] & calm[r, None]))
    value, (low, high) = change(np.arange(len(m))), interval(change, indices)
    for j, symbol in enumerate(data.names[:-1]):
        rows[symbol, "sốc trừ thường"] = {"b": value[j], "cận dưới": low[j], "cận trên": high[j]}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- G3: dừng

def kpss(x: np.ndarray) -> float:
    """Thống kê KPSS quanh hằng số (giá trị tới hạn 5%: 0,463; 1%: 0,739)."""
    e = x - x.mean()
    n = len(e)
    lags = int(12 * (n / 100) ** 0.25)
    long_run = e @ e / n + 2 * sum((1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n for lag in range(1, lags + 1))
    return float((np.cumsum(e) ** 2).sum() / (n**2 * long_run))


def by_period(data: FiveSeries, periods: int, draws: int, block: int, rng: np.random.Generator) -> pd.DataFrame:
    """Hiệu Θ(M → mã) − Θ(mã → M) và độ nhạy b trong từng giai đoạn dài bằng nhau."""
    m, rows = data.market, []
    for part in np.array_split(np.arange(len(data.y)), periods):
        y, fresh = data.y[part], data.fresh[part]
        def gap(r):
            theta = exceedance_coefficients(y[r], data.limits, fresh=fresh[r]).theta
            return theta[..., m, :m] - theta[..., :m, m]
        slope = lambda r: market_beta(y[r][:, :m], y[r][:, m], fresh[r][:, :m])
        everything, indices = np.arange(len(part)), block_bootstrap(len(part), draws, block, rng)
        g, (gl, gh) = gap(everything), np.quantile(gap(indices), [0.025, 0.975], axis=0)
        b, (bl, bh) = slope(everything), interval(slope, indices)
        label = f"{data.dates[part[0]]:%Y}–{data.dates[part[-1]]:%Y}"
        rows += [{"giai đoạn": label, "mã": data.names[j], "hiệu": g[j], "hiệu dưới": gl[j], "hiệu trên": gh[j],
                  "b": b[j], "b dưới": bl[j], "b trên": bh[j]} for j in range(m)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Dấu hiệu nhân quả khi ngưỡng cao dần

def threshold_path(data: FiveSeries, tails: np.ndarray, indices: np.ndarray) -> pd.DataFrame:
    """Θ hai chiều giữa thị trường và từng mã khi cú sốc được định nghĩa ngày càng hiếm."""
    m, rows = data.market, []
    for tail in tails:
        point = exceedance_coefficients(data.y, data.limits, fresh=data.fresh, tail=tail).theta
        boot = exceedance_coefficients(data.y[indices], data.limits, fresh=data.fresh[indices], tail=tail).theta
        low, high = np.quantile(boot, [0.05, 0.95], axis=0)
        for j in range(m):
            for direction, cell in (("xuôi", (m, j)), ("ngược", (j, m))):
                rows.append({"τ": tail, "mã": data.names[j], "chiều": direction, "Θ": point[cell], "dưới": low[cell], "trên": high[cell]})
    return pd.DataFrame(rows)
