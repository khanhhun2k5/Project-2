"""Kiểm chứng các giả định N1–N5 của Λ và đo cơ chế biên độ (notebook 11).

Mỗi hàm trả về số đo; việc diễn giải nằm trong notebook.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .assumptions import interval
from .five_dim import FiveSeries, psi_draws
from .local_study import scores_of, tighter_band
from .local_tail import LocalScores, local_coefficients, local_scores
from .market_factor import beta_within_band


# ---------------------------------------------------------------- N1: tuyến tính theo từng chiều

def sign_gap(data: FiveSeries, indices: np.ndarray, tail: float = 0.05) -> pd.DataFrame:
    """Độ nhạy khi thị trường sốc giảm trừ độ nhạy khi sốc tăng, kèm khoảng bootstrap 95%; bỏ phiên có |bM| vượt biên."""
    stocks, m = data.y[:, :-1], data.y[:, -1]
    shock = np.abs(m) >= np.quantile(np.abs(m), 1 - tail)
    side = lambda r, days: beta_within_band(stocks[r], m[r], data.fresh[r][:, :-1] & days[r, None], data.limits[:-1])
    gap = lambda r: side(r, shock & (m < 0)) - side(r, shock & (m > 0))
    low, high = interval(gap, indices)
    return pd.DataFrame({"giảm trừ tăng": gap(np.arange(len(m))), "cận dưới": low, "cận trên": high}, index=data.names[:-1])


# ---------------------------------------------------------------- N2: cú sốc độc lập sau khi biết biến động cùng phiên

def common_volatility(residuals: np.ndarray) -> np.ndarray:
    """Biến động chung của phiên: trung vị của |phần dư| (mỗi mã chia cho trung vị riêng) trên các mã ngoài mẫu."""
    size = np.abs(residuals)
    return np.median(size / np.median(size, axis=0), axis=1)


def joint_shocks(residuals: np.ndarray, tails=(0.10, 0.05, 0.02, 0.01)) -> pd.DataFrame:
    """P(|ε_k| thuộc nhóm lớn nhất | |ε_j| thuộc nhóm lớn nhất): trung bình và lớn nhất trên các cặp."""
    size, pairs = np.abs(residuals), np.triu_indices(residuals.shape[1], 1)
    rows = {}
    for tail in tails:
        big = (size >= np.quantile(size, 1 - tail, axis=0)).astype(float)
        together = (big.T @ big / big.sum(axis=0))[pairs]
        rows[tail] = {"trung bình": together.mean(), "lớn nhất": together.max(), "nếu độc lập": tail}
    return pd.DataFrame(rows).T.rename_axis("τ")


# ---------------------------------------------------------------- N3: đuôi

def heavier_than_market(shapes: pd.DataFrame, market: str) -> pd.DataFrame:
    """Kiểm định một phía H₀: ξ của mã ≥ ξ của thị trường, từng đuôi. p nhỏ = giả định bị bác bỏ."""
    rows = {}
    for (name, side), row in shapes.iterrows():
        if name == market:
            continue
        base = shapes.loc[(market, side)]
        z = (row["ξ"] - base["ξ"]) / np.hypot(row["sai số chuẩn"], base["sai số chuẩn"])
        rows[name, side] = {"ξ mã": row["ξ"], "ξ thị trường": base["ξ"], "z": z, "p một phía": stats.norm.cdf(z)}
    return pd.DataFrame(rows).T


def halving_ratio(data: FiveSeries, tails=(0.2, 0.1, 0.05, 0.025)) -> pd.DataFrame:
    """P(|X| ≥ x/2) / P(|X| ≥ x) tại các phân vị x; giả định đuôi nói tỷ số này bị chặn (bằng 2^α nếu đuôi lũy thừa)."""
    size = np.abs(data.y)
    rows = {tail: [(size[:, j] >= x / 2).mean() / (size[:, j] >= x).mean() for j, x in enumerate(np.quantile(size, 1 - tail, axis=0))]
            for tail in tails}
    return pd.DataFrame(rows, index=data.names).rename_axis(columns="τ")


# ---------------------------------------------------------------- N4, N5: ngưỡng cục bộ

def local_thresholds(data: FiveSeries, scores: LocalScores) -> pd.DataFrame:
    """Ngưỡng cục bộ so với biên độ, và tỷ lệ phiên phải bỏ."""
    known, bound = ~np.isnan(scores.high), data.limits * (1 - 1e-9)
    share = lambda event: [event[known[:, j], j].mean() for j in range(known.shape[1])]
    return pd.DataFrame({
        "ngưỡng phản ứng, trung vị": np.nanmedian(scores.ceiling, axis=0), "ngưỡng phản ứng, lớn nhất": np.nanmax(scores.ceiling, axis=0),
        "ngưỡng cú sốc, trung vị": np.nanmedian(scores.high, axis=0), "phiên có ngưỡng phản ứng trong biên": share(scores.ceiling < bound),
        "phiên có s = c": share(scores.high >= bound), "số cú sốc": scores.shock.sum(axis=0),
    }, index=data.names)


def shock_rate(scores: LocalScores, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Tỷ lệ phiên được gọi là cú sốc theo năm; ngưỡng cục bộ tốt phải giữ tỷ lệ này quanh τ."""
    frame = pd.DataFrame(np.where(scores.usable, scores.shock, np.nan), index=dates)
    return frame.groupby(dates.year).mean().dropna()


def yearly_rate_fixed(data: FiveSeries, tail: float = 0.05) -> pd.DataFrame:
    """Như ``shock_rate`` nhưng với một ngưỡng chung cho toàn mẫu."""
    size = np.where(data.fresh, np.abs(data.y), np.nan)
    shock = np.where(np.isnan(size), np.nan, size >= np.nanquantile(size, 1 - tail, axis=0))
    return pd.DataFrame(shock, index=data.dates).groupby(data.dates.year).mean()


# ---------------------------------------------------------------- Cơ chế biên độ

def band_experiment(data: FiveSeries, limits: np.ndarray) -> pd.DataFrame:
    """Chặn dữ liệu thật ở biên hẹp dần. Hai cách đo độ lệch, lấy lớn nhất trên các cặp:

    * ``lệch Λ``: so với Λ tính trên dữ liệu *không bị chặn thêm*, cùng ngưỡng cú sốc và cùng các phiên;
    * ``lệch Ψ``: so với Ψ ở đúng biên độ thật.
    """
    full, everything = scores_of(data), np.arange(len(data.y))
    psi = psi_draws(tighter_band(data, np.inf), everything)  # chặn đúng ở biên độ thật, để mốc và các mức hẹp xử lý như nhau
    rows = {}
    for limit in limits:
        narrow = tighter_band(data, limit)
        scores = scores_of(narrow)
        # Cùng sự kiện trên dữ liệu chưa chặn thêm: ngưỡng cú sốc min(s, c′), điểm phản ứng từ chuỗi gốc.
        same = LocalScores(full.usable, full.usable & (np.abs(data.y) >= np.fmin(full.high, narrow.limits * (1 - 1e-9))),
                           full.response, full.high, full.ceiling)
        value = local_coefficients(scores)
        both = LocalScores(full.usable & scores.usable, same.shock & scores.usable, np.where(scores.usable, full.response, 0), full.high, full.ceiling)
        rows[limit] = {
            "lệch Λ": np.nanmax(np.abs(value - local_coefficients(both))), "lệch Ψ": np.nanmax(np.abs(psi_draws(narrow, everything) - psi)),
            "phiên giữ lại": scores.usable.sum() / full.usable.sum(),
            "chạm biên": (np.abs(narrow.y) >= narrow.limits * (1 - 1e-9))[:, :-1].mean(),
        }
    return pd.DataFrame(rows).T.rename_axis("biên độ")


def hit_origin(data: FiveSeries, beta: np.ndarray) -> pd.DataFrame:
    """Phiên chạm biên của từng mã: phần thị trường |b·M| chiếm bao nhiêu của biên độ, và |M| so với phiên thường."""
    m, hit = data.y[:, -1], np.abs(data.y[:, :-1]) >= data.limits[:-1] * (1 - 1e-9)
    rows = {}
    for j, name in enumerate(data.names[:-1]):
        days = hit[:, j] & data.fresh[:, j]
        part = np.sign(data.y[days, j]) * beta[j] * m[days] / data.limits[j]  # âm: thị trường đi ngược chiều mã
        rows[name] = {"số phiên": days.sum(), "phần thị trường, trung vị": np.median(part), "thị trường chiếm trên nửa": (part > 0.5).mean(),
                      "trung vị |M| khi chạm biên": np.median(np.abs(m[days])), "trung vị |M| phiên khác": np.median(np.abs(m[~hit[:, j]]))}
    return pd.DataFrame(rows).T


def index_pull(everyone: FiveSeries) -> pd.DataFrame:
    """Sức kéo của từng mã lên chỉ số (hệ số hồi quy của M theo Y_i khi giữ trung bình các mã khác) và chênh lệch hai chiều của Λ."""
    stocks, m = everyone.y[:, :-1], everyone.y[:, -1]
    scores = scores_of(everyone)
    value, last, total = local_coefficients(scores), everyone.market, stocks.sum(axis=1)
    rows = {}
    for i, name in enumerate(everyone.names[:-1]):
        others = (total - stocks[:, i]) / (stocks.shape[1] - 1)
        design = np.column_stack([np.ones(len(m)), others, stocks[:, i]])
        rows[name] = {"sức kéo": np.linalg.lstsq(design, m, rcond=None)[0][2], "Λ(M → mã)": value[last, i], "Λ(mã → M)": value[i, last]}
    table = pd.DataFrame(rows).T
    table["đẩy tối đa"] = table["sức kéo"] * everyone.limits[:-1]
    table["chênh lệch"] = table["Λ(M → mã)"] - table["Λ(mã → M)"]
    table.attrs["ngưỡng"] = float(np.nanmedian(scores.ceiling[:, last]))
    return table
