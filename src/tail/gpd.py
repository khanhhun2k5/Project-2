r"""Ước lượng tham số hình dạng $\xi$ của phân phối Pareto tổng quát (GPD) trên phần vượt ngưỡng.

Theo Gnecco và cộng sự (2021, Mục 5.2): trước khi chạy EASE, ước lượng $\xi$ cho từng biến và từng
đuôi (trên, dưới) trên phần vượt phân vị 95%; $\xi$ > 0 $\Rightarrow$ đuôi nặng với $\alpha$ = $1/\xi$; khoảng $\hat{\xi}$ $\pm$ 2SE
chồng nhau giữa các biến $\Rightarrow$ giả định "cùng chỉ số đuôi" chấp nhận được.

Sai số chuẩn dùng ma trận thông tin Fisher của GPD (Smith 1985, hợp lệ khi $\xi$ > -1/2):
$Var(\hat{\xi})$ $\approx$ (1 + $\xi)^2$ / N_u. Không hiệu chỉnh phụ thuộc thời gian (bài báo cũng không làm cho dữ
liệu tài chính) — với chuỗi có cụm cực trị SE này thấp hơn thực tế.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ..core.parallel import pmap


def gpd_fit(x: np.ndarray | pd.Series, quantile: float = 0.95, tail: str = "upper") -> dict[str, float]:
    r"""MLE của GPD trên phần vượt phân vị ``quantile`` của ``x`` (đuôi dưới: dùng -x)."""
    if not 0 < quantile < 1:
        raise ValueError("quantile phải thuộc (0, 1)")
    if tail not in ("upper", "lower"):
        raise ValueError("tail phải là 'upper' hoặc 'lower'")
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    v = -v if tail == "lower" else v
    u = float(np.quantile(v, quantile))
    exc = v[v > u] - u
    if exc.size < 30:
        raise ValueError(f"Quá ít phần vượt ngưỡng ({exc.size} < 30)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xi, _, sigma = stats.genpareto.fit(exc, floc=0)
    se_xi = (1 + xi) / np.sqrt(exc.size) if xi > -0.5 else np.nan
    se_sigma = sigma * np.sqrt(2 * (1 + xi) / exc.size) if xi > -0.5 else np.nan
    return {"tail": tail, "threshold": u, "n_exceed": int(exc.size), "xi": float(xi), "xi_se": float(se_xi),
            "sigma": float(sigma), "sigma_se": float(se_sigma),
            "alpha": float(1 / xi) if xi > 0 else np.inf,
            "xi_significant": bool(xi - 2 * se_xi > 0) if np.isfinite(se_xi) else False}


def _gpd_row(name: str, values: np.ndarray, quantile: float, tail: str) -> dict[str, object]:
    try:
        return {"variable": name, **gpd_fit(values, quantile, tail)}
    except ValueError as err:
        return {"variable": name, "tail": tail, "note": str(err)}


def gpd_table(data: pd.DataFrame, quantile: float = 0.95, n_jobs: int | None = None) -> pd.DataFrame:
    r"""$\hat{\xi}$ $\pm$ SE cho mọi cột và cả hai đuôi (bảng tương tự Mục 5.2 của bài báo)."""
    tasks = [(str(col), np.asarray(data[col], dtype=float), quantile, tail) for col in data.columns
             for tail in ("upper", "lower")]
    return pd.DataFrame(pmap(_gpd_row, tasks, n_jobs))


def intervals_overlap(table: pd.DataFrame, width: float = 2.0) -> bool:
    r"""Các khoảng $\hat{\xi}$ $\pm$ $width\cdot SE$ có điểm chung (giao khác rỗng) — tiêu chí của bài báo."""
    lo = (table["xi"] - width * table["xi_se"]).max()
    hi = (table["xi"] + width * table["xi_se"]).min()
    return bool(lo <= hi)
