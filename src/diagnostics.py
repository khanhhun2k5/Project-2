"""Nhận diện trần/sàn trên dữ liệu thật và kiểm tra các giả định của EASE."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .causal_tail import tail_coefficients

LIMIT = 0.07
TICK_REFORM = pd.Timestamp("2016-09-12")  # HOSE giảm bước giá, nên giá trần sát +7% hơn


@dataclass(frozen=True)
class LimitedReturns:
    """Lợi suất đơn hằng ngày; phiên trần/sàn được đưa về đúng ±7%."""

    raw: pd.DataFrame
    ceiling: pd.DataFrame
    floor: pd.DataFrame

    @property
    def hits(self) -> pd.DataFrame:
        return self.ceiling | self.floor

    @property
    def censored(self) -> pd.DataFrame:
        return self.raw.clip(-LIMIT, LIMIT).mask(self.ceiling, LIMIT).mask(self.floor, -LIMIT)


def detect_limits(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame) -> LimitedReturns:
    """Phiên trần: đóng cửa ở giá cao nhất ngày và lợi suất sát +7% (sàn: tương tự).

    Giá trần được làm tròn xuống theo bước giá nên lợi suất trần nằm hơi dưới 7%; dung sai
    là 1 điểm % trước 12/09/2016 và 0,5 điểm % sau đó.
    """
    returns = close.pct_change(fill_method=None)
    slack = pd.Series(np.where(returns.index < TICK_REFORM, 0.010, 0.005), index=returns.index)
    ceiling = returns.ge(LIMIT - slack, axis=0) & close.eq(high)
    floor = returns.le(slack - LIMIT, axis=0) & close.eq(low)
    return LimitedReturns(returns.iloc[1:], ceiling.iloc[1:], floor.iloc[1:])


def tail_index(sample: np.ndarray, fraction: float, limit: float | None = None) -> float:
    """Ước lượng Hill của α trên |x|; nếu có ``limit`` thì dùng hợp lý kiểm duyệt phải."""
    size = np.sort(np.abs(np.asarray(sample)))[::-1]
    k = int(fraction * size.size)
    excess = np.log(size[:k] / size[k])
    exact = k if limit is None else np.count_nonzero(size[:k] < limit * (1 - 1e-9))
    return exact / excess.sum()


def ljung_box(x: np.ndarray, lags: int = 10) -> float:
    """p-value của kiểm định Ljung–Box: H0 là không tự tương quan."""
    z = np.asarray(x, dtype=float) - np.mean(x)
    n = z.size
    rho = np.array([z[lag:] @ z[:-lag] for lag in range(1, lags + 1)]) / (z @ z)
    return float(stats.chi2.sf(n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, lags + 1))), lags))


def limit_persistence(data: LimitedReturns) -> pd.DataFrame:
    """Xác suất lặp lại trần/sàn và lợi suất trung bình của phiên kế tiếp."""
    rows = {}
    for name, event in {"Sau phiên trần": data.ceiling, "Sau phiên sàn": data.floor}.items():
        previous = event.shift(1, fill_value=False)
        rows[name] = {
            "Số phiên": int(previous.to_numpy().sum()),
            "P(lặp lại cùng phía)": event.to_numpy()[previous.to_numpy()].mean(),
            "P(cùng phía) nói chung": event.to_numpy().mean(),
            "Lợi suất TB phiên kế tiếp (%)": 100 * data.raw.to_numpy()[previous.to_numpy()].mean(),
        }
    return pd.DataFrame(rows).T


def after_limit_filter(hits: np.ndarray) -> np.ndarray:
    """Hàng được giữ: những phiên mà phiên liền trước không biến nào chạm trần/sàn."""
    keep = np.ones(hits.shape[0], dtype=bool)
    keep[1:] = ~hits[:-1].any(axis=1)
    return keep


def filtered_tail_coefficients(x: np.ndarray, hits: np.ndarray, k: int) -> np.ndarray:
    """Ψ̂ (``ties='group'``) tính riêng cho từng cặp sau khi lọc phiên kế tiếp trần/sàn."""
    p = x.shape[1]
    result = np.full((p, p), np.nan)
    for i in range(p):
        for j in range(i + 1, p):
            pair = [i, j]
            block = tail_coefficients(x[after_limit_filter(hits[:, pair])][:, pair], k, ties="group")
            result[i, j], result[j, i] = block[0, 1], block[1, 0]
    return result


def block_bootstrap(n: int, repeats: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Chỉ số bootstrap khối vòng tròn, dạng ``(repeats, n)``; giữ phụ thuộc thời gian."""
    starts = rng.integers(0, n, (repeats, -(-n // block)))
    return ((starts[..., None] + np.arange(block)) % n).reshape(repeats, -1)[:, :n]
