"""Hệ số đuôi cục bộ Λ (notebook 11): nới lỏng giả định của Θ.

    Λ_jk = E[ g(U_k,t) | |X_j,t| ≥ s_j,t, phiên trước của j và k không chạm biên ],   g(u) = min(u, q̄)/q̄

U_k,t là hạng của |X_k,t| so với ``window`` phiên *trước đó* của chính k; s_j,t là phân vị 1−τ của |X_j| trên cùng
kiểu cửa sổ, dừng ở biên. Mọi ngưỡng chỉ dùng quá khứ, nên tính vững dựa vào martingale và không cần chuỗi dừng.
Hạng bị cắt tại q̄ < 1, nên khối điểm ở biên không ảnh hưởng đến g.

Quy ước mảng như ``exceedance``: phần tử ``[j, k]`` ứng với "X_j bị sốc", đường chéo là NaN.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_WINDOW = 250  # số phiên quá khứ (khoảng một năm giao dịch)
DEFAULT_TAIL = 0.05   # tỷ lệ phiên được coi là cú sốc
DEFAULT_CAP = 0.8     # q̄: hạng cao hơn mức này được coi là phản ứng trọn vẹn


@dataclass(frozen=True)
class LocalScores:
    """Điểm của từng phiên, dạng ``(n, p)``. Lấy mẫu lại theo hàng không làm đổi điểm vì ngưỡng đã cố định trước phiên."""

    usable: np.ndarray    # phiên trước không chạm biên, đủ cửa sổ, và phân vị q̄ nằm trong biên độ
    shock: np.ndarray     # |X| ≥ s_t trên các phiên dùng được
    response: np.ndarray  # g(U) trong [0, 1]; 0 ở phiên không dùng được
    high: np.ndarray      # s_t (NaN khi chưa đủ cửa sổ)
    ceiling: np.ndarray   # phân vị q̄ của cửa sổ (NaN khi chưa đủ cửa sổ)


def local_scores(
    y: np.ndarray, limits: float | np.ndarray | None = None, *, fresh: np.ndarray, window: int = DEFAULT_WINDOW,
    tail: float = DEFAULT_TAIL, cap: float = DEFAULT_CAP,
) -> LocalScores:
    """Điểm cú sốc và điểm phản ứng của từng phiên, so với ``window`` phiên không bị dồn gần nhất trước đó."""
    size = np.abs(np.asarray(y, dtype=float))
    if size.ndim != 2:
        raise ValueError("Cần mảng (n, p)")
    if np.isnan(size).any():
        raise ValueError("Dữ liệu chứa NaN")
    if not 0 < tail < 1 - cap < 1:
        raise ValueError(f"Cần 0 < tail < 1 − cap < 1, nhận tail={tail}, cap={cap}")
    n, p = size.shape
    bound = np.full(p, np.inf) if limits is None else np.broadcast_to(np.asarray(limits, dtype=float), p) * (1 - 1e-9)
    size = np.minimum(size, bound)  # sai số dấu phẩy động không được tách khối điểm tại biên
    fresh = np.asarray(fresh, dtype=bool)
    usable, shock = np.zeros((n, p), bool), np.zeros((n, p), bool)
    response, high, ceiling = np.zeros((n, p)), np.full((n, p), np.nan), np.full((n, p), np.nan)
    top, middle = window - max(1, int(np.ceil(tail * window - 1e-9))), int(np.ceil(cap * window - 1e-9)) - 1
    for j in range(p):
        kept = np.flatnonzero(fresh[:, j])
        if len(kept) <= window:
            raise ValueError(f"Biến {j} chỉ có {len(kept)} phiên dùng được, cần nhiều hơn window={window}")
        values = size[kept, j]
        past = np.lib.stride_tricks.sliding_window_view(values, window)[:-1]  # hàng i: các phiên trước kept[window + i]
        now, days = values[window:], kept[window:]
        ordered = np.partition(past, (middle, top), axis=1)
        high[days, j], ceiling[days, j] = ordered[:, top], ordered[:, middle]
        rank = (past < now[:, None]).mean(axis=1)
        inside = ordered[:, middle] < bound[j]
        usable[days, j] = inside
        shock[days, j] = inside & (now >= ordered[:, top])
        response[days, j] = np.where(inside, np.minimum(rank / cap, 1.0), 0.0)
    return LocalScores(usable, shock, response, high, ceiling)


def _pair_sums(scores: LocalScores, rows: np.ndarray | slice) -> tuple[np.ndarray, np.ndarray]:
    """(tổng điểm phản ứng, số cú sốc) của từng cặp; phiên được giữ cho cặp jk khi dùng được với cả j lẫn k."""
    shock = np.swapaxes(scores.shock[rows].astype(np.float32), -1, -2)
    return (shock @ scores.response[rows].astype(np.float32)).astype(float), (shock @ scores.usable[rows].astype(np.float32)).astype(float)


def local_coefficients(scores: LocalScores, rows: np.ndarray | None = None) -> np.ndarray:
    """Λ̂ dạng ``(..., p, p)``; ``rows`` dạng ``(..., n)`` chọn hoặc lấy mẫu lại các phiên."""
    total, count = _pair_sums(scores, slice(None) if rows is None else rows)
    diagonal = np.arange(count.shape[-1])
    count[..., diagonal, diagonal] = 1
    if (count == 0).any():  # NaN sẽ bị thuật toán hiểu nhầm thành "không có bằng chứng"
        raise ValueError("Có cặp không còn cú sốc nào: biên độ quá hẹp hoặc mẫu quá ngắn")
    result = total / count
    result[..., diagonal, diagonal] = np.nan
    return result


def shock_counts(scores: LocalScores) -> np.ndarray:
    """Số cú sốc của X_j dùng được cho từng cặp ``[j, k]``."""
    return _pair_sums(scores, slice(None))[1]


def local_limit(shared: np.ndarray, cap: float = DEFAULT_CAP) -> np.ndarray:
    """Giới hạn của Λ khi ngưỡng tăng và tham số không đổi: 1 − (q̄/2)(1 − ω) (Hệ quả 18)."""
    return 1 - cap / 2 * (1 - shared)
