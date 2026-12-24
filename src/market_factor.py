"""Khử nhân tố thị trường chung trước khi tính Θ, vẫn giữ tính bất biến với biên độ.

    R_j = Y_j − b_j M,   chỉ dùng các phiên có |b_j M| ≤ ROOM · c_j

Ở các phiên đó min(|R_j|, (1 − ROOM)·c_j) tính từ giá quan sát được bằng đúng giá trị tính từ lợi
suất tiềm ẩn (Mệnh đề 15, notebook 09), nên dùng lại được ``exceedance_coefficients`` với biên độ
mới (1 − ROOM)·c_j. Việc chọn phiên chỉ phụ thuộc M và quá khứ, không phụ thuộc cú sốc riêng.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .exceedance import DEFAULT_LEVEL, DEFAULT_TAIL, exceedance_coefficients, fresh_days

ROOM = 0.4  # phần biên độ dành cho biến động chung


@dataclass(frozen=True)
class MarketAdjusted:
    residual: np.ndarray       # Y − bM, dạng (n, p); 0 ở phiên không có M
    usable: np.ndarray         # phiên được dùng của từng mã
    beta: np.ndarray           # b̂, dạng (p,)
    limit: np.ndarray | float  # biên độ còn lại cho phần riêng


def market_beta(y: np.ndarray, market: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """b̂_j = argmin Σ|Y_j − bM|: trung vị của Y_j/M với trọng số |M|.

    Trung vị không cần moment bậc hai và không đổi khi phần dư lớn bị biên độ cắt bớt,
    miễn là |bM| còn nằm trong biên độ (``remove_market`` lo điều kiện này).
    """
    valid = np.isfinite(market) & (market != 0)
    ratio = y[valid] / market[valid, None]
    weight = np.abs(market[valid, None]) * usable[valid]
    order = np.argsort(ratio, axis=0)
    cumulative = np.cumsum(np.take_along_axis(weight, order, axis=0), axis=0)
    middle = (cumulative < cumulative[-1] / 2).sum(axis=0)
    return np.take_along_axis(ratio, np.take_along_axis(order, middle[None], axis=0), axis=0)[0]


def beta_within_band(y: np.ndarray, market: np.ndarray, usable: np.ndarray, limits: np.ndarray, room: float = 0.95, steps: int = 4) -> np.ndarray:
    """b̂ chỉ từ các phiên có |bM| ≤ room·c.

    Khi |bM| < c, phép chặn không làm Y đổi phía so với bM, nên trung vị có trọng số không bị kéo về 0. Phiên
    được chọn theo M, không theo phần riêng của mã. b chưa biết nên lặp: b̂ ban đầu bị kéo về 0 giữ quá nhiều phiên.
    """
    beta = market_beta(y, market, usable)
    for _ in range(steps):
        beta = market_beta(y, market, usable & (np.abs(market[:, None] * beta) <= room * limits))
    return beta


def remove_market(
    y: np.ndarray, market: np.ndarray, limit: float | np.ndarray, *,
    fresh: np.ndarray | None = None, room: float = ROOM,
) -> MarketAdjusted:
    """Phần riêng của từng mã. ``market`` có thể chứa NaN: các phiên đó bị bỏ, không nội suy."""
    if not 0 < room < 1:
        raise ValueError(f"Cần 0 < room < 1, nhận {room}")
    if fresh is None:
        fresh = fresh_days(np.abs(y) >= np.asarray(limit) * (1 - 1e-9))
    known = np.isfinite(market)
    filled = np.where(known, market, 0.0)[:, None]
    # Phiên có |bM| gần hoặc vượt biên độ kéo b̂ về 0, nên ước lượng lại trên các phiên còn dư địa.
    beta = market_beta(y, market, fresh)
    for _ in range(2):
        beta = market_beta(y, market, fresh & (np.abs(filled * beta) <= room * np.asarray(limit)))
    common = filled * beta
    usable = fresh & known[:, None] & (np.abs(common) <= room * np.asarray(limit))
    return MarketAdjusted(np.where(known[:, None], y - common, 0.0), usable, beta, (1 - room) * np.asarray(limit))


def adjusted_theta(
    y: np.ndarray, market: np.ndarray, limit: float | np.ndarray, *, fresh: np.ndarray | None = None,
    room: float = ROOM, tail: float = DEFAULT_TAIL, level: float = DEFAULT_LEVEL,
) -> np.ndarray:
    """Θ̂ giữa các phần riêng, sau khi khử nhân tố chung."""
    part = remove_market(y, market, limit, fresh=fresh, room=room)
    return exceedance_coefficients(part.residual, part.limit, tail=tail, level=level, fresh=part.usable).theta


def bootstrap_adjusted_theta(
    y: np.ndarray, market: np.ndarray, limit: float | np.ndarray, indices: np.ndarray, *, workers: int = 4, **options,
) -> np.ndarray:
    """Θ̂ sau khử trên từng mẫu bootstrap; b̂ được ước lượng lại mỗi lần để tính cả sai số của nó."""
    fresh = fresh_days(np.abs(y) >= np.asarray(limit) * (1 - 1e-9))
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(
            lambda i: adjusted_theta(y[i], market[i], limit, fresh=fresh[i], **options), indices)))
