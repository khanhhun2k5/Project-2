"""Hệ số đuôi nhân quả Γ, Ψ và thuật toán EASE (Gnecco và cộng sự, 2021).

Mọi hàm nhận mảng ``(..., n, p)``: các chiều đầu là các lần lặp mô phỏng/bootstrap, được
tính cùng lúc bằng phép nhân ma trận thay cho vòng lặp trên từng cặp biến.
Quy ước: phần tử ``[j, k]`` là hệ số của X_k khi X_j cực trị; đường chéo là NaN.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

Ties = Literal["literal", "first", "random", "group"]


def _ordinal_ranks(x: np.ndarray) -> np.ndarray:
    """Hạng 1..n theo trục n; giá trị trùng xếp theo thứ tự hàng."""
    order = np.argsort(x, axis=-2, kind="stable")
    ranks = np.empty(x.shape, dtype=np.int64)
    positions = np.arange(1, x.shape[-2] + 1)[:, None]
    np.put_along_axis(ranks, order, np.broadcast_to(positions, x.shape), axis=-2)
    return ranks


def _tie_bounds(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hạng nhỏ nhất và lớn nhất trong nhóm giá trị trùng của mỗi phần tử."""
    n = x.shape[-2]
    order = np.argsort(x, axis=-2, kind="stable")
    ordered = np.take_along_axis(x, order, axis=-2)
    changed = ordered[..., 1:, :] != ordered[..., :-1, :]
    edge = np.ones((*x.shape[:-2], 1, x.shape[-1]), dtype=bool)
    positions = np.arange(1, n + 1)[:, None]
    low = np.maximum.accumulate(np.where(np.concatenate([edge, changed], -2), positions, 0), axis=-2)
    high = np.where(np.concatenate([changed, edge], -2), positions, n + 1)
    high = np.flip(np.minimum.accumulate(np.flip(high, -2), axis=-2), -2)
    lowest, highest = np.empty_like(low), np.empty_like(high)
    np.put_along_axis(lowest, order, low, axis=-2)
    np.put_along_axis(highest, order, high, axis=-2)
    return lowest, highest


def rank_codes(x: np.ndarray) -> np.ndarray:
    """Thay mỗi giá trị của mảng ``(n, p)`` bằng thứ hạng nguyên của nó; giữ nguyên thứ tự và giá trị trùng.

    Ψ̂ chỉ phụ thuộc hạng nên không đổi. Dùng trước khi bootstrap: numpy sắp xếp số nguyên 16 bit
    bằng thuật toán cơ số.
    """
    if len(x) > np.iinfo(np.uint16).max:
        raise ValueError("Quá nhiều hàng cho mã 16 bit")
    if np.isnan(x).any():
        raise ValueError("Dữ liệu chứa NaN")
    return np.column_stack([np.unique(column, return_inverse=True)[1] for column in x.T]).astype(np.uint16)


def tail_coefficients(
    x: np.ndarray, k: int, *, both_tails: bool = True, ties: Ties = "literal",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Ước lượng ma trận Ψ (``both_tails``) hoặc Γ từ k thống kê thứ tự cực trị.

    Với Ψ, mỗi đuôi dùng ``k // 2`` quan sát. ``ties`` quyết định cách xử lý giá trị trùng:

    * ``literal`` – đúng công thức (8): F̂ liên tục phải, vượt ngưỡng *thực sự*, chia cho k.
    * ``first``   – giá trị trùng xếp theo thứ tự hàng, như gói R ``causalXtreme`` của tác giả.
    * ``random``  – phá hòa ngẫu nhiên rồi lấy đúng k hạng cao nhất.
    * ``group``   – lấy trọn nhóm hòa tại ngưỡng, chia cho số thực lấy, F̂ là hạng giữa.

    Bốn cách cho cùng kết quả (sai khác O(1/n)) khi dữ liệu không có giá trị trùng.
    """
    x = np.asarray(x)
    if x.dtype != np.uint16:  # mã hạng nguyên (``rank_codes``) cho cùng kết quả nhưng sắp xếp nhanh hơn nhiều
        x = x.astype(float)
    n = x.shape[-2]
    per_tail = k // 2 if both_tails else k
    if not 1 <= per_tail < n / (2 if both_tails else 1):
        raise ValueError(f"k={k} không hợp lệ với n={n}")
    if np.isnan(x).any():
        raise ValueError("Dữ liệu chứa NaN")

    if ties == "first":
        ranks = _ordinal_ranks(x)
        level = ranks / n
        upper, lower = ranks > n - per_tail, ranks <= per_tail
    elif ties == "random":
        rng = rng or np.random.default_rng(0)
        shuffle = np.argsort(rng.random(x.shape), axis=-2)
        shuffled = _ordinal_ranks(np.take_along_axis(x, shuffle, axis=-2))
        ranks = np.empty_like(shuffled)
        np.put_along_axis(ranks, shuffle, shuffled, axis=-2)
        level = ranks / n
        upper, lower = ranks > n - per_tail, ranks <= per_tail
    elif ties in ("literal", "group"):
        lowest, highest = _tie_bounds(x)
        if ties == "literal":
            level = highest / n
            # X > X_(n-k)  <=>  toàn bộ nhóm hòa của X nằm trên hạng n-k.
            upper, lower = lowest > n - per_tail, highest <= per_tail
        else:
            level = (lowest + highest - 1) / (2 * n)
            upper, lower = highest > n - per_tail, lowest <= per_tail
    else:
        raise ValueError(f"ties không hợp lệ: {ties}")

    def conditional_mean(event: np.ndarray, value: np.ndarray) -> np.ndarray:
        total = np.swapaxes(event.astype(float), -1, -2) @ value
        size = event.sum(axis=-2)[..., None] if ties == "group" else per_tail
        return total / size

    if both_tails:
        folded = np.abs(2 * level - 1)
        result = 0.5 * (conditional_mean(upper, folded) + conditional_mean(lower, folded))
    else:
        result = conditional_mean(upper, level)
    diagonal = np.arange(x.shape[-1])
    result[..., diagonal, diagonal] = np.nan
    return result


def ease_order(coefficients: np.ndarray) -> np.ndarray:
    """Thuật toán EASE. Trả về chỉ số biến theo thứ tự nhân quả, từ nguồn đến cuối.

    Khi điểm số bằng nhau, biến có chỉ số nhỏ hơn được chọn trước.
    """
    gamma = np.array(coefficients, dtype=float)
    p = gamma.shape[-1]
    if gamma.shape[-2] != p:
        raise ValueError("Cần ma trận vuông")
    gamma[..., np.arange(p), np.arange(p)] = -np.inf
    order = np.empty((*gamma.shape[:-2], p), dtype=np.int64)
    removed = np.zeros((*gamma.shape[:-2], p), dtype=bool)
    for step in range(p):
        score = np.where(removed, np.inf, gamma.max(axis=-2))
        if step == p - 1:  # biến cuối có điểm -inf nên argmin vẫn đúng
            score = np.where(removed, np.inf, 0.0)
        chosen = score.argmin(axis=-1)
        order[..., step] = chosen
        np.put_along_axis(removed, chosen[..., None], True, axis=-1)
        np.put_along_axis(gamma, chosen[..., None, None], -np.inf, axis=-2)
    return order


def order_positions(order: np.ndarray) -> np.ndarray:
    """Vị trí π(i) của từng biến trong thứ tự."""
    return np.argsort(order, axis=-1)


def ancestral_errors(order: np.ndarray, ancestors: np.ndarray) -> np.ndarray:
    """Tỷ lệ cặp (tổ tiên, hậu duệ) bị xếp ngược; 0 nghĩa là thứ tự nhân quả đúng."""
    cause, effect = np.nonzero(ancestors)
    if cause.size == 0:
        raise ValueError("Đồ thị không có quan hệ tổ tiên nào")
    position = order_positions(order)
    return (position[..., cause] > position[..., effect]).mean(axis=-1)


def default_k(n: int, exponent: float = 0.4) -> int:
    """Số quan sát cực trị k = ⌊n^ν⌋ mà bài báo dùng (ν = 0,4)."""
    return int(n**exponent)
