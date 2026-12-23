"""Hệ số vượt ngưỡng nhân quả Θ và thuật toán tìm thứ tự nhân quả từ Θ.

    Θ_jk = P(|X_k| > m_k  |  |X_j| ≥ s_j, hai phiên trước của j và k không chạm biên)

Chỉ cần biết *có vượt ngưỡng hay không*, và mọi ngưỡng đều nằm trong biên độ, nên giá trị
tính từ dữ liệu bị chặn trùng khít giá trị tính từ lợi suất tiềm ẩn (Mệnh đề 7, notebook 06).

Mảng có dạng ``(..., n, p)``; các chiều đầu là lần lặp mô phỏng/bootstrap. Phần tử ``[j, k]``
ứng với "X_j vượt ngưỡng cao", đường chéo là NaN: cùng quy ước với ``causal_tail``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

DEFAULT_TAIL = 0.05   # tỷ lệ phiên được coi là "cú sốc" của mỗi biến
DEFAULT_LEVEL = 0.5   # biến còn lại "có phản ứng" khi vượt phân vị này


@dataclass(frozen=True)
class ExceedanceEstimate:
    theta: np.ndarray    # Θ̂, dạng (..., p, p)
    shocks: np.ndarray   # số phiên điều kiện của từng cặp, dạng (..., p, p)
    high: np.ndarray     # ngưỡng cú sốc s_j, dạng (..., p)
    moderate: np.ndarray  # ngưỡng phản ứng m_k, dạng (..., p)


def fresh_days(hits: np.ndarray) -> np.ndarray:
    """``[t, j]`` đúng khi phiên t−1 của biến j không chạm biên (không có cú sốc dồn sang)."""
    hits = np.asarray(hits, dtype=bool)
    fresh = np.ones_like(hits)
    fresh[..., 1:, :] = ~hits[..., :-1, :]
    return fresh


def _upper_quantiles(size: np.ndarray, fresh: np.ndarray, tails: tuple[float, ...]) -> list[np.ndarray]:
    """Với mỗi ``tail``: giá trị lớn thứ ⌈tail·N⌉ trong N phiên được giữ của từng biến."""
    ordered = np.sort(np.swapaxes(np.where(fresh, size, -np.inf), -1, -2), axis=-1)  # trục liền kề: nhanh hơn
    count = fresh.sum(axis=-2)
    if (count == 0).any():
        raise ValueError("Có biến không còn phiên nào sau khi lọc")
    ranks = (np.maximum(np.ceil(tail * count - 1e-9).astype(int), 1) for tail in tails)
    return [np.take_along_axis(ordered, (size.shape[-2] - r)[..., None], axis=-1)[..., 0] for r in ranks]


def exceedance_coefficients(
    y: np.ndarray, limit: float | np.ndarray | None = None, *, tail: float = DEFAULT_TAIL,
    level: float = DEFAULT_LEVEL, fresh: np.ndarray | None = None,
) -> ExceedanceEstimate:
    """Ước lượng Θ bằng cách đếm số phiên vượt ngưỡng.

    ``limit`` là biên độ (chung hoặc theo từng biến); ``None`` nghĩa là không có biên độ. Ngưỡng
    cú sốc là phân vị 1−``tail`` của |Y_j|, tự động dừng ở biên nếu biến chạm biên thường xuyên hơn.
    ``fresh`` mặc định suy từ ``limit``; truyền vào khi hàng không còn theo thứ tự thời gian (bootstrap).
    """
    size = np.abs(np.asarray(y, dtype=float))
    if not 0 < tail < 1 - level < 1:
        raise ValueError(f"Cần 0 < tail < 1 − level < 1, nhận tail={tail}, level={level}")
    if np.isnan(size).any():
        raise ValueError("Dữ liệu chứa NaN")
    bound = np.inf if limit is None else np.asarray(limit, dtype=float) * (1 - 1e-9)
    size = np.minimum(size, bound)  # sai số dấu phẩy động không được tách khối điểm tại biên
    if fresh is None:
        fresh = fresh_days(size >= bound)

    high, moderate = _upper_quantiles(size, fresh, (tail, 1 - level))
    if (moderate >= bound).any():
        raise ValueError("Ngưỡng phản ứng chạm biên: cần giảm level")

    # 1{t giữ cho cặp jk} = fresh_j · fresh_k nên cả tử lẫn mẫu đều là một phép nhân ma trận.
    shock = np.swapaxes((fresh & (size >= high[..., None, :])).astype(np.float32), -1, -2)
    shocks = shock @ fresh.astype(np.float32)
    together = shock @ (fresh & (size > moderate[..., None, :])).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = together.astype(float) / shocks
    diagonal = np.arange(size.shape[-1])
    theta[..., diagonal, diagonal] = np.nan
    return ExceedanceEstimate(theta, shocks, high, moderate)


def shared_shock_fraction(theta: np.ndarray, level: float = DEFAULT_LEVEL) -> np.ndarray:
    """ω = 1 − (1 − Θ)/level: phần cú sốc của j đến từ nguồn chung với k (Hệ quả 9)."""
    return 1 - (1 - theta) / level


def contrast_order(theta: np.ndarray) -> np.ndarray:
    """Thứ tự nhân quả bằng EASE có đối chứng hai chiều.

    Như EASE, mỗi bước chọn biến có bằng chứng "bị gây ra" nhỏ nhất, nhưng Θ_jk chỉ được tính là
    bằng chứng j → k khi lớn hơn Θ_kj. Biến có chỉ số nhỏ hơn được chọn trước khi hòa điểm.
    """
    theta = np.asarray(theta, dtype=float)
    p = theta.shape[-1]
    if theta.shape[-2] != p:
        raise ValueError("Cần ma trận vuông")
    evidence = np.where(theta > np.swapaxes(theta, -1, -2), theta, 0.0)
    order = np.empty((*theta.shape[:-2], p), dtype=np.int64)
    removed = np.zeros((*theta.shape[:-2], p), dtype=bool)
    for step in range(p):
        chosen = np.where(removed, np.inf, evidence.max(axis=-2)).argmin(axis=-1)
        order[..., step] = chosen
        np.put_along_axis(removed, chosen[..., None], True, axis=-1)
        np.put_along_axis(evidence, chosen[..., None, None], 0.0, axis=-2)
    return order


def bootstrap_theta(
    y: np.ndarray, limit: float, indices: np.ndarray, *, tail: float = DEFAULT_TAIL,
    level: float = DEFAULT_LEVEL, batch: int = 25, workers: int = 4,
) -> np.ndarray:
    """Θ̂ trên từng mẫu bootstrap. Phiên bị lọc được xác định trên chuỗi gốc rồi lấy mẫu lại cùng hàng."""
    fresh = fresh_days(np.abs(y) >= limit * (1 - 1e-9))
    parts = np.array_split(indices, max(1, len(indices) // batch))
    with ThreadPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(
            lambda i: exceedance_coefficients(y[i], limit, tail=tail, level=level, fresh=fresh[i]).theta, parts)))
