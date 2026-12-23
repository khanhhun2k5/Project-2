"""DirectLiNGAM (Shimizu và cộng sự, 2011) và VAR-LiNGAM (Hyvärinen và cộng sự, 2010), viết theo lô để chạy bootstrap.

Độ độc lập giữa biến và phần dư đo bằng tỷ số hợp lý với entropy xấp xỉ của Hyvärinen và Smith (2013), như
mặc định của gói Python ``lingam``; bài gốc dùng thông tin tương hỗ nhân. Chỉ trả về thứ tự nhân quả.
"""
from __future__ import annotations

import numpy as np

_K1, _K2, _GAMMA = 79.047, 7.4129, 0.37457


def _entropy(u: np.ndarray) -> np.ndarray:
    """Entropy xấp xỉ của các biến đã chuẩn hóa, lấy theo trục cuối."""
    size = np.abs(u)
    log_cosh = size + np.log1p(np.exp(-2 * size)) - np.log(2)
    return ((1 + np.log(2 * np.pi)) / 2 - _K1 * (log_cosh.mean(axis=-1) - _GAMMA) ** 2
            - _K2 * (u * np.exp(-(u**2) / 2)).mean(axis=-1) ** 2)


def _standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True)


def direct_lingam_order(x: np.ndarray) -> np.ndarray:
    """Thứ tự nhân quả, dạng ``(..., p)``, của dữ liệu ``(..., n, p)``."""
    x = np.asarray(x, dtype=float)
    batch, (n, p) = x.shape[:-2], x.shape[-2:]
    work = _standardize(np.swapaxes(x.reshape(-1, n, p), -1, -2))  # (lô, p, n)
    lots = np.arange(len(work))
    left = np.ones((len(work), p), bool)
    order = np.empty((len(work), p), dtype=np.int64)
    for step in range(p):
        correlation = np.clip(work @ np.swapaxes(work, -1, -2) / n, -1 + 1e-12, 1 - 1e-12)
        single = _entropy(work)
        penalty = np.zeros((len(work), p))
        for i in range(p):
            for j in range(i + 1, p):
                rho = correlation[:, i, j, None]
                scale = np.sqrt(1 - rho**2)
                # Dương: i giống nguyên nhân của j hơn chiều ngược lại.
                ratio = (single[:, j] + _entropy((work[:, i] - rho * work[:, j]) / scale)
                         - single[:, i] - _entropy((work[:, j] - rho * work[:, i]) / scale))
                both = left[:, i] & left[:, j]
                penalty[:, i] += np.where(both, np.minimum(0, ratio) ** 2, 0)
                penalty[:, j] += np.where(both, np.minimum(0, -ratio) ** 2, 0)
        chosen = np.where(left, penalty, np.inf).argmin(axis=1)
        order[:, step] = chosen
        left[lots, chosen] = False
        if step < p - 1:
            root = work[lots, chosen]
            slope = correlation[lots, chosen][:, :, None]
            work = np.where(left[:, :, None], _standardize(work - slope * root[:, None, :] * left[:, :, None]), work)
    return order.reshape(*batch, p)


def var_residuals(x: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """Phần dư VAR(1) theo bình phương tối thiểu; ``rows`` (dạng ``(..., m)``, giá trị từ 1) chọn các cặp phiên (t−1, t)."""
    x = np.asarray(x, dtype=float)
    rows = np.arange(1, len(x)) if rows is None else np.asarray(rows)
    now, before = x[rows], x[rows - 1]
    now, before = now - now.mean(axis=-2, keepdims=True), before - before.mean(axis=-2, keepdims=True)
    lagged = np.swapaxes(before, -1, -2)
    return now - before @ np.linalg.solve(lagged @ before, lagged @ now)


def var_lingam_order(x: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """Thứ tự của quan hệ cùng phiên sau khi đã trừ phần dự báo được từ phiên trước."""
    return direct_lingam_order(var_residuals(x, rows))
