"""Thí nghiệm mô phỏng: EASE phục hồi thứ tự nhân quả ra sao dưới từng cơ chế biên độ."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .causal_tail import ancestral_errors, default_k, ease_order, tail_coefficients
from .diagnostics import after_limit_filter
from .scm import HeavyTailedSCM, clip_returns, clip_with_carry, pair_scm

RAW = "Không biên độ"
LITERAL = "Chặn tĩnh, công thức (8)"
STATIC = "Chặn tĩnh, gộp nhóm hòa"
CARRY = "Dồn cú sốc, gộp nhóm hòa"
CARRY_FIRST = "Dồn cú sốc, như gói R"
FILTERED = "Dồn cú sốc, đã lọc phiên sau trần/sàn"


def _coefficients(x: np.ndarray, limit: float, k: int) -> dict[str, np.ndarray]:
    static, carry = clip_returns(x, limit), clip_with_carry(x, limit)
    return {
        RAW: tail_coefficients(x, k),
        LITERAL: tail_coefficients(static, k),
        STATIC: tail_coefficients(static, k, ties="group"),
        CARRY: tail_coefficients(carry, k, ties="group"),
        CARRY_FIRST: tail_coefficients(carry, k, ties="first"),
        FILTERED: np.stack([
            tail_coefficients(sample[after_limit_filter(np.abs(sample) >= limit)], k, ties="group")
            for sample in carry
        ]),
    }


def _run_size(model: HeavyTailedSCM, limit: float, n: int, repeats: int, seed: int) -> list[dict]:
    rng = np.random.default_rng([seed, n])
    x = model.sample(rng, n, repeats)
    p = x.shape[-1]
    # Hoán vị cột ngẫu nhiên: nếu không, luật phá hòa "chọn cột đầu" của EASE sẽ được
    # điểm miễn phí vì cột đã xếp sẵn theo thứ tự nhân quả.
    columns = np.argsort(rng.random((repeats, p)), axis=1)
    x = np.take_along_axis(x, columns[:, None, :], axis=2)
    rows = []
    for scheme, estimate in _coefficients(x, limit, default_k(n)).items():
        order = np.take_along_axis(columns, ease_order(estimate), axis=1)
        errors = ancestral_errors(order, model.ancestors)
        back = np.argsort(columns, axis=1)
        original = estimate[np.arange(repeats)[:, None, None], back[:, :, None], back[:, None, :]]
        rows += [
            {"cơ chế": scheme, "n": n, "lần": r, "đúng": errors[r] == 0, "lỗi": errors[r],
             "xuôi": original[r, 0, 1], "ngược": original[r, 1, 0]}
            for r in range(repeats)
        ]
    return rows


def order_recovery(
    model: HeavyTailedSCM, limit: float, sizes: dict[int, int], seed: int = 2021, workers: int = 4,
) -> pd.DataFrame:
    """Chạy EASE dưới sáu cơ chế trên cùng các mẫu tiềm ẩn. ``sizes`` = {n: số lần lặp}.

    Cột ``xuôi``/``ngược`` là Ψ̂ giữa hai biến đầu tiên của ``model``.
    """
    with ThreadPoolExecutor(workers) as pool:
        parts = pool.map(lambda item: _run_size(model, limit, *item, seed), sizes.items())
        return pd.DataFrame([row for part in parts for row in part])


def success_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Tỷ lệ phục hồi đúng thứ tự theo cơ chế và cỡ mẫu."""
    order = list(dict.fromkeys(runs["cơ chế"]))
    return runs.pivot_table(index="cơ chế", columns="n", values="đúng", aggfunc="mean").loc[order]


def pooled_coefficients(observed: np.ndarray, limit: float) -> tuple[float, float]:
    """(Ψ xuôi, Ψ ngược) khi điều kiện là {biến chạm ±limit}, gộp mọi lần lặp của một cặp."""
    size = np.abs(observed.reshape(-1, 2))
    ranked = np.sort(size, axis=0)
    level = np.stack([
        (np.searchsorted(ranked[:, j], size[:, j], "left") + np.searchsorted(ranked[:, j], size[:, j], "right"))
        / (2 * len(size)) for j in range(2)
    ], axis=1)
    hit = size >= limit
    return float(level[hit[:, 0], 1].mean()), float(level[hit[:, 1], 0].mean())


def bootstrap_tail(x: np.ndarray, k: int, indices: np.ndarray, batch: int = 25) -> np.ndarray:
    """Ψ̂ (``ties='group'``) trên từng mẫu bootstrap; chia lô để giới hạn bộ nhớ."""
    parts = np.array_split(indices, max(1, len(indices) // batch))
    with ThreadPoolExecutor(4) as pool:
        return np.concatenate(list(pool.map(lambda i: tail_coefficients(x[i], k, ties="group"), parts)))


def carry_gap_map(
    betas: np.ndarray, sigmas: np.ndarray, alpha: float, limit: float, *,
    n: int = 1000, repeats: int = 400, seed: int = 7,
) -> np.ndarray:
    """Ψ xuôi − Ψ ngược dưới cơ chế dồn cú sốc, dạng ``(len(sigmas), len(betas))``."""
    noise = np.random.default_rng(seed).standard_t(alpha, (repeats, n, 2))

    def cell(point):
        beta, sigma = point
        x = noise @ (pair_scm(beta, sigma, alpha).path_matrix * [1.0, sigma]).T
        forward, backward = pooled_coefficients(clip_with_carry(x, limit), limit)
        return forward - backward

    with ThreadPoolExecutor(4) as pool:
        gaps = list(pool.map(cell, [(b, s) for s in sigmas for b in betas]))
    return np.reshape(gaps, (len(sigmas), len(betas)))


def market_loading(returns: np.ndarray) -> np.ndarray:
    """Tương quan của mỗi mã với trung bình (đã chuẩn hóa) của các mã còn lại."""
    z = (returns - returns.mean(axis=0)) / returns.std(axis=0)
    others = (z.sum(axis=1, keepdims=True) - z) / (z.shape[1] - 1)
    return (z * (others - others.mean(axis=0))).mean(axis=0) / others.std(axis=0)


def factor_placebo(
    loading: np.ndarray, hit_rate: np.ndarray, n: int, repeats: int, alpha: float, seed: int = 11,
) -> np.ndarray:
    """Thị trường giả X_j = b_j M + √(1−b_j²) ε_j: chỉ có một nhân tố ẩn, KHÔNG có cạnh nào
    giữa các cổ phiếu. Mỗi mã bị chặn sao cho tần suất chạm trần/sàn khớp ``hit_rate``."""
    rng = np.random.default_rng(seed)
    market = rng.standard_t(alpha, (repeats, n, 1))
    own = rng.standard_t(alpha, (repeats, n, len(loading)))
    x = loading * market + np.sqrt(1 - loading**2) * own
    size = np.abs(x).reshape(-1, len(loading))
    limits = np.array([np.quantile(size[:, j], 1 - rate) for j, rate in enumerate(hit_rate)])
    return np.clip(x, -limits, limits)
