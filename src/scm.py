"""SCM tuyến tính đuôi nặng, cơ chế biên độ giá và hệ số tổng thể tương ứng."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special


@dataclass(frozen=True)
class HeavyTailedSCM:
    """X = B X + ε với ε_j = scale_j · t(alpha); ``weights[j, k]`` là ảnh hưởng X_k → X_j."""

    weights: np.ndarray
    scales: np.ndarray
    alpha: float = 3.0

    @property
    def path_matrix(self) -> np.ndarray:
        """H = (I − B)⁻¹; H[j, h] = tổng trọng số các đường đi h → j."""
        return np.linalg.inv(np.eye(len(self.scales)) - self.weights)

    @property
    def ancestors(self) -> np.ndarray:
        """``[i, j]`` đúng khi X_i là tổ tiên thực sự của X_j."""
        reach = np.abs(self.path_matrix.T) > 1e-12
        np.fill_diagonal(reach, False)
        return reach

    def sample(self, rng: np.random.Generator, n: int, repeats: int | None = None) -> np.ndarray:
        shape = (n, len(self.scales)) if repeats is None else (repeats, n, len(self.scales))
        return rng.standard_t(self.alpha, shape) * self.scales @ self.path_matrix.T

    def tail_matrix(self) -> np.ndarray:
        """Ψ tổng thể theo Bổ đề 2 của bài báo (nhiễu đối xứng nên trùng công thức Γ)."""
        mass = np.abs(self.path_matrix * self.scales) ** self.alpha
        shared = mass @ (mass > 0).T.astype(float)
        result = 0.5 + 0.5 * shared / mass.sum(axis=1, keepdims=True)
        np.fill_diagonal(result, np.nan)
        return result


def pair_scm(beta: float, sigma: float, alpha: float = 3.0, scale: float = 1.0) -> HeavyTailedSCM:
    """X₁ = ε₁, X₂ = βX₁ + σε₂ (nhân chung với ``scale``)."""
    return HeavyTailedSCM(np.array([[0.0, 0.0], [beta, 0.0]]), scale * np.array([1.0, sigma]), alpha)


def clip_returns(x: np.ndarray, limit: float) -> np.ndarray:
    """Biên độ tĩnh: phần vượt giới hạn bị mất."""
    return np.clip(x, -limit, limit)


def clip_with_carry(x: np.ndarray, limit: float) -> np.ndarray:
    """Biên độ có dồn cú sốc: phần chưa phản ánh được cộng sang phiên sau."""
    observed = np.empty_like(x)
    carry = np.zeros((*x.shape[:-2], x.shape[-1]))
    for t in range(x.shape[-2]):
        wanted = x[..., t, :] + carry
        observed[..., t, :] = np.clip(wanted, -limit, limit)
        carry = wanted - observed[..., t, :]
    return observed


def aggregate(x: np.ndarray, days: int) -> np.ndarray:
    """Cộng lợi suất log theo các khối ``days`` phiên không chồng nhau."""
    blocks = x.shape[-2] // days
    trimmed = x[..., : blocks * days, :]
    return trimmed.reshape(*x.shape[:-2], blocks, days, x.shape[-1]).sum(axis=-2)


@dataclass(frozen=True)
class PairCoefficients:
    forward: float   # hệ số nguyên nhân → kết quả
    backward: float  # hệ số kết quả → nguyên nhân
    hit_cause: float
    hit_effect: float

    @property
    def gap(self) -> float:
        return self.forward - self.backward


def _uniform_nodes(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Nút/trọng số Gauss–Legendre trên (0, 1), dồn về hai đầu bằng phép đổi biến."""
    node, weight = np.polynomial.legendre.leggauss(count)
    s, w = (node + 1) / 2, weight / 2
    u = s**3 * (10 - 15 * s + 6 * s**2)
    # Chặn khỏi 0 và 1 vì phân vị Student-t tại đó là vô hạn.
    return np.clip(u, 1e-15, 1 - 1e-15), w * 30 * s**2 * (1 - s) ** 2


def censored_pair_coefficients(
    beta: float, sigma: float, limit: float, alpha: float = 3.0, *,
    both_tails: bool = True, nodes: int = 300,
) -> PairCoefficients:
    """Giới hạn tổng thể của ước lượng ``group``/``random`` khi (X₁, X₂) bị chặn ở ±limit.

    Tính bằng cầu phương số (không mô phỏng) với F là hàm phân phối trung điểm. Vì khối
    điểm tại ±limit có xác suất dương, u → 1⁻ chính là điều kiện {X_j ≥ limit}.
    """
    u, w = _uniform_nodes(nodes)
    x1 = special.stdtrit(alpha, u)
    noise = sigma * x1

    def cdf1(x):
        return special.stdtr(alpha, x)

    def cdf2(x):
        return (special.stdtr(alpha, (np.asarray(x)[..., None] - beta * x1) / sigma) * w).sum(-1)

    hit1, hit2 = cdf1(-limit), cdf2(-limit)

    def level(value, cdf, hit):
        inner = np.where(value >= limit, 1 - hit / 2, np.where(value <= -limit, hit / 2, cdf))
        return np.abs(2 * inner - 1) if both_tails else inner

    # Điều kiện X₂ ≥ limit: tích phân một chiều theo X₁.
    p_given = special.stdtr(alpha, (beta * x1 - limit) / sigma)
    backward = (w * level(x1, u, hit1) * p_given).sum() / hit2
    # Điều kiện X₁ ≥ limit: X₁ lấy theo phân vị trong đuôi, X₂ = βX₁ + nhiễu.
    tail_x1 = -special.stdtrit(alpha, hit1 * u)
    x2 = beta * tail_x1[:, None] + noise
    grid = np.linspace(-limit, limit, 401)
    forward = w @ level(x2, np.interp(x2, grid, cdf2(grid)), hit2) @ w
    return PairCoefficients(float(forward), float(backward), float(hit1), float(hit2))


def carry_limit_coefficients(beta: float, sigma: float, alpha: float) -> tuple[float, float]:
    """Hệ số (xuôi, ngược) khi cú sốc bị dồn phiên và biên độ hiếm bị chạm (limit → ∞).

    Xuôi: 1 − D/2 với D = Σ_{m≥1} [(m+1)^−α − β^α m^−α]⁺ / ζ(α). Tổng chỉ gồm các m vượt
    β/(1−β) nên viết được bằng hàm zeta Hurwitz. Chứng minh ở notebook 04.
    """
    if not (alpha > 1 and 0 < beta <= 1 and sigma > 0):
        raise ValueError("Công thức chỉ đúng khi alpha > 1, 0 < beta <= 1, sigma > 0")
    lost = 0.0
    if beta < 1:
        first = int(np.floor(beta / (1 - beta))) + 1
        lost = (special.zeta(alpha, first + 1) - beta**alpha * special.zeta(alpha, first)) / special.zeta(alpha)
    own = sigma**alpha / (beta**alpha + sigma**alpha)
    return 1 - lost / 2, 1 - own / 2


def carry_reversal_sigma(beta: np.ndarray, alpha: float) -> np.ndarray:
    """Ngưỡng σ*(β): σ < σ* thì EASE hội tụ về thứ tự ngược dưới cơ chế dồn cú sốc."""
    lost = np.array([2 * (1 - carry_limit_coefficients(b, 1.0, alpha)[0]) for b in np.atleast_1d(beta)])
    return np.atleast_1d(beta) * (lost / (1 - lost)) ** (1 / alpha)
