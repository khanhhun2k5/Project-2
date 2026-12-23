"""So sánh các cách tìm thứ tự nhân quả trên đồ thị ngẫu nhiên, dưới nhiều cơ chế thị trường.

Kết quả được tách theo hai yếu tố, *hệ số* (Ψ hay Θ) và *thuật toán* (EASE hay EASE có đối
chứng), để biết phần cải thiện đến từ đâu.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .causal_tail import ancestral_errors, default_k, ease_order, tail_coefficients
from .diagnostics import filtered_tail_coefficients
from .exceedance import contrast_order, exceedance_coefficients
from .scm import HeavyTailedSCM, limited_market

ORIGINAL = "Ψ gốc (gói R) + EASE"
FILTERED_EASE = "Ψ đã lọc + EASE"
FILTERED_CONTRAST = "Ψ đã lọc + đối chứng"
THETA_EASE = "Θ + EASE"
PROPOSED = "Θ + đối chứng (đề xuất)"


@dataclass(frozen=True)
class Scenario:
    """Một cơ chế thị trường. Mặc định: biên độ có dồn cú sốc, mọi giả thiết khác lý tưởng."""

    variables: int = 8
    edge_probability: float = 0.3
    alpha: tuple[float, float] = (2.5, 2.5)     # chỉ số đuôi của từng nhiễu, rút đều trong khoảng
    limited: bool = True
    carry: bool = True
    hit_rate: tuple[float, float] = (0.005, 0.07)  # khoảng quan sát được trên HOSE
    volatility: float = 0.0                     # độ lệch chuẩn của log biến động chung
    persistence: float = 0.95
    momentum: float = 0.0
    hidden: int = 0                             # số nguyên nhân chung bị ẩn
    gaussian: bool = False


SCENARIOS = {
    "Không biên độ": Scenario(limited=False),
    "Biên độ, mất phần vượt": Scenario(carry=False),
    "Biên độ, dồn cú sốc": Scenario(),
    "+ biến động co cụm": Scenario(volatility=0.5),
    "+ quán tính lợi suất": Scenario(volatility=0.5, momentum=0.1),
    "+ hai nguyên nhân ẩn": Scenario(volatility=0.5, momentum=0.1, hidden=2),
    "Đuôi khác nhau, α từ 2 đến 3": Scenario(alpha=(2.0, 3.0)),
    "Đuôi nhẹ hơn, α = 4": Scenario(alpha=(4.0, 4.0)),
    "Nhiễu Gauss (sai giả thiết)": Scenario(gaussian=True),
}


def random_model(rng: np.random.Generator, scenario: Scenario) -> tuple[HeavyTailedSCM, np.ndarray]:
    """SCM ngẫu nhiên có ít nhất một cạnh giữa các biến quan sát được, và chỉ số các biến đó."""
    p, hidden = scenario.variables, scenario.hidden
    size = p + hidden
    while True:
        magnitude = rng.uniform(0.2, 0.9, (size, size)) * rng.choice([-1, 1], (size, size))
        weights = np.tril(magnitude * (rng.random((size, size)) < scenario.edge_probability), -1)
        model = HeavyTailedSCM(weights, np.ones(size))
        visible = np.arange(hidden, size)  # biến ẩn là các nút nguồn
        if model.ancestors[np.ix_(visible, visible)].any():
            return model, visible


def simulate(rng: np.random.Generator, scenario: Scenario, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Một mẫu ``(n, p)`` đã chia cho biên độ (biên = 1) và ma trận tổ tiên. Cột được xáo ngẫu nhiên."""
    model, visible = random_model(rng, scenario)
    size = len(model.scales)
    if scenario.gaussian:
        noise = rng.standard_normal((n, size))
    else:
        noise = rng.standard_t(rng.uniform(*scenario.alpha, size), (n, size))
    if scenario.volatility:
        rho = scenario.persistence
        # Giá trị đầu lấy từ phân phối dừng để không cần giai đoạn khởi động.
        steps = rng.standard_normal(n) * np.sqrt(1 - rho**2)
        steps[0] /= np.sqrt(1 - rho**2)
        noise = noise * np.exp(scenario.volatility * lfilter([1.0], [1.0, -rho], steps))[:, None]
    latent = noise @ model.path_matrix.T
    if scenario.limited:
        rate = rng.uniform(*scenario.hit_rate, size)
        limit = np.array([np.quantile(np.abs(latent[:, j]), 1 - rate[j]) for j in range(size)])
        market = limited_market(noise, model.path_matrix, limit, carry=scenario.carry, momentum=scenario.momentum)
        market = market / limit
    else:
        market = latent
    columns = rng.permutation(visible)
    return market[:, columns], model.ancestors[np.ix_(columns, columns)]


def simulate_with_market(
    rng: np.random.Generator, scenario: Scenario, n: int, exposure: tuple[float, float] = (0.5, 1.5),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Như ``simulate`` nhưng mọi mã còn chịu một nhân tố thị trường **quan sát được** M.

    Trả về mẫu ``(n, p)`` đã chia cho biên độ, chuỗi M, và ma trận tổ tiên giữa các cổ phiếu.
    ``exposure`` là khoảng của hệ số tác động trực tiếp M → X_j. ``edge_probability`` = 0 cho thị
    trường không có cạnh nào giữa các mã.
    """
    p = scenario.variables
    magnitude = rng.uniform(0.2, 0.9, (p, p)) * rng.choice([-1, 1], (p, p))
    model = HeavyTailedSCM(np.tril(magnitude * (rng.random((p, p)) < scenario.edge_probability), -1), np.ones(p))
    noise = rng.standard_t(rng.uniform(*scenario.alpha, p + 1), (n, p + 1))  # cột cuối là M
    if scenario.volatility:
        rho = scenario.persistence
        steps = rng.standard_normal(n) * np.sqrt(1 - rho**2)
        steps[0] /= np.sqrt(1 - rho**2)
        noise = noise * np.exp(scenario.volatility * lfilter([1.0], [1.0, -rho], steps))[:, None]
    paths = model.path_matrix @ np.column_stack([np.eye(p), rng.uniform(*exposure, p)])
    latent = noise @ paths.T
    rate = rng.uniform(*scenario.hit_rate, p)
    limit = np.array([np.quantile(np.abs(latent[:, j]), 1 - rate[j]) for j in range(p)])
    observed = limited_market(noise, paths, limit, carry=scenario.carry, momentum=scenario.momentum) / limit
    columns = rng.permutation(p)
    return observed[:, columns], noise[:, -1], model.ancestors[np.ix_(columns, columns)]


def _filtered_psi(y: np.ndarray, limit: float) -> np.ndarray:
    return filtered_tail_coefficients(y, np.abs(y) >= limit * (1 - 1e-9), default_k(len(y)))


def orders(y: np.ndarray, limit: float = 1.0) -> dict[str, np.ndarray]:
    """Thứ tự nhân quả theo năm cách. ``limit`` = inf khi không có biên độ."""
    psi = _filtered_psi(y, limit)
    theta = exceedance_coefficients(y, limit).theta
    return {
        ORIGINAL: ease_order(tail_coefficients(y, default_k(len(y)), ties="first")),
        FILTERED_EASE: ease_order(psi),
        FILTERED_CONTRAST: contrast_order(psi),
        THETA_EASE: ease_order(theta),
        PROPOSED: contrast_order(theta),
    }


def compare(
    scenario: Scenario, n: int, graphs: int, seed: int = 2026, workers: int = 4,
    method: Callable[[np.ndarray, float], dict[str, np.ndarray]] = orders,
) -> pd.DataFrame:
    """Mỗi hàng: một đồ thị × một phương pháp; ``lỗi`` là tỷ lệ cặp tổ tiên–hậu duệ bị xếp ngược."""
    limit = 1.0 if scenario.limited else np.inf

    def one(graph: int) -> list[dict]:
        y, ancestors = simulate(np.random.default_rng([seed, graph, n]), scenario, n)
        return [
            {"đồ thị": graph, "n": n, "phương pháp": name, "lỗi": float(error), "đúng": error == 0}
            for name, order in method(y, limit).items()
            for error in [ancestral_errors(order, ancestors)]
        ]

    with ThreadPoolExecutor(workers) as pool:
        return pd.DataFrame([row for rows in pool.map(one, range(graphs)) for row in rows])


def scenario_table(n: int, graphs: int, scenarios: dict[str, Scenario] = SCENARIOS, **options) -> pd.DataFrame:
    return pd.concat([compare(s, n, graphs, **options).assign(**{"kịch bản": name}) for name, s in scenarios.items()])


def size_table(sizes: dict[int, int], scenario: Scenario = replace(Scenario(), volatility=0.5, momentum=0.1),
               **options) -> pd.DataFrame:
    """``sizes`` = {n: số đồ thị}."""
    return pd.concat([compare(scenario, n, graphs, **options) for n, graphs in sizes.items()])


def coefficient_convergence(
    model: HeavyTailedSCM, limit: float, sizes: dict[int, int], seed: int = 5, workers: int = 4,
) -> pd.DataFrame:
    """Θ̂ và Ψ̂ của hai biến đầu tiên, trên lợi suất tiềm ẩn và trên giá có biên độ dồn cú sốc."""
    def one(item: tuple[int, int]) -> pd.DataFrame:
        n, repeats = item
        latent = model.sample(np.random.default_rng([seed, n]), n, repeats)
        limited = limited_market(latent, np.eye(latent.shape[-1]), limit)
        k = default_k(n)
        parts = {
            ("Θ", "không biên độ"): exceedance_coefficients(latent).theta,
            ("Θ", "có biên độ"): exceedance_coefficients(limited, limit).theta,
            ("Ψ", "không biên độ"): tail_coefficients(latent, k, ties="group"),
            ("Ψ", "có biên độ"): tail_coefficients(limited, k, ties="group"),
        }
        return pd.concat([
            pd.DataFrame({"hệ số": name, "dữ liệu": data, "n": n, "xuôi": value[:, 0, 1], "ngược": value[:, 1, 0]})
            for (name, data), value in parts.items()
        ])

    with ThreadPoolExecutor(workers) as pool:
        return pd.concat(list(pool.map(one, sizes.items())), ignore_index=True)
