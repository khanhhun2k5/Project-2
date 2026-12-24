"""Bài toán 5 chiều: bốn cổ phiếu và một nhân tố thị trường, coi nhân tố như một biến bình thường.

Cột thị trường luôn đặt **cuối cùng**. Cả hai thuật toán chọn cột đứng trước khi hòa điểm, nên thị
trường không bao giờ được làm gốc nhờ hòa.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import stdtrit

from .causal_tail import ancestral_errors, default_k, ease_order, order_positions, rank_codes, tail_coefficients
from .diagnostics import block_bootstrap
from .exceedance import DEFAULT_LEVEL, DEFAULT_TAIL, contrast_order, exceedance_coefficients, fresh_days
from .scm import limited_market

ORIGINAL, PROPOSED = "Gốc: Ψ + EASE", "Đề xuất: Θ + đối chứng"


@dataclass(frozen=True)
class FiveSeries:
    """Dữ liệu đã bỏ các phiên thiếu nhân tố; ``fresh`` được tính trên lịch đầy đủ trước khi bỏ."""

    names: tuple[str, ...]
    dates: pd.DatetimeIndex
    raw: np.ndarray     # lợi suất gốc, dạng (n, 5)
    y: np.ndarray       # như ``raw`` nhưng phiên trần/sàn đưa về đúng biên độ
    limits: np.ndarray  # biên độ từng biến; vô cùng với nhân tố thị trường
    fresh: np.ndarray   # phiên trước của biến đó không chạm biên
    follows: np.ndarray | None = None  # hàng liền trên là phiên giao dịch liền trước; None = luôn đúng

    @property
    def market(self) -> int:
        return len(self.names) - 1


def five_series(raw: pd.DataFrame, censored: pd.DataFrame, market: pd.Series, stocks: list[str], limit: float,
                name: str = "VN-Index") -> FiveSeries:
    m = market.reindex(raw.index)
    known = m.notna().to_numpy()
    limits = np.r_[np.full(len(stocks), limit), np.inf]
    y = np.column_stack([censored[stocks].to_numpy(), m.fillna(0.0)])
    fresh = fresh_days(np.abs(y) >= limits * (1 - 1e-9))
    full = np.column_stack([raw[stocks].to_numpy(), m.fillna(0.0)])
    return FiveSeries((*stocks, name), raw.index[known], full[known], y[known], limits, fresh[known],
                      np.r_[False, known[:-1]][known])


def screen(profile: pd.DataFrame, max_hit: float = 0.02, count: int = 4) -> list[str]:
    """Quy tắc chọn mã: hiếm khi chạm biên, mỗi ngành một mã, tương quan với thị trường cao nhất.

    ``profile`` có các cột ``chạm biên``, ``tương quan``, ``ngành``. Mọi tiêu chí đều đối xứng giữa cổ
    phiếu và thị trường, nên không ưu tiên chiều nào.
    """
    eligible = profile[profile["chạm biên"] < max_hit].sort_values("tương quan", ascending=False)
    chosen = eligible.drop_duplicates("ngành").index[:count].tolist()
    if len(chosen) < count:
        raise ValueError("Không đủ mã thỏa điều kiện")
    return chosen


def theta_draws(data: FiveSeries, indices: np.ndarray, *, tail: float = DEFAULT_TAIL, level: float = DEFAULT_LEVEL) -> np.ndarray:
    return exceedance_coefficients(data.y[indices], data.limits, fresh=data.fresh[indices], tail=tail, level=level).theta


def psi_draws(data: FiveSeries, indices: np.ndarray, exponent: float = 0.4) -> np.ndarray:
    return tail_coefficients(rank_codes(data.raw)[indices], default_k(indices.shape[-1], exponent), ties="first")


def estimates(data: FiveSeries, indices: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{phương pháp: (hệ số, thứ tự)} trên các hàng ``indices`` dạng ``(..., n)``."""
    psi, theta = psi_draws(data, indices), theta_draws(data, indices)
    return {ORIGINAL: (psi, ease_order(psi)), PROPOSED: (theta, contrast_order(theta))}


def is_root(order: np.ndarray, node: int) -> np.ndarray:
    return order[..., 0] == node


# ---------------------------------------------------------------- Mô phỏng

@dataclass(frozen=True)
class World:
    """Thị trường mô phỏng 5 biến. ``role`` là vai trò *thật* của M:

    * ``root``  – M gây ra cả bốn cổ phiếu;
    * ``proxy`` – một nhân tố ẩn gây ra cả năm biến, M chỉ đo nhân tố đó kèm nhiễu;
    * ``index`` – M là trung bình của 30 cổ phiếu cùng chịu nhân tố ẩn, tức là *ngọn*.
    """

    role: str = "root"
    limited: bool = True
    tightness: float = 1.0                 # nhân vào biên độ: nhỏ hơn 1 = chạm biên thường xuyên hơn
    volatility: float = 0.0                # độ lệch chuẩn của log biến động chung
    persistence: float = 0.95
    momentum: float = 0.0
    alpha: tuple[float, float] = (3.0, 3.0)  # chỉ số đuôi của (M, nhiễu riêng)
    edge_probability: float = 0.3          # cạnh giữa các cổ phiếu
    kink: float = 0.0                      # độ nhạy với M tăng thêm tỷ lệ này ở phần vượt phân vị 90% của |M|
    drift: tuple[float, ...] = (1.0,)      # hệ số nhân của độ nhạy trong các giai đoạn dài bằng nhau
    regimes: tuple[tuple[float, float], ...] = ((1.0, 1.0),)  # hệ số nhân thang của (M, nhiễu riêng) theo giai đoạn
    asymmetry: float = 0.0                 # độ nhạy với M tăng thêm tỷ lệ này ở phiên M giảm


@dataclass(frozen=True)
class Calibration:
    """Tham số lấy từ dữ liệu thật: độ nhạy, thang nhiễu riêng (độ lệch tuyệt đối trung vị), biên độ."""

    beta: np.ndarray
    own: np.ndarray
    market: float
    limit: float


REALISTIC = World(volatility=0.4, momentum=0.1, alpha=(4.0, 4.0))
WORLDS = {
    "Đúng mô hình, không biên độ": World(limited=False),
    "Có biên độ, dồn cú sốc": World(),
    "Sát HOSE: thêm co cụm, quán tính": REALISTIC,
    "Sát HOSE, chạm biên thường xuyên": replace(REALISTIC, tightness=0.6),
    "Sát HOSE, đuôi khác nhau": replace(REALISTIC, alpha=(5.0, 3.0)),
    "Sát HOSE, nhạy hơn khi sốc": replace(REALISTIC, kink=0.5),
    "Sát HOSE, độ nhạy đổi theo thời gian": replace(REALISTIC, drift=(0.7, 1.4, 1.2, 0.7)),
}
CONTROLS = {
    "M chỉ đại diện cho nhân tố ẩn": replace(REALISTIC, role="proxy", edge_probability=0.0),
    "M là trung bình của 30 mã": replace(REALISTIC, role="index", edge_probability=0.0),
}


def _student(rng: np.random.Generator, alpha: float, size) -> np.ndarray:
    """Student-t chia cho trung vị của |t|, để thang không đổi khi đổi chỉ số đuôi."""
    return rng.standard_t(alpha, size) / stdtrit(alpha, 0.75)


def _log_volatility(rng: np.random.Generator, world: World, n: int) -> np.ndarray:
    rho = world.persistence
    steps = rng.standard_normal(n) * np.sqrt(1 - rho**2)
    steps[0] /= np.sqrt(1 - rho**2)
    return world.volatility * lfilter([1.0], [1.0, -rho], steps)


def simulate_five(rng: np.random.Generator, world: World, setting: Calibration, n: int) -> tuple[FiveSeries, np.ndarray]:
    """Một mẫu n phiên và ma trận tổ tiên thật giữa năm biến (M ở cột cuối)."""
    p = len(setting.beta)
    weights = np.zeros((p, p))
    if world.edge_probability:
        label = rng.permutation(p)
        lower = np.tril(rng.uniform(0.2, 0.6, (p, p)) * (rng.random((p, p)) < world.edge_probability), -1)
        weights[np.ix_(label, label)] = lower
    paths = np.linalg.inv(np.eye(p) - weights)
    scale = np.exp(_log_volatility(rng, world, n))[:, None] if world.volatility else 1.0
    limit = setting.limit * world.tightness if world.limited else np.inf
    factor = _student(rng, world.alpha[0], (n, 1)) * setting.market
    own = _student(rng, world.alpha[1], (n, p)) * setting.own * scale
    level = np.repeat(np.array(world.regimes), -(-n // len(world.regimes)), axis=0)[:n]
    own = own * level[:, [1]]
    factor = factor * scale * level[:, [0]]
    # Tác động trực tiếp của M lên từng mã; tuyến tính và không đổi khi kink = 0, drift = (1,).
    bend = np.quantile(np.abs(factor), 0.9)
    effect = factor + world.kink * np.sign(factor) * np.maximum(np.abs(factor) - bend, 0)
    effect = effect * np.where(factor < 0, 1 + world.asymmetry, 1.0)
    effect = effect * np.repeat(world.drift, -(-n // len(world.drift)))[:n, None]

    if world.role == "index":
        # 26 mã còn lại có tham số lấy lại ngẫu nhiên từ bốn mã đã hiệu chỉnh.
        pick = rng.integers(0, p, 26)
        rest = _student(rng, world.alpha[1], (n, 26)) * setting.own[pick] * scale * level[:, [1]]
        noise = np.column_stack([own, rest, effect])
        loads = np.column_stack([np.eye(p + 26), np.r_[setting.beta, setting.beta[pick]]])
        stocks = limited_market(noise, loads, limit, momentum=world.momentum)
        observed = np.column_stack([stocks[:, :p], stocks.mean(axis=1)])
        ancestors = np.zeros((p + 1, p + 1), bool)
        ancestors[:p, p] = True
    else:
        noise = np.column_stack([own + effect * setting.beta, factor])
        loads = np.zeros((p + 1, p + 1))
        loads[:p, :p], loads[p, p] = paths, 1.0
        observed = limited_market(noise, loads, np.r_[np.full(p, limit), np.inf], momentum=world.momentum)
        ancestors = np.zeros((p + 1, p + 1), bool)
        ancestors[:p, :p] = (np.abs(paths.T) > 1e-12) & ~np.eye(p, dtype=bool)
        if world.role == "root":
            ancestors[p, :p] = True
        elif world.role == "proxy":  # sai số đo bằng 30% thang của nhân tố
            observed[:, p] += (_student(rng, world.alpha[1], (n, 1)) * 0.3 * setting.market * scale)[:, 0]
        else:
            raise ValueError(f"role không hợp lệ: {world.role}")

    limits = np.r_[np.full(p, limit), np.inf]
    names = tuple(f"X{j + 1}" for j in range(p)) + ("M",)
    fresh = fresh_days(np.abs(observed) >= limits * (1 - 1e-9))
    return FiveSeries(names, pd.RangeIndex(n), observed, observed, limits, fresh), ancestors


def _run_parallel(function, tasks: list, workers: int) -> list:
    """Chạy trên nhiều tiến trình, mỗi tiến trình một luồng BLAS để chúng không tranh nhau CPU."""
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    before = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        with ProcessPoolExecutor(workers) as pool:
            return list(pool.map(function, tasks, chunksize=4))
    finally:
        for name, value in before.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})


def _study_one(task: tuple) -> list[dict]:
    """Một mẫu mô phỏng: chạy hai phương pháp trên mẫu đó và trên các mẫu bootstrap của nó."""
    name, world, setting, n, repeat, draws, block, seed = task
    rng = np.random.default_rng([*seed, repeat, n])
    data, ancestors = simulate_five(rng, world, setting, n)
    whole = estimates(data, np.arange(n))
    boot = estimates(data, block_bootstrap(n, draws, block, rng))
    cause, effect = np.nonzero(ancestors)
    rows = []
    for method, (_, order) in whole.items():
        places, here = order_positions(boot[method][1]), order_positions(order)
        low, high = np.quantile(places, [0.05, 0.95], axis=0)
        right = here[cause] < here[effect]
        forward = (places[:, cause] < places[:, effect]).mean(axis=0)
        rows.append({
            "kịch bản": name, "n": n, "lần": repeat, "phương pháp": method,
            "gốc": bool(is_root(order, data.market)), "tin cậy": is_root(boot[method][1], data.market).mean(),
            "dải": (high - low).mean(), "lỗi": float(ancestral_errors(order, ancestors)) if cause.size else np.nan,
            "cặp": list(zip(np.where(right, forward, 1 - forward), right)),
        })
    return rows


def uncertainty_study(
    worlds: dict[str, World], setting: Calibration, n: int, repeats: int, draws: int = 100, block: int = 20,
    seed: int = 10, workers: int = 5,
) -> pd.DataFrame:
    """Mỗi hàng: một mẫu mô phỏng × một phương pháp.

    ``gốc``: M được xếp đầu; ``tin cậy``: tỷ lệ mẫu bootstrap có M đứng đầu; ``dải``: độ rộng dải 90%
    trung bình của vị trí; ``lỗi``: tỷ lệ cặp tổ tiên–hậu duệ xếp ngược; ``cặp``: danh sách
    (độ tin cậy bootstrap của chiều được chọn, chiều đó đúng không) cho từng cặp có quan hệ tổ tiên.
    """
    tasks = [(name, world, setting, n, r, draws, block, (seed, i))
             for i, (name, world) in enumerate(worlds.items()) for r in range(repeats)]
    return pd.DataFrame([row for rows in _run_parallel(_study_one, tasks, workers) for row in rows])


def _gaps(data: FiveSeries, indices: np.ndarray) -> dict[str, np.ndarray]:
    """Hiệu (M → mã) − (mã → M) của từng mã, theo hai hệ số."""
    m = data.market
    return {name: c[..., m, :m] - c[..., :m, m] for name, (c, _) in estimates(data, indices).items()}


def _coverage_one(task: tuple) -> dict[str, np.ndarray]:
    world, setting, n, repeat, draws, block, seed = task
    rng = np.random.default_rng([seed, repeat, n])
    data, _ = simulate_five(rng, world, setting, n)
    point, boot = _gaps(data, np.arange(n)), _gaps(data, block_bootstrap(n, draws, block, rng))
    return {name: np.stack([point[name], boot[name].std(axis=0), *np.quantile(boot[name], [0.05, 0.95], axis=0)])
            for name in point}


def coverage_study(world: World, setting: Calibration, n: int, repeats: int, draws: int = 200, block: int = 20,
                   seed: int = 20, workers: int = 5, truth_size: int = 1_000_000) -> pd.DataFrame:
    """Khoảng bootstrap 90% có chứa giá trị thật với tần suất 90% không?

    Giá trị thật là hiệu hai chiều của **cùng hệ số, cùng tỷ lệ cú sốc**, tính trên một mẫu rất lớn của
    cùng thị trường nhưng *không có biên độ*. Đồ thị cố định (chỉ có M → mã) để mọi lần lặp có chung đích.
    """
    star = replace(world, edge_probability=0.0)
    huge, _ = simulate_five(np.random.default_rng(seed), replace(star, limited=False), setting, truth_size)
    m, k = huge.market, max(1, round(truth_size * default_k(n) / n))
    truth = {ORIGINAL: tail_coefficients(huge.raw, k, ties="first"), PROPOSED: exceedance_coefficients(huge.y).theta}
    tasks = [(star, setting, n, r, draws, block, seed) for r in range(repeats)]
    results = _run_parallel(_coverage_one, tasks, workers)
    rows = []
    for name, c in truth.items():
        target = c[m, :m] - c[:m, m]
        point, spread, low, high = np.stack([r[name] for r in results], axis=1)
        rows.append({
            "phương pháp": name, "hiệu thật": target.mean(), "hiệu ước lượng": point.mean(),
            "độ lệch": (point - target).mean(), "sai số thật": point.std(axis=0).mean(), "sai số bootstrap": spread.mean(),
            "tỷ lệ phủ": ((low <= target) & (target <= high)).mean(),
        })
    return pd.DataFrame(rows).set_index("phương pháp")


def reliability(runs: pd.DataFrame, edges: np.ndarray = np.array([0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])) -> pd.DataFrame:
    """Độ tin cậy bootstrap so với tần suất đúng thật, gộp mọi cặp có quan hệ tổ tiên."""
    pairs = np.array([pair for pairs in runs["cặp"] for pair in pairs], dtype=float)
    group = np.clip(np.digitize(pairs[:, 0], edges, right=True) - 1, 0, len(edges) - 2)
    table = pd.DataFrame({"nhóm": group, "tin cậy": pairs[:, 0], "đúng": pairs[:, 1]}).groupby("nhóm")
    return table.mean().assign(**{"số cặp": table.size()})


