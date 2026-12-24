"""Chọn mã, chạy năm phương pháp trên dữ liệu thật và trên thị trường mô phỏng cho notebook 11.

Mọi phương pháp nhận cùng năm chuỗi, cùng mẫu bootstrap khối, và không được báo cột nào là thị trường. Cột
thị trường đặt cuối nên không bao giờ thắng nhờ hòa điểm.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from .causal_tail import ancestral_errors, ease_order, order_positions
from .diagnostics import block_bootstrap
from .exceedance import contrast_order
from .five_dim import REALISTIC, Calibration, FiveSeries, World, _run_parallel, psi_draws, simulate_five, theta_draws
from .lingam import direct_lingam_order, var_lingam_order
from .local_tail import LocalScores, local_coefficients, local_scores, shock_counts

LOCAL, EXCEED, EASE, DIRECT, VAR = "Λ (đề xuất)", "Θ (notebook 06)", "EASE", "DirectLiNGAM", "VAR-LiNGAM"
METHODS = (LOCAL, EXCEED, EASE, DIRECT, VAR)
PSI_CONTRAST, LOCAL_EASE = "Ψ + đối chứng", "Λ + EASE"  # chỉ dùng để tách đóng góp của hệ số và của thuật toán

LOCAL_WORLDS = {
    "Đúng mô hình, không biên độ": World(limited=False),
    "Biên độ, dồn cú sốc": World(),
    "Sát HOSE": REALISTIC,
    "Biến động đổi chế độ": replace(REALISTIC, regimes=((1.0, 1.0), (1.6, 0.8), (0.8, 1.5), (1.3, 1.2))),
    "Độ nhạy đổi theo thời gian": replace(REALISTIC, drift=(0.7, 1.4, 1.2, 0.7)),
    "Phản ứng mạnh hơn khi giảm": replace(REALISTIC, asymmetry=0.5),
    "Cổ phiếu có đuôi nặng hơn": replace(REALISTIC, alpha=(5.0, 3.0)),
    "Thị trường có đuôi nặng hơn": replace(REALISTIC, alpha=(3.0, 5.0)),
    "Chạm biên thường xuyên": replace(REALISTIC, tightness=0.6),
}


def linear_with_visible_band(profile: pd.DataFrame, slope: pd.DataFrame, min_hit: float = 0.02, count: int = 4) -> pd.DataFrame:
    """Bảng sàng lọc mã, xếp theo mức lệch khỏi tuyến tính; cột ``chọn`` đánh dấu các mã được lấy.

    Quy tắc: chạm biên ít nhất ``min_hit`` số phiên, khoảng 95% của (độ nhạy ngày sốc − ngày thường) chứa 0, mỗi
    ngành một mã, rồi lấy mã có mức lệch tương đối nhỏ nhất. Không tiêu chí nào dùng đến chiều nhân quả.
    """
    change, calm = slope.xs("sốc trừ thường", level=1), slope.xs("ngày thường", level=1)["b"]
    table = profile.join(change.rename(columns={"b": "độ lệch"})).assign(**{"độ nhạy ngày thường": calm})
    table["lệch tương đối"] = table["độ lệch"].abs() / calm.abs()
    table["tuyến tính"] = (table["cận dưới"] <= 0) & (table["cận trên"] >= 0)
    table["biên độ rõ"] = table["chạm biên"] >= min_hit
    table = table.sort_values("lệch tương đối")
    eligible = table[table["tuyến tính"] & table["biên độ rõ"]].drop_duplicates("ngành").index[:count]
    if len(eligible) < count:
        raise ValueError("Không đủ mã thỏa điều kiện")
    return table.assign(**{"chọn": table.index.isin(eligible)})


def scores_of(data: FiveSeries, **options) -> LocalScores:
    return local_scores(data.y, data.limits, fresh=data.fresh, **options)


def _lagged_rows(data: FiveSeries, rows: np.ndarray) -> np.ndarray:
    """Các hàng có phiên liền trước cho VAR. Mẫu gốc: bỏ hàng không có. Mẫu bootstrap: thay bằng hàng hợp lệ kế tiếp để giữ cỡ mẫu."""
    valid = np.ones(len(data.y), bool) if data.follows is None else data.follows.copy()
    valid[0] = False
    if rows.ndim == 1:
        return rows[valid[rows]]
    usable = np.flatnonzero(valid)
    following = usable[np.searchsorted(usable, np.arange(len(valid))).clip(max=len(usable) - 1)]
    return following[rows]


def orders(data: FiveSeries, rows: np.ndarray, scores: LocalScores | None = None, methods=METHODS) -> dict[str, np.ndarray]:
    """Thứ tự nhân quả theo từng phương pháp trên các hàng ``rows`` dạng ``(..., n)``."""
    scores = scores_of(data) if scores is None else scores
    run = {
        LOCAL: lambda: contrast_order(local_coefficients(scores, rows)),
        LOCAL_EASE: lambda: ease_order(local_coefficients(scores, rows)),
        EXCEED: lambda: contrast_order(theta_draws(data, rows)),
        PSI_CONTRAST: lambda: contrast_order(psi_draws(data, rows)),
        EASE: lambda: ease_order(psi_draws(data, rows)),
        DIRECT: lambda: direct_lingam_order(data.y[rows]),
        VAR: lambda: var_lingam_order(data.y, _lagged_rows(data, rows)),
    }
    return {name: run[name]() for name in methods}


def bootstrap_orders(data: FiveSeries, indices: np.ndarray, scores: LocalScores | None = None, batch: int = 25, workers: int = 4) -> dict[str, np.ndarray]:
    """``orders`` trên từng mẫu bootstrap, chia lô để giới hạn bộ nhớ."""
    scores = scores_of(data) if scores is None else scores
    parts = np.array_split(indices, max(1, len(indices) // batch))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda part: orders(data, part, scores), parts))
    return {name: np.concatenate([r[name] for r in results]) for name in METHODS}


def _has_shocks(scores: LocalScores) -> bool:
    return bool((shock_counts(scores) > 0).all())


def _outcome(order: np.ndarray | None, ancestors: np.ndarray, market: int) -> dict:
    """``None``: phương pháp không trả lời được; tính là sai gốc và đoán mò (nửa số cặp ngược)."""
    if order is None:
        return {"gốc": False, "lỗi": 0.5 if ancestors.any() else np.nan, "không trả lời": True}
    return {"gốc": bool(order[0] == market), "lỗi": float(ancestral_errors(order, ancestors)) if ancestors.any() else np.nan, "không trả lời": False}


def _one_market(task: tuple) -> list[dict]:
    name, world, setting, n, repeat, draws, seed = task
    rng = np.random.default_rng([*seed, repeat, n])
    data, ancestors = simulate_five(rng, world, setting, n)
    scores, everything = scores_of(data), np.arange(n)
    silent = () if _has_shocks(scores) else (LOCAL, LOCAL_EASE)
    found = orders(data, everything, scores, [name_ for name_ in (*METHODS, PSI_CONTRAST, LOCAL_EASE) if name_ not in silent])
    boot = bootstrap_orders(data, block_bootstrap(n, draws, 20, rng), scores, workers=1) if draws else None
    rows = []
    for method, order in (found | dict.fromkeys(silent)).items():
        row = {"kịch bản": name, "n": n, "lần": repeat, "phương pháp": method} | _outcome(order, ancestors, data.market)
        if boot is not None and method in boot:
            place = order_positions(boot[method])
            low, high = np.quantile(place, [0.05, 0.95], axis=0)
            row |= {"tin cậy": (place[:, data.market] == 0).mean(), "dải": (high - low).mean()}
        rows.append(row)
    return rows


def simulation_study(worlds: dict[str, World], setting: Calibration, n: int, repeats: int, draws: int = 0, seed: int = 11,
                     workers: int = 6) -> pd.DataFrame:
    """Mỗi hàng: một thị trường mô phỏng × một phương pháp. ``gốc``: M được xếp đầu; ``lỗi``: tỷ lệ cặp xếp ngược."""
    tasks = [(name, world, setting, n, r, draws, (seed, i)) for i, (name, world) in enumerate(worlds.items()) for r in range(repeats)]
    return pd.DataFrame([row for rows in _run_parallel(_one_market, tasks, workers) for row in rows])


def _tune_one(task: tuple) -> list[dict]:
    i, name, world, setting, n, repeat, grid, seed = task
    data, ancestors = simulate_five(np.random.default_rng([seed, i, repeat]), world, setting, n)
    rows = []
    for window, tail, cap in grid:
        scores = scores_of(data, window=window, tail=tail, cap=cap)
        order = contrast_order(local_coefficients(scores)) if _has_shocks(scores) else None
        rows.append({"kịch bản": name, "W": window, "τ": tail, "q̄": cap} | _outcome(order, ancestors, data.market))
    return rows


def tuning_study(worlds: dict[str, World], setting: Calibration, n: int, repeats: int, grid: list[tuple[int, float, float]],
                 seed: int = 777, workers: int = 9) -> pd.DataFrame:
    """Chọn (W, τ, q̄) chỉ trên thị trường mô phỏng, với hạt giống không dùng ở nơi khác."""
    tasks = [(i, name, world, setting, n, r, grid, seed) for i, (name, world) in enumerate(worlds.items()) for r in range(repeats)]
    return pd.DataFrame([row for rows in _run_parallel(_tune_one, tasks, workers) for row in rows])


def tighter_band(data: FiveSeries, limit: float) -> FiveSeries:
    """Dữ liệu thật bị chặn thêm ở ``limit`` hẹp hơn biên độ thật; phiên dùng được giữ nguyên nên chỉ phép chặn thay đổi."""
    limits = np.minimum(data.limits, np.where(np.isfinite(data.limits), limit, np.inf))
    clipped = np.clip(data.y, -limits, limits)
    return replace(data, raw=np.clip(data.raw, -limits, limits), y=clipped, limits=limits)


