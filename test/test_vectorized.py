"""Bản vector hoá phải GIỐNG HỆT bản vòng lặp tham chiếu (giữ lại ở đây)."""
from __future__ import annotations

import numpy as np
import pytest

from src.causal import diagnostics as dg
from src.tail import regular_variation as rv


def _stationary_reference(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    starts = rng.integers(0, n, n)
    new_block = rng.random(n) < 1.0 / mean_block
    idx[0] = starts[0]
    for t in range(1, n):
        idx[t] = starts[t] if new_block[t] else (idx[t - 1] + 1) % n
    return idx


def _select_threshold_reference(xs_desc: np.ndarray, k_grid: np.ndarray) -> tuple[int, float, float]:
    gam = rv.hill_path(xs_desc, int(k_grid.max()))
    best = (int(k_grid[0]), np.nan, np.inf)
    for k in k_grid:
        g = gam[k - 1]
        if not np.isfinite(g) or g <= 0:
            continue
        alpha = 1.0 / g
        d = rv.ks_pareto_distance(xs_desc, int(k), alpha)
        if d < best[2]:
            best = (int(k), alpha, d)
    return best


@pytest.mark.parametrize("n,mean_block", [(1, 1.0), (2, 1.0), (50, 3.0), (500, 1.0), (500, 8.0), (3000, 14.0)])
@pytest.mark.parametrize("seed", [0, 1, 20261203])
def test_stationary_bootstrap_matches_loop(n, mean_block, seed):
    new = dg.stationary_bootstrap_indices(n, mean_block, np.random.default_rng(seed))
    old = _stationary_reference(n, mean_block, np.random.default_rng(seed))
    np.testing.assert_array_equal(new, old)


def test_stationary_bootstrap_consumes_same_rng_draws():
    r_new, r_old = np.random.default_rng(5), np.random.default_rng(5)
    dg.stationary_bootstrap_indices(300, 4.0, r_new)
    _stationary_reference(300, 4.0, r_old)
    assert r_new.random() == r_old.random()


def test_stationary_bootstrap_rejects_short_block():
    with pytest.raises(ValueError):
        dg.stationary_bootstrap_indices(10, 0.5, np.random.default_rng(0))


def _cases():
    rng = np.random.default_rng(7)
    for n, df in [(300, 1.5), (1000, 3.0), (3000, 2.0), (800, 8.0)]:
        yield np.sort(np.abs(rng.standard_t(df, n)))[::-1]
    # lợi suất bị cắt cụt tại biên độ: nhiều giá trị trùng ở đỉnh
    yield np.sort(np.minimum(np.abs(rng.standard_t(3.0, 2000)) * 0.02, 0.0675))[::-1]
    yield np.sort(np.round(np.abs(rng.standard_t(3.0, 1500)), 1) + 0.1)[::-1]    # trùng giá trị khắp nơi


def _same(a: tuple[int, float, float], b: tuple[int, float, float]) -> bool:
    return a[0] == b[0] and np.array_equal(a[1:], b[1:], equal_nan=True)


@pytest.mark.parametrize("case", range(6))
def test_select_threshold_matches_reference(case):
    xs = list(_cases())[case]
    grid = rv._k_grid(xs.size, rv.DetectorConfig())
    assert _same(rv.select_threshold(xs, grid), _select_threshold_reference(xs, grid))


def test_select_threshold_single_point_grid():
    xs = np.sort(np.abs(np.random.default_rng(1).standard_t(2.5, 400)))[::-1]
    grid = np.array([40])
    assert _same(rv.select_threshold(xs, grid), _select_threshold_reference(xs, grid))


def test_select_threshold_nonpositive_hill_returns_default():
    xs = np.full(200, 2.0)                      # Hill = 0 ở mọi k ⇒ không chọn được
    grid = np.array([30, 50])
    k, alpha, d = rv.select_threshold(xs, grid)
    assert (k, d) == (30, np.inf) and np.isnan(alpha)


def test_select_threshold_nan_grid_value_skipped():
    xs = np.sort(np.abs(np.random.default_rng(2).standard_t(2.0, 600)))[::-1]
    xs[:5] = np.inf                             # Hill không hữu hạn ở mọi k
    grid = np.array([30, 60, 90])
    assert rv.select_threshold(xs, grid)[0] == _select_threshold_reference(xs, grid)[0]


def test_select_threshold_empty_grid_raises():
    with pytest.raises(ValueError):
        rv.select_threshold(np.arange(10.0)[::-1], np.array([], dtype=int))


@pytest.mark.parametrize("seed", range(40))
def test_select_threshold_matches_reference_random(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(250, 3500))
    xs = np.sort(np.abs(rng.standard_t(rng.uniform(1.2, 6.0), n)))[::-1]
    if seed % 3 == 0:                                           # cắt cụt: đỉnh bị chặn
        xs = np.sort(np.minimum(xs, np.quantile(xs, 0.995)))[::-1]
    grid = rv._k_grid(n, rv.DetectorConfig(n_grid=int(rng.integers(2, 60))))
    assert _same(rv.select_threshold(xs, grid), _select_threshold_reference(xs, grid))
