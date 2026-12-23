"""Bài toán 5 chiều: chọn mã, chạy hai phương pháp, thị trường mô phỏng và các phép kiểm tra giả định."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.assumptions import (
    censored_gpd, equal_shapes, garch_shocks, holm, kpss, pairwise_dependence, slopes, spillover, structural_residuals, threshold_check,
)
from src.causal_tail import rank_codes, tail_coefficients
from src.diagnostics import block_bootstrap, ljung_box
from src.five_dim import (
    CONTROLS, ORIGINAL, PROPOSED, REALISTIC, WORLDS, Calibration, World, estimates, five_series, reliability, screen, simulate_five,
    uncertainty_study,
)

SETTING = Calibration(np.array([1.1, 1.1, 0.8, 0.8]), np.full(4, 0.008), 0.006, 0.07)


def world_sample(world=World(), seed=0, n=4000):
    return simulate_five(np.random.default_rng(seed), world, SETTING, n)


def test_screen_takes_one_stock_per_sector_and_ignores_band_huggers():
    profile = pd.DataFrame({"chạm biên": [0.001, 0.001, 0.09, 0.001], "tương quan": [0.9, 0.8, 0.95, 0.5],
                            "ngành": ["a", "a", "b", "c"]}, index=list("ABCD"))
    assert screen(profile, count=2) == ["A", "D"]
    with pytest.raises(ValueError):
        screen(profile, count=3)


def test_five_series_filters_on_full_calendar_and_drops_unknown_days():
    dates = pd.date_range("2024-01-01", periods=6)
    raw = pd.DataFrame({"A": [0.01, 0.069, 0.02, 0.01, 0.0, 0.03]}, index=dates)
    market = pd.Series([0.01, np.nan, 0.01, 0.02, 0.0, 0.01], index=dates)
    data = five_series(raw, raw.replace(0.069, 0.07), market, ["A"], 0.07)
    assert len(data.y) == 5 and data.market == 1 and data.limits[1] == np.inf
    assert data.fresh[:, 0].tolist() == [True, False, True, True, True]  # phiên trần bị bỏ vẫn đánh dấu phiên sau


def test_market_is_found_as_root_when_it_is_the_root():
    found = {ORIGINAL: 0, PROPOSED: 0}
    for seed in range(10):
        data, ancestors = world_sample(REALISTIC, seed)
        assert ancestors[4, :4].all() and not ancestors[:, 4].any()
        for name, (_, order) in estimates(data, np.arange(len(data.y))).items():
            found[name] += order[0] == 4
    assert found[PROPOSED] >= 9 and found[ORIGINAL] >= 7


def test_limits_hold_and_market_is_free():
    data, _ = world_sample(WORLDS["Sát HOSE, chạm biên thường xuyên"])
    limit = 0.07 * 0.6
    assert np.abs(data.y[:, :4]).max() == pytest.approx(limit) and np.abs(data.y[:, 4]).max() > limit


def test_kink_and_drift_break_linearity_and_constancy():
    straight, bent = (world_sample(replace(World(limited=False, edge_probability=0.0), kink=k), n=20_000)[0] for k in (0.0, 1.0))
    rows = np.tile(np.arange(20_000), (2, 1))
    change = lambda data: slopes(data, rows).xs("sốc trừ thường", level=1)["b"].mean()
    assert abs(change(straight)) < 0.05 < 0.2 < change(bent)
    drifting, _ = world_sample(World(limited=False, edge_probability=0.0, drift=(0.5, 1.5)), n=20_000)
    first, second = (np.corrcoef(part.T)[4, :4].mean() for part in np.array_split(drifting.y, 2))
    assert first < second - 0.1


def test_control_worlds_have_no_edge_from_market():
    for world in CONTROLS.values():
        assert not world_sample(world, n=300)[1][4].any()


def test_study_and_reliability():
    runs = uncertainty_study({"a": World()}, SETTING, 600, 4, draws=10, workers=2)
    assert len(runs) == 8 and runs[["gốc", "tin cậy"]].to_numpy().astype(float).max() <= 1
    table = reliability(runs)
    assert table["số cặp"].sum() == sum(map(len, runs["cặp"])) and table["đúng"].between(0, 1).all()


def test_censored_gpd_recovers_shape():
    rng = np.random.default_rng(0)
    u = rng.random(200_000)
    sample = (u**-0.3 - 1) / 0.3
    limit = np.quantile(sample, 0.995)
    for data, bound in ((sample, np.inf), (np.minimum(sample, limit), limit)):
        shape, error = censored_gpd(data, 5000, bound)
        assert abs(shape - 0.3) < 4 * error and error < 0.05


def test_equal_shapes_detects_difference():
    table = pd.DataFrame({"ξ": [0.3, 0.3, 0.3], "sai số chuẩn": 0.05})
    assert equal_shapes(table)[1] == pytest.approx(1)
    assert equal_shapes(table.assign(ξ=[0.0, 0.3, 0.6]))[1] < 0.001


def test_garch_removes_volatility_clustering():
    rng = np.random.default_rng(1)
    x, variance = np.zeros(4000), 1.0
    for t in range(4000):
        x[t] = np.sqrt(variance) * rng.standard_normal()
        variance = 0.05 + 0.15 * x[t] ** 2 + 0.8 * variance
    assert ljung_box(np.abs(x)) < 1e-6 and ljung_box(np.abs(garch_shocks(x))) > 0.01


def test_structural_residuals_are_unrelated_to_parents():
    data, _ = world_sample(World(limited=False, edge_probability=0.0), n=8000)
    residual = structural_residuals(data.y, np.array([4, 0, 1, 2, 3]), data.fresh)
    table = pairwise_dependence(residual, data.names)
    assert table["chiều"].abs().max() < 0.05 and table["p chiều"].min() > 0.01


def test_spillover_sees_carry_only_after_limit_days():
    data, _ = world_sample(replace(World(tightness=0.5), momentum=0.0), n=8000)
    table = spillover(data, block_bootstrap(len(data.y) - 1, 50, 20, np.random.default_rng(0)))
    assert (table.loc["sau phiên chạm biên", "cận dưới"] > 0).all()
    assert "M" not in table.loc["sau phiên chạm biên"].index
    assert table.loc["sau cú sốc trong biên", "trung bình"].abs().max() < 0.005


def test_threshold_check_flags_ratio():
    table = threshold_check(world_sample()[0])
    assert (table["s/c"] <= 1).all() and table.loc["M", "s/c"] == 0


def test_holm_and_kpss():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    rng = np.random.default_rng(3)
    assert kpss(rng.standard_normal(3000)) < 0.463 < kpss(rng.standard_normal(3000).cumsum())


@pytest.mark.parametrize("ties", ["first", "group", "literal"])
def test_rank_codes_do_not_change_psi(ties):
    x = np.round(np.random.default_rng(4).standard_t(3, (800, 4)), 1)  # làm tròn để có nhiều giá trị trùng
    rows = np.random.default_rng(5).integers(0, 800, (6, 800))
    np.testing.assert_array_equal(tail_coefficients(x[rows], 30, ties=ties), tail_coefficients(rank_codes(x)[rows], 30, ties=ties))
