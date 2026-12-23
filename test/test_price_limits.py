"""Kiểm chứng số các mệnh đề về biên độ giá trong notebook 02–04."""
import numpy as np
import pandas as pd
import pytest

from src.causal_tail import ease_order, tail_coefficients
from src.diagnostics import after_limit_filter, block_bootstrap, detect_limits, ljung_box, tail_index
from src.experiments import CARRY, FILTERED, RAW, factor_placebo, order_recovery, pooled_coefficients, success_table
from src.scm import (
    aggregate, carry_limit_coefficients, carry_reversal_sigma, censored_pair_coefficients,
    clip_returns, clip_with_carry, pair_scm,
)


def test_literal_estimator_collapses_to_zero_and_ease_returns_column_order():
    y = clip_returns(pair_scm(0.8, 0.8).sample(np.random.default_rng(0), 20_000), 4.0)
    for columns in ([0, 1], [1, 0]):
        estimate = tail_coefficients(y[:, columns], 50)
        assert np.nansum(estimate) == 0
        assert ease_order(estimate).tolist() == [0, 1]


def test_quadrature_matches_simulation_and_is_below_one():
    model = pair_scm(0.5, 0.3)
    y = clip_returns(model.sample(np.random.default_rng(1), 1_000_000), 4.0)
    exact = censored_pair_coefficients(0.5, 0.3, 4.0)
    assert pooled_coefficients(y, 4.0) == pytest.approx((exact.forward, exact.backward), abs=0.01)
    assert exact.forward < 1


def test_safe_zone_bound():
    """Mệnh đề 3: k >= số phiên trần thì |Γ̂(Y) − Γ̂(X)| <= max(p̂⁺, p̂⁻, 1/n) / 2."""
    x = pair_scm(0.7, 0.5).sample(np.random.default_rng(2), 3000)
    y = clip_returns(x, 4.0)
    k = int((y >= 4.0).sum(axis=0).max()) + 5
    raw = tail_coefficients(x, k, both_tails=False)
    censored = tail_coefficients(y, k, both_tails=False, ties="group")
    bound = np.maximum((y >= 4.0).mean(axis=0), (y <= -4.0).mean(axis=0)) / 2
    assert (bound > 0).all()
    assert np.nanmax(np.abs(raw - censored) - bound) <= 1e-12


def test_carry_respects_limit_and_spreads_single_shock():
    x = pair_scm(0.5, 0.3).sample(np.random.default_rng(3), 400)
    y = clip_with_carry(x, 2.0)
    assert np.abs(y).max() <= 2.0
    np.testing.assert_allclose(clip_with_carry(x / 100, 2.0), x / 100)
    single = np.zeros((6, 1)); single[0] = 5.0
    np.testing.assert_allclose(clip_with_carry(single, 2.0)[:, 0], [2, 2, 1, 0, 0, 0])


def test_filter_turns_carry_into_static_clipping():
    x = pair_scm(0.5, 0.3).sample(np.random.default_rng(4), 5000)
    y = clip_with_carry(x, 3.0)
    keep = after_limit_filter(np.abs(y) >= 3.0)
    assert 0 < (~keep).sum() < 1500
    np.testing.assert_allclose(y[keep], clip_returns(x, 3.0)[keep])


@pytest.mark.parametrize("alpha,beta", [(2.5, 0.4), (3.0, 0.3), (3.0, 0.75), (2.0, 0.5)])
def test_carry_formula_equals_direct_sum(alpha, beta):
    m = np.arange(1.0, 2_000_000)
    zeta = (m**-alpha).sum()
    lost = np.clip((m + 1) ** -alpha - beta**alpha * m**-alpha, 0, None).sum() / zeta
    assert carry_limit_coefficients(beta, 0.2, alpha)[0] == pytest.approx(1 - lost / 2, abs=1e-5)


def test_carry_formula_has_no_loss_when_effect_is_as_volatile():
    assert carry_limit_coefficients(1.0, 0.5, 3.0)[0] == 1
    with pytest.raises(ValueError):
        carry_limit_coefficients(1.2, 0.5, 3.0)


def test_reversal_boundary_separates_signs():
    star = carry_reversal_sigma(0.4, 2.5)[0]
    below, above = (carry_limit_coefficients(0.4, star * s, 2.5) for s in (0.9, 1.1))
    assert below[0] < below[1] and above[0] > above[1]


def test_counterexample():
    """Phản ví dụ của notebook 04: đúng khi không có biên độ, sai khi có, đúng lại khi lọc."""
    table = success_table(order_recovery(pair_scm(0.4, 0.15, 2.5), 4.0, {10_000: 80}))[10_000]
    assert table[RAW] > 0.9 and table[CARRY] < 0.15 and table[FILTERED] > 0.8


def test_aggregate_sums_blocks():
    assert aggregate(np.arange(7.0)[:, None], 3)[:, 0].tolist() == [3, 12]


def test_tail_index_correction_removes_censoring_bias():
    x = np.random.default_rng(5).pareto(2.5, 200_000) + 1
    limit = np.quantile(x, 0.97)
    y = np.minimum(x, limit)
    assert tail_index(y, 0.1, limit) == pytest.approx(2.5, rel=0.03)
    assert tail_index(y, 0.1) > 3.2


def test_ljung_box_detects_dependence():
    noise = np.random.default_rng(6).standard_normal(3000)
    assert ljung_box(noise) > 0.01
    assert ljung_box(np.convolve(noise, [1, 0.5])) < 1e-6


def test_block_bootstrap_shape_and_continuity():
    index = block_bootstrap(100, 7, 10, np.random.default_rng(7))
    assert index.shape == (7, 100) and index.min() >= 0 and index.max() < 100
    assert np.all((np.diff(index[:, :10], axis=1) - 1) % 100 == 0)


def test_detect_limits_requires_locked_close():
    days = pd.date_range("2020-01-01", periods=4)
    close = pd.DataFrame({"A": [10.0, 10.7, 11.44, 10.65]}, index=days)
    high = pd.DataFrame({"A": [10.0, 10.7, 11.5, 11.4]}, index=days)
    low = pd.DataFrame({"A": [10.0, 10.1, 10.9, 10.65]}, index=days)
    found = detect_limits(close, high, low)
    assert found.ceiling["A"].tolist() == [True, False, False]
    assert found.floor["A"].tolist() == [False, False, True]
    assert found.censored["A"].tolist() == pytest.approx([0.07, 0.0691589, -0.07], abs=1e-6)


def test_factor_placebo_matches_hit_rates():
    loading, rate = np.array([0.3, 0.6, 0.8]), np.array([0.01, 0.03, 0.06])
    y = factor_placebo(loading, rate, 2000, 20, 2.5)
    at_limit = np.abs(y) >= np.abs(y).max(axis=(0, 1)) * (1 - 1e-12)
    np.testing.assert_allclose(at_limit.mean(axis=(0, 1)), rate, rtol=0.02)


def test_quadrature_stable_for_many_nodes():
    coarse, fine = (censored_pair_coefficients(0.4, 0.15, 4.0, 2.5, nodes=m) for m in (300, 1200))
    assert fine.forward == pytest.approx(coarse.forward, abs=1e-3)
    assert fine.backward == pytest.approx(coarse.backward, abs=1e-3)
