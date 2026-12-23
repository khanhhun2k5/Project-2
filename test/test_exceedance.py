"""Hệ số Θ: đối chiếu với cách đếm trực tiếp, tính bất biến với biên độ, và giới hạn lý thuyết."""
import numpy as np
import pytest

from src.causal_tail import ancestral_errors, ease_order
from src.diagnostics import block_bootstrap
from src.exceedance import (
    bootstrap_theta, contrast_order, exceedance_coefficients, fresh_days, shared_shock_fraction,
)
from src.scm import (
    HeavyTailedSCM, clip_returns, clip_with_carry, exceedance_pair_coefficients, limited_market, pair_scm,
)


def diamond(alpha=1.5):
    b = np.zeros((4, 4))
    b[1, 0], b[2, 0], b[3, 1], b[3, 2] = 0.8, -0.6, 0.7, 0.5
    return HeavyTailedSCM(b, np.ones(4), alpha)


def direct_count(x, fresh, high, moderate):
    """Định nghĩa viết bằng vòng lặp từng cặp, từng phiên."""
    n, p = x.shape
    out = np.full((p, p), np.nan)
    for j in range(p):
        for k in range(p):
            if j != k:
                days = [t for t in range(n) if fresh[t, j] and fresh[t, k] and abs(x[t, j]) >= high[j]]
                out[j, k] = np.mean([abs(x[t, k]) > moderate[k] for t in days])
    return out


def test_matches_direct_count():
    y = clip_with_carry(diamond().sample(np.random.default_rng(0), 600), 6.0)
    estimate = exceedance_coefficients(y, 6.0)
    fresh = fresh_days(np.abs(y) >= 6.0)
    np.testing.assert_allclose(estimate.theta, direct_count(y, fresh, estimate.high * (1 - 1e-12), estimate.moderate),
                               rtol=1e-6)


def test_observed_prices_give_exactly_the_latent_value():
    """Mệnh đề 7: cùng ngưỡng, cùng phiên thì đếm trên Y và trên lợi suất tiềm ẩn X ra cùng một số."""
    latent = diamond().sample(np.random.default_rng(1), 3000)
    y = clip_with_carry(latent, 8.0)
    fresh = fresh_days(np.abs(y) >= 8.0)
    assert 0 < (~fresh).sum()
    seen = exceedance_coefficients(y, 8.0)
    np.testing.assert_allclose(seen.theta, direct_count(latent, fresh, seen.high, seen.moderate), rtol=1e-6)


def test_same_estimate_for_every_band_above_the_threshold():
    x = diamond().sample(np.random.default_rng(2), 4000)
    free = exceedance_coefficients(x, fresh=np.ones_like(x, bool))
    for limit in (free.high.max() * 1.001, 50.0):
        static = exceedance_coefficients(clip_returns(x, limit), limit, fresh=np.ones_like(x, bool))
        np.testing.assert_array_equal(static.theta, free.theta)


def test_threshold_is_capped_at_band_and_uses_every_hit():
    x = clip_returns(pair_scm(0.5, 0.5).sample(np.random.default_rng(3), 2000), 1.5)
    estimate = exceedance_coefficients(x, 1.5, fresh=np.ones_like(x, bool))
    assert estimate.high[0] == pytest.approx(1.5)
    assert estimate.shocks[0, 1] == (np.abs(x[:, 0]) >= 1.5).sum()


def test_batch_equals_loop():
    x = diamond().sample(np.random.default_rng(4), 500, 6)
    y = clip_with_carry(x, 6.0)
    batch = exceedance_coefficients(y, 6.0).theta
    np.testing.assert_array_equal(batch, np.stack([exceedance_coefficients(s, 6.0).theta for s in y]))
    np.testing.assert_array_equal(contrast_order(batch), np.stack([contrast_order(t) for t in batch]))


@pytest.mark.parametrize("level", [0.3, 0.5, 0.7])
def test_converges_to_function_of_beta(level):
    model = diamond()
    x = model.sample(np.random.default_rng(5), 1_000_000)
    estimate = exceedance_coefficients(x, tail=0.001, level=level).theta
    np.testing.assert_allclose(estimate, model.exceedance_limit(level), atol=0.05)
    np.testing.assert_allclose(shared_shock_fraction(model.exceedance_limit(level), level), model.shared_shock_matrix())


def test_limit_at_median_equals_original_coefficient():
    np.testing.assert_allclose(diamond().exceedance_limit(0.5), diamond().tail_matrix())


def test_quadrature_matches_simulation_under_carry():
    model = pair_scm(0.4, 0.5, 2.5)
    y = clip_with_carry(model.sample(np.random.default_rng(6), 20_000, 40), 5.0)
    theta = exceedance_coefficients(y, 5.0).theta.mean(axis=0)
    assert (theta[0, 1], theta[1, 0]) == pytest.approx(exceedance_pair_coefficients(0.4, 0.5, 0.05, alpha=2.5), abs=0.005)


def test_quadrature_reaches_the_limit():
    limit = pair_scm(0.4, 0.5, 2.5).exceedance_limit()
    assert exceedance_pair_coefficients(0.4, 0.5, 1e-6, alpha=2.5) == pytest.approx((limit[0, 1], limit[1, 0]), abs=2e-3)


@pytest.mark.parametrize("order_rule", [ease_order, contrast_order])
def test_order_recovered_from_population_matrix(order_rule):
    rng, model = np.random.default_rng(7), diamond()
    for _ in range(20):
        perm = rng.permutation(4)
        order = perm[order_rule(model.exceedance_limit()[np.ix_(perm, perm)])]
        assert ancestral_errors(order, model.ancestors) == 0


def test_repairs_the_counterexample_of_notebook_04():
    x = pair_scm(0.4, 0.15, 2.5).sample(np.random.default_rng(8), 10_000, 60)
    theta = exceedance_coefficients(clip_with_carry(x, 4.0), 4.0).theta
    assert (theta[:, 0, 1] > theta[:, 1, 0]).mean() > 0.95


def test_limited_market_reduces_to_carry_model():
    x = diamond().sample(np.random.default_rng(9), 300)
    np.testing.assert_allclose(limited_market(x, np.eye(4), 4.0), clip_with_carry(x, 4.0))
    np.testing.assert_allclose(limited_market(x, np.eye(4), 4.0, carry=False), clip_returns(x, 4.0))
    assert np.abs(limited_market(x, np.eye(4), 4.0, momentum=0.3)).max() <= 4.0


def test_bootstrap_uses_days_filtered_on_original_series():
    y = clip_with_carry(diamond().sample(np.random.default_rng(10), 800), 6.0)
    identity = np.tile(np.arange(800), (3, 1))
    np.testing.assert_array_equal(bootstrap_theta(y, 6.0, identity)[0], exceedance_coefficients(y, 6.0).theta)
    draws = bootstrap_theta(y, 6.0, block_bootstrap(800, 60, 20, np.random.default_rng(0)))
    assert draws.shape == (60, 4, 4) and draws[:, 0, 1].std() < 0.2


@pytest.mark.parametrize("options", [{"tail": 0}, {"tail": 0.6}, {"level": 1.0}])
def test_invalid_thresholds_rejected(options):
    with pytest.raises(ValueError):
        exceedance_coefficients(np.random.default_rng(0).normal(size=(100, 2)), **options)


def test_nan_and_too_narrow_band_rejected():
    with pytest.raises(ValueError, match="NaN"):
        exceedance_coefficients(np.full((100, 2), np.nan))
    x = np.random.default_rng(0).normal(size=(500, 2))
    with pytest.raises(ValueError, match="chạm biên"):
        exceedance_coefficients(clip_returns(x, 0.1), 0.1, fresh=np.ones_like(x, bool))
