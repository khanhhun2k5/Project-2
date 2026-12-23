"""Khử nhân tố thị trường: tính bất biến với biên độ, ước lượng b, và khả năng tìm lại thứ tự."""
from dataclasses import replace

import numpy as np
import pytest

from src.causal_tail import ancestral_errors
from src.exceedance import contrast_order, exceedance_coefficients, fresh_days
from src.market_factor import adjusted_theta, bootstrap_adjusted_theta, market_beta, remove_market
from src.order_study import Scenario, simulate_with_market
from src.scm import clip_with_carry

LOADINGS = np.array([0.5, 1.0, 1.4])


def factor_sample(seed=0, n=6000):
    rng = np.random.default_rng(seed)
    market = rng.standard_t(2.5, n)
    return LOADINGS * market[:, None] + rng.standard_t(2.5, (n, 3)), market


def test_residual_events_equal_latent_events():
    """Mệnh đề 15: trên các phiên được dùng, phần riêng tính từ giá bị chặn khớp phần riêng tiềm ẩn."""
    latent, market = factor_sample()
    y = clip_with_carry(latent, 7.0)
    part = remove_market(y, market, 7.0)
    hidden = np.minimum(np.abs(latent - market[:, None] * part.beta), part.limit)
    seen = np.minimum(np.abs(part.residual), part.limit)
    used = part.usable
    assert (np.abs(y) >= 7.0)[used].any() and (~used).any()
    np.testing.assert_allclose(seen[used], hidden[used], atol=1e-9)


def test_beta_is_recovered_and_barely_moved_by_the_band():
    latent, market = factor_sample(1, 40_000)
    y = clip_with_carry(latent, 7.0)
    free = market_beta(latent, market, np.ones_like(latent, bool))
    banded = remove_market(y, market, 7.0).beta
    np.testing.assert_allclose(free, LOADINGS, atol=0.03)
    np.testing.assert_allclose(banded, LOADINGS, atol=0.03)


def test_beta_minimises_absolute_error():
    latent, market = factor_sample(2, 501)
    usable = np.ones_like(latent, bool)
    beta = market_beta(latent, market, usable)
    loss = lambda b: np.abs(latent - market[:, None] * b).sum(axis=0)
    for step in (-1e-3, 1e-3):
        assert (loss(beta) <= loss(beta + step) + 1e-9).all()


def test_adding_the_market_as_a_node_leaves_stock_pairs_unchanged():
    """Mệnh đề 13."""
    latent, market = factor_sample(3)
    y = clip_with_carry(latent, 7.0)
    joined = exceedance_coefficients(np.column_stack([market, y]), np.array([np.inf, 7.0, 7.0, 7.0])).theta
    np.testing.assert_array_equal(joined[1:, 1:], exceedance_coefficients(y, 7.0).theta)


def test_independent_stocks_fall_back_to_baseline():
    latent, market = factor_sample(4, 40_000)
    y = clip_with_carry(latent, 7.0)
    off = ~np.eye(3, dtype=bool)
    assert exceedance_coefficients(y, 7.0).theta[off].max() > 0.6
    np.testing.assert_allclose(adjusted_theta(y, market, 7.0)[off], 0.5, atol=0.04)


def test_missing_market_days_are_dropped_not_filled():
    latent, market = factor_sample(5)
    y = clip_with_carry(latent, 7.0)
    market[100:140] = np.nan
    part = remove_market(y, market, 7.0)
    assert not part.usable[100:140].any() and np.isfinite(part.residual).all()
    reference = adjusted_theta(y, market, 7.0, fresh=part.usable)
    y[100:140] = 3.0  # giá trị ở các phiên bị bỏ không được ảnh hưởng kết quả
    np.testing.assert_array_equal(adjusted_theta(y, market, 7.0, fresh=part.usable), reference)


def test_identity_bootstrap_equals_estimate():
    latent, market = factor_sample(6, 1500)
    y = clip_with_carry(latent, 7.0)
    draws = bootstrap_adjusted_theta(y, market, 7.0, np.tile(np.arange(1500), (2, 1)))
    np.testing.assert_array_equal(draws[0], adjusted_theta(y, market, 7.0))


def test_removal_restores_the_order_when_causality_exists():
    world = Scenario(variables=12, edge_probability=0.2)
    before, after = [], []
    for seed in range(8):
        y, market, ancestors = simulate_with_market(np.random.default_rng(seed), world, 3473)
        before.append(ancestral_errors(contrast_order(exceedance_coefficients(y, 1.0).theta), ancestors))
        after.append(ancestral_errors(contrast_order(adjusted_theta(y, market, 1.0)), ancestors))
    assert np.mean(after) < 0.12 < np.mean(before)


def test_world_without_edges_has_no_ancestors():
    y, market, ancestors = simulate_with_market(np.random.default_rng(0), replace(Scenario(), edge_probability=0.0), 500)
    assert y.shape == (500, 8) and market.shape == (500,) and not ancestors.any() and np.abs(y).max() <= 1


@pytest.mark.parametrize("room", [0, 1, 1.5])
def test_invalid_room_rejected(room):
    latent, market = factor_sample(7, 200)
    with pytest.raises(ValueError, match="room"):
        remove_market(latent, market, 7.0, room=room)
