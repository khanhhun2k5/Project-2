import numpy as np
import pytest

from src.order_study import (
    ORIGINAL, PROPOSED, SCENARIOS, Scenario, coefficient_convergence, compare, simulate,
)
from src.scm import exceedance_pair_coefficients, pair_scm


@pytest.mark.parametrize("name", SCENARIOS)
def test_simulated_market_respects_its_scenario(name):
    scenario = SCENARIOS[name]
    y, ancestors = simulate(np.random.default_rng(0), scenario, 2000)
    assert y.shape == (2000, 8) and np.isfinite(y).all()
    assert ancestors.any() and not (ancestors & ancestors.T).any()
    if scenario.limited:
        hits = (np.abs(y) >= 1 - 1e-9).mean(axis=0)
        assert np.abs(y).max() <= 1 and hits.min() > 0 and hits.max() < 0.12


def test_comparison_is_reproducible_and_proposed_beats_original():
    runs = compare(Scenario(), 3473, 24)
    again = compare(Scenario(), 3473, 24, workers=2)
    assert runs.equals(again)
    success = runs.groupby("phương pháp")["đúng"].mean()
    assert success[PROPOSED] > success[ORIGINAL] + 0.2


def test_band_does_not_move_the_target_of_theta():
    runs = coefficient_convergence(pair_scm(0.4, 0.15, 2.5), 4.0, {20_000: 30})
    mean = runs.groupby(["hệ số", "dữ liệu"])[["xuôi", "ngược"]].mean()
    exact = exceedance_pair_coefficients(0.4, 0.15, 0.05, alpha=2.5)
    for data in ("không biên độ", "có biên độ"):
        assert tuple(mean.loc[("Θ", data)]) == pytest.approx(exact, abs=0.01)
    assert mean.loc[("Ψ", "có biên độ"), "xuôi"] < mean.loc[("Ψ", "có biên độ"), "ngược"]
