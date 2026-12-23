import numpy as np
import pytest

from src.causal_tail import ancestral_errors, ease_order, tail_coefficients
from src.scm import HeavyTailedSCM, pair_scm

RNG = np.random.default_rng(0)


def naive_literal(x, k, both):
    """Cài đặt trực tiếp công thức (8), vòng lặp từng cặp, làm chuẩn đối chiếu."""
    n, p = x.shape
    out = np.full((p, p), np.nan)
    cdf = np.array([[np.mean(x[:, j] <= x[i, j]) for j in range(p)] for i in range(n)])
    for a in range(p):
        for b in range(p):
            if a == b:
                continue
            m = k // 2 if both else k
            top = x[:, a] > np.sort(x[:, a])[n - m - 1]
            if both:
                low = x[:, a] < np.sort(x[:, a])[m]
                g = np.abs(2 * cdf[:, b] - 1)
                out[a, b] = (g[top].sum() + g[low].sum()) / (2 * m)
            else:
                out[a, b] = cdf[top, b].sum() / m
    return out


@pytest.mark.parametrize("both", [True, False])
@pytest.mark.parametrize("rounded", [True, False])
def test_literal_matches_direct_formula(both, rounded):
    x = RNG.standard_t(3, (200, 4))
    x = np.round(x) if rounded else x
    np.testing.assert_allclose(tail_coefficients(x, 20, both_tails=both), naive_literal(x, 20, both))


def test_all_tie_rules_agree_without_ties():
    x = RNG.standard_t(3, (500, 3))
    base = tail_coefficients(x, 30)
    for ties in ("first", "random", "group"):
        np.testing.assert_allclose(tail_coefficients(x, 30, ties=ties), base, atol=2 / 500)


def test_batch_equals_loop():
    x = np.round(RNG.standard_t(3, (5, 300, 3)), 1)
    for ties in ("literal", "first", "group"):
        batch = tail_coefficients(x, 20, ties=ties)
        np.testing.assert_allclose(batch, np.stack([tail_coefficients(s, 20, ties=ties) for s in x]))
        np.testing.assert_array_equal(ease_order(batch), np.stack([ease_order(g) for g in batch]))


def test_invariant_under_strictly_increasing_maps_but_not_clipping():
    x = pair_scm(0.5, 0.3).sample(RNG, 2000)
    base = tail_coefficients(x, 40)
    np.testing.assert_allclose(tail_coefficients(np.arctan(x), 40), base)
    assert not np.allclose(tail_coefficients(np.clip(x, -3, 3), 40), base, equal_nan=True)


def diamond():
    b = np.zeros((4, 4))
    b[1, 0], b[2, 0], b[3, 1], b[3, 2] = 0.8, -0.6, 0.7, 0.5
    return HeavyTailedSCM(b, np.ones(4), 1.5)


def test_ease_recovers_order_from_population_matrix():
    model = diamond()
    for _ in range(20):
        perm = RNG.permutation(4)
        order = perm[ease_order(model.tail_matrix()[np.ix_(perm, perm)])]
        assert ancestral_errors(order, model.ancestors) == 0


def test_ancestral_errors_counts_reversed_pairs():
    ancestors = np.triu(np.ones((3, 3), bool), 1)
    assert ancestral_errors(np.array([0, 1, 2]), ancestors) == 0
    assert ancestral_errors(np.array([2, 1, 0]), ancestors) == 1
    assert ancestral_errors(np.array([1, 0, 2]), ancestors) == pytest.approx(1 / 3)


def test_estimator_converges_to_lemma_2():
    model = diamond()
    estimate = tail_coefficients(model.sample(np.random.default_rng(1), 400_000), 1000)
    np.testing.assert_allclose(estimate, model.tail_matrix(), atol=0.05)


@pytest.mark.parametrize("k", [0, 1, 200])
def test_invalid_k_rejected(k):
    with pytest.raises(ValueError):
        tail_coefficients(np.zeros((100, 2)), k)


def test_nan_rejected():
    with pytest.raises(ValueError, match="NaN"):
        tail_coefficients(np.full((100, 2), np.nan), 10)
