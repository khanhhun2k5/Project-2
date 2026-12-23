import numpy as np
import pytest

from src.exceedance import contrast_order, fresh_days
from src.local_tail import local_coefficients, local_limit, local_scores, shock_counts


def chain(rng, n, b=1.0, alpha=3.0):
    """X0 → X1, X2 độc lập."""
    noise = rng.standard_t(alpha, (n, 3)) * 0.01
    return noise @ np.array([[1, b, 0], [0, 1, 0], [0, 0, 1.0]])


def everything(x):
    return np.ones(x.shape, bool)


def test_band_does_not_change_any_score():
    x = chain(np.random.default_rng(0), 4000)
    fresh = np.random.default_rng(1).random(x.shape) > 0.05
    limit = 1.2 * np.quantile(np.abs(x), 0.95, axis=0)
    free, banded = local_scores(x, fresh=fresh), local_scores(np.clip(x, -limit, limit), limit, fresh=fresh)
    assert np.array_equal(free.usable, banded.usable)
    below = ~(free.high >= limit)  # ngưỡng cú sốc nằm trong biên; ở các phiên khác, cú sốc = chạm biên
    assert below.mean() > 0.7
    assert np.array_equal(free.shock[below], banded.shock[below])
    assert np.array_equal(free.response, banded.response)


def test_response_is_invariant_even_when_shocks_reach_the_band():
    x = chain(np.random.default_rng(2), 3000)
    limit = np.quantile(np.abs(x), 0.9, axis=0)  # hẹp hơn ngưỡng 5%: cú sốc = chạm biên
    free, banded = local_scores(x, fresh=everything(x)), local_scores(np.clip(x, -limit, limit), limit, fresh=everything(x))
    both = banded.usable
    assert both.sum() > 0.9 * free.usable.sum()
    assert np.array_equal(free.response[both], banded.response[both])
    hit = np.abs(x) >= limit
    assert np.array_equal(banded.shock[both & (banded.high >= limit * (1 - 1e-8))], hit[both & (banded.high >= limit * (1 - 1e-8))])


def test_thresholds_only_use_the_past():
    x = chain(np.random.default_rng(3), 1200)
    later = x.copy()
    later[900:] *= 50
    a, b = local_scores(x, fresh=everything(x)), local_scores(later, fresh=everything(x))
    for name in ("shock", "response", "high", "usable"):
        assert np.array_equal(getattr(a, name)[:900], getattr(b, name)[:900], equal_nan=True)
    assert np.array_equal(a.high[900], b.high[900])


def test_matches_a_direct_loop():
    rng = np.random.default_rng(4)
    x = chain(rng, 500)
    fresh = rng.random(x.shape) > 0.1
    window, tail, cap = 60, 0.1, 0.7
    got = local_coefficients(local_scores(x, fresh=fresh, window=window, tail=tail, cap=cap))
    size = np.abs(x)
    def score(t, j):
        past = size[:t, j][fresh[:t, j]][-window:]
        if not fresh[t, j] or len(past) < window:
            return None
        return size[t, j] >= np.sort(past)[window - 6], min((past < size[t, j]).mean() / cap, 1)
    for j in range(3):
        for k in range(3):
            if j == k:
                assert np.isnan(got[j, k])
                continue
            kept = [score(t, k)[1] for t in range(500) if score(t, j) and score(t, k) and score(t, j)[0]]
            assert got[j, k] == pytest.approx(np.mean(kept))


def test_known_values():
    x = chain(np.random.default_rng(5), 400_000)
    value = local_coefficients(local_scores(x, fresh=everything(x), tail=0.004, cap=0.8))
    assert value[0, 2] == pytest.approx(0.6, abs=0.02)            # không liên quan: 1 − q̄/2
    assert value[0, 1] > 0.98                                     # tổ tiên → 1
    assert value[1, 0] == pytest.approx(local_limit(0.5), abs=0.03)  # một nửa cú sốc của X1 đến từ X0
    assert contrast_order(value)[0] != 1


def test_scale_changes_do_not_create_direction():
    """Hai chuỗi độc lập cùng đổi thang mạnh: ngưỡng cục bộ giữ hệ số gần mức không liên quan."""
    x = np.random.default_rng(6).standard_t(4, (40_000, 2)) * np.repeat([1.0, 4.0], 20_000)[:, None]
    local = local_coefficients(local_scores(x, fresh=everything(x)))
    assert np.allclose(local[[0, 1], [1, 0]], 0.6, atol=0.03)


def test_rows_batches_agree_with_single_calls():
    x = chain(np.random.default_rng(7), 1500)
    scores = local_scores(x, fresh=everything(x))
    rows = np.random.default_rng(8).integers(0, 1500, (3, 1500))
    batch = local_coefficients(scores, rows)
    assert np.allclose(batch[1], local_coefficients(scores, rows[1]), equal_nan=True)
    assert shock_counts(scores)[0, 1] == scores.shock[:, 0].sum()


@pytest.mark.parametrize("bad", [dict(window=2000), dict(tail=0.3), dict(cap=1.0)])
def test_bad_input_is_rejected(bad):
    x = chain(np.random.default_rng(9), 1000)
    with pytest.raises(ValueError):
        local_scores(x, fresh=everything(x), **bad)


def test_nan_is_rejected():
    x = chain(np.random.default_rng(9), 1000)
    x[3, 1] = np.nan
    with pytest.raises(ValueError):
        local_scores(x, fresh=everything(x))


def test_day_after_a_hit_is_unusable():
    x = np.clip(chain(np.random.default_rng(10), 3000), -0.02, 0.02)
    hits = np.abs(x) >= 0.02 * (1 - 1e-9)
    scores = local_scores(x, 0.02, fresh=fresh_days(hits))
    assert not (scores.usable[1:] & hits[:-1]).any()
