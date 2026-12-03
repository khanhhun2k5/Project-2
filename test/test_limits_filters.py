"""Các bước notebook 04 (bộ lọc) và 05 (biên độ giá): hàm lõi không cần dữ liệu thật."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.causal.ease import causal_tail_matrix
from src.ease import steps_filters as sf
from src.ease import steps_limits as sl


@pytest.fixture(scope="module")
def scm():
    rng = np.random.default_rng(0)
    e = rng.standard_t(3, (2000, 4))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    x[:, 1] = 0.8 * x[:, 0] + e[:, 1]
    x[:, 2] = 0.6 * x[:, 1] + e[:, 2]
    x[:, 3] = 0.5 * x[:, 0] + 0.5 * x[:, 2] + e[:, 3]
    return pd.DataFrame(x, columns=list("ABCD"))


def test_first_ties_match_causal_tail_matrix(scm):
    clipped = scm.clip(lower=scm.quantile(0.02), axis=1)
    for df in (scm, clipped):
        np.testing.assert_allclose(sl.gamma_lower_matrix(df, ties="first"), causal_tail_matrix(df, tail="lower"),
                                   equal_nan=True)


def test_tie_rules_agree_without_ties(scm):
    a = sl.gamma_lower_matrix(scm, ties="first")
    for t in ("average", "random"):
        np.testing.assert_allclose(sl.gamma_lower_matrix(scm, ties=t), a, equal_nan=True)
    with pytest.raises(ValueError):
        sl.lower_ranks(scm, "max")


def test_random_ties_independent_across_columns():
    x = np.repeat(np.r_[np.full(30, -1.0), np.arange(70.0)][:, None], 2, axis=1)   # hai cột hoà giống hệt
    r = sl.lower_ranks(x, "random", np.random.default_rng(1))
    assert sorted(r[:30, 0]) == list(range(71, 101))             # khối hoà vẫn chiếm đúng các hạng lớn nhất
    assert not np.array_equal(r[:30, 0], r[:30, 1])             # nhưng phá hoà khác nhau giữa hai cột


def test_average_ties_hand_computed():
    # n=10, k=3: X0 có khối hoà 4 phiên ở đuôi trái (hạng 7..10, trung bình 8.5) vắt qua ngưỡng n-k=7
    # => mỗi phiên trọng số 3/4, tổng 3 = k. X1 = 0..9 => hạng của -X1 = 10, 9, ..., 1.
    x = np.c_[[-5, -5, -5, -5, 1, 2, 3, 4, 5, 6], np.arange(10.0)].astype(float)
    g = sl.gamma_lower_matrix(x, k=3, ties="average")
    assert g[0, 1] == pytest.approx(0.75 * (10 + 9 + 8 + 7) / 30)
    # X1 không hoà: 3 phiên lỗ nhất là t=0,1,2, đều thuộc khối sàn của X0 (hạng trung bình 8.5)
    assert g[1, 0] == pytest.approx(3 * 8.5 / 30)


def test_gamma_lower_rejects_bad_input(scm):
    with pytest.raises(ValueError):
        sl.gamma_lower_matrix(scm, k=0)
    bad = scm.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        sl.gamma_lower_matrix(bad)


def test_censor_floor_sets_common_value(scm):
    floor = pd.DataFrame(False, index=scm.index, columns=scm.columns)
    floor.iloc[[0, 5], 1] = True
    out = sl.censor_floor(scm, floor)
    assert np.all(out.iloc[[0, 5], 1] == np.log1p(-0.0675))
    pd.testing.assert_frame_equal(out.drop(index=[0, 5]), scm.drop(index=[0, 5]))
    assert out.iloc[[0, 5], [0, 2, 3]].equals(scm.iloc[[0, 5], [0, 2, 3]])


def test_real_data_baselines_small(scm):
    from src.causal.benchmark import real_data_baselines
    res = real_data_baselines(scm.iloc[:500], methods=("ease", "ica_lingam", "random"), n_boot=2, n_jobs=1)
    sb = res["sid_between"]
    assert list(sb.index) == ["ease", "ica_lingam", "random"] and np.allclose(np.diag(sb), 0)
    assert set(res["stability"]["method"]) <= set(sb.index) and res["stability"]["sid_vs_full"].between(0, 1).all()


def test_tie_sensitivity_detects_ties(scm):
    k = int(np.floor(len(scm) ** 0.4))
    clipped = scm.clip(lower=scm.quantile(k / len(scm) * 1.5), axis=1)     # cả tập cực trị trái bị hoà
    res = sl.tie_sensitivity(clipped, n_random=30)
    assert res["tau_random"].size == 30 and np.nanmax(res["diff"]) > 0
    clean = sl.tie_sensitivity(scm, n_random=5)
    assert np.all(clean["tau_random"] == 1.0)


def test_clipping_simulation_shape():
    sim = sl.simulate_clipping(400, 4, 3.0, clip_probs=(0.0, 0.05), n_reps=2, n_jobs=1)
    assert set(sim["ties"]) == {"first", "average", "random"} and len(sim) == 2 * 2 * 3
    assert sim["sid"].between(0, 1).all()


def test_build_variants_drops_limit_days(scm):
    idx = pd.bdate_range("2015-01-05", periods=len(scm))
    data = scm.set_axis(idx)
    floor = pd.DataFrame(False, index=idx, columns=data.columns)
    floor.iloc[:10, 0] = True
    v = sl.build_variants(data, data.iloc[::5], floor, floor & False)
    assert len(v["daily_no_limit"]) == len(data) - 10 and set(v) == {"daily_first", "daily_no_limit", "weekly"}


def test_common_order_drops_extra_nodes():
    assert sf.common_order(["F1", "B", "A", "C"], ["A", "B", "C"]) == ["B", "A", "C"]
    lo, hi = sf.limit_thresholds(0.0675)
    assert lo == pytest.approx(np.log(1 - 0.0675)) and hi == pytest.approx(np.log(1.0675))
