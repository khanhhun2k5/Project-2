"""Test các phương pháp bổ sung theo Gnecco và cộng sự (2021): SID, thí nghiệm so sánh,
Γ theo k, chiều thời gian, ξ GPD và các thống kê cực trị của EDA bước 4e."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, rankdata

from src import eda_stats
from src.causal import benchmark as bm
from src.causal.ease import compute_caus_order
from src.causal.sid import (complete_dag_from_order, d_separated, sid_order,
                            structural_intervention_distance)
from src.causal.simulation import random_coeff, random_dag
from src.tail import gpd_fit, gpd_table, intervals_overlap

CHAIN = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])


# ------------------------------------------------------------------ SID
class TestSID:
    def test_identity_and_true_order_zero(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            dag = random_dag(7, 0.4, rng)
            assert structural_intervention_distance(dag, dag) == 0
            assert sid_order(dag, compute_caus_order(dag)) == 0             # mọi thứ tự topo đều đúng

    def test_chain_hand_computed(self) -> None:
        assert sid_order(CHAIN, [2, 1, 0], normalize=False) == 6          # đảo ngược: sai mọi cặp
        assert structural_intervention_distance(CHAIN, np.zeros((3, 3), int)) == 3

    def test_empty_truth_any_order_zero(self) -> None:
        assert sid_order(np.zeros((5, 5), int), [4, 2, 0, 1, 3]) == 0

    def test_normalized_in_unit_interval(self) -> None:
        rng = np.random.default_rng(1)
        dag = random_dag(6, 0.5, rng)
        v = sid_order(dag, rng.permutation(6))
        assert 0 <= v <= 1

    def test_matches_linear_gaussian_effects(self) -> None:
        """Kiểm chứng độc lập: trong SCM tuyến tính Gauss với hệ số tổng quát, H suy đúng
        p(x_j | do x_i) ⇔ hệ số điều chỉnh theo Pa_H(i) bằng hiệu ứng tổng (I − B)^{-1}."""
        rng = np.random.default_rng(2)
        for _ in range(25):
            p = 5
            g = random_dag(p, 0.5, rng)
            h = random_dag(p, 0.5, rng)
            adj = random_coeff(g, rng)
            total = np.linalg.inv(np.eye(p) - adj)                          # total[i, j] = hiệu ứng i → j
            cov = total.T @ total                                           # nhiễu chuẩn tắc
            wrong = 0
            for i in range(p):
                z = list(np.flatnonzero(h[:, i]))
                for j in range(p):
                    if j == i:
                        continue
                    if j in z:
                        est = 0.0
                    else:
                        idx = [i] + z
                        est = np.linalg.solve(cov[np.ix_(idx, idx)], cov[idx, j])[0]
                    wrong += not np.isclose(est, total[i, j], atol=1e-8)
            assert structural_intervention_distance(g, h) == wrong

    def test_d_separation_collider(self) -> None:
        coll = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]])                 # 0 → 2 ← 1
        assert d_separated(coll, 0, 1, set())
        assert not d_separated(coll, 0, 1, {2})

    def test_rejects_cycle_and_bad_order(self) -> None:
        with pytest.raises(ValueError, match="chu trình"):
            structural_intervention_distance(np.array([[0, 1], [1, 0]]), np.zeros((2, 2), int))
        with pytest.raises(ValueError):
            complete_dag_from_order([0, 0, 1])


# ------------------------------------------------------------------ thí nghiệm theo bài báo
def test_method_benchmark_small_grid() -> None:
    res = bm.run_method_benchmark(ns=(600,), ps=(4,), n_reps=2, seed=3)
    assert set(res["method"]) == set(bm.METHODS) and set(res["setting"]) == set(bm.SETTINGS)
    assert res["sid"].between(0, 1).all()
    lin = res[(res["setting"] == "linear") & (res["method"] == "ease")]
    assert lin["sid"].mean() < 0.3


def test_uniform_margins_invariance_of_ease() -> None:
    rng = np.random.default_rng(4)
    x, _ = bm.simulate_setting("linear", 2000, 5, rng, 1.5)
    assert np.array_equal(bm.ease_tail(x, 17, "both"), bm.ease_tail(bm.to_uniform_margins(x), 17, "both"))


def test_k_sweep_and_unknown_method() -> None:
    res = bm.run_k_exponent_sweep(ns=(500,), ps=(4,), alphas=(1.5,), nus=(0.3, 0.5), n_reps=2)
    assert set(res["nu"]) == {0.3, 0.5} and res["sid"].between(0, 1).all()
    with pytest.raises(ValueError, match="không tồn tại"):
        bm.run_method_benchmark(ns=(300,), ps=(3,), n_reps=1, methods=("xyz",))


def test_tail_matrix_lower_is_upper_of_negative() -> None:
    x = np.random.default_rng(5).standard_t(2, (500, 3))
    np.testing.assert_allclose(bm.tail_matrix(x, 20, "lower"), bm.tail_matrix(-x, 20, "upper"))
    with pytest.raises(ValueError):
        bm.tail_matrix(x, 20, "middle")


def test_tail_coeff_path_shape_and_ci() -> None:
    rng = np.random.default_rng(6)
    e = rng.standard_t(1.5, (1500, 3))
    df = pd.DataFrame({"A": e[:, 0], "B": 0.8 * e[:, 0] + e[:, 1], "C": e[:, 2]})
    res = bm.tail_coeff_path(df, [("A", "B")], nus=(0.4,), tails=("both", "upper"), n_boot=30, seed=1)
    assert len(res) == 2 * 3                                              # 2 đuôi × (thuận, nghịch, hiệu)
    fwd = res[(res["direction"] == "forward") & (res["tail"] == "both")].iloc[0]
    bwd = res[(res["direction"] == "backward") & (res["tail"] == "both")].iloc[0]
    assert fwd["gamma"] > bwd["gamma"]                                    # A là nguyên nhân của B
    assert (res["ci_low"] <= res["ci_high"]).all()


def test_bootstrap_sid_path() -> None:
    rng = np.random.default_rng(7)
    x, dag = bm.simulate_setting("linear", 1500, 4, rng, 1.5)
    res = bm.bootstrap_sid_path(pd.DataFrame(x), dag, nus=(0.3, 0.4), n_boot=5, seed=1)
    assert list(res["nu"]) == [0.3, 0.4] and (res["ci_low"] <= res["ci_high"]).all()


def test_time_direction_ar_positive_control() -> None:
    x = bm.simulate_ar(4000, [0.6, 0.2], 1.5, np.random.default_rng(8))
    out = bm.time_direction(x, n_lags=4)
    assert out["kendall_tau"] > 0.8 and out["mean_asymmetry"] > 0
    lag = bm.lagged_matrix(np.arange(100.0), 3)
    assert np.array_equal(lag[0], [3, 2, 1, 0])                          # cột ℓ = X_{t−ℓ}
    with pytest.raises(ValueError, match="quá ngắn"):
        bm.lagged_matrix(np.arange(20.0), 6)


# ------------------------------------------------------------------ GPD
def test_gpd_recovers_shape() -> None:
    rng = np.random.default_rng(9)
    x = rng.standard_t(3, 20000)                                           # ξ = 1/3
    fit = gpd_fit(x, 0.95, "upper")
    assert fit["xi"] == pytest.approx(1 / 3, abs=2.5 * fit["xi_se"] + 0.05)
    assert fit["xi_significant"]
    bounded = gpd_fit(rng.uniform(-1, 1, 20000), 0.95, "lower")           # đuôi bị chặn ⇒ ξ < 0
    assert bounded["xi"] < -0.5
    with pytest.raises(ValueError):
        gpd_fit(np.arange(100.0), 0.95)


def test_gpd_table_and_overlap() -> None:
    rng = np.random.default_rng(10)
    df = pd.DataFrame(rng.standard_t(3, (8000, 3)), columns=list("abc"))
    tab = gpd_table(df)
    assert len(tab) == 6 and set(tab["tail"]) == {"upper", "lower"}
    assert intervals_overlap(tab)


# ------------------------------------------------------------------ EDA 4e
def test_chi_curve_independence_and_comonotone() -> None:
    rng = np.random.default_rng(11)
    x = pd.Series(rng.standard_t(3, 20000))
    ind = eda_stats.chi_curve(x, pd.Series(rng.standard_t(3, 20000)), np.array([0.9]))
    assert ind["chi"].iloc[0] == pytest.approx(0.1, abs=0.02)
    same = eda_stats.chi_curve(x, x * 2, np.array([0.95]), tail="upper")
    assert same["chi"].iloc[0] == pytest.approx(1.0)


def test_chi_matrix_coexceedance_extremogram_rolling() -> None:
    rng = np.random.default_rng(12)
    idx = pd.bdate_range("2015-01-01", periods=1500)
    f = rng.standard_t(3, 1500)
    df = pd.DataFrame({c: f + rng.standard_t(3, 1500) for c in "abcd"}, index=idx)
    m = eda_stats.chi_matrix(df, 0.95)
    assert np.isnan(np.diag(m.to_numpy())).all() and (m.fillna(0).to_numpy() >= 0).all()
    coex = eda_stats.coexceedance_counts(df, 0.05)
    assert coex["ty_le_quan_sat"].sum() == pytest.approx(1.0)
    assert coex.loc[coex["so_ma"] == 4, "ty_le_quan_sat"].iloc[0] > coex.loc[coex["so_ma"] == 4, "ty_le_doc_lap"].iloc[0]
    ex_ = eda_stats.extremogram(df["a"], 5)
    assert len(ex_) == 5 and ex_["rho"].between(0, 1).all()
    roll = eda_stats.rolling_hill_alpha(df["a"], window=500, step=100)
    assert len(roll) > 0 and (roll > 0).all()


def test_consensus_dag_transitive_reduction() -> None:
    from src.pipeline_ease import consensus_dag
    prec = pd.DataFrame([[np.nan, 1, 1], [0, np.nan, 1], [0, 0, np.nan]])
    assert consensus_dag(prec, 0.8).tolist() == [[0, 1, 0], [0, 0, 1], [0, 0, 0]]   # bỏ cạnh 0 → 2
    with pytest.raises(ValueError):
        consensus_dag(pd.DataFrame([[np.nan, 0.5], [0.5, np.nan]]), 0.5)


def test_consensus_dag_cycle_at_08_resolved_by_order() -> None:
    """5 phép xoay vòng của 0..4 ⇒ P(i trước i+1 mod 5) = 0.8: chu trình ở ngưỡng 0.8."""
    from src.causal.ease import precedence_matrix
    from src.pipeline_ease import consensus_dag
    boots = np.array([np.roll(np.arange(5), -r) for r in range(5)])
    prec = pd.DataFrame(precedence_matrix(boots))
    with pytest.raises(ValueError, match="chu trình"):
        consensus_dag(prec, 0.8)
    dag = consensus_dag(prec, 0.8, order=np.arange(5))
    assert np.all(np.triu(dag) == dag)                                    # khớp thứ tự ⇒ không chu trình


def test_lagged_matrix_does_not_bridge_gaps() -> None:
    s = pd.Series([1.0, 2.0, np.nan, 4.0] + list(range(5, 105)))
    lag = bm.lagged_matrix(s, 2)
    assert not any((row[0] == 4.0) or (row[1] == 4.0 and row[2] == 2.0) for row in lag)


# ---------------------------------------------------------------- Rank PC: pdag2dag không được treo
def test_pdag2dag_guard_matches_library_when_it_terminates():
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.PDAG2DAG import pdag2dag
    n_ok = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x, _ = bm.simulate_setting("linear", 400, 5, rng, 2.0)
        cg = pc(norm.ppf(rankdata(x, axis=0) / (x.shape[0] + 1)), 5e-4, "fisherz", show_progress=False)
        try:
            mine = bm._pdag2dag(cg.G).graph
        except RuntimeError:
            continue
        np.testing.assert_array_equal(mine, pdag2dag(cg.G).graph)
        n_ok += 1
    assert n_ok >= 8


def test_rank_pc_does_not_hang_on_unextendable_cpdag():
    rng = np.random.default_rng(1)
    x, _ = bm.simulate_setting("hidden_confounders", 500, 4, rng, 1.5)       # từng làm pdag2dag gốc lặp vô hạn
    for m in ("ease", "ica_lingam", "pairwise_lingam"):
        bm.METHODS[m](x, rng)
    dag = bm.method_rank_pc(x, rng)
    assert dag.shape == (4, 4) and set(np.unique(dag)) <= {0, 1}
