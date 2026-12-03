"""Test EASE, tiện ích đồ thị, mô phỏng và các chẩn đoán giả định (dữ liệu có đáp án biết trước)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.causal import (ancestral_inversion_rate, causal_tail_coeff, causal_tail_matrix,
                        compute_ancestral_distance, compute_caus_order, ease, ease_order_from_matrix,
                        get_ancestors, order_agreement, precedence_matrix)
from src.causal import diagnostics as dg
from src.causal import experiments as ex
from src.causal.simulation import (SCENARIOS, broken_hockeystick, linear_scm, random_dag,
                                   simulate_scenario)


# ------------------------------------------------------------ hệ số đuôi
class TestCausalTailCoeff:
    def test_hand_computed_one_tail(self) -> None:
        # n = 5, k = 2: hai quan sát lớn nhất của v1 là hàng 4, 5 → hạng v2 = 5, 1
        v1 = np.array([1, 2, 3, 4, 5.0])
        v2 = np.array([2, 3, 4, 5, 1.0])
        assert causal_tail_coeff(v1, v2, k=2, both_tails=False) == pytest.approx((5 + 1) / (2 * 5))

    def test_hand_computed_two_tails(self) -> None:
        # k = 2: lấy hạng 1 và 5 của v1 → hàng 1, 5; hạng v2 = 2, 1; Σ 2|r−3| = 2 + 4
        v1 = np.array([1, 2, 3, 4, 5.0])
        v2 = np.array([2, 3, 4, 5, 1.0])
        assert causal_tail_coeff(v1, v2, k=2, both_tails=True) == pytest.approx(6 / 10)

    def test_lower_tail_is_mirrored_upper(self) -> None:
        # Gamma^L(X1, X2) = Gamma(-X1, -X2): k = 2 -> hai giá trị nhỏ nhất của v1 (hàng 0, 1); hạng của -v2 = 4, 3
        v1 = np.array([1, 2, 3, 4, 5.0])
        v2 = np.array([2, 3, 4, 5, 1.0])
        assert causal_tail_coeff(v1, v2, k=2) == pytest.approx((4 + 3) / 10)
        assert causal_tail_coeff(v1, v2, k=2) == causal_tail_coeff(-v1, -v2, k=2, tail="upper")

    def test_odd_k_rounded_down(self) -> None:
        rng = np.random.default_rng(0)
        v1, v2 = rng.standard_t(2, 300), rng.standard_t(2, 300)
        # chỉ Psi (hai đuôi) chia k/2 cho mỗi đuôi
        assert causal_tail_coeff(v1, v2, k=11, both_tails=True) == causal_tail_coeff(v1, v2, k=10, both_tails=True)

    @pytest.mark.parametrize("k", [0, 1, 300])
    def test_invalid_k(self, k: int) -> None:
        with pytest.raises(ValueError):
            causal_tail_coeff(np.arange(300.0), np.arange(300.0), k=k)

    def test_cause_effect_close_to_one(self) -> None:
        rng = np.random.default_rng(1)
        x1 = rng.standard_t(1.5, 20000)
        x2 = 0.7 * x1 + rng.standard_t(1.5, 20000)
        assert causal_tail_coeff(x1, x2) > 0.95
        assert causal_tail_coeff(x2, x1) < causal_tail_coeff(x1, x2) - 0.1

    def test_matrix_matches_pairwise_and_invariant_to_monotone_maps(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.standard_t(2, (800, 4)).cumsum(axis=1)
        m = causal_tail_matrix(x, 30)
        for i in range(4):
            for j in range(4):
                if i != j:
                    assert m[i, j] == pytest.approx(causal_tail_coeff(x[:, i], x[:, j], 30))
        assert np.isnan(np.diag(m)).all()
        np.testing.assert_allclose(causal_tail_matrix(np.exp(x / 10) * 3 + 1, 30), m)

    def test_nan_rejected(self) -> None:
        x = np.ones((50, 3))
        x[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            causal_tail_matrix(x, 5)


# ------------------------------------------------------------ EASE
class TestEase:
    def test_search_on_known_matrix(self) -> None:
        # chuỗi 2 → 0 → 1 : Ψ_20 = Ψ_21 = Ψ_01 = 1
        m = np.array([[np.nan, 1.0, 0.6], [0.6, np.nan, 0.55], [1.0, 1.0, np.nan]])
        order, scores, margins = ease_order_from_matrix(m)
        assert order.tolist() == [2, 0, 1]
        assert scores[0] == pytest.approx(0.6) and np.isnan(scores[-1])

    def test_ties_choose_smallest_index(self) -> None:
        m = np.full((3, 3), 0.7)
        np.fill_diagonal(m, np.nan)
        assert ease_order_from_matrix(m)[0].tolist() == [0, 1, 2]

    def test_recovers_chain_and_keeps_labels(self) -> None:
        rng = np.random.default_rng(3)
        e = rng.standard_t(2, (5000, 4))
        x = np.empty_like(e)
        x[:, 2] = e[:, 2]
        x[:, 0] = 0.8 * x[:, 2] + e[:, 0]
        x[:, 3] = -0.6 * x[:, 0] + e[:, 3]
        x[:, 1] = 0.5 * x[:, 3] + e[:, 1]
        res = ease(pd.DataFrame(x, columns=["a", "b", "c", "d"]))
        assert res.labels == ("c", "a", "d", "b")
        assert res.position()["c"] == 0
        assert res.steps_frame().shape == (4, 4)

    def test_recovers_random_dags(self) -> None:
        rng = np.random.default_rng(4)
        inv = []
        for _ in range(10):
            sim = simulate_scenario("baseline", 5000, 8, rng, alpha=2.0, prob_connect=0.4)
            inv.append(ancestral_inversion_rate(sim.dag, ease(sim.data).order))
        assert np.nanmean(inv) < 0.05

    def test_rejects_bad_input(self) -> None:
        with pytest.raises(ValueError):
            ease(np.ones((100, 1)))


# ------------------------------------------------------------ đồ thị
class TestGraph:
    dag = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])     # 0 → 1 → 2

    def test_ancestors_and_order(self) -> None:
        anc = get_ancestors(self.dag)
        assert anc[0, 2] == 1 and anc[2, 0] == 0 and np.all(np.diag(anc) == 1)
        assert compute_caus_order(self.dag).tolist() == [0, 1, 2]

    def test_cycle_detected(self) -> None:
        with pytest.raises(ValueError, match="chu trình"):
            compute_caus_order(np.array([[0, 1], [1, 0]]))

    def test_distances(self) -> None:
        assert compute_ancestral_distance(self.dag, [0, 1, 2]) == 0
        assert compute_ancestral_distance(self.dag, [2, 1, 0]) == 1
        assert ancestral_inversion_rate(self.dag, [1, 0, 2]) == pytest.approx(1 / 3)
        assert np.isnan(ancestral_inversion_rate(np.zeros((3, 3), int), [0, 1, 2]))
        with pytest.raises(ValueError):
            compute_ancestral_distance(self.dag, [0, 0, 1])

    def test_agreement_and_precedence(self) -> None:
        assert order_agreement([0, 1, 2], [0, 1, 2]) == pytest.approx(1)
        assert order_agreement([0, 1, 2], [2, 1, 0]) == pytest.approx(-1)
        prec = precedence_matrix(np.array([[0, 1, 2], [1, 0, 2]]))
        assert prec[0, 1] == 0.5 and prec[0, 2] == 1 and prec[2, 0] == 0


# ------------------------------------------------------------ mô phỏng
class TestSimulation:
    def test_random_dag_is_acyclic_and_respects_order(self) -> None:
        rng = np.random.default_rng(5)
        dag = random_dag(6, 1.0, rng, caus_order=np.array([3, 1, 0, 5, 2, 4]))
        assert dag.sum() == 15
        assert compute_caus_order(dag).tolist() == [3, 1, 0, 5, 2, 4]

    def test_linear_scm_structural_equation(self) -> None:
        adj = np.array([[0, 0.5], [0, 0.0]])
        noise = np.random.default_rng(6).standard_normal((10, 2))
        x = linear_scm(adj, noise)
        np.testing.assert_allclose(x[:, 1], 0.5 * x[:, 0] + noise[:, 1])

    def test_hockeystick_keeps_tails(self) -> None:
        v = np.arange(100.0)
        out = broken_hockeystick(v)
        np.testing.assert_array_equal(out[:5], v[:5])          # hạng 1..5 giữ nguyên
        np.testing.assert_array_equal(out[95:], v[95:])        # hạng 96..100 giữ nguyên
        assert np.all(out[5:95] == 0)

    @pytest.mark.parametrize("name", list(SCENARIOS))
    def test_all_scenarios_shape(self, name: str) -> None:
        sim = simulate_scenario(name, 400, 5, np.random.default_rng(7), alpha=3.0)
        assert sim.data.shape == (400, 5) and np.isfinite(sim.data).all()
        assert sim.dag.shape == (5, 5)

    def test_unknown_scenario(self) -> None:
        with pytest.raises(ValueError):
            simulate_scenario("xyz", 100, 3, np.random.default_rng(0))


# ------------------------------------------------------------ chẩn đoán
class TestDiagnostics:
    def test_tie_fraction_detects_clipping(self) -> None:
        rng = np.random.default_rng(8)
        x = rng.standard_t(3, (3000, 3))
        assert dg.tail_tie_fraction(x).eq(0).all()
        clipped = np.clip(x, *np.quantile(x, [0.01, 0.99]))
        assert dg.tail_tie_fraction(clipped).eq(1).all()

    def test_tail_index_homogeneity(self) -> None:
        rng = np.random.default_rng(9)
        equal = rng.standard_t(3, (4000, 4))
        unequal = np.column_stack([rng.standard_t(df, 4000) for df in (2, 2, 8, 8)])
        t_eq, s_eq = dg.tail_index_homogeneity(equal, n_boot=150, seed=1)
        _, s_un = dg.tail_index_homogeneity(unequal, n_boot=150, seed=1)
        assert s_un["p_value"] < 0.01 and s_un["i2"] > 0.65
        assert s_eq["i2"] < s_un["i2"]
        assert set(t_eq.columns) >= {"alpha_hill", "alpha_ci_low", "alpha_ci_high"}

    def test_extremal_index(self) -> None:
        rng = np.random.default_rng(10)
        iid = rng.standard_t(3, 20000)
        assert dg.extremal_index_intervals(iid) == pytest.approx(1.0, abs=0.1)
        clustered = np.repeat(rng.standard_t(3, 5000), 4)       # cụm kích thước 4
        assert dg.extremal_index_intervals(clustered) == pytest.approx(0.25, abs=0.08)

    def test_residual_independence_size_and_power(self) -> None:
        rng = np.random.default_rng(11)
        indep = rng.standard_t(3, (3000, 5))
        _, s0 = dg.extremal_independence_test(indep, n_perm=199, seed=0)
        dep = indep + rng.standard_t(3, (3000, 1)) * 2.0
        _, s1 = dg.extremal_independence_test(dep, n_perm=199, seed=0)
        assert s0["global_p"] > 0.05
        assert s1["global_p"] < 0.01 and s1["global_excess"] > 0.5

    def test_sequential_residuals_recover_noise(self) -> None:
        rng = np.random.default_rng(12)
        e = rng.standard_t(4, (5000, 2))
        x = np.column_stack([e[:, 0], 0.9 * e[:, 0] + e[:, 1]])
        res = dg.sequential_residuals(x, np.array([0, 1]))
        assert np.corrcoef(res[:, 1], e[:, 1])[0, 1] > 0.999

    def test_reset_detects_nonlinearity(self) -> None:
        rng = np.random.default_rng(13)
        x0 = rng.standard_normal(3000)
        lin = np.column_stack([x0, 0.5 * x0 + rng.standard_normal(3000)])
        non = np.column_stack([x0, x0 ** 2 + rng.standard_normal(3000)])
        assert dg.reset_linearity(lin, np.array([0, 1]))["p_value"].iloc[0] > 0.01
        assert dg.reset_linearity(non, np.array([0, 1]))["p_value"].iloc[0] < 1e-6

    def test_stationary_bootstrap_indices(self) -> None:
        idx = dg.stationary_bootstrap_indices(1000, 10, np.random.default_rng(0))
        assert idx.shape == (1000,) and idx.min() >= 0 and idx.max() < 1000
        cont = np.mean(np.diff(idx) % 1000 == 1)
        assert 0.85 < cont < 0.95                                   # ≈ 1 − 1/10

    def test_stability_helpers(self) -> None:
        sim = simulate_scenario("baseline", 3000, 5, np.random.default_rng(14), alpha=2.0, prob_connect=0.6)
        st = dg.split_sample_stability(sim.data)
        assert -1 <= st["kendall_tau_halves"] <= 1
        ks = dg.k_sensitivity(sim.data)
        assert (ks["k"].diff().dropna() >= 0).all()
        orders = dg.bootstrap_orders(sim.data, n_boot=5, seed=0)
        assert orders.shape == (5, 5)


# ------------------------------------------------------------ thí nghiệm
def test_experiment_tables() -> None:
    res = ex.run_violation_experiment(["baseline", "clipped"], n_reps=2, n=600, p=4,
                                      n_boot=20, n_perm=19, seed=1)
    acc = ex.summarize_accuracy(res)
    assert acc["scenario"].tolist() == ["baseline", "clipped"]
    rates = ex.detection_rates(res, {**ex.DETECTION_RULES, **ex.CENSORING_RULE})
    assert rates.loc["clipped", "A1' cắt cụt > 10% cực trị"] == 1.0
    assert rates.loc["baseline", "A1' cắt cụt > 10% cực trị"] == 0.0
    flags = ex.apply_detection_rules(res.iloc[0].to_dict())
    assert set(flags) == set(ex.DETECTION_RULES)


# ------------------------------------------------------------ hồi quy sau review
def test_censored_fraction_shape_check() -> None:
    with pytest.raises(ValueError):
        dg.censored_tail_fraction(np.ones((50, 2)), np.zeros((50, 3), bool))


def test_short_series_rejected() -> None:
    with pytest.raises(ValueError, match="quá ngắn"):
        dg.extremal_independence_test(np.random.default_rng(0).standard_t(3, (40, 3)))


def test_coeff_rejects_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        causal_tail_coeff(np.r_[np.nan, np.arange(99.0)], np.arange(100.0))
