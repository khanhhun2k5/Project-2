"""Khôi phục beta^X, Gamma^X của lợi suất gốc từ SEM trên Z: tác động tổng, hằng số đuôi, Gamma lý thuyết có dấu."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import special

from src.causal import tail_recovery as tr
from src.causal.ease import causal_tail_matrix, compute_ancestral_distance, ease_order_from_matrix
from src.causal.simulation import garch_volatility, linear_scm, random_coeff, random_dag, simulate_noise


def t_tail_const(nu: float) -> float:
    r"""$P(T_\nu > x) \sim c x^{-\nu}$, $c = K/\nu$,
    $K = \Gamma(\frac{\nu+1}{2})\nu^{(\nu+1)/2}/(\sqrt{\pi\nu}\Gamma(\nu/2))$."""
    k = np.exp(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2)) * nu ** ((nu + 1) / 2) / np.sqrt(np.pi * nu)
    return float(k / nu)


# ---------------------------------------------------------------------------
# T-R01, T-R02, T-R03
# ---------------------------------------------------------------------------

def test_r01_total_effects_chain():
    B = np.zeros((3, 3))
    B[0, 1], B[1, 2] = 0.5, 0.4
    A = tr.total_effects(B)
    assert A[0, 2] == pytest.approx(0.5 * 0.4)
    np.testing.assert_allclose(np.diag(A), 1.0)
    assert A[2, 0] == 0.0 and A[1, 0] == 0.0


def _frames(n=400, p=3, seed=0):
    rng = np.random.default_rng(seed)
    names = list("ABC")[:p]
    sigma = pd.DataFrame(np.exp(rng.normal(size=(n, p)) * 0.3), columns=names)
    z = pd.DataFrame(rng.standard_t(4, size=(n, p)), columns=names)
    Bz = pd.DataFrame(np.zeros((p, p)), index=names, columns=names)
    Bz.iloc[0, 1], Bz.iloc[0, 2], Bz.iloc[1, 2] = 0.6, -0.3, 0.5
    return sigma, z, Bz


def test_r01_scale_ratios_and_beta_path():
    sigma, _, Bz = _frames()
    r = tr.scale_ratios(sigma)
    assert r.shape == (400, 3, 3)
    np.testing.assert_allclose(r[5, 0, 1], sigma.iloc[5, 1] / sigma.iloc[5, 0])
    path = tr.beta_x_path(Bz, sigma, [("A", "B"), ("B", "C")])
    assert list(path.columns) == ["A->B", "B->C"] and path.shape == (400, 2)
    np.testing.assert_allclose(path["A->B"], 0.6 * sigma["B"] / sigma["A"])


@pytest.mark.parametrize("how", ["median", "mean", "geomean", "ls"])
def test_r02_constant_sigma_gives_ratio_of_scales(how):
    _, z, Bz = _frames()
    sig = pd.DataFrame(np.tile([0.01, 0.02, 0.04], (len(z), 1)), columns=z.columns)
    out = tr.beta_x_aggregate(Bz, sig, how=how, z=z)
    scale = sig.iloc[0].to_numpy()
    expect = Bz.to_numpy() * scale[None, :] / scale[:, None]
    np.testing.assert_allclose(out.to_numpy(), expect, rtol=1e-10, atol=1e-14)
    assert list(out.index) == list(Bz.index) and list(out.columns) == list(Bz.columns)


def test_r02_geomean_inverse_consistent_and_errors():
    sigma, z, _ = _frames()
    ones = pd.DataFrame(1.0 - np.eye(3), index=sigma.columns, columns=sigma.columns)
    g = tr.beta_x_aggregate(ones, sigma, how="geomean").to_numpy()
    off = ~np.eye(3, dtype=bool)
    np.testing.assert_allclose((g * g.T)[off], 1.0)
    with pytest.raises(ValueError):
        tr.beta_x_aggregate(ones, sigma, how="ls")                 # thiếu z
    with pytest.raises(ValueError):
        tr.beta_x_aggregate(ones, sigma, how="mode", z=z)


def test_r03_reconstruction_identity():
    rng = np.random.default_rng(1)
    n, p = 300, 4
    B = np.triu(rng.uniform(-0.5, 0.5, (p, p)), 1)
    Z = rng.standard_t(5, size=(n, p)) + 0.2
    c = rng.normal(size=p)
    eps = Z - c - Z @ B
    sigma = np.exp(rng.normal(size=(n, p)) * 0.2)
    mu = rng.normal(size=p) * 0.01
    X = mu + sigma * Z
    got = tr.simulate_x_from_sem(B, eps, sigma, mu, np.random.default_rng(0), resample="none", intercept=c)
    np.testing.assert_allclose(got, X, atol=1e-10)
    clipped = tr.simulate_x_from_sem(B, eps, sigma, mu, np.random.default_rng(0), resample="none", intercept=c,
                                     limits=(-0.5, 0.5))
    assert clipped.max() <= 0.5 and clipped.min() >= -0.5
    with pytest.raises(ValueError):
        tr.simulate_x_from_sem(B, eps, sigma, mu, np.random.default_rng(0), resample="shuffle")


def test_r03_permute_keeps_marginals_and_breaks_dependence():
    rng = np.random.default_rng(2)
    n, p = 2000, 3
    common = rng.standard_normal(n)
    eps = np.column_stack([common + 0.1 * rng.standard_normal(n) for _ in range(p)])
    B = np.zeros((p, p))
    sigma = np.ones((n, p))
    out = tr.simulate_x_from_sem(B, eps, sigma, np.zeros(p), np.random.default_rng(0), resample="permute")
    np.testing.assert_allclose(np.sort(out, axis=0), np.sort(eps, axis=0))
    assert abs(np.corrcoef(out[:, 0], out[:, 1])[0, 1]) < 0.1 < np.corrcoef(eps[:, 0], eps[:, 1])[0, 1]


# ---------------------------------------------------------------------------
# T-R04, T-R05: Gamma lý thuyết
# ---------------------------------------------------------------------------

def test_r04_hand_example_positive_coefficient():
    b, alpha, c1, c2 = 0.7, 1.5, 2.0, 1.0
    B = np.array([[0.0, b], [0.0, 0.0]])
    g = tr.theoretical_gamma(B, np.array([c1, c2]), np.array([c1, c2]), alpha)
    assert np.isnan(g[0, 0]) and np.isnan(g[1, 1])
    assert g[0, 1] == pytest.approx(1.0)
    w = b ** alpha * c1 / (b ** alpha * c1 + c2)
    assert g[1, 0] == pytest.approx(0.5 + 0.5 * w)


def test_r04_independent_nodes_give_half():
    g = tr.theoretical_gamma(np.zeros((4, 4)), np.ones(4), np.ones(4), 1.5)
    off = ~np.eye(4, dtype=bool)
    np.testing.assert_allclose(g[off], 0.5)
    assert np.isnan(np.diag(g)).all()


def test_r04_negative_coefficient_sign_convention():
    b, alpha = -0.7, 1.5
    cl, cu = np.array([2.0, 1.0]), np.array([3.0, 1.0])
    g = tr.theoretical_gamma(np.array([[0.0, b], [0.0, 0.0]]), cl, cu, alpha)
    assert g[0, 1] == pytest.approx(0.0)                       # đuôi trái của X1 đi cùng đuôi phải của X2
    w = abs(b) ** alpha * cu[0] / (abs(b) ** alpha * cu[0] + cl[1])    # cú nhảy đến từ ĐUÔI PHẢI của eps_1
    assert g[1, 0] == pytest.approx(0.5 - 0.5 * w)


def test_r04_zero_tol_and_input_checks():
    B = np.array([[0.0, 1e-12], [0.0, 0.0]])
    g = tr.theoretical_gamma(B, np.ones(2), np.ones(2), 1.5)
    assert g[0, 1] == pytest.approx(0.5)                       # hệ số dưới ngưỡng coi như 0
    with pytest.raises(ValueError):
        tr.theoretical_gamma(np.zeros((2, 3)), np.ones(2), np.ones(2), 1.5)
    with pytest.raises(ValueError):
        tr.theoretical_gamma(np.zeros((2, 2)), np.ones(2), np.ones(2), -1.0)


def test_r04_dominant_only_drops_light_tail_terms():
    # eps_1 có đuôi trái nặng (alpha 1.5), đuôi phải nhẹ (alpha 3); hệ số âm => cú nhảy đến từ đuôi phải (nhẹ)
    B = np.array([[0.0, -0.8], [0.0, 0.0]])
    al = np.array([[1.5, 3.0], [1.5, 3.0]])
    g_dom = tr.theoretical_gamma(B, np.ones(2), np.ones(2), 1.5, alpha_h=al, dominant_only=True)
    assert g_dom[1, 0] == pytest.approx(0.5)          # chỉ còn eps_2 (A_22 = 1, A_21 = 0) nên ô là 1/2
    g_all = tr.theoretical_gamma(B, np.ones(2), np.ones(2), 1.5)
    assert g_all[1, 0] < 0.5


def test_r04_invalid_tail_constants_raise_with_column_name():
    B = np.array([[0.0, 0.7, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    one = np.ones(3)
    with pytest.raises(ValueError, match="cột 0"):                    # c_lower toàn 0, mọi A_hi > 0 => W.sum() = 0
        tr.theoretical_gamma(np.zeros((3, 3)), np.zeros(3), one, 1.5)
    with pytest.raises(ValueError, match="c_lower"):
        tr.theoretical_gamma(B, np.array([1.0, np.nan, 1.0]), one, 1.5)
    with pytest.raises(ValueError, match="c_upper"):
        tr.theoretical_gamma(B, one, np.array([1.0, -1.0, 1.0]), 1.5)
    with pytest.raises(ValueError, match="alpha"):
        tr.theoretical_gamma(B, one, one, float("nan"))
    with pytest.raises(ValueError, match="alpha_h"):
        tr.theoretical_gamma(B, one, one, 1.5, alpha_h=np.array([1.5, np.nan, 1.5]), dominant_only=True)
    # cột có W.sum() == 0 chỉ ở một cột: nêu đúng chỉ số cột đó
    with pytest.raises(ValueError, match="cột 1"):
        tr.theoretical_gamma(np.array([[0.0, 0.0], [0.0, 0.0]]), np.array([1.0, 0.0]), np.array([1.0, 0.0]), 1.5)


def test_r05_scale_invariance():
    rng = np.random.default_rng(3)
    p, alpha = 5, 1.7
    dag = random_dag(p, 0.6, rng)
    B = random_coeff(dag, rng, two_intervals=True)
    cl, cu = rng.uniform(0.5, 2, p), rng.uniform(0.5, 2, p)
    d = rng.uniform(0.3, 3, p)
    g1 = tr.theoretical_gamma(B, cl, cu, alpha)
    g2 = tr.theoretical_gamma(B / d[:, None] * d[None, :], cl * d ** alpha, cu * d ** alpha, alpha)
    np.testing.assert_allclose(g1, g2, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("seed", range(5))
def test_r08_theoretical_gamma_gives_compatible_order(seed):
    rng = np.random.default_rng(seed)
    p = 6
    dag = random_dag(p, 0.4, rng)
    B = random_coeff(dag, rng)
    g = tr.theoretical_gamma(B, np.ones(p), np.ones(p), 1.5)
    order, _, _ = ease_order_from_matrix(g)
    assert compute_ancestral_distance(dag, order) == 0


# ---------------------------------------------------------------------------
# T-R09: hằng số đuôi
# ---------------------------------------------------------------------------

def test_r09_tail_constants_symmetric_pareto():
    rng = np.random.default_rng(4)
    n, p, alpha = 100_000, 3, 2.0
    mag = rng.uniform(size=(n, p)) ** (-1 / alpha)
    eps = pd.DataFrame(np.where(rng.random((n, p)) < 0.5, -mag, mag), columns=list("XYZ"))
    tab = tr.tail_constants(eps)
    assert list(tab.columns) == ["alpha_lower", "alpha_upper", "c_lower", "c_upper"]
    assert list(tab.index) == ["X", "Y", "Z"]
    assert np.all(np.abs(tab[["alpha_lower", "alpha_upper"]].to_numpy() - alpha) < 0.3)
    assert abs(tab.attrs["alpha"] - alpha) < 0.3
    np.testing.assert_allclose(tab[["c_lower", "c_upper"]].to_numpy(), 0.5, rtol=0.25)
    fixed = tr.tail_constants(eps, k=300, alpha=2.0)
    assert fixed.attrs["alpha"] == 2.0
    cvals = fixed[["c_lower", "c_upper"]].to_numpy()          # sai số tương đối ~ 2/sqrt(k) ~ 11% mỗi ô
    np.testing.assert_allclose(cvals, 0.5, rtol=0.3)
    assert abs(cvals.mean() - 0.5) < 0.05


# ---------------------------------------------------------------------------
# Gamma mô hình (hoán vị nhiễu) và bảng thứ tự
# ---------------------------------------------------------------------------

def test_model_implied_gamma_reproducible_and_ordered():
    rng = np.random.default_rng(5)
    n = 4000
    B = np.zeros((3, 3))
    B[0, 1], B[1, 2] = 0.8, 0.8
    eps = simulate_noise(n, 3, rng, "student_t", 2.0)
    Z = linear_scm(B, eps)
    sigma = np.ones((n, 3))
    m1, s1 = tr.model_implied_gamma(B, eps, sigma, np.zeros(3), k=60, seed=11, n_rep=6)
    m2, s2 = tr.model_implied_gamma(B, eps, sigma, np.zeros(3), k=60, seed=11, n_rep=6)
    np.testing.assert_array_equal(m1, m2)
    assert m1.shape == s1.shape == (3, 3) and np.isnan(np.diag(m1)).all() and (s1[~np.eye(3, dtype=bool)] >= 0).all()
    assert m1[0, 1] > m1[1, 0] and m1[0, 2] > m1[2, 0]
    emp = causal_tail_matrix(Z, k=60)
    assert abs(m1[0, 1] - emp[0, 1]) < 0.15


def test_recovered_orders_table():
    g1 = np.array([[np.nan, 0.5, 0.9], [1.0, np.nan, 0.9], [0.5, 0.5, np.nan]])
    g2 = np.array([[np.nan, 1.0, 1.0], [0.5, np.nan, 1.0], [0.5, 0.5, np.nan]])
    tab = tr.recovered_orders({"a": g1, "b": g2}, ["X", "Y", "Z"])
    assert list(tab.columns) == ["a", "b"] and list(tab.index) == [1, 2, 3]
    assert tab["b"].tolist() == ["X", "Y", "Z"]
    with pytest.raises(ValueError):
        tr.recovered_orders({"a": g1}, ["X", "Y"])


# ---------------------------------------------------------------------------
# T-R06, T-R07, T-R10 (chậm): khớp Gamma thực nghiệm với lý thuyết
# ---------------------------------------------------------------------------

def _offdiag_maxerr(a: np.ndarray, b: np.ndarray) -> float:
    off = ~np.eye(a.shape[0], dtype=bool)
    return float(np.max(np.abs(a[off] - b[off])))


@pytest.mark.slow
def test_r06_empirical_matches_theory_positive_coefficients():
    rng = np.random.default_rng(6)
    n, p, nu = 200_000, 4, 1.5
    dag = random_dag(p, 0.6, rng)
    # hệ số >= 0.3: với hệ số ~0.1 sai lệch hữu hạn mẫu tại k = sqrt(n) lên tới ~0.08 (|A|^alpha nhỏ, tiệm cận chậm)
    B = random_coeff(dag, rng, low=0.3)
    eps = simulate_noise(n, p, rng, "student_t", nu)
    Z = linear_scm(B, eps)
    k = int(np.floor(n ** 0.5))
    emp = causal_tail_matrix(Z, k=k)
    c = np.full(p, t_tail_const(nu))
    th = tr.theoretical_gamma(B, c, c, nu)
    assert _offdiag_maxerr(emp, th) < 0.06
    est = tr.tail_constants(pd.DataFrame(eps), k=k)
    th_est = tr.theoretical_gamma(B, est["c_lower"].to_numpy(), est["c_upper"].to_numpy(), est.attrs["alpha"])
    assert _offdiag_maxerr(emp, th_est) < 0.08


@pytest.mark.slow
def test_r07_empirical_matches_theory_negative_coefficients_asymmetric_noise():
    rng = np.random.default_rng(7)
    n, p, nu_l, nu_r = 200_000, 4, 1.5, 3.0
    dag = random_dag(p, 0.7, rng)
    B = random_coeff(dag, rng, low=0.3, two_intervals=True)
    assert (B < 0).any()
    left = np.abs(simulate_noise(n, p, rng, "student_t", nu_l))
    right = np.abs(simulate_noise(n, p, rng, "student_t", nu_r))
    eps = np.where(rng.random((n, p)) < 0.5, -left, right)
    Z = linear_scm(B, eps)
    k = int(np.floor(n ** 0.5))
    emp = causal_tail_matrix(Z, k=k)
    c_l = np.full(p, t_tail_const(nu_l))
    c_r = np.full(p, t_tail_const(nu_r))
    al = np.tile([nu_l, nu_r], (p, 1))
    th = tr.theoretical_gamma(B, c_l, c_r, nu_l, alpha_h=al, dominant_only=True)
    assert _offdiag_maxerr(emp, th) < 0.06


@pytest.mark.slow
def test_r10_breiman_garch_scaling_does_not_change_gamma():
    rng = np.random.default_rng(10)
    n, p, nu = 200_000, 4, 1.5
    dag = random_dag(p, 0.6, rng)
    B = random_coeff(dag, rng)
    Z = linear_scm(B, simulate_noise(n, p, rng, "student_t", nu))
    sigma = np.column_stack([garch_volatility(n, rng, omega=0.02, a=0.08, b=0.90)[0] for _ in range(p)])
    X = sigma * Z
    c = np.full(p, t_tail_const(nu))
    th = tr.theoretical_gamma(B, c, c, nu)
    k = int(np.floor(n ** 0.5))
    assert _offdiag_maxerr(causal_tail_matrix(X, k=k), th) < 0.1


def _signed_b(edges: dict[tuple[int, int], float], p: int = 4) -> np.ndarray:
    B = np.zeros((p, p))
    for (i, j), v in edges.items():
        B[i, j] = v
    return B


# Hai DAG p = 4 có hệ số hai dấu và KHÔNG có triệt tiêu giữa các đường (|A| không nhỏ), nên tiệm cận hội tụ nhanh
SIGNED_DAGS = {
    "neg_01_13": {(0, 1): -0.8, (0, 2): 0.8, (1, 3): -0.8, (2, 3): 0.7},
    "neg_12_03": {(0, 1): 0.8, (1, 2): -0.9, (0, 3): -0.7, (2, 3): 0.8},
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(SIGNED_DAGS))
def test_r07c_right_tail_heavier_constant_keeps_negative_terms(name):
    """Cùng chỉ số đuôi (1.5) nhưng đuôi PHẢI nặng gấp 3 đuôi trái (c^+ = 3 c^-): số hạng A < 0 (kappa = c^+)
    được dominant_only giữ lại và trọng số của chúng khác hẳn khi dùng nhầm c^-.

    Phạm vi: lý thuyết single big jump giả định MỌI cột có cùng chỉ số đuôi. Nếu đuôi phải nặng hơn đuôi trái về chỉ số
    (vd t(1.5) và t(3)) thì cột chỉ có số hạng A > 0 có đuôi trái t(3) còn cột có A < 0 có đuôi t(1.5): chỉ số đuôi
    khác nhau giữa các cột nên Gamma thực nghiệm lệch xa công thức (đo được sai lệch ~0.24) — đó là giới hạn của
    lý thuyết chứ không phải lỗi quy ước dấu. Với |A| nhỏ (do triệt tiêu giữa các đường, ~0.2) sai lệch mẫu hữu hạn
    tại k = sqrt(n) lên tới ~0.09 và giảm khi n tăng hoặc k giảm."""
    rng = np.random.default_rng(31)
    n, p, nu, q = 200_000, 4, 1.5, 0.25
    B = _signed_b(SIGNED_DAGS[name])
    A = tr.total_effects(B)
    assert (A < -1e-10).any()
    mag = np.abs(simulate_noise(n, p, rng, "student_t", nu))
    eps = np.where(rng.random((n, p)) < q, -mag, mag)
    Z = linear_scm(B, eps)
    c = t_tail_const(nu)
    c_l, c_r = np.full(p, 2 * q * c), np.full(p, 2 * (1 - q) * c)
    al = np.full((p, 2), nu)
    th = tr.theoretical_gamma(B, c_l, c_r, nu, alpha_h=al, dominant_only=True)
    wrong = tr.theoretical_gamma(B, c_l, c_l, nu)            # dùng nhầm c^- cho số hạng A < 0
    emp = causal_tail_matrix(Z, k=int(np.floor(n ** 0.5)))
    assert _offdiag_maxerr(emp, th) < 0.06
    assert _offdiag_maxerr(th, wrong) > 0.02                 # phép thử có khả năng phân biệt nhánh kappa = c^+


def test_r04_dominant_only_keeps_negative_term_when_right_tail_heavier():
    B = np.array([[0.0, -0.8], [0.0, 0.0]])
    al = np.array([[3.0, 1.5], [3.0, 1.5]])                  # đuôi trái nhẹ (3), đuôi phải nặng (1.5)
    g = tr.theoretical_gamma(B, np.ones(2), np.ones(2), 1.5, alpha_h=al, dominant_only=True)
    # cột 1: A_01 < 0 dùng đuôi phải (1.5) được giữ, A_11 = 1 dùng đuôi trái (3) bị loại => cú nhảy chỉ từ eps_0
    assert g[1, 0] == pytest.approx(0.0)
    assert g[0, 1] == pytest.approx(0.0)
    full = tr.theoretical_gamma(B, np.ones(2), np.ones(2), 1.5)
    assert full[1, 0] > 0.0
