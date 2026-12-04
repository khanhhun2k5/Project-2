"""Solver L1 tự cài (ISTA, FISTA, ADMM, CD), sklearn CD, LARS và các hàm hồi quy SEM theo thứ tự."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.linear_model import ElasticNet, Lasso, LassoLars, Ridge

from src.causal import sem_regression as sr

SOLVERS = ("ista", "fista", "admm", "cd", "sklearn_cd", "lars")


def make_problem(seed: int, n: int = 500, p: int = 10, rho: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Hồi quy thưa, cột tương quan đều ``rho``."""
    rng = np.random.default_rng(seed)
    cov = np.full((p, p), rho) + (1 - rho) * np.eye(p)
    X = rng.multivariate_normal(np.zeros(p), cov, size=n) + 0.3
    b = np.zeros(p)
    b[[0, 3, 7]] = [1.5, -1.0, 0.7]
    y = X @ b + rng.standard_normal(n) + 2.0
    return X, y


@pytest.fixture(scope="module", params=[0, 1, 2])
def problem(request):
    return make_problem(request.param)


# ---------------------------------------------------------------------------
# Hàm cơ bản
# ---------------------------------------------------------------------------

def test_soft_threshold_and_center(problem):
    v = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    np.testing.assert_allclose(sr.soft_threshold(v, 1.0), [-2.0, 0.0, 0.0, 0.0, 2.0])
    X, y = problem
    Xc, yc, xm, ym = sr.center(X, y)
    np.testing.assert_allclose(Xc.mean(0), 0, atol=1e-12)
    assert abs(yc.mean()) < 1e-12 and ym == pytest.approx(y.mean())
    np.testing.assert_allclose(xm, X.mean(0))


def test_lipschitz_and_lambda_max(problem):
    X, y = problem
    Xc, yc, _, _ = sr.center(X, y)
    assert sr.lipschitz(Xc) == pytest.approx(np.linalg.eigvalsh(Xc.T @ Xc / len(y)).max())
    assert sr.lambda_max(X, y) == pytest.approx(np.abs(Xc.T @ yc).max() / len(y))
    assert sr.lasso_objective(Xc, yc, np.zeros(X.shape[1]), 0.3) == pytest.approx(0.5 * np.mean(yc ** 2))


# ---------------------------------------------------------------------------
# T-S01: mọi solver cùng nghiệm
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("frac", [0.5, 0.1, 0.01])
def test_s01_all_solvers_agree(problem, frac):
    X, y = problem
    lam = frac * sr.lambda_max(X, y)
    table, results, fstar = sr.compare_lasso_solvers(X, y, lam)
    assert set(table.index) == set(SOLVERS) == set(sr.LASSO_SOLVERS)
    assert (table["coef_maxdiff"] < 1e-4).all(), table
    assert (table["obj_gap"].abs() < 1e-8).all(), table
    Xc, yc, _, _ = sr.center(X, y)
    for name, res in results.items():
        assert res.solver == name
        assert fstar <= sr.lasso_objective(Xc, yc, res.coef, lam) + 1e-12


# ---------------------------------------------------------------------------
# T-S02: tính đơn điệu và cận FISTA
# ---------------------------------------------------------------------------

def test_s02_ista_and_cd_monotone(problem):
    X, y = problem
    lam = 0.05 * sr.lambda_max(X, y)
    for fn in (sr.lasso_ista, sr.lasso_cd):
        res = fn(X, y, lam)
        assert np.all(np.diff(res.objective) <= 1e-12), fn.__name__
    res = sr.lasso_ista(X, y, lam, backtracking=True)
    assert np.all(np.diff(res.objective) <= 1e-12)


def test_s02_fista_theoretical_bound_and_restart_monotone(problem):
    X, y = problem
    lam = 0.05 * sr.lambda_max(X, y)
    Xc, yc, _, _ = sr.center(X, y)
    ref = sr.lasso_cd(X, y, lam, tol=1e-15, max_iter=50000)
    fstar = sr.lasso_objective(Xc, yc, ref.coef, lam)
    L = sr.lipschitz(Xc)
    res = sr.lasso_fista(X, y, lam, max_iter=300, tol=0.0)
    k = np.arange(res.objective.size)
    bound = 2 * L * np.sum(ref.coef ** 2) / (k + 1) ** 2        # b0 = 0
    assert np.all(res.objective - fstar <= bound + 1e-10)
    assert res.objective[-1] - fstar < 1e-8
    rs = sr.lasso_fista(X, y, lam, restart=True)
    assert np.all(np.diff(rs.objective) <= 1e-12)
    assert rs.objective[-1] - fstar < 1e-9


# ---------------------------------------------------------------------------
# T-S03: ADMM
# ---------------------------------------------------------------------------

def test_s03_admm_residuals_vanish_and_sparse(problem):
    X, y = problem
    lam = 0.3 * sr.lambda_max(X, y)
    res = sr.lasso_admm(X, y, lam)
    assert res.converged
    assert res.info["primal_residual"][-1] < 1e-6 and res.info["dual_residual"][-1] < 1e-6
    assert res.info["primal_residual"][-1] < res.info["primal_residual"][0]
    assert np.sum(res.coef == 0.0) >= 3
    res2 = sr.lasso_admm(X, y, lam, rho=0.5 * sr.lipschitz(sr.center(X, y)[0]))
    assert np.max(np.abs(res2.coef - res.coef)) < 1e-4


# ---------------------------------------------------------------------------
# T-S04: lambda >= lambda_max
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mult", [1.0, 2.0])
@pytest.mark.parametrize("solver", SOLVERS)
def test_s04_lambda_above_max_gives_zero(problem, solver, mult):
    X, y = problem
    res = sr.LASSO_SOLVERS[solver](X, y, mult * sr.lambda_max(X, y))
    assert np.max(np.abs(res.coef)) < 1e-8
    assert res.intercept == pytest.approx(y.mean(), abs=1e-6)


# ---------------------------------------------------------------------------
# T-S05 / T-S06: khoá thang alpha của sklearn (G7)
# ---------------------------------------------------------------------------

def test_s05_ridge_closed_form_equals_sklearn(problem):
    X, y = problem
    n = len(y)
    lam = 0.2
    b, c = sr.ridge_closed_form(X, y, lam)
    sk = Ridge(alpha=n * lam).fit(X, y)
    np.testing.assert_allclose(b, sk.coef_, atol=1e-10)
    assert c == pytest.approx(sk.intercept_)
    Xc, yc, _, _ = sr.center(X, y)
    np.testing.assert_allclose(b, np.linalg.solve(Xc.T @ Xc / n + lam * np.eye(X.shape[1]), Xc.T @ yc / n), atol=1e-10)


def test_s05_lasso_equals_sklearn(problem):
    X, y = problem
    lam = 0.1 * sr.lambda_max(X, y)
    res = sr.lasso_cd(X, y, lam, tol=1e-14, max_iter=20000)
    sk = Lasso(alpha=lam, tol=1e-14, max_iter=100000).fit(X, y)
    np.testing.assert_allclose(res.coef, sk.coef_, atol=1e-6)
    assert res.intercept == pytest.approx(sk.intercept_, abs=1e-6)


def test_s05_elasticnet_kkt_matches_plan_objective(problem):
    """ElasticNet(alpha=lam, l1_ratio=rho) tối ưu (1/2n)||.||^2 + lam*rho*||b||_1 + lam*(1-rho)/2*||b||^2."""
    X, y = problem
    n = len(y)
    lam, rho = 0.05, 0.5
    sk = ElasticNet(alpha=lam, l1_ratio=rho, tol=1e-14, max_iter=100000).fit(X, y)
    Xc, yc, _, _ = sr.center(X, y)
    grad = Xc.T @ (yc - Xc @ sk.coef_) / n
    nz = sk.coef_ != 0
    np.testing.assert_allclose(grad[nz], lam * rho * np.sign(sk.coef_[nz]) + lam * (1 - rho) * sk.coef_[nz], atol=1e-7)
    assert np.all(np.abs(grad[~nz]) <= lam * rho + 1e-7)


def test_s06_lars_equals_lassolars_and_lasso(problem):
    X, y = problem
    lam = 0.1 * sr.lambda_max(X, y)
    res = sr.lasso_lars(X, y, lam)
    ll = LassoLars(alpha=lam).fit(X, y)
    sk = Lasso(alpha=lam, tol=1e-14, max_iter=100000).fit(X, y)
    np.testing.assert_allclose(res.coef, ll.coef_, atol=1e-6)
    np.testing.assert_allclose(res.coef, sk.coef_, atol=1e-6)
    assert res.intercept == pytest.approx(sk.intercept_, abs=1e-6)
    assert res.n_iter >= 1


# ---------------------------------------------------------------------------
# penalized_path
# ---------------------------------------------------------------------------

def test_penalized_path_shapes_and_endpoints(problem):
    X, y = problem
    p = X.shape[1]
    lams, coefs = sr.penalized_path(X, y, "lasso", n_lambdas=20)
    assert lams.shape == (20,) and coefs.shape == (20, p)
    assert np.all(np.diff(lams) < 0) and lams[0] == pytest.approx(sr.lambda_max(X, y))
    assert np.max(np.abs(coefs[0])) < 1e-8
    assert np.count_nonzero(coefs[-1]) >= np.count_nonzero(coefs[1])
    lams_r, coefs_r = sr.penalized_path(X, y, "ridge", n_lambdas=10)
    np.testing.assert_allclose(coefs_r[3], sr.ridge_closed_form(X, y, lams_r[3])[0], atol=1e-10)
    _, coefs_e = sr.penalized_path(X, y, "enet", lambdas=np.array([0.2, 0.05]), l1_ratio=0.5)
    assert coefs_e.shape == (2, p)
    with pytest.raises(ValueError):
        sr.penalized_path(X, y, "huber")


# ---------------------------------------------------------------------------
# Bước 4: SEM theo thứ tự, chọn lambda, R^2 ngoài mẫu, thước đo cạnh
# ---------------------------------------------------------------------------
import pandas as pd  # noqa: E402

from src.causal.simulation import linear_scm, random_coeff, random_dag, simulate_noise  # noqa: E402


@pytest.fixture(scope="module")
def scm():
    """SCM tuyến tính p=5, n=20000, nhiễu t(4), thứ tự nhân quả bị hoán vị."""
    rng = np.random.default_rng(7)
    p, n = 5, 20000
    order = rng.permutation(p)
    dag = random_dag(p, 0.6, rng, caus_order=order)
    B = random_coeff(dag, rng)
    Z = linear_scm(B, simulate_noise(n, p, rng, "student_t", 4.0))
    df = pd.DataFrame(Z, columns=list("ABCDE"))
    return df, B, order, dag


def _edges(B: np.ndarray) -> set[tuple[int, int]]:
    return {(int(i), int(j)) for i, j in zip(*np.nonzero(B), strict=True)}


def test_s07_ols_recovers_b_triangular_and_residuals(scm):
    df, B, order, _ = scm
    fit = sr.fit_ordered_sem(df, order, "ols")
    assert list(fit.B.index) == list(df.columns) and list(fit.B.columns) == list(df.columns)
    assert np.max(np.abs(fit.B.to_numpy() - B)) < 0.03
    pos = np.empty(len(order), dtype=int)
    pos[order] = np.arange(len(order))
    for i, j in _edges(fit.B.to_numpy()):
        assert pos[i] < pos[j]
    expect = df.to_numpy() - fit.intercept.to_numpy() - df.to_numpy() @ fit.B.to_numpy()
    np.testing.assert_allclose(fit.residuals.to_numpy(), expect, atol=1e-10)
    assert fit.pvalues is not None and fit.pvalues.shape == fit.B.shape
    assert fit.method == "ols"


def test_s08_lasso_cv_support_recovery_f1(scm):
    df, B, order, _ = scm
    fit = sr.fit_ordered_sem(df, order, "lasso", lam="cv", rule="min")
    m = sr.edge_metrics(fit.B.to_numpy(), B)
    assert m["f1"] >= 0.8, m
    assert fit.lambdas.notna().sum() == len(order) - 1
    sup = fit.support()
    assert sup.dtypes.eq(bool).all() and sup.to_numpy().sum() == len(_edges(fit.B.to_numpy()))


def test_s08_time_series_folds_have_no_leakage():
    folds = sr.time_series_folds(300, 5)
    assert len(folds) == 5
    for tr, te in folds:
        assert tr.max() < te.min() and len(np.intersect1d(tr, te)) == 0
    assert folds[0][0].min() == 0


def test_s09_root_node_and_lambda_dict(scm):
    df, B, order, _ = scm
    root = df.columns[order[0]]
    lam = {c: 0.001 for c in df.columns}
    lam[df.columns[order[-1]]] = 10.0                     # nút cuối bị phạt cực mạnh
    fit = sr.fit_ordered_sem(df, order, "lasso", lam=lam)
    np.testing.assert_allclose(fit.residuals[root], df[root] - df[root].mean(), atol=1e-12)
    assert fit.intercept[root] == pytest.approx(df[root].mean())
    assert fit.B[root].abs().sum() == 0
    assert np.isnan(fit.lambdas[root]) and fit.lambdas[df.columns[order[-1]]] == 10.0
    assert fit.B[df.columns[order[-1]]].abs().sum() == 0
    with pytest.raises(ValueError):
        sr.fit_ordered_sem(df, order, "lasso", lam={root: 0.1})            # thiếu nút không phải gốc


def test_s09_scalar_lambda_bic_and_bad_inputs(scm):
    df, _, order, _ = scm
    f_bic = sr.fit_ordered_sem(df, order, "lasso", lam="bic")
    assert f_bic.lambdas.notna().sum() == len(order) - 1
    with pytest.raises(ValueError):
        sr.fit_ordered_sem(df, order, "ridge", lam="bic")
    with pytest.raises(ValueError):
        sr.fit_ordered_sem(df, order, "huber")
    with pytest.raises(ValueError):
        sr.fit_ordered_sem(df, np.array([0, 1, 2]), "ols")
    f_r = sr.fit_ordered_sem(df, order, "ridge", lam=0.01)
    f_o = sr.fit_ordered_sem(df, order, "ols")
    assert np.max(np.abs(f_r.B.to_numpy() - f_o.B.to_numpy())) < 0.01
    f_e = sr.fit_ordered_sem(df, order, "enet", lam=0.01, l1_ratio=0.5)
    assert np.max(np.abs(f_e.B.to_numpy() - f_o.B.to_numpy())) < 0.05


def test_s09_other_lasso_solvers_agree_with_sklearn(scm):
    df, _, order, _ = scm
    ref = sr.fit_ordered_sem(df.iloc[:2000], order, "lasso", lam=0.02)
    for solver in ("cd", "fista", "admm", "lars"):
        alt = sr.fit_ordered_sem(df.iloc[:2000], order, "lasso", lam=0.02, solver=solver)
        assert np.max(np.abs(alt.B.to_numpy() - ref.B.to_numpy())) < 1e-4, solver


def test_s10_edge_metrics_hand_example():
    true = np.zeros((3, 3))
    true[0, 1], true[0, 2], true[1, 2] = 0.5, 0.4, 0.3
    hat = np.zeros((3, 3))
    hat[0, 1], hat[1, 2], hat[2, 0] = 0.5, 0.3, 0.2          # 2 TP, 1 FP; 0->2 bị đảo thành 2->0
    m = sr.edge_metrics(hat, true)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["shd"] == 1.0                                    # một cạnh đảo chiều tính là một lỗi
    assert m["mse"] == pytest.approx(((0.4 ** 2) + (0.2 ** 2)) / 9)
    perfect = sr.edge_metrics(true, true)
    assert perfect["f1"] == 1.0 and perfect["shd"] == 0.0 and perfect["mse"] == 0.0
    empty = sr.edge_metrics(np.zeros((3, 3)), true)
    assert empty["precision"] == 0.0 and empty["recall"] == 0.0 and empty["f1"] == 0.0 and empty["shd"] == 3.0
    assert sr.edge_metrics(hat, true, tol=0.25)["precision"] == pytest.approx(1.0)


def test_select_lambda_cv_rules_and_bic(scm):
    df, _, order, _ = scm
    j, parents = order[-1], order[:-1]
    X, y = df.to_numpy()[:3000][:, parents], df.to_numpy()[:3000][:, j]
    sel_min = sr.select_lambda_cv(X, y, "lasso", rule="min")
    sel_1se = sr.select_lambda_cv(X, y, "lasso", rule="1se")
    assert sel_min.cv_mean.shape == sel_min.lambdas.shape == sel_min.cv_se.shape
    assert sel_1se.lam >= sel_min.lam and sel_min.criterion == "cv_mse"
    assert sel_min.cv_mean[np.argmin(np.abs(sel_min.lambdas - sel_min.lam))] == sel_min.cv_mean.min()
    for method in ("ridge", "enet"):
        assert sr.select_lambda_cv(X, y, method).lam > 0
    bic = sr.select_lambda_bic(X, y)
    assert bic.criterion == "bic" and bic.lam >= 0
    with pytest.raises(ValueError):
        sr.select_lambda_cv(X, y, "lasso", rule="median")
    with pytest.raises(ValueError):
        sr.select_lambda_cv(X, y, "ols")


def test_oos_r2_table(scm):
    df, _, order, _ = scm
    small = df.iloc[:3000]
    tab = sr.oos_r2(small, order, methods=("ols", "lasso"), n_splits=3)
    assert list(tab.columns) == ["ols", "lasso"] and list(tab.index) == list(df.columns)
    assert tab.loc[df.columns[order[0]]].isna().all()
    assert (tab.drop(index=df.columns[order[0]]).to_numpy() <= 1.0).all()
    assert (tab.drop(index=df.columns[order[0]]).to_numpy() > 0.0).any()


@pytest.mark.parametrize("solver", ["ista", "fista", "admm"])
def test_constant_columns_raise_clear_error(solver):
    rng = np.random.default_rng(0)
    X = np.ones((50, 3))                       # mọi cột hằng => L = 0
    y = rng.standard_normal(50)
    with pytest.raises(ValueError, match="hằng"):
        sr.LASSO_SOLVERS[solver](X, y, 0.1)


def test_one_constant_column_among_others_still_runs():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.standard_normal(100), np.full(100, 3.0)])
    y = X[:, 0] + 0.1 * rng.standard_normal(100)
    for solver in ("ista", "fista", "admm", "cd"):
        res = sr.LASSO_SOLVERS[solver](X, y, 0.01)
        assert abs(res.coef[1]) < 1e-8 and res.coef[0] > 0.5


def test_oos_r2_skips_folds_with_constant_target():
    rng = np.random.default_rng(2)
    n = 300
    a = rng.standard_normal(n)
    b = np.where(np.arange(n) < 150, 1.0, 0.0) + 0.0      # hằng trong các fold đầu: sst = 0
    b[150:] = a[150:] + 0.1 * rng.standard_normal(n - 150)
    data = pd.DataFrame({"a": a, "b": b})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        tab = sr.oos_r2(data, np.array([0, 1]), methods=("ols",), n_splits=5)
    assert np.isfinite(tab.loc["b", "ols"])               # chỉ tính trên các fold sst > 0
    assert not np.isinf(tab.to_numpy()).any()


def test_select_lambda_cv_grid_extends_to_eps_lambda_max():
    """G1: lưới mặc định kéo xuống 1e-4 * lambda_max (lưới 1e-3 làm lambda_CV chạm biên dưới); eps tuỳ chỉnh được."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 4))
    y = X @ np.array([1.0, 0.5, 0.0, 0.0]) + rng.standard_normal(400)
    lmax = sr.lambda_max(X, y)
    sel = sr.select_lambda_cv(X, y, "lasso")
    assert sel.lambdas.max() == pytest.approx(lmax) and sel.lambdas.min() == pytest.approx(1e-4 * lmax)
    old = sr.select_lambda_cv(X, y, "lasso", eps=1e-3, n_lambdas=60)
    assert old.lambdas.min() == pytest.approx(1e-3 * lmax) and old.lambdas.size == 60
