"""Mô phỏng SCM + GARCH có kiểm duyệt (có đáp án) và pipeline CGEASE."""
from __future__ import annotations

import numpy as np
import pytest

from src.causal.simulation import CensoredScmSample, garch_scale_paths, simulate_censored_garch_scm
from src.filtering import price_limit_bounds

LIMITS = price_limit_bounds(0.0675)


def _sim(seed=0, n=2000, p=5, **kw):
    return simulate_censored_garch_scm(n, p, np.random.default_rng(seed), limits=kw.pop("limits", LIMITS), **kw)


def test_p01_shapes_censoring_rate_and_masks():
    s = _sim(1, n=3000, p=6)
    assert isinstance(s, CensoredScmSample)
    for arr in (s.x_obs, s.x_latent, s.z, s.sigma, s.censored):
        assert arr.shape == (3000, 6)
    assert s.dag.shape == s.b_true.shape == (6, 6)
    lo, hi = LIMITS
    assert s.x_obs.min() >= lo and s.x_obs.max() <= hi
    np.testing.assert_array_equal(s.censored, (s.x_latent <= lo) | (s.x_latent >= hi))
    np.testing.assert_array_equal(s.x_obs[~s.censored], s.x_latent[~s.censored])
    rate = s.censored.mean()
    assert 0.002 < rate < 0.10, rate
    assert (s.sigma > 0).all()


def test_p01_no_limits_means_no_censoring():
    s = _sim(2, limits=None)
    assert not s.censored.any()
    np.testing.assert_array_equal(s.x_obs, s.x_latent)


def test_p01_b_true_matches_variance_standardisation():
    s = _sim(3, n=50_000, p=4, prob_connect=0.7)
    np.testing.assert_allclose(s.z.var(axis=0), 1.0, atol=0.1)
    assert ((s.b_true != 0) == (s.dag == 1)).all() and (s.b_true >= 0).all()
    s5 = _sim(4, n=50_000, p=4, prob_connect=0.7, noise_df=5.0)
    for j in range(4):
        pa = np.nonzero(s5.dag[:, j])[0]
        if pa.size:
            coef = np.linalg.lstsq(s5.z[:, pa], s5.z[:, j], rcond=None)[0]
            np.testing.assert_allclose(coef, s5.b_true[pa, j], atol=0.05)


def test_p01_signed_coefficients_option():
    s = simulate_censored_garch_scm(500, 6, np.random.default_rng(5), prob_connect=0.9, positive=False)
    assert (s.b_true < 0).any() and (s.b_true > 0).any()


def test_p01_reproducible_and_invalid_inputs():
    a, b = _sim(7), _sim(7)
    np.testing.assert_array_equal(a.x_obs, b.x_obs)
    assert not np.array_equal(a.x_obs, _sim(8).x_obs)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        simulate_censored_garch_scm(100, 3, rng, noise_df=2.0)
    with pytest.raises(ValueError):
        simulate_censored_garch_scm(100, 3, rng, limits=(0.1, -0.1))
    with pytest.raises(ValueError):
        simulate_censored_garch_scm(100, 1, rng)


def test_garch_scale_paths_unconditional_variance():
    rng = np.random.default_rng(9)
    burn, n, p = 500, 20_000, 3
    z = rng.standard_normal((n + burn, p))
    sig = garch_scale_paths(z, rng, (0.05, 0.12), (0.82, 0.90), 0.02, burn)
    assert sig.shape == (n, p) and (sig > 0).all()
    assert abs(np.mean(sig ** 2) / 0.02 ** 2 - 1.0) < 0.3


# ---------------------------------------------------------------------------
# Bước 7: config, cgease.common, steps_filter (C1)
# ---------------------------------------------------------------------------
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.reporting import ReportWriter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mini():
    s = simulate_censored_garch_scm(400, 3, np.random.default_rng(0), limits=LIMITS)
    return pd.DataFrame(s.x_obs, index=pd.bdate_range("2020-01-01", periods=400), columns=list("ABC"))


@pytest.fixture(scope="module")
def bundle(mini):
    from src.cgease import fit_filter_bundle
    return fit_filter_bundle(mini, n_jobs=1, use_cache=False)


@pytest.fixture
def writer(tmp_path):
    return ReportWriter(tmp_path / "figure", tmp_path / "pdf", tmp_path / "table")


def _has(writer, name, figure=True, table=False):
    ok = True
    if figure:
        ok &= (writer.figure_dir / f"{name}.png").exists() and (writer.pdf_dir / f"{name}.pdf").exists()
    if table:
        ok &= (writer.table_dir / f"{name}.csv").exists() and (writer.table_dir / f"{name}.tex").exists()
    return ok


def test_config_cgease_dirs_and_seed(monkeypatch):
    fig, pdf, tab = config.report_dirs("cgease")
    assert fig == ROOT / "report" / "figure" / "cgease"
    assert pdf == ROOT / "report" / "pdf" / "cgease" and tab == ROOT / "report" / "table" / "cgease"
    assert config.CGEASE_SEED == 20261204
    monkeypatch.setattr(config.RUN, "quick", True)
    assert config.report_dirs("cgease")[0] == config.QUICK_ROOT / "figure" / "cgease"
    assert config.report_dirs("ease")[0] == config.QUICK_ROOT / "figure" / "ease"       # kind cũ không đổi


def test_p05_import_cgease_does_not_pull_eda_or_ease_report():
    code = ("import sys, src.cgease, src.pipeline_cgease; "
            "bad = [m for m in sys.modules if m == 'src.eda' or m.startswith('src.eda.') or m == 'src.ease.report']; "
            "print(bad); sys.exit(1 if bad else 0)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_p02_filter_bundle_keys_and_finite_z(bundle, mini):
    keys = {f"{d}_{m}" for d in ("normal", "t", "ged") for m in ("censored", "plain")}
    assert set(bundle.z) == keys == set(bundle.sigma) == set(bundle.fits)
    for k in keys:
        assert bundle.z[k].shape == mini.shape and not bundle.z[k].isna().any().any()
        assert (bundle.sigma[k] > 0).all().all()
        assert list(bundle.z[k].columns) == list("ABC") and bundle.z[k].index.equals(mini.index)
    assert bundle.censored.shape == mini.shape and bundle.censored.dtypes.eq(bool).all()
    assert {"variable", "dist", "model", "mu", "omega", "alpha", "beta", "nu", "persistence", "loglik",
            "n_floor", "n_ceiling", "converged"} <= set(bundle.table.columns)
    assert len(bundle.table) == 18
    assert (bundle.table.loc[bundle.table["dist"] == "normal", "nu"].isna()).all()


def test_p02_cache_roundtrip_reproduces_bundle(mini, tmp_path, monkeypatch):
    from src.cgease import fit_filter_bundle
    monkeypatch.setattr(config, "DATA_INTERIM", tmp_path)
    a = fit_filter_bundle(mini, dists=("t",), n_jobs=1, use_cache=True)
    assert list(tmp_path.glob("cgease_filter_*.parquet"))
    b = fit_filter_bundle(mini, dists=("t",), n_jobs=1, use_cache=True)
    pd.testing.assert_frame_equal(a.z["t_censored"], b.z["t_censored"])
    assert b.fits["t_censored"]["A"].bic == pytest.approx(a.fits["t_censored"]["A"].bic)
    assert b.fits["t_censored"]["A"].lower == pytest.approx(LIMITS[0])
    assert b.fits["t_plain"]["A"].lower is None
    pd.testing.assert_frame_equal(a.table, b.table)


def test_p02_criteria_and_dist_selection(bundle):
    from src.cgease import dist_criteria, select_dist
    crit = dist_criteria(bundle)
    assert {"variable", "dist", "model", "loglik", "aic", "bic", "n_params", "delta_bic"} <= set(crit.columns)
    assert len(crit) == 18 and (crit["delta_bic"] >= -1e-9).all()
    sub = crit[(crit["model"] == "censored") & (crit["variable"] == "A")]
    assert sub.loc[sub["bic"].idxmin(), "delta_bic"] == pytest.approx(0.0)
    best = select_dist(bundle, "bic")
    assert list(best.index) == list("ABC") and set(best) <= {"normal", "t", "ged"}
    for v in "ABC":
        s = crit[(crit["model"] == "censored") & (crit["variable"] == v)]
        assert best[v] == s.loc[s["bic"].idxmin(), "dist"]
    common = select_dist(bundle, "common")
    totals = crit[crit["model"] == "censored"].groupby("dist")["bic"].sum()
    assert (common == totals.idxmin()).all()
    with pytest.raises(ValueError):
        select_dist(bundle, "aic")


def test_p02_pit_table_reproducible(bundle):
    from src.cgease import pit_table
    t1, pit = pit_table(bundle, seed=3)
    t2, _ = pit_table(bundle, seed=3)
    pd.testing.assert_frame_equal(t1, t2)
    assert {"variable", "dist", "model", "ks_stat", "ks_p"} <= set(t1.columns) and len(t1) == 18
    assert t1["ks_p"].between(0, 1).all()
    s = pit[("t", "A")]
    assert ((s > 0) & (s < 1)).all() and len(s) == 400


def test_p03_c1_steps_write_expected_files(bundle, writer):
    from src import cgease
    cgease.stepC1_params(bundle, writer)
    cgease.stepC1_criteria(bundle, writer)
    cgease.stepC1_qq(bundle, writer)
    cgease.stepC1_pit(bundle, writer)
    cgease.stepC1_volatility(bundle, writer)
    cgease.stepC1_imputation(bundle, writer)
    for name in ("C1a_tham_so", "C1b_loglik_aic_bic", "C1c_chon_phan_phoi", "C1g_pit_ks", "C1j_tieu_chi_duoi_trai"):
        assert _has(writer, name, figure=False, table=True), name
    for name in ("C1d_delta_bic", "C1e_qq", "C1f_pit_hist", "C1h_bien_dong", "C1i_phan_du_kiem_duyet"):
        assert _has(writer, name), name
    assert cgease.stepC1_criteria.__name__ == "stepC1_criteria"


# ---------------------------------------------------------------------------
# Bước 8: steps_ease (C2)
# ---------------------------------------------------------------------------

VARIANT_KEYS = {"cg_normal", "cg_t", "cg_ged", "cg_tail", "cg_bic", "cg_common", "plain_normal", "plain_t", "plain_ged", "raw_X"}


def test_c2_z_variants_keys_alignment(bundle, mini):
    from src.cgease import z_variants
    v = z_variants(bundle, mini)
    assert set(v) == VARIANT_KEYS
    for k, df in v.items():
        assert df.shape == mini.shape and list(df.columns) == list("ABC") and not df.isna().any().any(), k
    pd.testing.assert_frame_equal(v["raw_X"], mini)
    pd.testing.assert_frame_equal(v["cg_t"], bundle.z["t_censored"])
    pd.testing.assert_frame_equal(v["plain_ged"], bundle.z["ged_plain"])


def test_c2_gamma_bootstrap_shapes_and_reproducible(bundle):
    from src.cgease import gamma_bootstrap
    z = bundle.z["t_censored"]
    a = gamma_bootstrap(z, n_boot=12, seed=5)
    b = gamma_bootstrap(z, n_boot=12, seed=5)
    assert a["gamma_mean"].shape == a["gamma_se"].shape == a["precedence"].shape == (3, 3)
    assert a["orders"].shape == (12, 3) and a["tau"].shape == (12,)
    np.testing.assert_array_equal(a["gamma_se"], b["gamma_se"])
    off = ~np.eye(3, dtype=bool)
    assert (a["gamma_se"][off] >= 0).all() and np.isnan(np.diag(a["precedence"])).all()
    np.testing.assert_allclose((a["precedence"] + a["precedence"].T)[off], 1.0)


def test_p03_c2_steps_write_expected_files(bundle, mini, writer):
    from src import cgease
    v = cgease.z_variants(bundle, mini)
    cgease.stepC2_gamma(v["cg_tail"], v["raw_X"], writer)
    cgease.stepC2_bootstrap(v["cg_tail"], writer, n_boot=10)
    out = cgease.stepC2_orders(v, writer)
    cgease.stepC2_k_sensitivity(v, writer, nus=(0.3, 0.4, 0.5))
    for name in ("C2b_gamma_Z", "C2c_gamma_se", "C2d_precedence", "C2e_thu_tu", "C2h_k_sensitivity"):
        assert _has(writer, name, figure=False, table=True), name
    for name in ("C2a_gamma_Z_X", "C2c_gamma_se", "C2d_precedence", "C2f_kendall_tau", "C2g_margins",
                 "C2h_k_sensitivity"):
        assert _has(writer, name), name
    tau = out["tau"]
    assert tau.shape == (len(VARIANT_KEYS), len(VARIANT_KEYS))
    np.testing.assert_allclose(np.diag(tau.to_numpy()), 1.0)


# ---------------------------------------------------------------------------
# Bước 9: steps_beta (C3)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def zmini(bundle):
    return bundle.z["t_censored"]


def test_c3_demo_node_is_last_in_order():
    from src.cgease import demo_node
    assert demo_node(np.array([2, 0, 1])) == 1
    with pytest.raises(ValueError):
        demo_node(np.array([0]))


def test_p03_c3_steps_write_expected_files(zmini, writer):
    from src import cgease
    order = np.array([0, 1, 2])
    sol = cgease.stepC3_solvers(zmini, order, writer, max_iter=3000)
    cgease.stepC3_paths(zmini, order, writer)
    cgease.stepC3_selection(zmini, order, writer)
    sem = cgease.stepC3_sem(zmini, order, writer)
    cgease.stepC3_oos(zmini, order, writer, n_splits=3)
    for name in ("C3b_doi_chieu_solver", "C3g_lambda", "C3i_canh", "C3j_r2_oos"):
        assert _has(writer, name, figure=False, table=True), name
    for name in ("C3a_hoi_tu", "C3c_fista_restart", "C3d_admm_rho", "C3e_lasso_path", "C3f_cv_curve",
                 "C3h_B_heatmap", "C3j_r2_oos"):
        assert _has(writer, name), name
    tab = sol["table"]
    assert set(tab.index) == {"ista", "fista", "admm", "cd", "sklearn_cd", "lars"}
    assert (tab["coef_maxdiff"] < 1e-4).all()
    assert set(sem["fits"]) == {"ols", "ridge", "lasso"}
    assert (np.tril(sem["fits"]["lasso"].B.to_numpy()) == 0).all()          # tam giác theo thứ tự [0, 1, 2]


# ---------------------------------------------------------------------------
# Bước 10: steps_recover (C4)
# ---------------------------------------------------------------------------

def test_p03_c4_steps_write_expected_files(bundle, mini, writer):
    from src import cgease
    from src.causal.sem_regression import fit_ordered_sem
    variants = cgease.z_variants(bundle, mini)
    order = np.array([0, 1, 2])
    fit = fit_ordered_sem(variants["cg_tail"], order, "lasso", lam="cv", rule="1se")
    bx = cgease.stepC4_beta_x(fit, bundle, writer)
    gx = cgease.stepC4_gamma_x(fit, bundle, writer, n_rep=3)
    tau = cgease.stepC4_orders(gx, writer)
    for name in ("C4c_beta_x", "C4f_hang_so_duoi", "C4g_thu_tu_X"):
        assert _has(writer, name, figure=False, table=True), name
    for name in ("C4a_ty_so_sigma", "C4b_beta_x_t", "C4d_gamma_4", "C4e_gamma_scatter", "C4h_tau_orders"):
        assert _has(writer, name), name
    tab = bx["table"]
    assert {"nguyen_nhan", "ket_qua", "beta_z", "median", "mean", "geomean", "ls", "beta_ols_X"} <= set(tab.columns)
    g = gx["gammas"]
    assert set(g) == {"gamma_Z_emp", "gamma_X_emp", "gamma_X_model", "gamma_theory"}
    assert all(m.shape == (3, 3) and np.isnan(np.diag(m)).all() for m in g.values())
    assert list(tau.index) == list(tau.columns) == list(g)
    np.testing.assert_allclose(np.diag(tau.to_numpy()), 1.0)
    assert {"alpha_lower", "alpha_upper", "c_lower", "c_upper", "alpha_z_lower"} <= set(gx["tails"].columns)


# ---------------------------------------------------------------------------
# Bước 11: steps_baselines (C5), Monte Carlo
# ---------------------------------------------------------------------------

MC_METRICS = {"scenario", "rep", "method", "sid", "ancestral", "anc_tau", "dag_id", "seconds", "censor_rate", "mse_ols", "mse_ridge",
              "mse_lasso", "f1_ols", "f1_ridge", "f1_lasso", "precision_lasso", "recall_lasso", "gamma_err_theory",
              "gamma_err_emp"}
MC_METHODS = {"cgease_normal", "cgease_t", "cgease_ged", "cgease_tail", "cgease_bic", "plain_normal", "plain_t", "plain_ged",
              "ease_x", "ease_oracle", "ica_lingam", "pairwise_lingam", "rank_pc", "random"}


@pytest.fixture(scope="module")
def mc_censored():
    from src.cgease import run_cgease_montecarlo
    return run_cgease_montecarlo(("censor_7pct",), n_reps=1, n=600, p=4, seed=7, n_jobs=1, use_cache=False)


def test_p04_montecarlo_columns_and_methods(mc_censored):
    df = mc_censored
    assert MC_METRICS <= set(df.columns)
    assert set(df["method"]) == MC_METHODS and set(df["scenario"]) == {"censor_7pct"}
    assert len(df) == len(MC_METHODS)
    assert df["sid"].between(0, 1).all() and df["ancestral"].dropna().between(0, 1).all()
    assert df["seconds"].gt(0).all()
    row = df.set_index("method")
    assert np.isfinite(row.loc["cgease_tail", ["mse_ols", "mse_lasso", "f1_lasso", "gamma_err_theory", "gamma_err_emp"]]).all()
    assert row.loc["ease_oracle", "mse_lasso"] >= 0
    assert row["censor_rate"].nunique() == 1 and 0 < row["censor_rate"].iloc[0] < 0.2


def test_p04_montecarlo_reproducible_by_seed_and_no_censor_skips_plain():
    from src.cgease import run_cgease_montecarlo
    kw = dict(scenarios=("no_censor",), n_reps=1, n=500, p=3, n_jobs=1, use_cache=False)
    a, b = run_cgease_montecarlo(seed=11, **kw), run_cgease_montecarlo(seed=11, **kw)
    cols = [c for c in a.columns if c != "seconds"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    other = run_cgease_montecarlo(seed=12, **kw)
    assert not other[["sid", "anc_tau", "mse_lasso"]].equals(a[["sid", "anc_tau", "mse_lasso"]])
    assert not any(m.startswith("plain_") for m in a["method"])           # không kiểm duyệt => bản thường trùng bản CG
    with pytest.raises(ValueError):
        run_cgease_montecarlo(scenarios=("bogus",), n_reps=1, n=300, p=3, n_jobs=1, use_cache=False)


def test_b05_direct_lingam_default_measure_is_pwling():
    lingam = pytest.importorskip("lingam")
    import inspect
    assert inspect.signature(lingam.DirectLiNGAM).parameters["measure"].default == "pwling"


def test_true_noise_scales_give_unit_variance_and_tail_constants():
    from src.cgease.steps_baselines import true_noise_scales, true_tail_constants
    b = np.zeros((3, 3))
    b[0, 1], b[1, 2] = 0.5, 0.4
    nu = 3.0
    d = true_noise_scales(b, nu)
    A = np.linalg.inv(np.eye(3) - b)
    var_eps_star = (nu / (nu - 2.0)) / d ** 2                      # Var(eps_h / d_h)
    np.testing.assert_allclose((A * A).T @ var_eps_star, 1.0)        # Var(Z_j) = 1 với mọi j
    c = true_tail_constants(b, nu)
    assert c.shape == (3,) and (c > 0).all()
    np.testing.assert_allclose(c * d ** nu, c[0] * d[0] ** nu)       # c_h d_h^nu = hằng số t(nu)


def test_p03_c5_real_steps_write_expected_files(bundle, mini, writer):
    from src import cgease
    variants = cgease.z_variants(bundle, mini)
    real = cgease.stepC5_real_baselines(variants, writer, n_boot=3, n_jobs=1)
    for name in ("C5c_tau_baselines",):
        assert _has(writer, name, figure=False, table=True), name
    for name in ("C5a_sid_giua_phuong_phap", "C5b_on_dinh_bootstrap"):
        assert _has(writer, name), name
    tab = real["table"]
    assert {"method", "ten", "tau_vs_cgease", "sid_vs_cgease", "oos_r2_lasso"} <= set(tab.columns)
    assert tab.loc[tab["method"] == "cgease_tail", "tau_vs_cgease"].iloc[0] == pytest.approx(1.0)


def test_p03_c5_montecarlo_and_summary_files(mc_censored, bundle, mini, writer, monkeypatch):
    from src import cgease
    from src.cgease import steps_baselines as sb
    monkeypatch.setattr(sb, "run_cgease_montecarlo", lambda *a, **k: mc_censored)
    mc = cgease.stepC5_montecarlo(writer, n_reps=1, p=4, n=600, scenarios=("censor_7pct",))
    for name in ("C5h_mc_tom_tat", "C5i_thoi_gian"):
        assert _has(writer, name, figure=False, table=True), name
    for name in ("C5d_mc_sid", "C5e_mc_ancestral", "C5f_mc_beta", "C5g_mc_gamma_err"):
        assert _has(writer, name), name
    variants = cgease.z_variants(bundle, mini)
    real = cgease.stepC5_real_baselines(variants, writer, n_boot=2, n_jobs=1)
    summ = cgease.stepC5_summary(real, mc, writer)
    assert _has(writer, "C5j_tong_hop", figure=False, table=True)
    assert "method" in summ.columns and len(summ) >= 1


# ---------------------------------------------------------------------------
# Vòng sửa 2: QQ theo PIT, tiêu chí đuôi trái, ghép cặp Monte Carlo, khoá đệm, khớp biến thể (C1, C2, C3, C4, C7, G7)
# ---------------------------------------------------------------------------

def _garch_series_with_varying_threshold(seed=0, n=3000, dist="normal"):
    """Chuỗi GARCH(1,1) có biến động thay đổi mạnh (ngưỡng chuẩn hoá a_t = (c - mu)/sigma_t đổi theo t), bị chặn ở +-6.75%."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + 300)
    sig2 = np.empty_like(z)
    sig2[0] = 0.03 ** 2
    om, a, b = 0.03 ** 2 * 0.05, 0.12, 0.83
    for t in range(1, z.size):
        sig2[t] = om + a * (np.sqrt(sig2[t - 1]) * z[t - 1]) ** 2 + b * sig2[t - 1]
    x = np.sqrt(sig2) * z
    lo, hi = LIMITS
    return pd.Series(np.clip(x[300:], lo, hi), index=pd.bdate_range("2015-01-01", periods=n), name="S")


@pytest.fixture(scope="module")
def varying_fit():
    from src.filtering import fit_censored_garch
    x = _garch_series_with_varying_threshold()
    return x, fit_censored_garch(x, *LIMITS, dist="normal")


def test_c1_qq_uses_pit_and_matches_diagonal_with_time_varying_threshold(varying_fit):
    """Mô hình đúng + ngưỡng đổi theo thời gian: QQ theo PIT nằm sát đường chéo, kể cả đuôi trái có phiên chạm sàn."""
    from src.cgease.steps_filter import qq_points
    x, res = varying_fit
    assert res.n_censored_low >= 10                                   # có đủ phiên chạm sàn để kiểm
    th, emp, lt, le = qq_points(res, n_tail=0.05)
    assert th.shape == emp.shape == (len(x),) and np.all(np.diff(emp) >= 0)
    assert np.isfinite(emp).all()
    mid = slice(len(x) // 10, -len(x) // 10)
    np.testing.assert_allclose(emp[mid], th[mid], atol=0.25)
    ratio = le / lt
    assert 0.75 < np.median(ratio) < 1.3, np.median(ratio)           # đuôi trái: log-log quanh đường y = x
    # tái lập theo hạt giống
    np.testing.assert_array_equal(emp, qq_points(res, n_tail=0.05)[1])


def test_c1_old_qq_assumption_would_misplace_floor_hits(varying_fit):
    """Minh hoạ lỗi cũ: phiên chạm sàn KHÔNG phải n_low giá trị z nhỏ nhất khi a_t đổi theo t."""
    _, res = varying_fit
    lows = res.censored.to_numpy() == -1
    z = res.std_resid.to_numpy()
    smallest = np.zeros(z.size, dtype=bool)
    smallest[np.argsort(z)[: lows.sum()]] = True
    assert (lows != smallest).any()


def test_c7_per_obs_loglik_sums_to_fit_loglik(varying_fit):
    from src.cgease.steps_filter import per_obs_loglik
    x, res = varying_fit
    assert per_obs_loglik(res, x.to_numpy()).sum() == pytest.approx(res.loglik, rel=1e-9)
    with pytest.raises(ValueError):
        per_obs_loglik(res, x.to_numpy()[:-1])


def test_c7_left_tail_score_and_selection(bundle):
    from src.cgease import select_dist
    from src.cgease.steps_filter import left_tail_score, tail_criteria
    crit = tail_criteria(bundle)
    assert {"variable", "dist", "model", "tail_score", "frac_zero", "bic_nonzero", "delta_tail"} <= set(crit.columns)
    assert len(crit) == 18 and (crit["delta_tail"] >= -1e-9).all() and crit["frac_zero"].between(0, 1).all()
    best = select_dist(bundle, "tail")
    assert list(best.index) == list("ABC") and set(best) <= {"normal", "t", "ged"}
    sub = crit[(crit["model"] == "censored") & (crit["variable"] == "A")]
    assert best["A"] == sub.loc[sub["tail_score"].idxmax(), "dist"]
    nz = select_dist(bundle, "bic_nonzero")
    assert set(nz) <= {"normal", "t", "ged"}
    r = bundle.fits["t_censored"]["A"]
    x = bundle.data["A"].to_numpy()
    with pytest.raises(ValueError):
        left_tail_score(r, x, level=1.5)
    assert left_tail_score(r, x, 0.05) != left_tail_score(r, x, 0.2)


def test_c7_zero_block_does_not_drive_tail_score():
    """Khối lợi suất bằng 0 làm GED/BIC toàn phần thắng, nhưng không đổi điểm đuôi trái của phần còn lại cho Normal vs t."""
    from src.cgease.steps_filter import left_tail_score
    from src.filtering import fit_censored_garch
    x = _garch_series_with_varying_threshold(seed=3, n=1500)
    x.iloc[::10] = 0.0                                                # 10% phiên không đổi giá
    fits = {d: fit_censored_garch(x, *LIMITS, dist=d) for d in ("normal", "t")}
    sc = {d: left_tail_score(f, x.to_numpy()) for d, f in fits.items()}
    assert all(np.isfinite(v) for v in sc.values())


def test_c3_ancestral_tau_values():
    from src.cgease.steps_baselines import ancestral_tau
    dag = np.zeros((3, 3), dtype=int)
    dag[0, 1] = dag[1, 2] = 1
    assert ancestral_tau(dag, np.array([0, 1, 2])) == pytest.approx(1.0)
    assert ancestral_tau(dag, np.array([2, 1, 0])) == pytest.approx(-1.0)
    assert np.isnan(ancestral_tau(np.zeros((3, 3), dtype=int), np.array([0, 1, 2])))
    # hai nhánh độc lập: mọi thứ tự topo đúng đều cho tau = 1, không phụ thuộc thứ tự topo cụ thể được chọn
    dag2 = np.zeros((4, 4), dtype=int)
    dag2[0, 1] = dag2[2, 3] = 1
    for order in ([0, 1, 2, 3], [2, 3, 0, 1], [0, 2, 1, 3]):
        assert ancestral_tau(dag2, np.array(order)) == pytest.approx(1.0)


def test_c2_montecarlo_common_random_numbers_pair_scenarios():
    """Cùng lần lặp => cùng DAG ở mọi kịch bản; khác lần lặp => khác DAG; chỉ limits / target_vol khác nhau."""
    from src.cgease import run_cgease_montecarlo
    df = run_cgease_montecarlo(("no_censor", "censor_7pct"), n_reps=3, n=400, p=5, seed=5, n_jobs=1, use_cache=False)
    dag = df.groupby(["scenario", "rep"])["dag_id"].agg(lambda s: set(s))
    assert all(len(v) == 1 for v in dag)                              # một DAG mỗi (kịch bản, lần lặp)
    for r in range(3):
        assert dag[("no_censor", r)] == dag[("censor_7pct", r)]
    assert len({next(iter(dag[("no_censor", r)])) for r in range(3)}) >= 2
    assert (df.loc[df["scenario"] == "no_censor", "censor_rate"] == 0).all()
    assert (df.loc[df["scenario"] == "censor_7pct", "censor_rate"] > 0).any()


def test_c2_paired_differences_use_same_rep():
    from src.cgease.steps_baselines import paired_scenario_effect, paired_vs_method
    rows = []
    for sc, shift in (("no_censor", 0.0), ("censor_7pct", 0.1)):
        for rep in range(4):
            for m, base in (("cgease_tail", 0.2), ("ica_lingam", 0.1)):
                rows.append({"scenario": sc, "rep": rep, "method": m, "sid": base + 0.01 * rep + shift,
                             "ancestral": base + shift, "anc_tau": 1 - base})
    df = pd.DataFrame(rows)
    eff = paired_scenario_effect(df)
    assert set(eff["scenario"]) == {"censor_7pct"} and (eff["n_pairs"] == 4).all()
    sid = eff[(eff["metric"] == "sid") & (eff["method"] == "ica_lingam")].iloc[0]
    assert sid["diff_mean"] == pytest.approx(0.1) and sid["diff_se"] == pytest.approx(0.0, abs=1e-12)   # nhiễu theo rep triệt tiêu
    vs = paired_vs_method(df)
    row = vs[(vs["metric"] == "ancestral") & (vs["scenario"] == "no_censor")].iloc[0]
    assert row["method"] == "ica_lingam" and row["diff_mean"] == pytest.approx(-0.1)


def test_c4_mc_cache_key_depends_on_limits_scenario_and_sim_params(monkeypatch):
    from src.cgease import steps_baselines as sb
    from src.cgease.common import CGEASE_CACHE_VERSION
    from src.core.cache import cache_path

    def path(**kw):
        a = dict(scenarios=("no_censor", "censor_7pct"), n_reps=3, n=400, p=4, seed=1)
        a.update(kw)
        return cache_path("cgease_mc", sb.mc_spec(**a), CGEASE_CACHE_VERSION)

    base = path()
    assert path() == base
    monkeypatch.setattr(config, "NEAR_LIMIT_RETURN", 0.05)
    assert path() != base                                              # đổi ngưỡng kiểm duyệt => đệm khác
    monkeypatch.undo()
    assert path() == base
    monkeypatch.setitem(sb.SCENARIOS["censor_7pct"], "target_vol", 0.05)
    assert path() != base                                              # đổi nội dung kịch bản
    monkeypatch.undo()
    monkeypatch.setattr(sb, "NOISE_DF", 5.0)
    assert path() != base
    monkeypatch.undo()
    monkeypatch.setattr(sb, "DAG_METHODS", ("ica_lingam",))
    assert path() != base
    monkeypatch.undo()
    monkeypatch.setattr(sb, "_sim_defaults", lambda: {"prob_connect": 0.5})
    assert path() != base
    assert path(scenarios=("no_censor",)) != base
    with pytest.raises(ValueError):
        sb.mc_spec(("bogus",), 1, 100, 3, 0)


def test_c4_mc_cache_validate_rejects_wrong_reps(monkeypatch):
    from src.cgease import run_cgease_montecarlo
    kw = dict(scenarios=("no_censor",), n=300, p=3, seed=2, n_jobs=1, use_cache=True)
    a = run_cgease_montecarlo(n_reps=1, **kw)
    assert a["rep"].nunique() == 1
    b = run_cgease_montecarlo(n_reps=2, **kw)                          # khoá khác (n_reps) => tính mới
    assert b["rep"].nunique() == 2


def test_g7_recover_steps_reject_fit_from_other_variant(bundle, mini, writer):
    from src import cgease
    from src.causal.sem_regression import fit_ordered_sem
    variants = cgease.z_variants(bundle, mini)
    order = np.array([0, 1, 2])
    wrong = fit_ordered_sem(variants["raw_X"], order, "ols")          # SEM trên X, không phải Z đã lọc
    with pytest.raises(ValueError, match="khớp|ước lượng"):
        cgease.stepC4_beta_x(wrong, bundle, writer)
    with pytest.raises(ValueError):
        cgease.stepC4_gamma_x(wrong, bundle, writer, n_rep=2)
    right = fit_ordered_sem(variants["cg_tail"], order, "ols")
    cgease.stepC4_beta_x(right, bundle, writer)                        # biến thể đúng thì chạy bình thường
    # truyền đúng dists cho biến thể khác
    only_t = pd.Series("t", index=list("ABC"))
    fit_t = fit_ordered_sem(bundle.z["t_censored"], order, "ols")
    cgease.stepC4_beta_x(fit_t, bundle, writer, dists=only_t)


def test_g4_gamma_heatmaps_share_colour_scale():
    from src.cgease.common import GAMMA_VMAX, GAMMA_VMIN
    assert (GAMMA_VMIN, GAMMA_VMAX) == (0.5, 1.0)
