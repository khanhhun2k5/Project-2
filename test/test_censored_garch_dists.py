"""Censored GARCH tổng quát (Normal / Student-t / GED): hồi quy GARCH-t cũ, mômen cắt cụt, khôi phục tham số, PIT."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.filtering import fit_censored_garch

REF = Path(__file__).parent / "data" / "censored_t_reference.json"
LO, HI = np.log(1 - 0.0675), np.log(1 + 0.0675)


def reference_series(n: int = 1200, seed: int = 11) -> pd.Series:
    """Chuỗi GARCH-t cố định (dùng cho tham chiếu hồi quy; KHÔNG đổi tham số)."""
    rng = np.random.default_rng(seed)
    nu, omega, a, b = 5.0, 4e-6, 0.09, 0.88
    z = rng.standard_t(nu, n + 300) * np.sqrt((nu - 2) / nu)
    e = np.empty(n + 300)
    sig2 = omega / (1 - a - b)
    for t in range(n + 300):
        if t:
            sig2 = omega + a * e[t - 1] ** 2 + b * sig2
        e[t] = np.sqrt(sig2) * z[t]
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(e[300:] * 3 + 0.0003, index=idx, name="REF")


def test_g01_t_regression_matches_pre_change_reference():
    ref = json.loads(REF.read_text())
    r = reference_series()
    for key, (lo, hi) in {"plain": (None, None), "censored": (LO, HI)}.items():
        res = fit_censored_garch(r, lo, hi)
        want = ref[key]
        for k, v in want["params"].items():
            assert abs(res.params[k] - v) < 1e-10, (key, k)
        assert abs(res.loglik - want["loglik"]) < 1e-8
        np.testing.assert_allclose(res.std_resid.to_numpy(), np.array(want["std_resid"]), atol=1e-10)


# ---------------------------------------------------------------------------
# Bước 1: mômen cắt cụt và hàm phân phối chuẩn hoá
# ---------------------------------------------------------------------------
import pytest  # noqa: E402
from scipy import integrate, special, stats  # noqa: E402

from src.filtering import censored_garch as cg  # noqa: E402

A_GRID = [-2.0, 0.0, 1.0, 3.0, 6.0]
NU_GRID = [0.8, 1.0, 1.5, 2.0, 3.0]


def ged_scale(nu: float) -> float:
    return float(np.sqrt(special.gamma(1 / nu) / special.gamma(3 / nu)))


def _quad_moments(pdf, a: float, side: str) -> tuple[float, float]:
    """E[z | z>=a] và E[z^2 | z>=a] (hoặc phía dưới) bằng tích phân số."""
    lo, hi = (a, np.inf) if side == "upper" else (-np.inf, a)
    m0 = integrate.quad(pdf, lo, hi, epsabs=0, epsrel=1e-11, limit=400)[0]
    m1 = integrate.quad(lambda z: z * pdf(z), lo, hi, epsabs=0, epsrel=1e-11, limit=400)[0]
    m2 = integrate.quad(lambda z: z * z * pdf(z), lo, hi, epsabs=0, epsrel=1e-11, limit=400)[0]
    return m1 / m0, m2 / m0


def test_price_limit_bounds():
    lo, hi = cg.price_limit_bounds(0.0675)
    assert lo == pytest.approx(np.log(1 - 0.0675)) and hi == pytest.approx(np.log(1.0675))


@pytest.mark.parametrize("side", ["upper", "lower"])
def test_g02_truncated_normal_matches_quad(side):
    a = np.array(A_GRID)
    m1, m2 = cg.truncated_normal_moments(a, side)
    for k, ak in enumerate(A_GRID):
        e1, e2 = _quad_moments(stats.norm.pdf, ak, side)
        assert m1[k] == pytest.approx(e1, rel=1e-7, abs=1e-12)
        assert m2[k] == pytest.approx(e2, rel=1e-7)


@pytest.mark.parametrize("side", ["upper", "lower"])
@pytest.mark.parametrize("nu", NU_GRID)
def test_g02_truncated_ged_matches_quad(nu, side):
    a = np.array(A_GRID)
    m1, m2 = cg.truncated_ged_moments(a, nu, side)
    s = ged_scale(nu)
    pdf = lambda z: stats.gennorm.pdf(z, nu, scale=s)  # noqa: E731
    for k, ak in enumerate(A_GRID):
        e1, e2 = _quad_moments(pdf, ak, side)
        assert m1[k] == pytest.approx(e1, rel=1e-7, abs=1e-10), (nu, ak)
        assert m2[k] == pytest.approx(e2, rel=1e-7), (nu, ak)


def test_g02_invalid_side_raises():
    with pytest.raises(ValueError):
        cg.truncated_normal_moments(np.array([0.0]), "mid")
    with pytest.raises(ValueError):
        cg.truncated_ged_moments(np.array([0.0]), 1.5, "mid")


def test_g03_ged_nu2_equals_normal():
    a = np.array(A_GRID)
    z = np.linspace(-6, 6, 25)
    np.testing.assert_allclose(cg.std_logpdf(z, "ged", 2.0), cg.std_logpdf(z, "normal", None), atol=1e-10)
    np.testing.assert_allclose(cg.std_logsf(a, "ged", 2.0), cg.std_logsf(a, "normal", None), atol=1e-10)
    for side in ("upper", "lower"):
        g1, g2 = cg.truncated_ged_moments(a, 2.0, side)
        n1, n2 = cg.truncated_normal_moments(a, side)
        np.testing.assert_allclose(g1, n1, atol=1e-10)
        np.testing.assert_allclose(g2, n2, atol=1e-10)


@pytest.mark.parametrize("nu", NU_GRID)
def test_g03_ged_logpdf_matches_gennorm_and_unit_variance(nu):
    z = np.linspace(-5, 5, 41)
    np.testing.assert_allclose(cg.std_logpdf(z, "ged", nu), stats.gennorm.logpdf(z, nu, scale=ged_scale(nu)),
                               atol=1e-10)
    var = integrate.quad(lambda x: x * x * np.exp(cg.std_logpdf(np.array(x), "ged", nu)), -np.inf, np.inf,
                         epsabs=0, epsrel=1e-8, limit=400)[0]
    assert var == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize(("dist", "shape"), [("normal", None), ("t", 5.0), ("ged", 0.8), ("ged", 1.3), ("ged", 3.0),
                                             ("ged", 5.0)])
def test_g04_logsf_finite_and_monotone(dist, shape):
    a = np.array([-5.0, 0.0, 1.0, 5.0, 10.0, 20.0, 40.0])
    ls = cg.std_logsf(a, dist, shape)
    assert np.all(np.isfinite(ls))
    assert np.all(np.diff(ls) < 0)
    np.testing.assert_allclose(cg.std_logcdf(-a, dist, shape), ls, atol=1e-12)


@pytest.mark.parametrize(("dist", "shape"), [("normal", None), ("t", 5.0), ("ged", 0.8), ("ged", 3.0)])
def test_g04_cdf_ppf_roundtrip(dist, shape):
    u = np.array([0.001, 0.05, 0.5, 0.9, 0.999])
    np.testing.assert_allclose(cg.std_cdf(cg.std_ppf(u, dist, shape), dist, shape), u, atol=1e-10)


@pytest.mark.parametrize("nu", [1.3, 3.0, 5.0])
def test_g04_ged_moments_extreme_a_finite(nu):
    m1, m2 = cg.truncated_ged_moments(np.array([20.0, 40.0]), nu, "upper")
    assert np.all(np.isfinite(m1)) and np.all(np.isfinite(m2))
    assert np.all(m1 >= np.array([20.0, 40.0]) - 1e-9)


def test_g05_t_moments_via_dispatch():
    a = np.array(A_GRID)
    for side in ("upper", "lower"):
        got = cg.truncated_moments(a, "t", 5.0, side)
        want = cg.truncated_t_moments(a, 5.0, side)
        np.testing.assert_allclose(got[0], want[0], atol=1e-14)
        np.testing.assert_allclose(got[1], want[1], atol=1e-14)
    with pytest.raises(ValueError):
        cg.truncated_moments(a, "cauchy", None, "upper")


# ---------------------------------------------------------------------------
# Bước 2: fit_censored_garch(dist), aic/bic, fit_garch_panel, pit_values
# ---------------------------------------------------------------------------
from src.filtering import censored_garch_panel, fit_garch_panel, pit_values  # noqa: E402

TRUE = {"omega": 4e-6, "a": 0.08, "b": 0.88}


def simulate_garch(dist: str, n: int, seed: int, shape: float | None = None) -> pd.Series:
    """GARCH(1,1) với nhiễu chuẩn hoá Normal / t(shape) / GED(shape), phương sai 1."""
    rng = np.random.default_rng(seed)
    m = n + 300
    if dist == "normal":
        z = rng.standard_normal(m)
    elif dist == "t":
        z = rng.standard_t(shape, m) * np.sqrt((shape - 2) / shape)
    else:
        z = stats.gennorm.rvs(shape, scale=ged_scale(shape), size=m, random_state=rng)
    e = np.empty(m)
    sig2 = TRUE["omega"] / (1 - TRUE["a"] - TRUE["b"])
    for t in range(m):
        if t:
            sig2 = TRUE["omega"] + TRUE["a"] * e[t - 1] ** 2 + TRUE["b"] * sig2
        e[t] = np.sqrt(sig2) * z[t]
    return pd.Series(e[300:] * 3, index=pd.bdate_range("2010-01-01", periods=n), name=dist)


def two_percent_limits(r: pd.Series) -> tuple[float, float]:
    lo, hi = np.quantile(r, [0.01, 0.99])
    return float(lo), float(hi)


def test_g10_aic_bic_nparams_and_nu_nan():
    r = simulate_garch("normal", 600, 3)
    lo, hi = two_percent_limits(r)
    for dist, k in (("normal", 4), ("t", 5), ("ged", 5)):
        res = fit_censored_garch(r, lo, hi, dist=dist)
        assert res.dist == dist and res.nobs == len(r) and res.n_params == k
        assert res.aic == pytest.approx(-2 * res.loglik + 2 * k)
        assert res.bic == pytest.approx(-2 * res.loglik + k * np.log(len(r)))
    assert np.isnan(fit_censored_garch(r, lo, hi, dist="normal").params["nu"])
    assert set(res.params) == {"mu", "omega", "alpha", "beta", "nu", "persistence"}


def test_g10_default_dist_is_t():
    res = fit_censored_garch(reference_series(500), None, None)
    assert res.dist == "t" and res.n_params == 5


def test_g09_invalid_dist_raises():
    r = reference_series(300)
    with pytest.raises(ValueError):
        fit_censored_garch(r, None, None, dist="cauchy")
    with pytest.raises(ValueError):
        censored_garch_panel(r.to_frame(), LO, HI, n_jobs=1, dist="cauchy")
    with pytest.raises(ValueError):
        fit_garch_panel(r.to_frame(), None, None, "cauchy", n_jobs=1)


def test_g09_panel_keeps_old_columns_and_accepts_dist():
    wide = pd.concat([reference_series(400, 1).rename("A"), reference_series(400, 2).rename("B")], axis=1)
    z_c, z_p, table = censored_garch_panel(wide, LO, HI, n_jobs=1)
    assert list(z_c.columns) == ["A", "B"] and list(z_p.columns) == ["A", "B"]
    assert {"variable", "model", "mu", "omega", "alpha", "beta", "nu", "persistence", "loglik", "n_floor",
            "n_ceiling", "converged"} <= set(table.columns)
    _, _, tab_n = censored_garch_panel(wide, LO, HI, n_jobs=1, dist="normal")
    assert tab_n["nu"].isna().all()


def test_g09_fit_garch_panel_returns_dict():
    wide = pd.concat([reference_series(400, 1).rename("A"), reference_series(400, 2).rename("B")], axis=1)
    out = fit_garch_panel(wide, LO, HI, "ged", n_jobs=1)
    assert list(out) == ["A", "B"] and all(v.dist == "ged" for v in out.values())
    for res in out.values():                      # số phiên kiểm duyệt khớp mặt nạ (x <= LO) | (x >= HI)
        x = wide[res.censored.name].to_numpy()
        assert res.n_censored_low == int((x <= LO).sum()) and res.n_censored_high == int((x >= HI).sum())
        assert res.n_censored_low + res.n_censored_high == int(((x <= LO) | (x >= HI)).sum())


@pytest.mark.parametrize(("dist", "shape"), [("normal", None), ("t", 5.0), ("ged", 1.3)])
def test_g08_pit_uniform_and_censored_intervals(dist, shape):
    r = simulate_garch(dist, 1500, 41, shape)
    lo, hi = two_percent_limits(r)
    res = fit_censored_garch(r, lo, hi, dist=dist)
    assert res.n_censored_low + res.n_censored_high > 0
    u = pit_values(res, lo, hi, np.random.default_rng(0))
    assert u.index.equals(r.index) and ((u > 0) & (u < 1)).all()
    assert stats.kstest(u.to_numpy(), "uniform").pvalue > 0.01
    sd = res.cond_vol.to_numpy()
    mu = res.params["mu"]
    sh = None if dist == "normal" else res.params["nu"]
    hi_m, lo_m = (res.censored == 1).to_numpy(), (res.censored == -1).to_numpy()
    assert (u.to_numpy()[hi_m] >= cg.std_cdf((hi - mu) / sd[hi_m], dist, sh) - 1e-12).all()
    assert (u.to_numpy()[lo_m] <= cg.std_cdf((lo - mu) / sd[lo_m], dist, sh) + 1e-12).all()


def test_pit_defaults_use_limits_stored_in_fit():
    r = reference_series()
    res = fit_censored_garch(r, LO, HI)
    assert res.lower == LO and res.upper == HI
    plain = fit_censored_garch(r, None, None)
    assert plain.lower is None and plain.upper is None
    u_default = pit_values(res, rng=np.random.default_rng(3))
    u_explicit = pit_values(res, LO, HI, np.random.default_rng(3))
    np.testing.assert_array_equal(u_default.to_numpy(), u_explicit.to_numpy())
    assert ((pit_values(plain, rng=np.random.default_rng(0)) > 0).all())


def test_bic_aic_raise_when_nobs_not_positive():
    res = fit_censored_garch(reference_series(300), None, None)
    from dataclasses import replace
    bad = replace(res, nobs=0)
    with pytest.raises(ValueError, match="nobs"):
        _ = bad.bic
    with pytest.raises(ValueError, match="nobs"):
        _ = bad.aic
    assert np.isfinite(res.bic) and np.isfinite(res.aic)


@pytest.fixture(scope="module")
def recovery_fits():
    """Mô phỏng 3 nhiễu x ước lượng 3 phân phối (kiểm duyệt ~2%). Chậm."""
    out = {}
    for gen, shape in (("normal", None), ("t", 6.0), ("ged", 1.3)):
        r = simulate_garch(gen, 3000, {"normal": 21, "t": 22, "ged": 23}[gen], shape)
        lo, hi = two_percent_limits(r)
        out[gen] = {d: fit_censored_garch(r, lo, hi, dist=d) for d in cg.DISTS}
    return out


@pytest.mark.slow
@pytest.mark.parametrize(("gen", "shape"), [("normal", None), ("t", 6.0), ("ged", 1.3)])
def test_g06_parameter_recovery(recovery_fits, gen, shape):
    res = recovery_fits[gen][gen]
    assert abs(res.params["alpha"] - TRUE["a"]) < 0.04
    assert abs(res.params["beta"] - TRUE["b"]) < 0.06
    if shape is not None:
        assert abs(res.params["nu"] - shape) < 0.3 * shape
    assert res.n_censored_low + res.n_censored_high > 0


@pytest.mark.slow
def test_g07_bic_selects_generating_dist(recovery_fits):
    hits = sum(min(fits, key=lambda d: fits[d].bic) == gen for gen, fits in recovery_fits.items())
    assert hits >= 2
