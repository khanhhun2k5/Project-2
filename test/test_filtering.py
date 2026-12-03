"""Bộ lọc trước EASE: AR/ARMA/GARCH, GARCH có kiểm duyệt, mô hình nhân tố."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.filtering import (
    factor_residuals,
    filter_panel,
    fit_censored_garch,
    fit_univariate,
    loo_market_residuals,
    marchenko_pastur_count,
    pca_residuals,
    truncated_t_moments,
    volatility_clustering_tests,
)


def simulate_garch_t(n, rng, omega=0.05, a=0.08, b=0.9, nu=5.0, phi=0.0, burn=500):
    s = np.sqrt((nu - 2) / nu)
    z = rng.standard_t(nu, n + burn) * s
    e = np.empty(n + burn)
    r = np.zeros(n + burn)
    sig2 = omega / (1 - a - b)
    for t in range(n + burn):
        if t:
            sig2 = omega + a * e[t - 1] ** 2 + b * sig2
        e[t] = np.sqrt(sig2) * z[t]
        r[t] = (phi * r[t - 1] if t else 0.0) + e[t]
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.Series(r[burn:] / 100, index=idx)


@pytest.fixture(scope="module")
def garch_series():
    return simulate_garch_t(2500, np.random.default_rng(1), phi=0.3).rename("G")


def test_clustering_detected_like_eda(garch_series):
    rng = np.random.default_rng(2)
    iid = pd.Series(rng.standard_t(5, garch_series.size) / 100, index=garch_series.index, name="I")
    res = volatility_clustering_tests(pd.concat([garch_series, iid], axis=1)).set_index("variable")
    assert bool(res.loc["G", "clustering"]) and not bool(res.loc["I", "clustering"])


def test_ar_garch_recovers_persistence(garch_series):
    fit = fit_univariate(garch_series, mean="ar", vol="garch")
    assert fit.ar_order >= 1 and fit.ma_order == 0
    assert fit.persistence == pytest.approx(0.98, abs=0.1)
    assert fit.std_resid.var() == pytest.approx(1.0, abs=0.15)
    assert acorr_ljungbox(fit.std_resid ** 2, lags=[10])["lb_pvalue"].iloc[0] > 0.01


def test_arma_order_selection():
    rng = np.random.default_rng(3)
    e = rng.standard_normal(3000)
    x = np.zeros_like(e)
    for t in range(1, e.size):
        x[t] = 0.6 * x[t - 1] + e[t] + 0.5 * e[t - 1]
    s = pd.Series(x, name="A")
    assert (fit_univariate(s, mean="arma").ar_order, fit_univariate(s, mean="arma").ma_order) == (1, 1)
    assert fit_univariate(s, mean="ar").ma_order == 0


def test_filter_panel_applies_garch_only_with_clustering(garch_series):
    rng = np.random.default_rng(4)
    iid = pd.Series(rng.standard_t(5, garch_series.size) / 100, index=garch_series.index, name="I")
    wide = pd.concat([garch_series, iid], axis=1)
    fp = filter_panel(wide, "ar_garch", pd.Series({"G": True, "I": False}), n_jobs=1)
    tab = fp.table.set_index("variable")
    assert tab.loc["G", "vol_model"] == "garch" and tab.loc["I", "vol_model"] == "none"
    assert not fp.residuals.isna().any().any() and list(fp.residuals.columns) == ["G", "I"]
    with pytest.raises(ValueError):
        filter_panel(wide, "garch_only")


@pytest.mark.parametrize("nu", [2.5, 5.0, 12.0])
@pytest.mark.parametrize("a", [-1.5, 0.3, 2.0])
def test_truncated_t_moments_match_quadrature(nu, a):
    s = np.sqrt((nu - 2) / nu)
    pdf = lambda z: stats.t.pdf(z / s, nu) / s                       # noqa: E731
    for side, lo, hi in (("upper", a, np.inf), ("lower", -np.inf, a)):
        mass = integrate.quad(pdf, lo, hi)[0]
        m1 = integrate.quad(lambda z: z * pdf(z), lo, hi)[0] / mass
        m2 = integrate.quad(lambda z: z * z * pdf(z), lo, hi)[0] / mass
        g1, g2 = truncated_t_moments(np.array([a]), nu, side)
        assert g1[0] == pytest.approx(m1, abs=1e-6) and g2[0] == pytest.approx(m2, abs=1e-6)


def test_censored_garch_beats_plain_on_clipped_data():
    rng = np.random.default_rng(5)
    r = simulate_garch_t(3000, rng, omega=0.05, a=0.08, b=0.9, nu=4.0).rename("C")
    lo, hi = np.quantile(r, [0.03, 0.97])
    clipped = r.clip(lo, hi)
    cens = fit_censored_garch(clipped, lo, hi)
    plain = fit_censored_garch(clipped, None, None)
    assert cens.converged and cens.n_censored_low + cens.n_censored_high > 100
    assert abs(cens.params["nu"] - 4.0) < abs(plain.params["nu"] - 4.0)
    assert abs(cens.params["persistence"] - 0.98) <= abs(plain.params["persistence"] - 0.98) + 0.01
    sd_lo = (lo - cens.params["mu"]) / cens.cond_vol[cens.censored == -1]
    assert (cens.std_resid[cens.censored == -1] < sd_lo).all()      # thay bằng E[z | z <= a] < a
    free = fit_censored_garch(r, None, None)                       # không chặn: khôi phục tham số
    assert free.params["nu"] == pytest.approx(4.0, abs=1.2)
    assert free.params["persistence"] == pytest.approx(0.98, abs=0.04)


@pytest.fixture(scope="module")
def one_factor():
    rng = np.random.default_rng(6)
    n, p = 3000, 8
    f = rng.standard_t(4, (n, 1))
    x = f * rng.uniform(0.7, 1.2, p) + rng.standard_t(4, (n, p))
    return pd.DataFrame(x, columns=[f"S{i}" for i in range(p)])


def test_factor_models_remove_common_factor(one_factor):
    assert marchenko_pastur_count(one_factor) == 1
    p = one_factor.shape[1]
    off = ~np.eye(p, dtype=bool)
    # Nhân tố ước lượng từ chính x (chứa nhiễu riêng) ⇒ phần dư bị ép tương quan ÂM, cỡ −1/(p−1):
    # khó khăn cố hữu khi lọc nhân tố trước EASE (nhiễu không còn độc lập).
    for method in ("pca", "fa"):
        corr = factor_residuals(one_factor, method).resid_corr.to_numpy()[off]
        assert -0.25 < corr.mean() < -0.05 and corr.max() < 0
    pca = factor_residuals(one_factor, "pca")
    assert pca.resid_corr.to_numpy()[off].mean() == pytest.approx(-1 / (p - 1), abs=0.05)
    assert pca_residuals(one_factor, 2).rank == p - 2


def test_loo_excludes_own_stock(one_factor):
    res = loo_market_residuals(one_factor)
    assert (res.loadings["beta"] > 0).all()
    xs = (one_factor - one_factor.mean()) / one_factor.std()
    for j, c in enumerate(one_factor.columns):
        expected = xs.drop(columns=c).mean(axis=1)
        np.testing.assert_allclose(res.factors.iloc[:, j], expected, atol=1e-12)
