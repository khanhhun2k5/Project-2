"""Monte Carlo benchmarks for upper-tail coefficients under censoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

from ..core.cache import cached_frame
from ..core.parallel import pmap, spawn_seeds
from .ease import default_k
from .latent_gamma_profile import BOUNDS, CensoredPair, LatentTail, _fit_unconstrained

SCENARIOS = {
    "null": (0.0, 0.0, "normal"),
    "weak": (0.10, 0.0, "normal"),
    "strong": (0.25, 0.0, "normal"),
    "reverse": (0.0, 0.25, "normal"),
    "student_t5": (0.25, 0.0, "student_t5"),
}


def simulate_latent(lag, *, steps, paths, burn, innovation, seed):
    """Draw independent paths from a stable VAR(1)–GARCH(1,1)."""
    lag = np.asarray(lag, dtype=float)
    if lag.ndim != 2 or lag.shape[0] != lag.shape[1] or np.max(np.abs(np.linalg.eigvals(lag))) >= 1:
        raise ValueError("The VAR lag matrix must be square and stable.")
    if innovation not in ("normal", "student_t5") or min(paths, steps) < 1 or burn < 0:
        raise ValueError("Invalid simulation settings.")
    rng = np.random.default_rng(seed)
    shape = (burn + steps, paths, lag.shape[0])
    shocks = (rng.standard_normal(shape) if innovation == "normal"
              else rng.standard_t(5, size=shape) * np.sqrt(3 / 5))
    value = np.zeros(shape[1:])
    variance = np.ones(shape[1:])
    out = np.empty_like(shocks[burn:])
    for t, z in enumerate(shocks):
        eps = np.sqrt(variance) * z
        value = value @ lag.T + eps
        variance = 0.04 + 0.08 * eps**2 + 0.88 * variance
        if t >= burn:
            out[t - burn] = value
    return out


def tail_gamma(latent, u, horizon):
    """Empirical upper-tail matrix with both conditioning and future windows on one path."""
    latent = np.asarray(latent, dtype=float)
    steps, paths, n_vars = latent.shape
    if not 0 < u < 1 or not 1 <= horizon < steps:
        raise ValueError("Use a probability in (0, 1) and a valid positive horizon.")
    ranks = rankdata(latent.reshape(-1, n_vars), method="max", axis=0).reshape(latent.shape) / (steps * paths)
    mask = (ranks[:-horizon] > u).reshape(-1, n_vars)
    future = np.lib.stride_tricks.sliding_window_view(ranks[1:], horizon, axis=0).max(axis=-1).reshape(-1, n_vars)
    counts = mask.sum(axis=0)
    totals = mask.astype(float).T @ future
    gamma = np.divide(totals, counts[:, None], out=np.full(totals.shape, np.nan), where=counts[:, None] > 0)
    np.fill_diagonal(gamma, np.nan)
    return gamma, counts


def clip_sample(latent, lower, upper):
    """Keep the censored value and the separate censoring flag."""
    latent = np.asarray(latent)
    return np.clip(latent, lower, upper), np.where(latent <= lower, -1, np.where(latent >= upper, 1, 0))


def estimate_censored_pair(observed, lower, upper, status, *, u, horizon, seed, particles, maxiter):
    observed = pd.DataFrame(observed)
    shape = observed.shape
    lo, hi = (pd.DataFrame(np.broadcast_to(bound, shape)) for bound in (lower, upper))
    has_censoring = bool(np.any(status))
    # With complete observations the particle states are identical and the
    # likelihood is smooth, so two duplicate states suffice for exact scoring.
    model = CensoredPair(observed, lo, hi, pd.DataFrame(status), seed=seed,
                         particles=particles if has_censoring else 2)
    lag_start = np.linalg.lstsq(model.x[:-1], model.x[1:], rcond=None)[0].T
    start = np.clip(np.r_[np.zeros(2), lag_start.ravel(), np.zeros(2), [0.95, 0.95], [0.08, 0.08]],
                    *np.asarray(BOUNDS).T)
    if has_censoring:
        fit = _fit_unconstrained(model, start, maxiter)
    else:
        fit = minimize(lambda params: model.negative_loglik(params) / len(observed), start,
                       method="L-BFGS-B", bounds=BOUNDS, options={"maxiter": maxiter, "ftol": 1e-10})
    sim = LatentTail(horizon, n_paths=96, steps=384, burn=300, seed=seed + 1)
    forward, _ = sim.statistic(fit.x, np.array([u]))
    reverse, _ = sim.statistic(fit.x, np.array([u]), source=1)
    return np.array([[np.nan, forward[0]], [reverse[0], np.nan]]), bool(fit.success)


def _pair_replication(name, lag, innovation, reference, bounds, n, u, horizon, rep, seed, particles, maxiter):
    data_seed, fit_seed = seed.generate_state(2)
    latent = simulate_latent(lag, steps=n, paths=1, burn=1000, innovation=innovation, seed=data_seed)
    latent_gamma, latent_counts = tail_gamma(latent, u, horizon)
    rows = []
    for rate, (lo, hi) in bounds.items():
        observed, flags = clip_sample(latent, lo, hi)
        observed_gamma, observed_counts = tail_gamma(observed, u, horizon)
        fitted, converged = estimate_censored_pair(
            observed[:, 0, :], lo, hi, flags[:, 0, :], u=u, horizon=horizon,
            seed=int(fit_seed), particles=particles, maxiter=maxiter,
        )
        for method, estimate, fit_ok, counts in (
            ("latent", latent_gamma, True, latent_counts),
            ("naive", observed_gamma, True, observed_counts),
            ("censored_garch", fitted, converged, [np.nan, np.nan]),
        ):
            rows.append({"scenario": name, "rep": rep, "censor_target": rate,
                         "censor_actual": float(np.mean(flags != 0)), "method": method, "converged": fit_ok,
                         "gamma_xy": estimate[0, 1], "gamma_yx": estimate[1, 0],
                         "oracle_xy": reference[0, 1], "oracle_yx": reference[1, 0],
                         "events_x": counts[0], "events_y": counts[1]})
    return pd.DataFrame(rows)


def run_pair_pilot(*, n=2913, horizon=5, repetitions=30, censor_rates=(0.0, 0.02, 0.10),
                   seed=20261204, particles=64, maxiter=290, n_jobs=None):
    """Run paired Monte Carlo replications and cache the tidy estimates."""
    u = 1 - default_k(n) / n
    configuration = {"n": n, "p": horizon, "u": u, "rates": list(censor_rates), "repetitions": repetitions,
                     "seed": seed, "particles": particles, "maxiter": maxiter}
    if min(censor_rates) < 0 or max(censor_rates) >= 1:
        raise ValueError("Censoring probabilities must be in [0, 1).")

    def compute():
        tasks = []
        seeds = iter(spawn_seeds(seed, len(SCENARIOS), repetitions + 2))
        for name, (a21, a12, innovation) in SCENARIOS.items():
            lag = np.array([[0.15, a12], [a21, 0.15]])
            oracle = simulate_latent(lag, steps=2048, paths=256, burn=1000, innovation=innovation, seed=next(seeds))
            reference, _ = tail_gamma(oracle, u, horizon)
            if name == "null":
                reference[0, 1] = reference[1, 0] = (reference[0, 1] + reference[1, 0]) / 2
            calibration = simulate_latent(
                lag, steps=2048, paths=64, burn=1000, innovation=innovation, seed=next(seeds),
            ).reshape(-1, 2)
            bounds = {rate: (np.quantile(calibration, [rate / 2, 1 - rate / 2], axis=0) if rate
                             else (np.full(2, -np.inf), np.full(2, np.inf))) for rate in censor_rates}
            tasks.extend((name, lag, innovation, reference, bounds, n, u, horizon, rep, next(seeds), particles, maxiter)
                         for rep in range(repetitions))
        return pd.concat(pmap(_pair_replication, tasks, n_jobs), ignore_index=True)

    return cached_frame("latent_gamma_pair_pilot", configuration, compute, version="2",
                        validate=lambda f: len(f) == len(SCENARIOS) * repetitions * len(censor_rates) * 3)
