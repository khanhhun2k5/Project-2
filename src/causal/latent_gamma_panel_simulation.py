"""Monte Carlo check of EASE rankings for twelve censored VAR–GARCH series."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from ..core.cache import cached_frame
from ..core.parallel import pmap, spawn_seeds
from .ease import default_k, ease_order_from_matrix, order_agreement
from .latent_gamma_simulation import clip_sample, estimate_censored_pair, simulate_latent, tail_gamma

_PANEL_DIM = 12
_PANEL_NAMES = [f"X{j + 1:02}" for j in range(_PANEL_DIM)]
_EDGES = [(j, j + 1) for j in range(_PANEL_DIM - 1) if j % 4 != 3]
_PAIRS = list(combinations(range(_PANEL_DIM), 2))


def _panel_lag() -> np.ndarray:
    lag = 0.15 * np.eye(_PANEL_DIM)
    for source, target in _EDGES:
        lag[target, source] = 0.25
    return lag


def _fit_panel_pair(observed, lower, upper, status, u, horizon, seed, particles, maxiter):
    return estimate_censored_pair(observed, lower, upper, status, u=u, horizon=horizon,
                                  seed=seed, particles=particles, maxiter=maxiter)


def _evaluate_order(matrix: np.ndarray, oracle_order: np.ndarray, oracle: np.ndarray) -> dict:
    off_diagonal = ~np.eye(len(matrix), dtype=bool)
    if not np.isfinite(matrix[off_diagonal]).all():
        return {"kendall_tau": np.nan, "inversion_fraction": np.nan,
                "matrix_rmse": np.nan, "order": None}
    order = ease_order_from_matrix(matrix)[0]
    positions = np.argsort(order)
    inversions = sum(positions[source] > positions[target] for source, target in _EDGES)
    return {
        "kendall_tau": order_agreement(order, oracle_order),
        "inversion_fraction": inversions / len(_EDGES),
        "matrix_rmse": np.sqrt(np.mean((matrix[off_diagonal] - oracle[off_diagonal]) ** 2)),
        "order": " → ".join(_PANEL_NAMES[j] for j in order),
    }


def run_panel_pilot(*, n: int = 2913, horizon: int = 5, u: float | None = None, repetitions: int = 3,
                    censor_rates: tuple[float, ...] = (0.02, 0.10), oracle_steps: int = 2000,
                    oracle_paths: int = 256, burn: int = 1000, particles: int = 64, maxiter: int = 290,
                    seed: int = 20261204, n_jobs: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return replicate-level metrics and the latent reference Gamma matrix.

    Each of the three independent chains has four nodes and three directed lagged edges.
    A replicate's censoring scenarios share its latent path. Pair convergence is reported
    as a count out of 66. The oracle row reports order and metrics for the long reference.
    """
    if not 1 <= horizon < min(n, oracle_steps) or repetitions < 1:
        raise ValueError("Use at least one repetition and a horizon shorter than both series lengths.")
    if (not censor_rates or len(set(censor_rates)) != len(censor_rates)
            or any(not 0 <= rate < 1 for rate in censor_rates)):
        raise ValueError("Provide distinct censoring rates in [0, 1).")
    u = 1 - default_k(n) / n if u is None else u
    if not 0 < u < 1:
        raise ValueError("The tail threshold u must be strictly between 0 and 1.")
    seeds = [int(s.generate_state(1)[0]) for s in spawn_seeds(seed, 2 + 2 * repetitions)]
    lag = _panel_lag()
    reference = simulate_latent(lag, steps=oracle_steps, paths=oracle_paths, burn=burn,
                                innovation="normal", seed=seeds[0])
    oracle, tail_counts = tail_gamma(reference, u, horizon)
    off_diagonal = ~np.eye(_PANEL_DIM, dtype=bool)
    if not np.isfinite(oracle[off_diagonal]).all():
        raise ValueError("The oracle simulation has too few threshold exceedances. Increase its size.")
    oracle_order = ease_order_from_matrix(oracle)[0]
    calibration = simulate_latent(lag, steps=oracle_steps, paths=64, burn=burn,
                                  innovation="normal", seed=seeds[1]).reshape(-1, _PANEL_DIM)
    bounds = {
        rate: np.quantile(calibration, [rate / 2, 1 - rate / 2], axis=0)
        if rate else np.array([np.full(_PANEL_DIM, -np.inf), np.full(_PANEL_DIM, np.inf)])
        for rate in censor_rates
    }
    key = {"n": n, "horizon": horizon, "u": u, "repetitions": repetitions, "rates": list(censor_rates),
           "oracle_steps": oracle_steps, "oracle_paths": oracle_paths, "burn": burn,
           "particles": particles, "maxiter": maxiter, "seed": seed}

    def compute() -> pd.DataFrame:
        rows = [{"method": "oracle", "replicate": 0, "censor_rate": np.nan, "realized_censor_rate": np.nan,
                 "pair_convergence": np.nan, "exceedances_min": tail_counts.min(),
                 **_evaluate_order(oracle, oracle_order, oracle)}]
        for rep in range(1, repetitions + 1):
            latent = simulate_latent(lag, steps=n, paths=1, burn=burn,
                                     innovation="normal", seed=seeds[rep + 1])
            latent_gamma, latent_counts = tail_gamma(latent, u, horizon)
            rows.append({"method": "latent", "replicate": rep, "censor_rate": np.nan,
                         "realized_censor_rate": 0.0, "pair_convergence": np.nan,
                         "exceedances_min": latent_counts.min(),
                         **_evaluate_order(latent_gamma, oracle_order, oracle)})
            tasks = []
            realized_rates = []
            pair_seeds = spawn_seeds(seeds[repetitions + rep + 1], len(_PAIRS))
            for rate in censor_rates:
                lower, upper = bounds[rate]
                observed, status = clip_sample(latent, lower, upper)
                realized_rate = np.mean(status != 0)
                realized_rates.append(realized_rate)
                naive_gamma, naive_counts = tail_gamma(observed, u, horizon)
                rows.append({"method": "naive", "replicate": rep, "censor_rate": rate,
                             "realized_censor_rate": realized_rate, "pair_convergence": np.nan,
                             "exceedances_min": naive_counts.min(),
                             **_evaluate_order(naive_gamma, oracle_order, oracle)})
                for (i, j), pair_seed in zip(_PAIRS, pair_seeds):
                    cols = [i, j]
                    tasks.append((observed[:, 0, cols], lower[cols], upper[cols], status[:, 0, cols],
                                  u, horizon, int(pair_seed.generate_state(1)[0]), particles, maxiter))
            fits = iter(pmap(_fit_panel_pair, tasks, n_jobs))
            for rate, realized_rate in zip(censor_rates, realized_rates):
                estimated = np.full((_PANEL_DIM, _PANEL_DIM), np.nan)
                converged = 0
                for i, j in _PAIRS:
                    pair_matrix, success = next(fits)
                    estimated[i, j] = pair_matrix[0, 1]
                    estimated[j, i] = pair_matrix[1, 0]
                    converged += int(success)
                rows.append({"method": "censored", "replicate": rep, "censor_rate": rate,
                             "realized_censor_rate": realized_rate, "pair_convergence": converged,
                             "exceedances_min": np.nan,
                             **_evaluate_order(estimated, oracle_order, oracle)})
        return pd.DataFrame(rows)

    rows = cached_frame("latent_gamma_simulation_panel", key, compute, version="2",
                        validate=lambda frame: len(frame) == 1 + repetitions * (1 + 2 * len(censor_rates)))
    return rows, pd.DataFrame(oracle, index=_PANEL_NAMES, columns=_PANEL_NAMES)
