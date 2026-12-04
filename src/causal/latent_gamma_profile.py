"""Particle likelihood and finite-threshold profiles for a censored VAR–GARCH pair."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import optimize, signal, special, stats

from ..core.cache import cached_frame, data_fingerprint
from ..core.parallel import pmap


@dataclass(frozen=True)
class VarGarch:
    mean: np.ndarray
    lag: np.ndarray
    variance: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray

    @classmethod
    def unpack(cls, params: np.ndarray) -> VarGarch:
        persistence, shock_share = params[8:10], params[10:12]
        return cls(params[:2], params[2:6].reshape(2, 2), np.exp(params[6:8]),
                   persistence * shock_share, persistence * (1 - shock_share))

    @property
    def omega(self) -> np.ndarray:
        return self.variance * (1 - self.alpha - self.beta)


# Each VAR row has absolute sum <= 0.98, so every candidate is stable.
BOUNDS = [(-1.0, 1.0)] * 2 + [(-0.49, 0.49)] * 4 + [(-2.0, 2.0)] * 2 + [(0.02, 0.995)] * 2 + [(0.002, 0.95)] * 2
LOG_2PI = np.log(2 * np.pi)


class CensoredPair:
    """Conditional particle likelihood with independent joint Gaussian innovations.

    Fully observed runs are integrated together. At censored dates, conditional
    draws come from the corresponding truncated normals and their probabilities
    enter the importance weights. Particles propagate both the latent level and
    its variance. Initial levels and variances are the stationary means.
    """

    def __init__(self, observed: pd.DataFrame, lower: pd.DataFrame, upper: pd.DataFrame,
                 status: pd.DataFrame, particles: int = 64, seed: int = 0, *,
                 calibration_size: int | None = None):
        if observed.shape[1] != 2 or len(observed) < 3 or particles < 2:
            raise ValueError("Provide two aligned series and at least two particles.")
        for frame in (lower, upper, status):
            if not frame.index.equals(observed.index) or not frame.columns.equals(observed.columns):
                raise ValueError("Bounds and censoring status must match the observations.")
        if not np.isin(status.to_numpy(), [-1, 0, 1]).all():
            raise ValueError("Censoring indicators must be -1, 0 or 1.")
        if np.any(lower.to_numpy() >= upper.to_numpy()):
            raise ValueError("Each lower bound must be below its upper bound.")
        if calibration_size is not None and not 3 <= calibration_size <= len(observed):
            raise ValueError("Calibration size must contain at least three observed rows.")
        calibration = observed.iloc[:calibration_size]
        center, scale = calibration.mean(), calibration.std(ddof=0)
        if not np.isfinite(observed.to_numpy()).all() or not (scale > 0).all():
            raise ValueError("Observations must be finite with positive marginal variances.")
        self.center, self.scale = center, scale
        self.x = ((observed - center) / scale).to_numpy()
        self.status = status.to_numpy()
        self.boundary = np.where(self.status < 0, (lower - center) / scale, (upper - center) / scale)
        if not np.isfinite(self.boundary[self.status != 0]).all():
            raise ValueError("Censored observations require finite active bounds.")
        self.censored_times = np.flatnonzero(np.any(self.status != 0, axis=1))
        self.particles = particles
        rng = np.random.default_rng(seed)
        self.uniforms = rng.uniform(1e-12, 1 - 1e-12, (len(self.censored_times), particles, 2))
        # For holdout scoring, the training resampling stream must not depend
        # on how many censored observations there are after the split.
        resampling_rng = rng if calibration_size is None else np.random.default_rng(np.random.SeedSequence([seed, 1]))
        self.resampling = resampling_rng.random(len(self.censored_times))

    def initial(self, fits: list) -> np.ndarray:
        lag = np.linalg.lstsq(self.x[:-1], self.x[1:], rcond=None)[0].T
        persistence = np.array([fit.params["persistence"] for fit in fits])
        share = np.array([fit.params["alpha"] for fit in fits]) / persistence
        return np.clip(np.r_[np.zeros(2), lag.ravel(), np.zeros(2), persistence, share], *np.asarray(BOUNDS).T)

    def negative_loglik(self, params: np.ndarray, *, stop: int | None = None) -> float:
        """Negative log-likelihood through a prefix, using the same particle draws."""
        stop = len(self.x) if stop is None else stop
        if not 1 <= stop <= len(self.x):
            raise ValueError("Likelihood prefix must be within the observed series.")
        model = VarGarch.unpack(params)
        omega = model.omega
        # COBYLA can evaluate outside its bounds while building a local model.
        if (not np.isfinite(params).all() or np.any(model.alpha < 0)
                or np.any(model.beta < 0) or np.any(omega <= 0)):
            return np.inf
        prev = np.tile(model.mean, (self.particles, 1))
        h = np.tile(model.variance, (self.particles, 1))
        weights = np.full(self.particles, -np.log(self.particles))
        loglik = 0.0
        begin = 0
        events = self.censored_times[:np.searchsorted(self.censored_times, stop)]
        for event, end in enumerate(np.r_[events, stop]):
            if end > begin:
                first = self.x[begin] - model.mean - (prev - model.mean) @ model.lag.T
                weights -= 0.5 * np.sum(LOG_2PI + np.log(h) + first**2 / h, axis=1)
                h = omega + model.alpha * first**2 + model.beta * h
                errors = self.x[begin + 1:end] - model.mean - (self.x[begin:end - 1] - model.mean) @ model.lag.T
                if len(errors):
                    forcing = np.vstack([np.zeros(2), omega + model.alpha * errors**2])
                    base = np.column_stack([signal.lfilter([1.0], [1.0, -b], f)
                                            for b, f in zip(model.beta, forcing.T)])
                    decay = model.beta ** np.arange(len(base))[:, None]
                    paths = base[:, None, :] + decay[:, None, :] * h[None, :, :]
                    v = paths[:-1]
                    weights -= 0.5 * np.sum(LOG_2PI + np.log(v) + errors[:, None, :]**2 / v, axis=(0, 2))
                    h = paths[-1]
                prev = self.x[end - 1][None, :]
            if end == stop:
                break

            location = model.mean + (prev - model.mean) @ model.lag.T
            sd = np.sqrt(h)
            innovation = (self.x[end] - location) / sd
            for j, status in enumerate(self.status[end]):
                if status == 0:
                    weights -= 0.5 * (LOG_2PI + innovation[:, j]**2) + np.log(sd[:, j])
                else:
                    bound_z = (self.boundary[end, j] - location[:, j]) / sd[:, j]
                    log_mass = special.log_ndtr(-status * bound_z)
                    weights += log_mass
                    innovation[:, j] = -status * special.ndtri_exp(log_mass + np.log(self.uniforms[event, :, j]))
            prev = location + sd * innovation
            h = omega + h * (model.alpha * innovation**2 + model.beta)
            increment = special.logsumexp(weights)
            if not np.isfinite(increment):
                return np.inf
            loglik += increment
            cdf = np.cumsum(np.exp(weights - increment))
            cdf[-1] = 1.0
            ancestors = np.searchsorted(cdf, (self.resampling[event] + np.arange(self.particles)) / self.particles)
            prev, h = prev[ancestors], h[ancestors]
            weights.fill(-np.log(self.particles))
            begin = end + 1
        # Convert the exact-coordinate densities back to the data's original units.
        jacobian = (self.status[:stop] == 0).sum(axis=0) @ np.log(self.scale.to_numpy())
        return float(-loglik - special.logsumexp(weights) + jacobian)


class LatentTail:
    """Common-random-number simulations for unconditional marginal ranks."""

    def __init__(self, horizon: int, n_paths: int, steps: int, burn: int, seed: int):
        if not 1 <= horizon < steps or burn < 0 or n_paths < 1:
            raise ValueError("Invalid simulation length, horizon or number of paths.")
        self.horizon, self.burn = horizon, burn
        self.shocks = np.random.default_rng(seed).normal(size=(steps + burn, n_paths, 2))

    def statistic(self, params: np.ndarray, thresholds: np.ndarray, *,
                  source: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Compute the upper-tail coefficient from coordinate `source` to the other."""
        if source not in (0, 1):
            raise ValueError("The source coordinate must be 0 or 1.")
        model = VarGarch.unpack(params)
        prev, h = model.mean, model.variance
        omega = model.omega
        sim = np.empty_like(self.shocks[self.burn:])
        for t, shocks in enumerate(self.shocks):
            eps = np.sqrt(h) * shocks
            prev = model.mean + (prev - model.mean) @ model.lag.T + eps
            h = omega + model.alpha * eps**2 + model.beta * h
            if t >= self.burn:
                sim[t - self.burn] = prev
        ranks = stats.rankdata(sim.reshape(-1, 2), axis=0).reshape(sim.shape) / (sim.shape[0] * sim.shape[1])
        x = ranks[:-self.horizon, :, source]
        y = np.lib.stride_tricks.sliding_window_view(ranks[1:, :, 1 - source], self.horizon, axis=0).max(axis=-1)
        selected = [y[x > u] for u in thresholds]
        return np.array([v.mean() if v.size else np.nan for v in selected]), np.array([v.size for v in selected])


def _profile_start(base, statistic, target, tolerance):
    """Find a feasible start by varying the lagged X effect in the Y equation."""
    idx = 4  # row 2, column 1 of the row-major VAR matrix
    initial_gap = statistic(base) - target
    if abs(initial_gap) <= tolerance:
        return base
    for jump in (0.02, 0.06, 0.14, 0.30, 0.60):
        for sign in (1, -1):
            end = base.copy()
            end[idx] = np.clip(base[idx] + sign * jump, *BOUNDS[idx])
            end_gap = statistic(end) - target
            if abs(end_gap) <= tolerance:
                return end
            if np.sign(end_gap) == np.sign(initial_gap):
                continue
            start = base.copy()
            for _ in range(10):
                middle = (start + end) / 2
                gap = statistic(middle) - target
                if abs(gap) <= tolerance:
                    return middle
                if np.sign(gap) == np.sign(initial_gap):
                    start = middle
                else:
                    end = middle
    return None


def _fit_unconstrained(pair: CensoredPair, initial: np.ndarray, maxiter: int):
    return optimize.minimize(lambda params: pair.negative_loglik(params) / len(pair.x),
                             initial, method="COBYLA", bounds=BOUNDS,
                             options={"maxiter": maxiter, "rhobeg": 0.06, "tol": 2e-4})


def _fit_pair_gamma(pair_names, observed, marginal_fits, thresholds, horizon, particles, seed, maxiter):
    observed = observed.loc[:, list(pair_names)].dropna()
    starts = [marginal_fits[name] for name in pair_names]
    lower, upper = (pd.DataFrame(np.broadcast_to(bounds, observed.shape),
                                 index=observed.index, columns=observed.columns)
                    for bounds in ([fit.lower for fit in starts], [fit.upper for fit in starts]))
    status = pd.concat([fit.censored for fit in starts], axis=1).loc[observed.index, observed.columns]
    model = CensoredPair(observed, lower, upper, status, particles=particles, seed=seed)
    fit = _fit_unconstrained(model, model.initial(starts), maxiter)
    latent = LatentTail(horizon, n_paths=96, steps=384, burn=300, seed=seed + 1)
    forward, n_forward = latent.statistic(fit.x, thresholds)
    reverse, n_reverse = latent.statistic(fit.x, thresholds, source=1)
    return pd.DataFrame({
        "x": pair_names[0], "y": pair_names[1], "u": thresholds,
        "gamma_xy": forward, "gamma_yx": reverse,
        "n_xy": n_forward, "n_yx": n_reverse, "nobs": len(observed),
        "censored_x": status.iloc[:, 0].ne(0).sum(), "censored_y": status.iloc[:, 1].ne(0).sum(),
        "converged": fit.success, "loglik": -len(observed) * fit.fun,
    })


def fit_gamma_panel(observed: pd.DataFrame, marginal_fits: dict, thresholds: np.ndarray, *,
                    horizon: int = 5, particles: int = 64, seed: int = 0, maxiter: int = 290,
                    n_jobs: int | None = None) -> pd.DataFrame:
    """Fit each unordered censored pair and evaluate both directed profile maximizers.

    The unconstrained fit attains the maximum of the likelihood profile at its
    implied coefficient. Each direction is evaluated at that same fitted model.
    """
    observed = observed.sort_index()
    thresholds = np.asarray(thresholds, dtype=float)
    if (thresholds.ndim != 1 or not thresholds.size or not ((thresholds > 0) & (thresholds < 1)).all()
            or len(np.unique(thresholds)) != len(thresholds)):
        raise ValueError("Thresholds must be distinct probabilities in (0, 1).")
    names = list(observed.columns)
    pairs = list(combinations(names, 2))
    if not pairs or not observed.columns.is_unique:
        raise ValueError("Provide at least two distinct series.")
    fits = {name: marginal_fits[name] for name in names}
    spec = {
        "data": data_fingerprint(observed),
        "status": data_fingerprint({name: fit.censored for name, fit in fits.items()}),
        "inputs": {name: [fit.lower, fit.upper, fit.params["alpha"], fit.params["persistence"]]
                   for name, fit in fits.items()},
        "thresholds": thresholds.tolist(), "horizon": horizon, "particles": particles,
        "seed": seed, "maxiter": maxiter,
    }
    tasks = [(pair, observed, {name: fits[name] for name in pair}, thresholds, horizon, particles, seed, maxiter)
             for pair in pairs]
    return cached_frame(
        "latent_gamma_panel", spec, lambda: pd.concat(pmap(_fit_pair_gamma, tasks, n_jobs), ignore_index=True),
        version="1",
        validate=lambda f: (len(f) == len(pairs) * len(thresholds)
                            and np.isfinite(f[["gamma_xy", "gamma_yx"]].to_numpy()).all()),
    )


def _score_pair_forecast(names, observed, lower, upper, status, train_size, particles, seed, maxiter):
    cols = list(names)
    model = CensoredPair(observed[cols], lower[cols], upper[cols], status[cols],
                         particles=particles, seed=seed, calibration_size=train_size)
    train = model.x[:train_size]
    lag = np.linalg.lstsq(train[:-1], train[1:], rcond=None)[0].T
    initial = np.clip(np.r_[np.zeros(2), lag.ravel(), np.zeros(2), [0.95, 0.95], [0.08, 0.08]],
                      *np.asarray(BOUNDS).T)

    def train_loss(params):
        return model.negative_loglik(params, stop=train_size) / train_size

    # Nested baseline: set A12 and A21 to zero and re-estimate every remaining parameter.
    diagonal_mask = np.array([i for i in range(len(BOUNDS)) if i not in (3, 4)])

    def diagonal_params(params):
        full = np.zeros(len(BOUNDS))
        full[diagonal_mask] = params
        return full

    options = {"maxiter": maxiter, "rhobeg": 0.06, "tol": 2e-4}
    diagonal = optimize.minimize(lambda params: train_loss(diagonal_params(params)),
                                initial[diagonal_mask], method="COBYLA",
                                bounds=[BOUNDS[i] for i in diagonal_mask], options=options)
    theta_diagonal = diagonal_params(diagonal.x)
    full = optimize.minimize(train_loss, theta_diagonal, method="COBYLA", bounds=BOUNDS, options=options)

    n_test = len(observed) - train_size
    full_score = (train_size * full.fun - model.negative_loglik(full.x)) / n_test
    diagonal_score = (train_size * diagonal.fun - model.negative_loglik(theta_diagonal)) / n_test
    return {
        "x": names[0], "y": names[1], "n_train": train_size, "n_test": n_test,
        "test_censored": int(np.any(model.status[train_size:] != 0, axis=1).sum()),
        "full_log_score": full_score, "diagonal_log_score": diagonal_score,
        "delta": full_score - diagonal_score,
        "full_converged": bool(full.success), "diagonal_converged": bool(diagonal.success),
    }


def validate_gamma_panel(observed: pd.DataFrame, lower: pd.DataFrame, upper: pd.DataFrame,
                         status: pd.DataFrame, *, train_size: int, particles: int = 64,
                         seed: int = 0, maxiter: int = 290, n_jobs: int | None = None) -> pd.DataFrame:
    """Score all censored pairs on a common, contiguous holdout segment."""
    if not 3 <= train_size < len(observed) or not observed.index.is_monotonic_increasing:
        raise ValueError("Provide ordered observations and a nonempty chronological holdout.")
    pairs = list(combinations(observed.columns, 2))
    key = {"data": data_fingerprint({"obs": observed, "lower": lower, "upper": upper, "status": status}),
           "train_size": train_size, "particles": particles, "seed": seed, "maxiter": maxiter}
    tasks = [(pair, observed, lower, upper, status, train_size, particles, seed, maxiter) for pair in pairs]
    return cached_frame(
        "latent_gamma_holdout", key, lambda: pd.DataFrame(pmap(_score_pair_forecast, tasks, n_jobs)),
        version="1",
        validate=lambda frame: (len(frame) == len(pairs)
                                and np.isfinite(frame[["full_log_score", "diagonal_log_score"]]).all().all()),
    )


def fit_profiles(pair: CensoredPair, simulator: LatentTail, initial: np.ndarray, thresholds: np.ndarray,
                 offsets: np.ndarray, tolerance: float = 0.003, maxiter: int = 200):
    """Local likelihood profiles using an explicit numerical equality band."""
    n = len(pair.x)

    def objective(params):
        return pair.negative_loglik(params) / n

    base = _fit_unconstrained(pair, initial, 2 * maxiter)
    estimates, counts = simulator.statistic(base.x, thresholds)
    rows = []
    for i, (u, estimate) in enumerate(zip(thresholds, estimates)):
        def statistic(params):
            return simulator.statistic(params, thresholds[i:i + 1])[0][0]

        for target in np.unique(np.clip(estimate + offsets, 0.0, 1.0)):
            def constraint(params):
                return tolerance - abs(statistic(params) - target)

            def constrained_fit(start, radius):
                return optimize.minimize(
                    objective, start, method="COBYLA", bounds=BOUNDS,
                    constraints=({"type": "ineq", "fun": constraint},),
                    options={"maxiter": maxiter, "rhobeg": radius, "tol": 2e-4, "catol": 1e-6},
                )

            fit = base if target == estimate else constrained_fit(base.x, 0.045)
            evaluations = fit.nfev
            if constraint(fit.x) < -1e-6:
                warm = _profile_start(base.x, statistic, target, tolerance)
                if warm is not None:
                    retry = constrained_fit(warm, 0.015)
                    evaluations += retry.nfev + 1
                    fallback = optimize.OptimizeResult(x=warm, fun=objective(warm), success=False)
                    fit = min((result for result in (retry, fallback) if constraint(result.x) >= -1e-6),
                              key=lambda result: result.fun)
            achieved = statistic(fit.x)
            error = abs(achieved - target)
            rows.append({"u": u, "gamma": target, "g": achieved, "error": error,
                         "loglik": -n * fit.fun, "feasible": error <= tolerance + 1e-6,
                         "converged": bool(fit.success), "evaluations": evaluations, "theta": fit.x.copy()})
    return base, estimates, counts, pd.DataFrame(rows)
