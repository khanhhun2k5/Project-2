"""So sánh hệ số đuôi thực nghiệm và đối chứng biến động giữa hai giai đoạn CGEASE."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..causal.ease import causal_tail_matrix
from ..causal.sem_regression import SemFit, fit_ordered_sem
from ..causal.tail_recovery import simulate_x_from_sem
from ..plotting import PALETTE, create_subplots, make_heatmap
from ..reporting import ReportWriter
from .common import _w
from .steps_filter import FilterBundle, assemble, select_dist


def _moving_block_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap bằng khối liên tiếp, lấy có hoàn lại, không quấn qua ranh giới."""
    starts = rng.integers(0, n - block_size + 1, size=(n + block_size - 1) // block_size)
    return (starts[:, None] + np.arange(block_size)).ravel()[:n]


def _tail_diagnostics(data: pd.DataFrame, k: int, regime: str, series: str) -> list[dict]:
    rows = []
    for name, values in data.items():
        threshold = np.partition(values.to_numpy(), k - 1)[k - 1]
        strict = int((values < threshold).sum())
        ties = int((values == threshold).sum())
        rows.append({"giai_doan": regime, "chuoi": series, "ma": name, "nguong_thu_k": threshold,
                     "n_duoi_nguong": strict, "n_bang_nguong": ties, "tie_cat_qua_k": strict + ties > k})
    return rows


def stepC6_stress(
    fit: SemFit,
    bundle: FilterBundle,
    reference: tuple[str, str],
    stress: tuple[str, str],
    edges: tuple[tuple[str, str], ...],
    writer: ReportWriter | None = None,
    *,
    k: int = 12,
    block_size: int = 10,
    n_boot: int = 400,
    n_sim: int = 200,
    rolling_window: int = 126,
    rolling_step: int = 5,
    seed: int = config.CGEASE_SEED,
    dists: pd.Series | str | None = None,
) -> dict[str, object]:
    """Hiệu căng thẳng trừ tham chiếu. Hai cửa sổ lấy cùng số quan sát và cùng k."""
    X = bundle.data
    Z, sigma, mu = assemble(bundle, select_dist(bundle, "tail") if dists is None else dists)
    names = list(X.columns)
    if not isinstance(X.index, pd.DatetimeIndex) or not X.index.is_monotonic_increasing or not X.index.is_unique:
        raise ValueError("X cần chỉ số ngày tăng dần và duy nhất")
    if not (X.index.equals(Z.index) and X.index.equals(sigma.index) and X.index.equals(fit.residuals.index)):
        raise ValueError("X, Z, sigma và phần dư SEM cần cùng chỉ số")
    if not (names == list(fit.B.index) == list(fit.B.columns) == list(Z.columns) == list(sigma.columns)):
        raise ValueError("X, Z, sigma và SEM cần cùng danh sách và thứ tự cột")
    beta = fit.B.to_numpy(dtype=float)
    intercept = fit.intercept[names].to_numpy(dtype=float)
    errors = fit.residuals[names].to_numpy(dtype=float)
    if not np.allclose(Z.to_numpy() - intercept - Z.to_numpy() @ beta, errors, atol=1e-6):
        raise ValueError("SEM phải được ước lượng trên đúng biến thể Z")
    if not edges or any(i == j or i not in names or j not in names for i, j in edges):
        raise ValueError("edges cần chứa cặp hai mã khác nhau có trong dữ liệu")

    ref_start, ref_end = map(pd.Timestamp, reference)
    stress_start, stress_end = map(pd.Timestamp, stress)
    if not (ref_start <= ref_end and stress_start <= stress_end
            and (ref_end < stress_start or stress_end < ref_start)):
        raise ValueError("Hai giai đoạn cần hợp lệ và không chồng lấn")
    ref_available = X.loc[ref_start:ref_end].index
    stress_available = X.loc[stress_start:stress_end].index
    n = min(len(ref_available), len(stress_available))
    if not (1 <= k < n and n > len(names)):
        raise ValueError("Mỗi giai đoạn cần nhiều hơn k và nhiều hơn số mã quan sát")
    if not (1 <= block_size < n and n_boot >= 2 and n_sim >= 1):
        raise ValueError("Cần 1 <= block_size < n, n_boot >= 2 và n_sim >= 1")
    if not (k < rolling_window <= len(X) and rolling_step >= 1):
        raise ValueError("Cần k < rolling_window <= số phiên và rolling_step >= 1")
    windows = {"tham_chieu": ref_available[-n:], "cang_thang": stress_available[:n]}
    indexes = [(names.index(i), names.index(j)) for i, j in edges]
    i_edges, j_edges = np.asarray(indexes).T

    gammas: dict[str, dict[str, np.ndarray]] = {}
    beta_z = {}
    diagnostics = []
    for regime, dates in windows.items():
        raw, standardized = X.loc[dates], Z.loc[dates]
        gammas[regime] = {"X": causal_tail_matrix(raw, k), "Z": causal_tail_matrix(standardized, k)}
        beta_z[regime] = fit_ordered_sem(standardized, fit.order, "ols").B
        diagnostics.extend(_tail_diagnostics(raw, k, regime, "X"))
        diagnostics.extend(_tail_diagnostics(standardized, k, regime, "Z"))

    seed_sim, seed_boot = np.random.SeedSequence(seed).spawn(2)
    rng_sim, rng_boot = np.random.default_rng(seed_sim), np.random.default_rng(seed_boot)
    scales = {regime: sigma.loc[dates].to_numpy() for regime, dates in windows.items()}
    model_means = {regime: np.zeros_like(beta) for regime in windows}
    for _ in range(n_sim):
        draws = errors[rng_sim.integers(len(errors), size=(n, len(names))), np.arange(len(names))]
        for regime, scale in scales.items():
            simulated = simulate_x_from_sem(beta, draws, scale, mu[names].to_numpy(), rng_sim, resample="none",
                                           limits=bundle.limits, intercept=intercept)
            model_means[regime] += causal_tail_matrix(simulated, k)
    for regime in windows:
        gammas[regime]["doi_chung_sigma"] = model_means[regime] / n_sim

    def selected(matrix: np.ndarray) -> np.ndarray:
        return matrix[i_edges, j_edges]

    before, during = "tham_chieu", "cang_thang"
    delta = {key: gammas[during][key] - gammas[before][key] for key in gammas[before]}
    beta_delta = beta_z[during] - beta_z[before]

    window_arrays = {regime: (X.loc[dates].to_numpy(), Z.loc[dates].to_numpy())
                     for regime, dates in windows.items()}
    boot = np.empty((n_boot, 2, len(edges)))
    for b in range(n_boot):
        boot_gammas = {}
        for regime, panels in window_arrays.items():
            rows = _moving_block_indices(n, block_size, rng_boot)
            boot_gammas[regime] = np.stack([selected(causal_tail_matrix(panel[rows], k)) for panel in panels])
        boot[b] = boot_gammas[during] - boot_gammas[before]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    comparisons = pd.DataFrame([
        {"nguyen_nhan": i, "ket_qua": j, "chuoi": key,
         "tham_chieu": gammas[before][key][a, b], "cang_thang": gammas[during][key][a, b],
         "chenh_lech": delta[key][a, b],
         "ci_diem_025": lo[h, e] if h < 2 else np.nan, "ci_diem_975": hi[h, e] if h < 2 else np.nan}
        for h, key in enumerate(delta)
        for e, ((i, j), (a, b)) in enumerate(zip(edges, indexes, strict=True))
    ])

    ends = sorted(set(range(rolling_window, len(X) + 1, rolling_step)) | {len(X)})
    rolling_dates = X.index[np.asarray(ends) - 1]
    rolling_gamma = np.stack([causal_tail_matrix(X.iloc[end - rolling_window:end], k) for end in ends])
    rolling = pd.DataFrame(rolling_gamma[:, i_edges, j_edges], index=rolling_dates,
                           columns=[f"{i}->{j}" for i, j in edges])

    sample = pd.DataFrame(
        [{"giai_doan": regime, "tu_ngay": dates[0], "den_ngay": dates[-1], "n": n, "k": k, "k/n": k / n,
          "ty_le_cham_bien": np.mean((X.loc[dates].to_numpy() <= bundle.limits[0])
                                     | (X.loc[dates].to_numpy() >= bundle.limits[1]))}
         for regime, dates in windows.items()]
    )
    ties = pd.DataFrame(diagnostics)
    w = _w(writer)
    w.save_table(sample, "C6a_mau", "Số phiên, số điểm đuôi và tỷ lệ chạm biên theo giai đoạn")
    w.save_table(ties, "C6b_ties", "Chẩn đoán giá trị đồng hạng quanh ngưỡng đuôi dưới")
    w.save_table(comparisons, "C6c_chenh_lech_gamma", "Hiệu hệ số đuôi và khoảng bootstrap từng cặp")
    w.save_table(beta_delta.rename_axis("nguyen_nhan").reset_index(), "C6d_chenh_lech_beta_z",
                 "Hiệu hệ số OLS trên Z với thứ tự EASE cố định")
    w.save_table(rolling.rename_axis("den_ngay").reset_index(), "C6e_gamma_truot",
                 "Hệ số đuôi của X theo cửa sổ trượt cho các cặp minh họa")

    titles = {"X": r"$X$ thực nghiệm", "Z": r"$Z$ thực nghiệm", "doi_chung_sigma": r"Đối chứng chỉ đổi $\sigma_t$"}
    fig, axes = create_subplots(1, 3, figsize=(16, 5))
    bound = max(np.nanmax(np.abs(mat)) for mat in delta.values()) or 1.0
    for ax, (key, mat) in zip(axes, delta.items(), strict=True):
        make_heatmap(ax, mat, names, vmin=-bound, vmax=bound, cbar_label=r"$\Delta\Gamma^L$", tick_fontsize=8)
        ax.set_title(titles[key])
        ax.set(xlabel="Mã đích j", ylabel="Mã điều kiện i")
    w.save_figure(fig, "C6f_heatmap_delta_gamma", "Hiệu hệ số đuôi giữa hai giai đoạn")

    fig, axes = create_subplots(figsize=(11, 4.5))
    ax = axes[0]
    for name in rolling.columns:
        ax.plot(rolling.index, rolling[name], label=name, lw=1.3)
    ax.axvspan(windows[before][0], windows[before][-1], color=PALETTE["blue_main"], alpha=0.12, label="Tham chiếu")
    ax.axvspan(windows[during][0], windows[during][-1], color=PALETTE["red_strong"], alpha=0.12, label="Căng thẳng")
    ax.set(xlabel="Ngày cuối cửa sổ", ylabel=r"$\hat\Gamma^L(X)$",
           title=f"Cửa sổ {rolling_window} phiên, cập nhật mỗi {rolling_step} phiên")
    ax.legend(ncol=2, fontsize=8)
    w.save_figure(fig, "C6g_gamma_truot", "Hệ số đuôi thực nghiệm trên X theo thời gian")

    return {"sample": sample, "ties": ties, "comparisons": comparisons, "gamma": gammas,
            "delta_gamma": delta, "beta_z": beta_z, "delta_beta_z": beta_delta,
            "rolling": rolling, "rolling_gamma": rolling_gamma, "names": names}

