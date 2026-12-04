r"""(C4) Khôi phục $\beta^X$ và $\Gamma^X$ của lợi suất gốc từ SEM ước lượng trên $Z$.

* $\beta^X_{ij,t}=\beta^Z_{ij}\,\sigma_{jt}/\sigma_{it}$ (và 4 cách tổng hợp theo thời gian).
* $\Gamma^X$: (i) thực nghiệm trên $X$, (ii) theo MÔ HÌNH (hoán vị nhiễu ước lượng, giữ $\sigma_t$ thật) — **không** dùng tái dựng
  bằng chính $\hat\varepsilon$ vì khi đó $\hat X\equiv X$ (đồng nhất thức), (iii) lý thuyết (single big jump có dấu).

Giới hạn cần nhớ khi diễn giải: công thức có dấu của $\Gamma$ lý thuyết là phần MỞ RỘNG do dự án tự suy (kiểm bằng mô phỏng, không
phải mệnh đề nguyên văn của Gnecco và cộng sự); tiệm cận chậm khi $|A_{hi}|$ nhỏ; quy tắc dominance (``dominant_only``) chỉ là
hiệu chỉnh mẫu hữu hạn (heuristic).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..causal.assumptions import lower_tail_hill
from ..causal.ease import causal_tail_matrix, default_k, order_agreement
from ..causal.sem_regression import SemFit, fit_ordered_sem
from ..causal.tail_recovery import (
    beta_x_aggregate,
    beta_x_path,
    model_implied_gamma,
    recovered_orders,
    scale_ratios,
    tail_constants,
    theoretical_gamma,
)
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, make_heatmap, panel_label
from ..reporting import ReportWriter
from .common import GAMMA_VMAX, GAMMA_VMIN, _w
from .steps_filter import FilterBundle, assemble, select_dist

HOWS = ("median", "mean", "geomean", "ls")
GAMMA_VI = {"gamma_Z_emp": r"$\hat\Gamma^L(Z)$ thực nghiệm", "gamma_X_emp": r"$\hat\Gamma^L(X)$ thực nghiệm",
            "gamma_X_model": r"$\Gamma^{X,\mathrm{model}}$ (mô phỏng theo mô hình)",
            "gamma_theory": r"$\Gamma^{\mathrm{theory}}(Z)$ (tham chiếu SCM)"}
PI_VI = {"gamma_Z_emp": r"$\hat\pi^Z$ (EASE trên $Z$)", "gamma_X_emp": r"EASE trên $X$ gốc",
         "gamma_X_model": r"$\hat\pi^X$ (mô hình)", "gamma_theory": r"SCM lý thuyết trên $Z$"}
TOP_EDGES = 6


def _matched_variant(fit: SemFit, bundle: FilterBundle, dists: pd.Series | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    r"""($Z$, $\sigma$, $\mu$) của đúng biến thể mà ``fit`` đã ước lượng (mặc định chọn theo điểm đuôi trái từng mã).

    Kiểm ``fit`` khớp ``Z``: cùng cột, cùng chỉ số thời gian và $\hat\varepsilon = Z - c - ZB$; lệch thì ``ValueError``
    (tránh dùng $\sigma_t$ của một bộ lọc khác với bộ lọc đã tạo $Z$)."""
    pick = select_dist(bundle, "tail") if dists is None else dists
    Z, sigma, mu = assemble(bundle, pick)
    names = [str(c) for c in Z.columns]
    if list(fit.B.columns) != names or list(fit.residuals.columns) != names:
        raise ValueError("fit không cùng danh sách biến với biến thể Z được chọn")
    if not fit.residuals.index.equals(Z.index):
        raise ValueError("fit không cùng chỉ số thời gian với biến thể Z được chọn")
    pred = fit.intercept[names].to_numpy() + Z.to_numpy(dtype=float) @ fit.B.loc[names, names].to_numpy()
    if not np.allclose(Z.to_numpy(dtype=float) - pred, fit.residuals.to_numpy(dtype=float), atol=1e-6):
        raise ValueError("fit không được ước lượng trên biến thể Z (phân phối từng mã) đã chọn; truyền đúng `dists`")
    return Z, sigma, mu


def _edge_pairs(fit: SemFit) -> list[tuple[str, str]]:
    """Cặp (nguyên nhân, kết quả) trong tam giác của thứ tự, xếp giảm dần theo $|\\hat\\beta^Z|$."""
    names = list(fit.B.columns)
    order = np.asarray(fit.order, dtype=int)
    pairs = [(names[order[i]], names[order[j]]) for i in range(len(order)) for j in range(i + 1, len(order))]
    return sorted(pairs, key=lambda ij: -abs(float(fit.B.loc[ij[0], ij[1]])))


@timed_step()
def stepC4_beta_x(fit: SemFit, bundle: FilterBundle, writer: ReportWriter | None = None,
                  top: int = TOP_EDGES, dists: pd.Series | None = None) -> dict[str, object]:
    r"""$\beta^X_{ij}=\beta^Z_{ij}\,\sigma_{jt}/\sigma_{it}$: tỷ số $\sigma$, đường theo thời gian và các cách tổng hợp (C4a–C4c).

    Z, $\sigma$ theo phân phối từng mã ``dists`` (mặc định điểm đuôi trái; phải là biến thể mà ``fit`` đã ước lượng, nếu không ``ValueError``); đối chứng: OLS trực tiếp trên $X$ gốc."""
    w = _w(writer)
    Z, sigma, _ = _matched_variant(fit, bundle, dists)
    X = bundle.data
    pairs = _edge_pairs(fit)
    edges = pairs[:top]
    aggs = {how: beta_x_aggregate(fit.B, sigma, how=how, z=Z) for how in HOWS}
    ols_x = fit_ordered_sem(X, fit.order, "ols").B
    nonzero = [(i, j) for i, j in pairs if fit.B.loc[i, j] != 0.0]
    rows = [{"nguyen_nhan": i, "ket_qua": j, "beta_z": float(fit.B.loc[i, j]),
             **{how: float(aggs[how].loc[i, j]) for how in HOWS}, "beta_ols_X": float(ols_x.loc[i, j])}
            for i, j in dict.fromkeys(nonzero + edges)]
    tab = pd.DataFrame(rows)
    w.save_table(tab, "C4c_beta_x",
                 r"$\beta^X_{ij}=\beta^Z_{ij}\bar r_{ij}$ theo 4 cách tổng hợp $\bar r_{ij}$ của $\sigma_j/\sigma_i$ (median, mean, "
                 r"geomean, ls) và OLS trực tiếp trên $X$ gốc theo cùng thứ tự")
    ratios = scale_ratios(sigma[list(fit.B.columns)])
    cols = list(fit.B.columns)
    fig, axes = create_subplots(1, 1, figsize=(8.5, 4.6))
    ax = axes[0]
    data = [ratios[:, cols.index(i), cols.index(j)] for i, j in edges]
    ax.boxplot(data, orientation="horizontal", showfliers=False, patch_artist=True,
               tick_labels=[rf"{i} $\to$ {j}" for i, j in edges], boxprops={"facecolor": PALETTE["blue_secondary"], "alpha": 0.6})
    ax.axvline(1.0, color=PALETTE["ink"], ls="--", lw=1)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel(r"Tỷ số biến động $\hat\sigma_{jt}/\hat\sigma_{it}$ (log)")
    ax.set_ylabel(r"Cạnh $i\to j$ (theo $|\hat\beta^Z|$ giảm dần)")
    panel_label(ax, "a")
    w.save_figure(fig, "C4a_ty_so_sigma", r"Phân phối theo thời gian của $\sigma_j/\sigma_i$ cho các cạnh mạnh nhất")
    shown = edges[:2]
    fig, axes = create_subplots(1, len(shown), figsize=(7.4 * len(shown), 4.6))
    path = beta_x_path(fit.B, sigma, shown)
    colors = {"median": PALETTE["blue_main"], "mean": PALETTE["teal"], "geomean": PALETTE["violet"], "ls": PALETTE["red_strong"]}
    for ax, (i, j), letter in zip(axes, shown, "ab"):
        ax.plot(path.index, path[f"{i}->{j}"], color=PALETTE["neutral"], lw=1, label=r"$\beta^X_{ij,t}$")
        for how in HOWS:
            ax.axhline(aggs[how].loc[i, j], color=colors[how], lw=2, ls="--", label=how)
        ax.axhline(fit.B.loc[i, j], color=PALETTE["ink"], lw=1.2, label=r"$\beta^Z_{ij}$")
        ax.set_xlabel("Ngày")
        ax.set_ylabel(rf"$\beta^X_{{ij,t}}$, {i} $\to$ {j}")
        ax.set_yscale("symlog", linthresh=max(abs(float(fit.B.loc[i, j])), 1e-3))
        panel_label(ax, letter)
    axes[0].legend(fontsize=8, ncol=2)
    w.save_figure(fig, "C4b_beta_x_t", r"$\beta^X_{ij,t}$ theo thời gian và 4 mức tổng hợp (đường nét đứt) cho hai cạnh mạnh nhất")
    return {"table": tab, "aggregates": aggs, "ols_x": ols_x, "edges": edges}


@timed_step()
def stepC4_gamma_x(fit: SemFit, bundle: FilterBundle, writer: ReportWriter | None = None, n_rep: int = 20,
                   seed: int = config.CGEASE_SEED, k: int | None = None, dists: pd.Series | None = None) -> dict[str, object]:
    r"""Bốn ma trận $\Gamma$: $\hat\Gamma^L(Z)$, $\hat\Gamma^L(X)$ thực nghiệm, $\Gamma^{X,\mathrm{model}}$ (hoán vị nhiễu,
    $R=$ ``n_rep``) và $\Gamma^\mathrm{theory}$ (C4d–C4f). ``fit`` là SEM trên $Z$ của biến thể ``dists`` (mặc định: điểm đuôi trái)."""
    w = _w(writer)
    Z, sigma, mu = _matched_variant(fit, bundle, dists)
    X = bundle.data
    names = [str(c) for c in Z.columns]
    k = default_k(len(Z)) if k is None else int(k)
    eps = fit.residuals[names]
    tails = tail_constants(eps)
    alpha = float(tails.attrs["alpha"])
    kc = int(np.floor(len(Z) ** 0.5))
    tails["alpha_z_lower"] = [lower_tail_hill(Z[c].to_numpy(), kc) for c in names]
    B = fit.B.loc[names, names].to_numpy()
    model, model_sd = model_implied_gamma(B, eps.to_numpy(), sigma[names].to_numpy(), mu[names].to_numpy(), k, seed,
                                          n_rep=n_rep, limits=bundle.limits, intercept=fit.intercept[names].to_numpy())
    theory = theoretical_gamma(B, tails["c_lower"].to_numpy(), tails["c_upper"].to_numpy(), alpha,
                               alpha_h=tails[["alpha_lower", "alpha_upper"]].to_numpy(), dominant_only=True, names=names)
    gammas = {"gamma_Z_emp": causal_tail_matrix(Z, k), "gamma_X_emp": causal_tail_matrix(X, k),
              "gamma_X_model": model, "gamma_theory": theory}
    order = np.asarray(fit.order, dtype=int)
    labels = [names[i] for i in order]
    ix = np.ix_(order, order)
    fig, axes = create_subplots(2, 2, figsize=(13.5, 11.5))
    for ax, (key, mat), letter in zip(axes, gammas.items(), "abcd"):
        make_heatmap(ax, mat[ix], labels, cmap="pub_blues", vmin=GAMMA_VMIN, vmax=GAMMA_VMAX, cbar_label=r"$\Gamma^L_{ij}$", tick_fontsize=8,
                     annotate=len(labels) <= 6)
        ax.set_xlabel("Kết quả $j$")
        ax.set_ylabel("Nguyên nhân $i$")
        ax.set_title(GAMMA_VI[key])
        panel_label(ax, letter)
    w.save_figure(fig, "C4d_gamma_4",
                  rf"Bốn ma trận $\Gamma^L$ (hàng/cột theo $\hat\pi^Z$, $k={k}$, $R={n_rep}$): (a) $Z$, (b) $X$ thực nghiệm, (c) mô hình, (d) lý thuyết")
    off = ~np.eye(len(names), dtype=bool)
    fig, axes = create_subplots(1, 3, figsize=(16.5, 5.0))
    errs = {}
    for ax, key, letter in zip(axes, ("gamma_Z_emp", "gamma_X_emp", "gamma_X_model"), "abc"):
        x, y = theory[off], gammas[key][off]
        ax.plot([0, 1], [0, 1], "--", color=PALETTE["ink"], lw=1)
        ax.plot(x, y, "o", ms=5, color=PALETTE["blue_main"], alpha=0.6)
        ok = np.isfinite(x) & np.isfinite(y)
        errs[key] = {"mae": float(np.mean(np.abs(x[ok] - y[ok]))), "max_abs": float(np.max(np.abs(x[ok] - y[ok]))),
                     "corr": float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 else float("nan")}
        ax.set_xlabel(r"$\Gamma^{\mathrm{theory}}_{ij}$")
        ax.set_ylabel(GAMMA_VI[key])
        ax.set_title(f"MAE = {errs[key]['mae']:.3f}, tương quan = {errs[key]['corr']:.2f}", fontsize=11)
        panel_label(ax, letter)
    w.save_figure(fig, "C4e_gamma_scatter", r"$\Gamma^L$ lý thuyết so với thực nghiệm trên $Z$, trên $X$ và theo mô hình (mỗi chấm là một cặp $i\neq j$)")
    w.save_table(tails.reset_index(names="variable"), "C4f_hang_so_duoi",
                 r"Chỉ số đuôi Hill ($\hat\alpha^\mp$ của $\hat\varepsilon$, $\hat\alpha^Z$ của $Z$) và hằng số đuôi $\hat c^\mp_h$; "
                 rf"$\alpha$ chung = {alpha:.3g} (trung vị)")
    return {"gammas": gammas, "model_sd": model_sd, "tails": tails, "alpha": alpha, "k": k, "errors": errs,
            "names": names, "order": order}


@timed_step()
def stepC4_orders(gx: dict[str, object], writer: ReportWriter | None = None) -> pd.DataFrame:
    r"""Thứ tự EASE suy ra từ mỗi ma trận $\Gamma$ (C4g) và Kendall $\tau$ giữa chúng (C4h); trả ma trận $\tau$."""
    w = _w(writer)
    gammas, names = gx["gammas"], gx["names"]
    tab = recovered_orders(gammas, names)
    w.save_table(tab.rename(columns=lambda c: c).reset_index(names="buoc"), "C4g_thu_tu_X",
                 r"Thứ tự nhân quả (bước 1 = nút gốc) suy ra từ bốn ma trận $\Gamma^L$ bằng EASE")
    pos = {c: pd.Series(np.arange(len(names)), index=tab[c]).reindex(names).to_numpy() for c in tab}
    keys = list(tab)
    ordr = {c: np.argsort(pos[c]) for c in keys}
    tau = pd.DataFrame([[order_agreement(ordr[a], ordr[b]) for b in keys] for a in keys], index=keys, columns=keys)
    fig, axes = create_subplots(1, 1, figsize=(7.2, 6.2))
    make_heatmap(axes[0], tau.to_numpy(), None, cmap="pub_div", vmin=-1, vmax=1, cbar_label=r"Kendall $\tau$", annotate=True,
                 annot_fontsize=10)
    labs = [PI_VI[c] for c in keys]
    axes[0].set_xticks(range(len(keys)), labs, rotation=35, ha="right", fontsize=10)
    axes[0].set_yticks(range(len(keys)), labs, fontsize=10)
    axes[0].set_title(r"Đồng thuận giữa $\hat\pi^Z$, $\hat\pi^X$ và EASE trên $X$")
    panel_label(axes[0], "a")
    w.save_figure(fig, "C4h_tau_orders", r"Kendall $\tau$ giữa các thứ tự suy ra từ bốn ma trận $\Gamma^L$")
    return tau
