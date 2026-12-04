r"""(C2) $\Gamma^L(Z)$ và EASE trên phần dư chuẩn hoá: ma trận, bất định bootstrap, thứ tự, độ nhạy theo $k$."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .. import config
from ..causal.diagnostics import default_block_length, stationary_bootstrap_indices
from ..causal.ease import (
    causal_tail_matrix,
    default_k,
    ease,
    ease_order_from_matrix,
    order_agreement,
    precedence_matrix,
)
from ..core.logging import timed_step
from ..filtering import DISTS
from ..plotting import PALETTE, create_subplots, make_heatmap, panel_label
from ..reporting import ReportWriter
from .common import GAMMA_VMAX, GAMMA_VMIN, NU_LABEL, NUS, ORDER_SEP, VARIANT_COLORS, VARIANT_VI, _w
from .steps_filter import FilterBundle, assemble, bundle_key, select_dist


def z_variants(bundle: FilterBundle, data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r"""Các phiên bản dữ liệu đưa vào EASE: ``cg_<dist>`` (GARCH kiểm duyệt), ``cg_tail`` (phân phối chọn theo điểm đuôi trái từng mã, biến thể CHÍNH), ``cg_bic`` (chọn theo BIC từng mã),
    ``cg_common`` (một phân phối chung), ``plain_<dist>`` (GARCH thường không kiểm duyệt) và ``raw_X`` (lợi suất gốc)."""
    out: dict[str, pd.DataFrame] = {f"cg_{d}": bundle.z[bundle_key(d, "censored")] for d in DISTS if d in bundle.dists}
    out["cg_tail"] = assemble(bundle, select_dist(bundle, "tail"))[0]
    out["cg_bic"] = assemble(bundle, select_dist(bundle, "bic"))[0]
    out["cg_common"] = assemble(bundle, select_dist(bundle, "common"))[0]
    out |= {f"plain_{d}": bundle.z[bundle_key(d, "plain")] for d in DISTS if d in bundle.dists}
    out["raw_X"] = data
    return out


def ease_order(Z: pd.DataFrame) -> np.ndarray:
    r"""Thứ tự EASE ($\Gamma^L$, $k=\lfloor n^{0.4}
floor$) của $Z$: chỉ số cột, nút gốc trước ($\hat\pi^Z$)."""
    return ease(Z).order


def gamma_bootstrap(Z: pd.DataFrame, n_boot: int = 200, seed: int = config.CGEASE_SEED, k: int | None = None,
                    mean_block: float | None = None) -> dict[str, object]:
    r"""Bootstrap khối dừng của $\hat\Gamma^L$ trên $Z$ (CÓ ĐIỀU KIỆN theo bộ lọc: không ước lượng lại GARCH).

    Trả ``gamma`` (mẫu đầy đủ), ``gamma_mean``, ``gamma_se``, ``orders`` ($B \times p$), ``precedence`` (xác suất $i$ đứng
    trước $j$), ``tau`` (Kendall $\tau$ của từng thứ tự bootstrap với thứ tự mẫu đầy đủ), ``full_order``, ``k``."""
    arr = Z.to_numpy(dtype=float)
    n, p = arr.shape
    k = default_k(n) if k is None else int(k)
    block = default_block_length(n) if mean_block is None else mean_block
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    full = causal_tail_matrix(arr, k)
    full_order = ease_order_from_matrix(full)[0]
    mats = np.empty((n_boot, p, p))
    orders = np.empty((n_boot, p), dtype=int)
    for b in range(n_boot):
        mats[b] = causal_tail_matrix(arr[stationary_bootstrap_indices(n, block, rng)], k)
        orders[b] = ease_order_from_matrix(mats[b])[0]
    with warnings.catch_warnings():                   # đường chéo luôn NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        g_mean, g_se = np.nanmean(mats, axis=0), np.nanstd(mats, axis=0, ddof=1 if n_boot > 1 else 0)
    return {"gamma": full, "gamma_mean": g_mean, "gamma_se": g_se,
            "orders": orders, "precedence": precedence_matrix(orders),
            "tau": np.array([order_agreement(o, full_order) for o in orders]), "full_order": full_order, "k": k}


def _mat_axis(ax, mat: np.ndarray, labels: list[str], cmap: str, vmin: float, vmax: float, cbar: str, title: str) -> None:
    make_heatmap(ax, mat, labels, cmap=cmap, vmin=vmin, vmax=vmax, cbar_label=cbar, tick_fontsize=8,
                 annotate=len(labels) <= 6)
    ax.set_xlabel("Kết quả $j$")
    ax.set_ylabel("Nguyên nhân $i$")
    ax.set_title(title)


@timed_step()
def stepC2_gamma(Z: pd.DataFrame, X: pd.DataFrame, writer: ReportWriter | None = None) -> dict[str, object]:
    r"""$\hat\Gamma^L(Z)$ và $\hat\Gamma^L(X)$ (cùng thứ tự hàng/cột theo EASE trên $Z$) và hiệu của chúng (C2a, C2b)."""
    w = _w(writer)
    ez, ex = ease(Z), ease(X)
    labels = list(ez.labels)
    idx = [list(Z.columns).index(v) for v in labels]
    gz = ez.tail_matrix[np.ix_(idx, idx)]
    gx = ex.tail_matrix[np.ix_(idx, idx)]
    diff = gz - gx
    fig, axes = create_subplots(1, 3, figsize=(18, 5.6))
    _mat_axis(axes[0], gz, labels, "pub_blues", GAMMA_VMIN, GAMMA_VMAX, r"$\hat\Gamma^L_{ij}$", rf"$\hat\Gamma^L(Z)$, $k={ez.k}$")
    _mat_axis(axes[1], gx, labels, "pub_blues", GAMMA_VMIN, GAMMA_VMAX, r"$\hat\Gamma^L_{ij}$", r"$\hat\Gamma^L(X)$, lợi suất gốc")
    lim = float(np.nanmax(np.abs(diff))) or 1.0
    _mat_axis(axes[2], diff, labels, "pub_div", -lim, lim, r"$\hat\Gamma^L(Z)-\hat\Gamma^L(X)$", "Hiệu: lọc GARCH thay đổi gì")
    for ax, letter in zip(axes, "abc"):
        panel_label(ax, letter)
    w.save_figure(fig, "C2a_gamma_Z_X",
                  r"Hệ số đuôi nhân quả trái: (a) trên phần dư chuẩn hoá $Z$, (b) trên lợi suất gốc $X$, (c) hiệu; hàng/cột theo thứ tự EASE của $Z$")
    w.save_table(pd.DataFrame(gz, index=labels, columns=labels).reset_index(names="cause"), "C2b_gamma_Z",
                 r"$\hat\Gamma^L(Z)$ (hàng = nguyên nhân, cột = kết quả), thứ tự theo EASE")
    return {"ease_z": ez, "ease_x": ex, "gamma_z": gz, "gamma_x": gx, "labels": labels}


@timed_step()
def stepC2_bootstrap(Z: pd.DataFrame, writer: ReportWriter | None = None, n_boot: int = 200,
                     seed: int = config.CGEASE_SEED) -> dict[str, object]:
    r"""SE bootstrap của $\hat\Gamma^L$ và xác suất thứ tự (C2c, C2d). Bootstrap có điều kiện theo bộ lọc."""
    w = _w(writer)
    res = gamma_bootstrap(Z, n_boot=n_boot, seed=seed)
    names = list(Z.columns)
    labels = [names[i] for i in res["full_order"]]
    idx = res["full_order"]
    ix = np.ix_(idx, idx)
    for key, name, cmap, vmin, vmax, cbar, title, cap in (
            ("gamma_se", "C2c_gamma_se", "pub_violets", 0.0, None, r"SE bootstrap của $\hat\Gamma^L_{ij}$",
             rf"SE của $\hat\Gamma^L(Z)$ ({n_boot} mẫu bootstrap khối dừng)",
             r"Sai số chuẩn bootstrap khối dừng của $\hat\Gamma^L(Z)$ (có điều kiện theo bộ lọc, không ước lượng lại GARCH)"),
            ("precedence", "C2d_precedence", "pub_blues", 0.0, 1.0, r"$P(i \prec j)$", "Xác suất $i$ đứng trước $j$ trong thứ tự EASE",
             r"Tỷ lệ mẫu bootstrap trong đó $i$ đứng trước $j$ trong thứ tự EASE (hàng/cột theo thứ tự mẫu đầy đủ)")):
        mat = res[key][ix]
        fig, axes = create_subplots(1, 1, figsize=(7.5, 6.2))
        vmax_ = float(np.nanmax(mat)) if vmax is None else vmax
        _mat_axis(axes[0], mat, labels, cmap, vmin, vmax_, cbar, title)
        panel_label(axes[0], "a")
        w.save_figure(fig, name, cap)
        w.save_table(pd.DataFrame(mat, index=labels, columns=labels).reset_index(names="cause"), name, cap)
    res["labels"] = labels
    res["tau_summary"] = pd.Series(res["tau"]).describe()
    return res


@timed_step()
def stepC2_orders(variants: dict[str, pd.DataFrame], writer: ReportWriter | None = None) -> dict[str, object]:
    r"""Thứ tự EASE của mọi biến thể, Kendall $\tau$ giữa chúng và khoảng cách EASE theo bước (C2e, C2f, C2g)."""
    w = _w(writer)
    results = {k: ease(df) for k, df in variants.items()}
    names = list(variants)
    tau = pd.DataFrame([[order_agreement(results[a].order, results[b].order) for b in names] for a in names],
                       index=names, columns=names)
    rows = []
    for k, r in results.items():
        pos = pd.Series(r.position(), index=r.variable_names)
        rows.append({"bien_the": k, "mo_ta": VARIANT_VI[k], "thu_tu": ORDER_SEP.join(r.labels),
                     "kendall_tau_vs_cg_tail": float(tau.loc[k, "cg_tail"]) if "cg_tail" in tau else np.nan,
                     **{f"vi_tri_{v}": int(pos[v]) for v in r.variable_names}})
    tab = pd.DataFrame(rows)
    w.save_table(tab, "C2e_thu_tu", r"Thứ tự nhân quả EASE ($\Gamma^L$) theo biến thể dữ liệu; vị trí 0 = nút gốc")
    fig, axes = create_subplots(1, 1, figsize=(8.2, 7.0))
    make_heatmap(axes[0], tau.to_numpy(), None, cmap="pub_div", vmin=-1, vmax=1, cbar_label=r"Kendall $\tau$",
                 annotate=True, annot_fontsize=9)
    labs = [VARIANT_VI[k] for k in names]
    axes[0].set_xticks(range(len(names)), labs, rotation=40, ha="right", fontsize=10)
    axes[0].set_yticks(range(len(names)), labs, fontsize=10)
    axes[0].set_title("Đồng thuận thứ tự giữa các biến thể")
    panel_label(axes[0], "a")
    w.save_figure(fig, "C2f_kendall_tau", r"Kendall $\tau$ giữa các thứ tự EASE theo biến thể dữ liệu")
    fig, axes = create_subplots(1, 2, figsize=(13, 4.8), sharex=True)
    for k, r in results.items():
        ls = "-" if k in ("cg_tail", "raw_X") else ":"
        steps = np.arange(1, len(r.scores) + 1)
        axes[0].plot(steps, r.scores, ls, marker="o", ms=3.5, color=VARIANT_COLORS[k], label=VARIANT_VI[k])
        axes[1].plot(steps, r.margins, ls, marker="o", ms=3.5, color=VARIANT_COLORS[k])
    axes[0].set_ylabel(r"$\max_i\hat\Gamma^L_{ij}$ của nút được chọn")
    axes[1].set_ylabel("Khoảng cách tới ứng viên kế tiếp")
    for ax, letter in zip(axes, "ab"):
        ax.set_xlabel("Bước EASE (vị trí trong thứ tự)")
        panel_label(ax, letter)
    axes[0].legend(fontsize=8, ncol=2)
    w.save_figure(fig, "C2g_margins", r"Quyết định ở từng bước EASE: (a) điểm của nút được chọn, (b) khoảng cách tới ứng viên kế")
    return {"results": results, "tau": tau, "orders": tab}


@timed_step()
def stepC2_k_sensitivity(variants: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                         nus: tuple[float, ...] = NUS, ref_nu: float = 0.4,
                         keys: tuple[str, ...] = ("cg_tail", "plain_t", "raw_X")) -> dict[str, object]:
    r"""Độ nhạy theo $k=\lfloor n^\nu\rfloor$: $\tau$ giữa thứ tự ở $\nu$ và ở $\nu$ tham chiếu; $\tau$ giữa $Z$ và $X$ (C2h)."""
    w = _w(writer)
    keys = tuple(k for k in keys if k in variants)
    orders = {k: {nu: ease(variants[k], k=int(np.floor(len(variants[k]) ** nu))).order for nu in (*nus, ref_nu)}
              for k in keys}
    rows = []
    for nu in nus:
        for k in keys:
            rows.append({"nu": nu, "bien_the": k, "k": int(np.floor(len(variants[k]) ** nu)),
                         "tau_vs_nu_ref": order_agreement(orders[k][nu], orders[k][ref_nu]),
                         "tau_vs_raw_X": order_agreement(orders[k][nu], orders["raw_X"][nu]) if "raw_X" in orders else np.nan})
    tab = pd.DataFrame(rows)
    w.save_table(tab, "C2h_k_sensitivity", rf"Độ nhạy của thứ tự EASE theo $\nu$ ($k=\lfloor n^\nu\rfloor$), tham chiếu $\nu={ref_nu}$")
    fig, axes = create_subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for k in keys:
        s = tab[tab["bien_the"] == k]
        axes[0].plot(s["nu"], s["tau_vs_nu_ref"], "o-", color=VARIANT_COLORS[k], label=VARIANT_VI[k])
        if k != "raw_X":
            axes[1].plot(s["nu"], s["tau_vs_raw_X"], "o-", color=VARIANT_COLORS[k], label=VARIANT_VI[k])
    axes[0].set_ylabel(rf"Kendall $\tau$ với thứ tự ở $\nu={ref_nu}$")
    axes[1].set_ylabel(r"Kendall $\tau$ với EASE trên $X$ gốc (cùng $\nu$)")
    for ax, letter in zip(axes, "ab"):
        ax.axvline(ref_nu, color=PALETTE["neutral_dark"], ls="--", lw=1)
        ax.set_xlabel(NU_LABEL)
        panel_label(ax, letter)
    axes[0].legend(fontsize=9)
    w.save_figure(fig, "C2h_k_sensitivity", r"Độ nhạy của thứ tự EASE theo $\nu$: (a) tự nhất quán, (b) so với EASE trên $X$ gốc")
    return {"table": tab}
