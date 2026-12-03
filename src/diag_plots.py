r"""Biểu đồ chẩn đoán giả định của EASE (đuôi nặng, đuôi trái $\Gamma^L$).

Mọi hàm nhận ``AssumptionSuite`` (hoặc bảng tóm tắt) từ ``src.causal.assumptions`` và trả
``matplotlib.figure.Figure`` (lưu bằng ``ReportWriter.save_figure``). Nhãn trên hình dùng
mathtext trong chuỗi thô; không dùng ký tự Unicode toán (xem skill ``bieu-do-chan-doan``).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .causal.assumptions import AssumptionSuite
from .causal.ease import order_agreement
from .plotting import (PALETTE, VERDICT_COLORS, apply_publication_style, create_subplots,
                       make_heatmap, panel_label)

P_FLOOR = 1e-6   # sàn p-value khi vẽ thang log

# Nhãn dùng chung (tiếng Việt + mathtext) cho tên chỉ số
LABELS: dict[str, str] = {
    "lb_p": r"Ljung–Box $\hat{\varepsilon}$",
    "lb_sq_p": r"Ljung–Box $\hat{\varepsilon}^{2}$",
    "arch_lm_p": "ARCH-LM",
    "extremal_index": r"$\hat{\theta}$ (đuôi trái)",
    "chi_u": r"$\hat{\chi}^{L}(0.95)$",
    "alpha_hill": r"$\hat{\alpha}$",
    "alpha_k": r"$\hat{\alpha}(k)$",
    "i2": r"$I^{2}$",
    "q_p": r"$p_{Q}$",
    "hazard_norm": r"$\hat{h}(y)/\hat{\alpha}$",
    "log_y": r"$\log y$ (với $Y=-X$)",
    "w_ratio": r"$W_i/\bar{W}$ (gộp mọi mã)",
    "trend_p": r"Xu hướng Spearman của $W_i$",
    "ks_p": r"KS so với $\mathrm{Exp}$",
    "share_lb_pass": r"Ljung–Box $\hat{\varepsilon}$",
    "share_lb_sq_pass": r"Ljung–Box $\hat{\varepsilon}^{2}$",
    "share_arch_pass": "ARCH-LM",
    "share_theta_pass": r"$\hat{\theta}\geq 0.8$",
    "share_indep_pass": r"Độc lập chéo ($\hat{\chi}^{L}$)",
    "share_rv": "Biến thiên chính quy",
    "share_von_mises_pass": "von Mises",
    "share_no_ties_pass": "Không hoà",
    "mean_theta": r"$\bar{\hat{\theta}}$",
    "alpha_i2": r"$I^{2}$ của $\hat{\alpha}$",
    "tau": r"Kendall $\tau$",
}

VERDICT_LABELS: dict[str, str] = {
    "RV": "RV", "NOT_RV_BOUNDED": "Không RV: bị chặn", "NOT_RV_LIGHT": "Không RV: đuôi nhẹ",
    "NOT_RV_POOR_FIT": "Không RV: lệch lũy thừa", "INCONCLUSIVE": "Chưa kết luận",
    "INSUFFICIENT_DATA": "Thiếu dữ liệu",
}


def _finish(fig: Figure, title: str | None) -> Figure:
    if title:
        fig.suptitle(title)
    return fig


def _logp(values: np.ndarray | pd.Series) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), P_FLOOR, 1.0)


def _annotate_matrix(ax: plt.Axes, mat: np.ndarray, fmt: str, vmax: float, fontsize: float = 7) -> None:
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                dark = abs(mat[i, j]) > 0.6 * vmax
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=fontsize,
                        color="white" if dark else PALETTE["ink"])


# ---------------------------------------------------------------------------
# (1a)(1b) độc lập của nhiễu
# ---------------------------------------------------------------------------

def plot_noise_independence(suite: AssumptionSuite, title: str | None = None) -> Figure:
    r"""Độc lập của $\hat{\varepsilon}$: (a) p-value theo thời gian, (b) $\hat{\theta}$, (c) $\hat{\chi}^{L}$ chéo."""
    apply_publication_style()
    fig, axes = create_subplots(1, 3, figsize=(16, 4.4))
    s = suite.serial
    x = np.arange(len(s))
    ax = axes[0]
    for col, marker, color in (("lb_p", "o", "blue_main"), ("lb_sq_p", "s", "red_strong"),
                               ("arch_lm_p", "^", "teal")):
        ax.plot(x, _logp(s[col]), marker=marker, ls="none", color=PALETTE[color], label=LABELS[col])
    ax.axhline(0.05, color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.text(len(s) - 0.5, 0.06, r"$0.05$", ha="right", va="bottom", color=PALETTE["neutral_dark"])
    ax.set_yscale("log")
    ax.set_ylim(P_FLOOR / 2, 2)
    ax.set_xticks(x, s["variable"], rotation=60, fontsize=8)
    ax.set_ylabel(r"$p$-value (thang log)")
    ax.set_title(r"Độc lập theo thời gian của $\hat{\varepsilon}_j$")
    ax.legend(loc="lower right", ncol=1)
    panel_label(ax, "a")

    ax = axes[1]
    ax.bar(x, s["extremal_index"], color=PALETTE["blue_secondary"], width=0.7)
    ax.axhline(1.0, color=PALETTE["neutral_dark"], ls=":", lw=1)
    ax.axhline(0.8, color=PALETTE["red_strong"], ls="--", lw=1)
    ax.text(len(s) - 0.5, 0.81, r"$0.8$", ha="right", va="bottom", color=PALETTE["red_strong"])
    ax.set_ylim(0, 1.1)
    ax.set_xticks(x, s["variable"], rotation=60, fontsize=8)
    ax.set_ylabel(LABELS["extremal_index"])
    ax.set_title(r"Chỉ số cực trị đuôi trái ($\hat{\theta}=1$: không theo cụm)")
    panel_label(ax, "b")

    ax = axes[2]
    names = list(suite.eps.columns.astype(str))
    pos = {n: i for i, n in enumerate(names)}
    mat = np.full((len(names), len(names)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for r in suite.cross_pairs.itertuples():
        i, j = pos[r.var_i], pos[r.var_j]
        mat[i, j] = mat[j, i] = r.chi_u
        sig[i, j] = sig[j, i] = r.p_bh < 0.05
    vmax = max(0.3, float(np.nanmax(mat))) if np.isfinite(mat).any() else 1.0
    make_heatmap(ax, mat, names, cmap="pub_blues", vmin=0, vmax=vmax, cbar_label=LABELS["chi_u"])
    for i, j in zip(*np.nonzero(sig)):
        ax.text(j, i, "*", ha="center", va="center", color=PALETTE["red_strong"], fontsize=12,
                fontweight="bold")
    ax.set_title(r"Phụ thuộc đuôi trái chéo giữa các $\hat{\varepsilon}$ (* : $p_{BH}<0.05$)")
    panel_label(ax, "c")
    return _finish(fig, title)


# ---------------------------------------------------------------------------
# (1c) biến thiên chính quy, cùng alpha
# ---------------------------------------------------------------------------

def plot_noise_regular_variation(suite: AssumptionSuite, title: str | None = None) -> Figure:
    r"""Biến thiên chính quy của $\hat{\varepsilon}$: (a) đường Hill, (b) forest $\hat{\alpha}$, (c) verdict."""
    apply_publication_style()
    fig, axes = create_subplots(1, 3, figsize=(16, 4.4))
    hp, tab, summ = suite.hill_paths, suite.rv_table, suite.rv_summary
    ax = axes[0]
    for col in hp.columns:
        ax.plot(hp.index, hp[col], color=PALETTE["blue_secondary"], alpha=0.35, lw=0.9)
    ax.plot(hp.index, hp.mean(axis=1), color=PALETTE["blue_main"], lw=2.2,
            label=r"trung bình các mã")
    if np.isfinite(summ.get("alpha_pooled", np.nan)):
        ax.axhline(summ["alpha_pooled"], color=PALETTE["red_strong"], ls="--", lw=1.2,
                   label=r"$\hat{\alpha}$ gộp")
    ax.axvline(summ["k"], color=PALETTE["neutral_dark"], ls=":", lw=1.2, label=r"$k$ đã chọn")
    ax.set_xscale("log")
    ax.set_xlabel(r"$k$ (số quan sát đuôi trái)")
    ax.set_ylabel(LABELS["alpha_k"])
    ax.set_title(r"Đường Hill đuôi trái của $\hat{\varepsilon}_j$")
    ax.legend(loc="best")
    panel_label(ax, "a")

    ax = axes[1]
    y = np.arange(len(tab))[::-1]
    colors = [PALETTE["blue_main"] if r else PALETTE["red_strong"] for r in tab["is_rv"]]
    ax.errorbar(tab["alpha_hill"], y, xerr=1.96 * tab["se"], fmt="none", ecolor=PALETTE["neutral_dark"],
                elinewidth=1.2, capsize=2)
    ax.scatter(tab["alpha_hill"], y, c=colors, zorder=3, s=28)
    if np.isfinite(summ.get("alpha_pooled", np.nan)):
        ax.axvline(summ["alpha_pooled"], color=PALETTE["red_strong"], ls="--", lw=1.2)
    ax.set_yticks(y, tab["variable"], fontsize=8)
    ax.set_xlabel(r"$\hat{\alpha}\pm 1.96\,\mathrm{se}$")
    i2, qp = summ.get("i2", np.nan), summ.get("q_p", np.nan)
    note = (r"$I^{2}=" + f"{100 * i2:.0f}" + r"\%$" + "\n" + r"$p_{Q}=" + f"{qp:.3g}" + "$")
    ax.text(0.97, 0.03, note, transform=ax.transAxes, ha="right", va="bottom")
    ax.set_title(r"Cùng chỉ số đuôi $\alpha$? (Cochran $Q$)")
    panel_label(ax, "b")

    ax = axes[2]
    counts = tab["verdict"].value_counts()
    keys = [k for k in VERDICT_COLORS if k in counts.index]
    ax.bar(range(len(keys)), [counts[k] for k in keys], color=[VERDICT_COLORS[k] for k in keys])
    ax.set_xticks(range(len(keys)), [VERDICT_LABELS[k] for k in keys], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Số mã")
    ax.set_title(r"Kết luận biến thiên chính quy của $\hat{\varepsilon}_j$ (đuôi trái)")
    panel_label(ax, "c")
    return _finish(fig, title)


# ---------------------------------------------------------------------------
# (2) von Mises
# ---------------------------------------------------------------------------

def plot_von_mises(suite: AssumptionSuite, title: str | None = None) -> Figure:
    r"""Điều kiện von Mises của $X_j$: (a) hàm nguy cơ chuẩn hoá, (b) QQ mũ của $W_i$, (c) p-value."""
    apply_publication_style()
    fig, axes = create_subplots(1, 3, figsize=(16, 4.4))
    cur, vm = suite.von_mises_curves, suite.von_mises
    ax = axes[0]
    for _, g in cur.groupby("variable", sort=False):
        ax.plot(g["log_y"], g["hazard_local"] / g["alpha_hat"], color=PALETTE["blue_secondary"],
                alpha=0.5, lw=1.0)
    ax.axhline(1.0, color=PALETTE["red_strong"], ls="--", lw=1.2, label=r"von Mises thoả: $\hat{h}/\hat{\alpha}=1$")
    if len(cur):
        ratio = (cur["hazard_local"] / cur["alpha_hat"]).replace([np.inf, -np.inf], np.nan).dropna()
        top = float(min(max(3.0, ratio.quantile(0.95)), 6.0)) if len(ratio) else 3.0
        ax.set_ylim(0, top)                          # hoà (W_i = 0) làm hàm nguy cơ nổ: kẹp để đọc được
        if (ratio > top).any():
            ax.text(0.03, 0.03, f"{(ratio > top).mean():.0%} điểm vượt trục (hoà)", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=8, color=PALETTE["neutral_dark"])
    ax.set_xlabel(LABELS["log_y"])
    ax.set_ylabel(LABELS["hazard_norm"])
    ax.set_title("Hàm nguy cơ cục bộ chuẩn hoá")
    ax.legend(loc="best")
    panel_label(ax, "a")

    ax = axes[1]
    if len(cur):
        z = np.sort(np.concatenate([g["w"].to_numpy() / g["w"].mean() for _, g in cur.groupby("variable")]))
        m = z.size
        theo = -np.log(1.0 - (np.arange(1, m + 1) - 0.5) / m)
        ax.plot(theo, z, ".", ms=2.5, color=PALETTE["blue_main"], alpha=0.6)
        lim = float(max(theo.max(), z.max()))
        ax.plot([0, lim], [0, lim], color=PALETTE["red_strong"], lw=1.2, label=r"$y=x$")
        ax.legend(loc="upper left")
    ax.set_xlabel(r"Phân vị $\mathrm{Exp}(1)$")
    ax.set_ylabel(LABELS["w_ratio"])
    ax.set_title(r"QQ-plot mũ của các khoảng cách chuẩn hoá $W_i$")
    panel_label(ax, "b")

    ax = axes[2]
    x = np.arange(len(vm))
    ax.plot(x, _logp(vm["trend_p"].fillna(1.0)), "o", color=PALETTE["blue_main"], label=LABELS["trend_p"])
    ax.plot(x, _logp(vm["ks_p"].fillna(1.0)), "s", color=PALETTE["teal"], label=LABELS["ks_p"])
    ties = np.flatnonzero((vm["tie_fraction"] > 0).to_numpy())
    if ties.size:
        ax.plot(ties, np.full(ties.size, 1.4), "X", color=PALETTE["red_strong"], ms=8, label="có giá trị hoà")
    ax.axhline(0.05, color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_ylim(P_FLOOR / 2, 3)
    ax.set_xticks(x, vm["variable"], rotation=60, fontsize=8)
    ax.set_ylabel(r"$p$-value (thang log)")
    ax.set_title("Kiểm định von Mises theo mã")
    ax.legend(loc="lower right")
    panel_label(ax, "c")
    return _finish(fig, title)


# ---------------------------------------------------------------------------
# So sánh phương pháp lọc
# ---------------------------------------------------------------------------

def plot_suite_comparison(summary: pd.DataFrame, title: str | None = None) -> Figure:
    r"""So sánh các phương pháp lọc: tỷ lệ đạt từng giả định, kèm $\bar{\hat{\theta}}$ và $I^{2}$.

    ``summary``: dòng = phương pháp (index hoặc cột ``name``), cột = khoá của ``AssumptionSuite.summary_row``.
    """
    apply_publication_style()
    df = summary.set_index("name") if "name" in summary.columns else summary
    ok = pd.DataFrame({
        "share_lb_pass": df["share_lb_pass"], "share_lb_sq_pass": df["share_lb_sq_pass"],
        "share_arch_pass": df["share_arch_pass"], "share_theta_pass": df["share_theta_pass"],
        "share_indep_pass": 1.0 - df["share_pairs_dependent"], "share_rv": df["share_rv"],
        "share_von_mises_pass": df["share_von_mises_pass"], "share_no_ties_pass": 1.0 - df["share_ties"],
    })
    extra = df[["mean_theta", "alpha_i2"]]
    nr = len(df)
    fig, axes = create_subplots(1, 2, figsize=(13, 1.2 + 0.55 * nr + 2.2),
                                gridspec_kw={"width_ratios": [ok.shape[1], 2.2]})
    for ax, mat, cmap, fmt, cb in (
            (axes[0], ok.to_numpy(float), "pub_blues", "{:.0%}", r"Tỷ lệ đạt (0 đến 1)"),
            (axes[1], extra.to_numpy(float), "pub_blues", "{:.2f}", None)):
        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        _annotate_matrix(ax, mat, fmt, 1.0, fontsize=9)
        ax.set_yticks(range(nr), list(df.index.astype(str)))
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        if cb:
            bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            bar.outline.set_visible(False)
            bar.set_label(cb)
    axes[0].set_xticks(range(ok.shape[1]), [LABELS[c] for c in ok.columns], rotation=35, ha="right", fontsize=9)
    axes[1].set_xticks(range(2), [LABELS[c] for c in extra.columns], rotation=35, ha="right", fontsize=9)
    axes[1].set_yticks([])
    axes[0].set_title(r"Tỷ lệ mã/cặp thoả giả định (xanh đậm: tốt)")
    axes[1].set_title(r"$\bar{\hat{\theta}}$ (cao: tốt), $I^{2}$ (thấp: tốt)")
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    return _finish(fig, title)


def plot_order_agreement(orders: dict[str, list[str]], title: str | None = None) -> Figure:
    r"""Heatmap Kendall $\tau$ giữa các thứ tự EASE của nhiều phương pháp lọc (nhãn biến phải cùng tập)."""
    apply_publication_style()
    names = list(orders)
    base = sorted(next(iter(orders.values())))
    pos = {v: i for i, v in enumerate(base)}
    idx = {m: np.array([pos[v] for v in o], dtype=int) for m, o in orders.items()}
    mat = np.array([[1.0 if a == b else order_agreement(idx[a], idx[b]) for b in names] for a in names])
    fig, axes = create_subplots(1, 1, figsize=(1.6 + 0.9 * len(names), 1.2 + 0.8 * len(names)))
    ax = axes[0]
    make_heatmap(ax, mat, names, cmap="pub_div", vmin=-1, vmax=1, cbar_label=LABELS["tau"])
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    _annotate_matrix(ax, mat, "{:.2f}", 1.0, fontsize=9)
    ax.set_title(r"Đồng thuận thứ tự nhân quả (Kendall $\tau$)")
    return _finish(fig, title)
