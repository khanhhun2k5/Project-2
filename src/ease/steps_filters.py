r"""(F) Phản ứng của EASE ($\Gamma^L$) với các cách lọc dữ liệu trước khi suy luận nhân quả (notebook 04).

* (F1) Kiểm định cụm biến động như EDA (Ljung–Box $r$, $r^2$) + ARCH-LM: quyết định mã nào cần GARCH.
* (F2) Lọc chuỗi thời gian: AR, ARMA, AR-GARCH, ARMA-GARCH (GARCH-$t$ chỉ cho mã có cụm biến động).
* (F3) GARCH-$t$ có kiểm duyệt cho biên độ giá (mục duy nhất của notebook 04 xét biên độ).
* (F4) Nhân tố ẩn / giảm chiều: PCA, FA, LOO (thị trường bỏ-một) và phương án đưa nhân tố vào như một nút.
* (F5) So sánh: thứ tự EASE, Kendall $\tau$, SID, và bộ chẩn đoán giả định trên từng tập phần dư.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .. import diag_plots as dp
from ..causal import assumptions as asm
from ..causal import benchmark as bm
from ..causal.ease import ease, order_agreement
from ..causal.sid import complete_dag_from_order, sid_order
from ..core.logging import timed_step
from ..filtering import (
    censored_garch_panel,
    factor_residuals,
    filter_panel,
    marchenko_pastur_count,
    price_limit_bounds,
    volatility_clustering_tests,
)
from ..plotting import PALETTE, create_subplots, panel_label
from ..reporting import ReportWriter
from .common import ORDER_SEP, _w

FILTER_VI: dict[str, str] = {
    "raw": "Gốc (không lọc)",
    "ar": "AR", "arma": "ARMA", "ar_garch": "AR-GARCH-$t$", "arma_garch": "ARMA-GARCH-$t$",
    "garch_plain": "GARCH-$t$ thường", "garch_censored": "GARCH-$t$ kiểm duyệt",
    "pca": "PCA", "fa": "FA", "loo": "LOO thị trường", "pca_aug": "Gốc + nhân tố PCA (nút)",
}
TS_SPECS = ("ar", "arma", "ar_garch", "arma_garch")
FACTOR_METHODS = ("pca", "fa", "loo")


# ---------------------------------------------------------------------------
# (F1) Cụm biến động
# ---------------------------------------------------------------------------

@timed_step()
def stepF1_clustering(data: pd.DataFrame, writer: ReportWriter | None = None, lags: int = 10) -> pd.DataFrame:
    r"""Kiểm định cụm biến động theo EDA: mã có cụm $\Leftrightarrow$ Ljung–Box($r^2$) VÀ ARCH-LM bác bỏ ở 5%."""
    w = _w(writer)
    res = volatility_clustering_tests(data, lags=lags)
    w.save_table(res, "F1_clustering",
                 r"Kiểm định cụm biến động (Ljung–Box của $r$, $r^2$ và ARCH-LM, " + f"{lags} trễ)")
    fig, axes = create_subplots(1, 1, figsize=(8.5, 4.2))
    ax = axes[0]
    y = np.arange(len(res))
    for off, col, color, lab in ((-0.27, "lb_r_p", PALETTE["neutral_dark"], "Ljung–Box $r$"),
                                 (0.0, "lb_sq_p", PALETTE["blue_main"], "Ljung–Box $r^{2}$"),
                                 (0.27, "arch_lm_p", PALETTE["red_strong"], "ARCH-LM")):
        ax.barh(y + off, res[col].clip(lower=1e-12), 0.27, color=color, label=lab)
    ax.set_xscale("log")
    ax.axvline(0.05, color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.set_yticks(y, res["variable"])
    ax.invert_yaxis()
    ax.set_xlabel("p-value (thang log, kẹp sàn $10^{-12}$)")
    ax.set_title(f"Cụm biến động: {int(res['clustering'].sum())}/{len(res)} mã cần GARCH")
    ax.legend(fontsize=8, loc="lower right")
    w.save_figure(fig, "F1_clustering", "Kiểm định cụm biến động trước khi chọn bộ lọc GARCH")
    return res


# ---------------------------------------------------------------------------
# (F2) AR / ARMA / GARCH
# ---------------------------------------------------------------------------

@timed_step()
def stepF2_timeseries(data: pd.DataFrame, clustering: pd.DataFrame, writer: ReportWriter | None = None,
                      specs: tuple[str, ...] = TS_SPECS, n_jobs: int | None = None) -> dict[str, object]:
    r"""Lọc từng mã: bậc AR/ARMA chọn theo BIC ($p, q \leq 2$); GARCH(1,1)-$t$ chỉ cho mã có cụm biến động."""
    w = _w(writer)
    clus = clustering.set_index("variable")["clustering"]
    panels = {spec: filter_panel(data, spec, clus, n_jobs=n_jobs) for spec in specs}
    table = pd.concat([p.table.assign(spec=s) for s, p in panels.items()], ignore_index=True)
    w.save_table(table, "F2_models", r"Mô hình lọc theo mã: bậc $(p, q)$, GARCH, độ bền $\alpha_1 + \beta_1$, $\nu$")
    g = table[table["vol_model"] == "garch"]
    if len(g):
        fig, axes = create_subplots(1, 2, figsize=(12, 4.0))
        for ax, col, lab, letter in ((axes[0], "persistence", r"Độ bền $\hat\alpha_1 + \hat\beta_1$", "a"),
                                     (axes[1], "nu", r"Bậc tự do $\hat\nu$ của nhiễu $t$", "b")):
            for spec, color in zip(("ar_garch", "arma_garch"), (PALETTE["blue_main"], PALETTE["violet"])):
                sub = g[g["spec"] == spec]
                ax.plot(sub[col], sub["variable"], "o", color=color, label=FILTER_VI[spec])
            ax.set_xlabel(lab)
            ax.invert_yaxis()
            panel_label(ax, letter)
        axes[0].axvline(1, color=PALETTE["ink"], lw=0.8)
        axes[1].axvline(4, color=PALETTE["neutral_dark"], ls="--", lw=1)
        axes[0].legend(fontsize=8)
        w.save_figure(fig, "F2_garch_params", "Tham số GARCH-$t$ của các mã có cụm biến động")
    return {"panels": panels, "table": table, "residuals": {s: p.residuals for s, p in panels.items()}}


# ---------------------------------------------------------------------------
# (F3) GARCH có kiểm duyệt (biên độ giá)
# ---------------------------------------------------------------------------

def limit_thresholds(near: float = config.NEAR_LIMIT_RETURN) -> tuple[float, float]:
    r"""Ngưỡng log-return coi là chạm sàn / trần: $\ln(1 \mp \text{near})$."""
    return price_limit_bounds(near)


@timed_step()
def stepF3_censored_garch(data: pd.DataFrame, writer: ReportWriter | None = None,
                          n_jobs: int | None = None) -> dict[str, object]:
    r"""GARCH(1,1)-$t$ Tobit: quan sát chạm biên đóng góp $P(r \leq L)$ / $P(r \geq U)$ vào hợp lý; phần dư
    tại phiên chạm biên thay bằng kỳ vọng có điều kiện $E[z \mid z \leq a]$. So với GARCH-$t$ bỏ qua kiểm duyệt."""
    w = _w(writer)
    lo, hi = limit_thresholds()
    z_c, z_p, table = censored_garch_panel(data, lo, hi, n_jobs=n_jobs)
    w.save_table(table, "F3_censored_garch",
                 r"GARCH-$t$ có kiểm duyệt vs thường: tham số, số phiên chạm sàn/trần")
    piv = table.pivot(index="variable", columns="model", values=["nu", "persistence"])
    fig, axes = create_subplots(1, 2, figsize=(12, 4.2))
    for ax, par, lab, letter in ((axes[0], "nu", r"$\hat\nu$", "a"),
                                 (axes[1], "persistence", r"$\hat\alpha_1 + \hat\beta_1$", "b")):
        x, y = piv[(par, "plain")], piv[(par, "censored")]
        ax.scatter(x, y, color=PALETTE["blue_main"], s=25)
        for name in piv.index:
            ax.annotate(name, (x[name], y[name]), fontsize=7, xytext=(3, 2), textcoords="offset points")
        lim = [float(min(x.min(), y.min())) * 0.95, float(max(x.max(), y.max())) * 1.05]
        ax.plot(lim, lim, "--", color=PALETTE["neutral_dark"], lw=1)
        ax.set_xlabel(lab + " — GARCH-$t$ thường")
        ax.set_ylabel(lab + " — GARCH-$t$ kiểm duyệt")
        panel_label(ax, letter)
    axes[0].set_title(r"Đuôi nhiễu: kiểm duyệt $\Rightarrow$ $\hat\nu$ nhỏ hơn (đuôi nặng hơn)")
    axes[1].set_title("Độ bền phương sai có điều kiện")
    w.save_figure(fig, "F3_censored_garch", r"Ảnh hưởng của việc mô hình hoá biên độ $\pm 7\%$ lên tham số GARCH-$t$")
    return {"residuals": {"garch_plain": z_p, "garch_censored": z_c}, "table": table}


# ---------------------------------------------------------------------------
# (F4) Nhân tố ẩn / giảm chiều
# ---------------------------------------------------------------------------

def _lingam_feasibility(resid: pd.DataFrame, seed: int = config.EASE_SEED) -> dict[str, object]:
    """ICA-LiNGAM / Pairwise LiNGAM có chạy được trên phần dư không (ma trận hiệp phương sai suy biến)."""
    x = resid.to_numpy(dtype=float)
    eig = np.linalg.eigvalsh(np.cov(x, rowvar=False))
    row: dict[str, object] = {"cond_number": float(eig.max() / max(eig.min(), 1e-300)),
                              "min_eigenvalue": float(eig.min())}
    rng = np.random.default_rng(seed)
    for m in ("ica_lingam", "pairwise_lingam"):
        try:
            dag = bm.METHODS[m](x, rng)
            row[m] = f"chạy được ({int(dag.sum())} cạnh)"
        except Exception as err:                   # noqa: BLE001 — ghi lại lỗi để thảo luận
            row[m] = f"lỗi: {type(err).__name__}"
    return row


@timed_step()
def stepF4_factors(data: pd.DataFrame, writer: ReportWriter | None = None,
                   methods: tuple[str, ...] = FACTOR_METHODS) -> dict[str, object]:
    r"""PCA / FA (số nhân tố theo cận Marchenko–Pastur) và LOO; phần dư dùng cho EASE.

    Chẩn đoán khó khăn: phần dư PCA/FA có hạng $p - m$ và tương quan âm cỡ $-1/(p-1)$ (nhiễu không còn
    độc lập); thêm phương án ``pca_aug``: giữ biến gốc và đưa nhân tố PCA vào như một nút quan sát."""
    w = _w(writer)
    n, p = data.shape
    m = marchenko_pastur_count(data)
    results = {meth: factor_residuals(data, meth) for meth in methods}
    xs = (data - data.mean()) / data.std()
    eig = np.sort(np.linalg.eigvalsh(np.corrcoef(xs.to_numpy(), rowvar=False)))[::-1]
    mp_upper = (1 + np.sqrt(p / n)) ** 2
    off = ~np.eye(p, dtype=bool)
    rows = []
    for meth, r in results.items():
        c = r.resid_corr.to_numpy()[off]
        rows.append({"phuong_phap": meth, "so_nhan_to": r.n_factors, "ty_le_giai_thich": r.explained,
                     "hang_phan_du": r.rank, "tuong_quan_phan_du_tb": float(c.mean()),
                     "tuong_quan_phan_du_min": float(c.min()), "tuong_quan_phan_du_max": float(c.max()),
                     **_lingam_feasibility(r.residuals)})
    table = pd.DataFrame(rows)
    w.save_table(table, "F4_factors",
                 r"Mô hình nhân tố: số nhân tố (Marchenko–Pastur), hạng và tương quan của phần dư, "
                 r"khả năng chạy LiNGAM")
    pca = results.get("pca")
    residuals = {meth: r.residuals for meth, r in results.items()}
    if pca is not None:
        aug = pd.concat([data, pca.factors.iloc[:, :1].set_axis(["F1"], axis=1)
                         .mul(-1 if pca.loadings.iloc[:, 0].mean() < 0 else 1)], axis=1).dropna()
        residuals["pca_aug"] = aug

    fig, axes = create_subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    ax.bar(np.arange(1, p + 1), eig, color=[PALETTE["blue_main"] if e > mp_upper else PALETTE["neutral"]
                                            for e in eig])
    ax.axhline(mp_upper, color=PALETTE["red_strong"], ls="--", lw=1.2,
               label=r"Cận Marchenko–Pastur $(1 + \sqrt{p/n})^{2}$")
    ax.set_xlabel("Thành phần")
    ax.set_ylabel("Giá trị riêng của ma trận tương quan")
    ax.set_title(f"Số nhân tố giữ lại: m = {m}")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    bins = np.linspace(-0.4, 0.6, 41)
    ax.hist(xs.corr().to_numpy()[off], bins=bins, color=PALETTE["neutral"], alpha=0.7, label="Biến gốc")
    for meth, color in zip(results, (PALETTE["blue_main"], PALETTE["teal"], PALETTE["violet"])):
        ax.hist(results[meth].resid_corr.to_numpy()[off], bins=bins, histtype="step", lw=1.6, color=color,
                label=FILTER_VI[meth])
    ax.axvline(-1 / (p - 1), color=PALETTE["red_strong"], ls="--", lw=1.2, label=r"$-1/(p-1)$")
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_xlabel("Tương quan cặp")
    ax.set_ylabel("Số cặp")
    ax.set_title("Phần dư nhân tố bị ép tương quan âm")
    ax.legend(fontsize=7)
    panel_label(ax, "b")
    ax = axes[2]
    if pca is not None:
        load = pca.loadings.iloc[:, 0]
        load = load * (-1 if load.mean() < 0 else 1)
        ax.barh(load.index.astype(str), load.to_numpy(), color=PALETTE["blue_main"])
        ax.invert_yaxis()
        ax.set_xlabel("Hệ số tải nhân tố PCA thứ nhất")
        ax.set_title(f"Nhân tố 1 giải thích {pca.explained:.0%} phương sai")
    panel_label(ax, "c")
    w.save_figure(fig, "F4_factors", "Nhân tố ẩn: số nhân tố, tương quan phần dư và hệ số tải")
    return {"results": results, "table": table, "residuals": residuals, "n_factors": m}


# ---------------------------------------------------------------------------
# (F5) So sánh phản ứng của EASE
# ---------------------------------------------------------------------------

def common_order(order_labels: list[str], variables: list[str]) -> list[str]:
    """Thứ tự chỉ trên tập biến ``variables`` (bỏ các nút phụ như nhân tố F1)."""
    keep = set(variables)
    return [v for v in order_labels if v in keep]


@timed_step()
def stepF5_compare(residual_sets: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                   reference: str = "raw", seed: int = config.EASE_SEED, n_perm: int = 199, n_mc: int = 199,
                   figures: bool = True) -> dict[str, object]:
    r"""Chạy EASE ($\Gamma^L$) và bộ chẩn đoán giả định (nhiễu $\hat\varepsilon$ + von Mises) trên từng tập."""
    w = _w(writer)
    variables = [str(c) for c in residual_sets[reference].columns]
    suites, orders, rows = {}, {}, []
    for name, df in residual_sets.items():
        res = ease(df)
        suites[name] = asm.assumption_suite(df, FILTER_VI.get(name, name), order=res.order, seed=seed,
                                            n_perm=n_perm, n_mc=n_mc)
        orders[FILTER_VI.get(name, name)] = common_order(list(res.labels), variables)
    ref_lab = orders[FILTER_VI.get(reference, reference)]
    idx = {v: i for i, v in enumerate(variables)}
    ref_dag = complete_dag_from_order(np.array([idx[v] for v in ref_lab]))
    for name, df in residual_sets.items():
        lab = orders[FILTER_VI.get(name, name)]
        o = np.array([idx[v] for v in lab])
        rows.append({"bo_loc": name, "ten": FILTER_VI.get(name, name), "n": len(df),
                     "thu_tu": ORDER_SEP.join(lab),
                     "kendall_tau_vs_goc": order_agreement(o, np.array([idx[v] for v in ref_lab])),
                     "sid_vs_goc": sid_order(ref_dag, o), **suites[name].summary_row()})
    table = pd.DataFrame(rows)
    w.save_table(table, "F5_comparison",
                 r"EASE ($\Gamma^L$) theo bộ lọc: thứ tự, Kendall $\tau$ và SID so với dữ liệu gốc, tỷ lệ đạt giả định")
    summary = table.set_index("ten")[[c for c in table.columns if c.startswith(("share_", "mean_", "alpha_"))]]
    w.save_figure(dp.plot_suite_comparison(summary.reset_index(names="name")), "F5_assumptions",
                  r"Tỷ lệ đạt giả định của nhiễu $\hat\varepsilon$ và von Mises theo bộ lọc")
    w.save_figure(dp.plot_order_agreement(orders), "F5_order_agreement",
                  r"Kendall $\tau$ giữa các thứ tự EASE theo bộ lọc")
    if figures:
        for name, s in suites.items():
            vi = FILTER_VI.get(name, name)
            w.save_figure(dp.plot_noise_independence(s, title=vi), f"F5_noise_independence_{name}",
                          r"Độc lập của $\hat\varepsilon$ — " + vi)
            w.save_figure(dp.plot_noise_regular_variation(s, title=vi), f"F5_noise_rv_{name}",
                          r"Biến thiên chính quy đuôi trái của $\hat\varepsilon$ — " + vi)
            w.save_figure(dp.plot_von_mises(s, title=vi), f"F5_von_mises_{name}",
                          "Điều kiện von Mises — " + vi)
    return {"table": table, "suites": suites, "orders": orders}
