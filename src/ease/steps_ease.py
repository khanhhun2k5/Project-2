r"""(E2) Chạy EASE ($\Gamma^L$) trên dữ liệu thật, so sánh với các phương pháp cơ sở, $\hat\Gamma^L$ theo $\nu$."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..causal import benchmark as bm
from ..causal.ease import EaseResult, ease, order_agreement
from ..causal.sid import complete_dag_from_order, sid_order
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, make_heatmap, panel_label
from ..reporting import ReportWriter
from .common import DATASET_VI, MAIN_DATASET, METHOD_COLORS, NU_LABEL, NUS, ORDER_SEP, _band, _w


# ===========================================================================
# (E2) Chạy EASE và so sánh phương pháp trên dữ liệu thật
# ===========================================================================

def run_ease_all(datasets: dict[str, pd.DataFrame]) -> dict[str, EaseResult]:
    r"""EASE với $\Gamma^L$ (đuôi trái) trên từng bộ dữ liệu."""
    return {name: ease(df) for name, df in datasets.items()}


def lingam_order(data: pd.DataFrame, measure: str = "pwling", seed: int = config.EASE_SEED) -> np.ndarray:
    """Pairwise LiNGAM (``measure='pwling'``, như bài báo) hoặc DirectLiNGAM gốc (``'kernel'``)."""
    import lingam
    model = lingam.DirectLiNGAM(random_state=seed, measure=measure)
    model.fit(((data - data.mean()) / data.std()).to_numpy())
    return np.asarray(model.causal_order_)


def ica_lingam_order(data: pd.DataFrame, seed: int = config.EASE_SEED) -> np.ndarray:
    import lingam
    model = lingam.ICALiNGAM(random_state=seed, max_iter=2000)
    model.fit(((data - data.mean()) / data.std()).to_numpy())
    return np.asarray(model.causal_order_)


def real_data_orders(data: pd.DataFrame) -> dict[str, np.ndarray]:
    r"""Thứ tự của EASE ($\Gamma^L$) và hai biến thể LiNGAM (Rank PC/DAG ngẫu nhiên không cho thứ tự toàn phần:
    so sánh qua SID ở ``stepE2_baselines``)."""
    orders = {bm.METHOD_VI["ease"]: ease(data).order}
    try:
        orders["ICA-LiNGAM"] = ica_lingam_order(data)
        orders["Pairwise LiNGAM"] = lingam_order(data)
    except ImportError:                                     # lingam là phụ thuộc tuỳ chọn
        pass
    return orders


@timed_step()
def stepE2_ease(datasets: dict[str, pd.DataFrame], writer: ReportWriter | None = None) -> dict[str, object]:
    w = _w(writer)
    results = run_ease_all(datasets)
    main = results[MAIN_DATASET]
    names = list(main.variable_names)
    positions = pd.DataFrame({name: r.position() for name, r in results.items()})
    positions["mean_position"] = positions.mean(axis=1)
    positions = positions.sort_values(MAIN_DATASET)
    orders = real_data_orders(datasets[MAIN_DATASET])
    methods = list(orders)
    tau = pd.DataFrame([[order_agreement(orders[a], orders[b]) for b in methods] for a in methods],
                       index=methods, columns=methods)
    ref_dag = complete_dag_from_order(orders[methods[0]])
    orders_tbl = pd.DataFrame({"phuong_phap": methods,
                               "thu_tu": [ORDER_SEP.join(names[i] for i in orders[m]) for m in methods],
                               "kendall_tau_vs_EASE": [tau.iloc[0][m] for m in methods],
                               "SID_vs_EASE": [sid_order(ref_dag, orders[m]) for m in methods]})
    w.save_table(main.steps_frame(), "E2_ease_steps",
                 r"Các bước EASE trên lợi suất ngày gốc: max $\hat\Gamma^L$ và khoảng cách tới ứng viên kế tiếp")
    w.save_table(main.matrix_frame().reset_index(names="cause"), "E2_gamma_matrix",
                 r"Ma trận $\hat\Gamma^L$ (hàng = nguyên nhân, cột = kết quả), lợi suất ngày gốc")
    w.save_table(positions.reset_index(names="symbol"), "E2_positions",
                 "Vị trí trong thứ tự nhân quả (0 = gốc) theo từng bộ dữ liệu")
    w.save_table(orders_tbl, "E2_method_orders",
                 r"Thứ tự nhân quả trên lợi suất ngày gốc theo phương pháp (SID so với EASE $\Gamma^L$)")

    fig, axes = create_subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1.25, 1, 1.1]})
    ax = axes[0]
    labels = list(main.labels)
    mat = main.matrix_frame().loc[labels, labels].to_numpy()
    make_heatmap(ax, mat, labels, cmap="pub_blues", vmin=0.5, vmax=1.0, cbar_label=r"$\hat\Gamma^L_{ij}$ (hàng $\to$ cột)")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Kết quả j")
    ax.set_ylabel("Nguyên nhân i")
    ax.set_title(r"$\hat\Gamma^L$ — " + f"{DATASET_VI[MAIN_DATASET]} (k = {main.k})")
    panel_label(ax, "a")
    ax = axes[1]
    steps = main.steps_frame().iloc[:-1]
    ax.plot(steps["step"], steps["max_gamma"], "o-", color=PALETTE["blue_main"],
            label=r"max $\hat\Gamma^L$ của nút được chọn")
    ax.bar(steps["step"], steps["margin"], color=PALETTE["highlight"], alpha=0.8,
           label="Khoảng cách tới ứng viên kế")
    ax.set_xticks(steps["step"], steps["variable"], rotation=90)
    ax.set_ylabel("Giá trị")
    ax.set_title("Quyết định ở từng bước EASE")
    ax.legend(fontsize=8)
    panel_label(ax, "b")
    ax = axes[2]
    make_heatmap(ax, tau.to_numpy(), None, cmap="pub_div", vmin=-1, vmax=1, cbar_label=r"Kendall $\tau$")
    ax.set_xticks(range(len(methods)), methods, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(methods)), methods, fontsize=8)
    for i in range(len(methods)):
        for j in range(len(methods)):
            ax.text(j, i, f"{tau.iat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(tau.iat[i, j]) > 0.6 else PALETTE["ink"])
    ax.set_title("Đồng thuận thứ tự giữa các phương pháp")
    panel_label(ax, "c")
    w.save_figure(fig, "E2_ease_result",
                  r"Ma trận $\hat\Gamma^L$, các bước EASE và mức đồng thuận với LiNGAM (lợi suất ngày gốc)")
    return {"results": results, "positions": positions, "orders": orders, "orders_table": orders_tbl,
            "method_tau": tau}


@timed_step()
def stepE2_baselines(datasets: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                     n_boot: int = 30, seed: int = config.EASE_SEED,
                     n_jobs: int | None = None) -> dict[str, object]:
    r"""Các phương pháp cơ sở của bài báo trên dữ liệu thật: EASE ($\Gamma^L$), ICA-LiNGAM, Pairwise LiNGAM,
    Rank PC, DAG ngẫu nhiên. Không có DAG đúng nên so sánh (a) SID chuẩn hoá giữa các DAG ước lượng và
    (b) độ ổn định bootstrap khối: SID giữa DAG trên mẫu bootstrap và DAG trên mẫu đầy đủ."""
    w = _w(writer)
    out: dict[str, object] = {}
    stab_all = []
    for name, df in datasets.items():
        res = bm.real_data_baselines(df, n_boot=n_boot, seed=seed, n_jobs=n_jobs)
        out[name] = res
        stab_all.append(res["stability"].assign(dataset=name))
    stab = pd.concat(stab_all, ignore_index=True)
    summary = (stab.groupby(["dataset", "method"])
               .agg(sid_on_dinh_tb=("sid_vs_full", "mean"), sid_on_dinh_se=("sid_vs_full", "sem"),
                    so_canh_tb=("n_edges", "mean"), so_lan=("rep", "count")).reset_index())
    main = out[MAIN_DATASET]
    w.save_table(main["sid_between"].reset_index(names="tham_chieu"), "E2c_sid_between",
                 r"SID chuẩn hoá giữa DAG của các phương pháp (hàng = tham chiếu), " + DATASET_VI[MAIN_DATASET])
    w.save_table(summary, "E2c_stability",
                 f"Độ ổn định bootstrap khối ({n_boot} lần): SID chuẩn hoá so với DAG trên mẫu đầy đủ")
    w.save_table(main["edges"], "E2c_edges", "Số cạnh của DAG ước lượng (Rank PC: liệt kê cạnh)")

    methods = list(main["sid_between"].index)
    vi = [bm.METHOD_VI.get(m, m) for m in methods]
    fig, axes = create_subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    sb = main["sid_between"].to_numpy()
    make_heatmap(ax, sb, None, cmap="pub_violets", vmin=0, vmax=1, cbar_label="SID chuẩn hoá")
    ax.set_xticks(range(len(vi)), vi, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(vi)), vi, fontsize=8)
    for i in range(len(vi)):
        for j in range(len(vi)):
            ax.text(j, i, f"{sb[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if sb[i, j] > 0.6 else PALETTE["ink"])
    ax.set_xlabel("DAG ước lượng")
    ax.set_ylabel("DAG tham chiếu")
    ax.set_title(f"Khác biệt giữa các phương pháp — {DATASET_VI[MAIN_DATASET]}")
    panel_label(ax, "a")
    ax = axes[1]
    ds_names = list(datasets)
    width = 0.8 / len(ds_names)
    x = np.arange(len(methods))
    hatches = ["", "//", ".."]
    for d, ds in enumerate(ds_names):
        sub = summary[summary["dataset"] == ds].set_index("method").reindex(methods)
        ax.bar(x + (d - (len(ds_names) - 1) / 2) * width, sub["sid_on_dinh_tb"], width,
               yerr=2 * sub["sid_on_dinh_se"].fillna(0), capsize=2,
               color=[METHOD_COLORS.get(m, PALETTE["neutral_dark"]) for m in methods],
               hatch=hatches[d % len(hatches)], edgecolor=PALETTE["ink"], lw=0.8, label=DATASET_VI[ds])
    ax.set_xticks(x, vi, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(r"SID chuẩn hoá (bootstrap vs đầy đủ) $\pm$ 2SE")
    ax.set_title("Độ ổn định của DAG ước lượng (thấp = ổn định)")
    ax.legend(fontsize=8)
    panel_label(ax, "b")
    w.save_figure(fig, "E2c_baselines",
                  r"EASE ($\Gamma^L$) và các phương pháp cơ sở của bài báo trên dữ liệu thật: khác biệt và độ ổn định")
    out["stability_summary"] = summary
    return out


def choose_pairs(result: EaseResult) -> list[tuple[str, str]]:
    """Cặp (gốc, mã thứ 2), (gốc, mã giữa), (gốc, mã cuối) theo thứ tự EASE — tương tự cách bài
    báo ghép biến được giả thuyết là nguyên nhân (EURCHF) với ba cổ phiếu."""
    lab = list(result.labels)
    return [(lab[0], lab[1]), (lab[0], lab[len(lab) // 2]), (lab[0], lab[-1])]


@timed_step()
def stepE2_tail_coeff_path(datasets: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                           n_boot: int = 200, seed: int = config.EASE_SEED,
                           n_jobs: int | None = None) -> pd.DataFrame:
    r"""Hình 6 bài báo: $\hat\Gamma^L_{ij}$ (đen) và $\hat\Gamma^L_{ji}$ (xanh) theo $\nu$ kèm KTC bootstrap 90%."""
    w = _w(writer)
    data = datasets[MAIN_DATASET]
    pairs = choose_pairs(ease(data))
    res = bm.tail_coeff_path(data, pairs, NUS, ("lower",), n_boot=n_boot, seed=seed, n_jobs=n_jobs)
    w.save_table(res, "E2b_gamma_vs_k",
                 r"$\hat\Gamma^L$ theo $\nu$ với KTC bootstrap khối 90% (" + f"{n_boot} lần)")
    fig, axes = create_subplots(1, len(pairs), figsize=(4.8 * len(pairs), 3.8), sharey=True)
    for c, (a, b) in enumerate(pairs):
        ax = axes[c]
        sub = res[(res["tail"] == "lower") & (res["pair"] == f"{a}–{b}")]
        fwd, bwd = sub[sub["direction"] == "forward"], sub[sub["direction"] == "backward"]
        _band(ax, fwd["nu"], fwd["gamma"], fwd["ci_low"], fwd["ci_high"], PALETTE["ink"], rf"{a} $\to$ {b}")
        _band(ax, bwd["nu"], bwd["gamma"], bwd["ci_low"], bwd["ci_high"], PALETTE["blue_main"],
              rf"{b} $\to$ {a}", marker="s")
        ax.axvline(0.4, color=PALETTE["neutral_dark"], ls="--", lw=1)
        ax.set_title(f"{a} – {b}", fontsize=10)
        if c == 0:
            ax.set_ylabel(r"$\hat\Gamma^L$")
            ax.legend(fontsize=8, loc="lower left")
        ax.set_xlabel(NU_LABEL)
    w.save_figure(fig, "E2b_gamma_vs_k",
                  r"$\hat\Gamma^L$ theo $\nu$ cho các cặp (nút gốc EASE, mã khác) với KTC bootstrap 90% (Hình 6 bài báo)")
    return res
