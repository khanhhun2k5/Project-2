r"""(E7) Chế độ thị trường: nhãn trên VNINDEX, so sánh EASE giữa hai chế độ và mô phỏng lực phát hiện.

Phần tính toán nằm ở ``src/causal/regime.py`` và ``src/causal/regime_power.py``; file này chỉ vẽ hình và ghi bảng.
Mọi khoảng ngày sự kiện bên dưới là MẶC ĐỊNH TẠM (cần xác nhận theo lịch HOSE).
"""
from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config
from ..causal.regime import (
    STATES,
    RegimeComparison,
    RegimeLabels,
    event_regimes,
    markov_regimes,
    rv_regimes,
)
from ..causal.regime_power import run_power_preset, summarize_power
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, make_heatmap
from ..reporting import ReportWriter
from .common import _vn_returns, _w

EVENT_WINDOWS: dict[str, list[tuple[str, str]]] = {         # GIÁ TRỊ TẠM, người dùng chốt
    "cang_thang": [("2018-04-09", "2018-07-05"), ("2020-02-20", "2020-04-30"), ("2022-04-04", "2022-11-30")],
    "binh_on": [("2017-01-03", "2017-12-29"), ("2019-01-02", "2019-12-31")],
}
METHOD_VI = {"markov": "Markov-switching (phương sai)", "events": "Sự kiện",
             "rv": r"Biến động thực hiện $RV_{21}$ trễ 1 phiên"}
REGIME_COLORS = {STATES[0]: PALETTE["blue_main"], STATES[1]: PALETTE["red_strong"]}
SERIES_STYLE = {"X": "-", "Z": "--"}
METRIC_LABEL = {"ty_le_tau": r"Tỷ lệ bác bỏ $H_0$ (thứ tự, Kendall $\tau$)",
                "ty_le_delta": r"Tỷ lệ bác bỏ $H_0$ (có cạnh $\Delta\Gamma^L$ ý nghĩa sau BH)",
                "ty_le_canh_doi": r"Tỷ lệ phát hiện cạnh bị đổi"}


# ---------------------------------------------------------------------------
# Hình
# ---------------------------------------------------------------------------

def plot_regime_labels(vn_returns: pd.Series, regimes: Mapping[str, RegimeLabels], *,
                       figsize: tuple[float, float] | None = None) -> plt.Figure:
    """Mỗi phương pháp một hàng: chỉ số VNINDEX tích luỹ (lợi suất log cộng dồn), nền tô theo chế độ; NaN không tô.

    Markov-switching thêm trục phụ xác suất làm trơn của trạng thái căng thẳng.
    """
    n = len(regimes)
    if n == 0:
        raise ValueError("cần ít nhất một phương pháp gán nhãn")
    fig, axes = create_subplots(n, 1, figsize=figsize or (12, 2.4 * n), sharex=True)
    level = vn_returns.cumsum()
    for ax, (name, reg) in zip(axes, regimes.items(), strict=True):
        ax.plot(level.index, level.to_numpy(), color=PALETTE["ink"], lw=0.9)
        labels = reg.labels.reindex(level.index)
        for state in STATES:
            mask = (labels == state).to_numpy()
            ax.fill_between(level.index, 0, 1, where=mask, transform=ax.get_xaxis_transform(),
                            color=REGIME_COLORS[state], alpha=0.28, lw=0,
                            label="Căng thẳng" if state == STATES[1] else "Bình ổn")
        ax.set(ylabel=r"$\sum r_t$", title=METHOD_VI.get(name, name))
        if reg.method == "markov" and reg.score is not None:
            twin = ax.twinx()
            twin.plot(reg.score.index, reg.score.to_numpy(), color=PALETTE["violet"], lw=0.7, alpha=0.8)
            twin.set(ylim=(0, 1), ylabel="Xác suất căng thẳng")
        ax.legend(loc="upper left", ncol=2, fontsize=8)
    axes[-1].set_xlabel("Ngày")
    return fig


def plot_power_curves(summary: pd.DataFrame, *, metric: str = "ty_le_tau", alpha: float = 0.05) -> plt.Figure:
    r"""Lưới cột = kịch bản; đường theo $n$ cho từng (chuỗi $X$ nét liền / $Z$ nét đứt, ``sigma_ratio`` là màu);
    dải $\pm 2$SE.

    Đường ngang $\alpha$ ở kịch bản null (ở đó đường là báo động giả; ở kịch bản khác là lực phát hiện).
    """
    se_col = "se_" + metric[len("ty_le_"):]
    if metric not in summary or se_col not in summary:
        raise ValueError(f"summary thiếu cột {metric!r} hoặc {se_col!r}")
    scenarios = list(dict.fromkeys(summary["scenario"]))
    ratios = sorted(summary["sigma_ratio"].unique())
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.85, len(ratios)))          # một màu cho MỖI tỷ lệ sigma
    fig, axes = create_subplots(1, len(scenarios), figsize=(4.8 * len(scenarios), 4.2), sharey=True)
    for ax, scenario in zip(axes, scenarios, strict=True):
        part = summary[summary["scenario"] == scenario]
        for series, style in SERIES_STYLE.items():
            for color, ratio in zip(colors, ratios, strict=True):
                cur = part[(part["series"] == series) & (part["sigma_ratio"] == ratio)].sort_values("n")
                if cur.empty:
                    continue
                ax.plot(cur["n"], cur[metric], style, color=color, marker="o", ms=3.5,
                        label=rf"${series}$, $\sigma$ x {ratio:g}")
                ax.fill_between(cur["n"], cur[metric] - 2 * cur[se_col], cur[metric] + 2 * cur[se_col],
                                color=color, alpha=0.12, lw=0)
        if scenario.startswith("null"):
            ax.axhline(alpha, color=PALETTE["neutral_dark"], lw=1, ls=":")
        ax.set(title=scenario, xlabel=r"$n$ mỗi chế độ", ylim=(-0.02, 1.02))
    axes[0].set_ylabel(METRIC_LABEL.get(metric, metric))
    axes[0].legend(fontsize=7, ncol=1)
    return fig


def plot_delta_gamma(cmp: RegimeComparison, *, ax: plt.Axes | None = None) -> plt.Figure:
    r"""Heatmap $\Delta\Gamma^L$ (chế độ B trừ A); ô có ý nghĩa sau BH được đánh dấu bằng chấm."""
    d = cmp.delta
    names = list(dict.fromkeys(list(d["nguyen_nhan"]) + list(d["ket_qua"])))
    grid = np.full((len(names), len(names)), np.nan)
    sig = np.zeros_like(grid, dtype=bool)
    pos = {name: i for i, name in enumerate(names)}
    for row in d.itertuples(index=False):
        i, j = pos[row.nguyen_nhan], pos[row.ket_qua]
        grid[i, j], sig[i, j] = row.chenh_lech, bool(row.co_y_nghia)
    if ax is None:
        fig, axes = create_subplots(1, 1, figsize=(6.2, 5.2))
        ax = axes[0]
    fig = ax.figure
    bound = float(np.nanmax(np.abs(grid))) if np.isfinite(grid).any() else 1.0
    bound = bound or 1.0
    make_heatmap(ax, grid, names, vmin=-bound, vmax=bound, cbar_label=r"$\Delta\Gamma^L$", tick_fontsize=8)
    ii, jj = np.nonzero(sig)
    ax.scatter(jj, ii, s=14, color=PALETTE["highlight"], edgecolor=PALETTE["ink"], lw=0.5, zorder=3)
    ax.set(xlabel="Mã đích j", ylabel="Mã điều kiện i")
    return fig


# ---------------------------------------------------------------------------
# Bước E7
# ---------------------------------------------------------------------------

@timed_step()
def stepE7_regimes(processed: dict[str, pd.DataFrame], writer: ReportWriter | None = None, *, threshold: float = 0.8,
                   events: Mapping[str, list[tuple[str, str]]] = EVENT_WINDOWS, rv_q: float = 0.75,
                   seed: int = config.EASE_SEED) -> dict[str, RegimeLabels]:
    """Gán nhãn chế độ trên VNINDEX theo ba cách; bảng ``E7a_che_do`` và hình ``E7b_che_do_vnindex``."""
    w = _w(writer)
    vn = _vn_returns(processed)
    regimes = {"markov": markov_regimes(vn, threshold=threshold, seed=seed),
               "events": event_regimes(vn.index, events),
               "rv": rv_regimes(vn, q=rv_q)}
    sizes = pd.concat([reg.sizes().assign(phuong_phap=name, threshold_mode=str(reg.meta.get("threshold_mode", "")),
                                          prob=str(reg.meta.get("prob", ""))) for name, reg in regimes.items()],
                      ignore_index=True)
    w.save_table(sizes[["phuong_phap", "threshold_mode", "prob", "che_do", "n_phien", "n_doan", "doan_dai_nhat",
                        "doan_trung_vi"]],
                 "E7a_che_do", "Số phiên và số đoạn liên tục theo chế độ và phương pháp gán nhãn")
    w.save_figure(plot_regime_labels(vn, regimes), "E7b_che_do_vnindex", "Nhãn chế độ thị trường trên VNINDEX")
    return regimes


@timed_step()
def stepE7_compare(data: pd.DataFrame, regimes: Mapping[str, RegimeLabels], writer: ReportWriter | None = None,
                   **compare_kw: object) -> dict[str, RegimeComparison]:
    r"""So sánh EASE giữa chế độ bình ổn và căng thẳng theo từng phương pháp.

    Ghi ``E7c_tau``, ``E7d_delta_gamma`` và ``E7e_heatmap_delta_gamma``."""
    from ..causal.regime import compare_regimes
    w = _w(writer)
    results = {name: compare_regimes(data, reg, **compare_kw) for name, reg in regimes.items()}
    tau_rows = [{"phuong_phap": name, "n": c.n, "k": c.k, **c.tau_summary, "n_a": c.meta["n_a"], "n_b": c.meta["n_b"]}
                for name, c in results.items()]
    w.save_table(pd.DataFrame(tau_rows), "E7c_tau",
                 r"Kendall $\tau$ giữa thứ tự EASE của hai chế độ (cùng $n$, cùng $k$) và giá trị p hoán vị theo khối")
    w.save_table(pd.concat([c.delta.assign(phuong_phap=name) for name, c in results.items()], ignore_index=True),
                 "E7d_delta_gamma", r"$\Delta\Gamma^L$ theo cạnh (căng thẳng trừ bình ổn), khoảng bootstrap và BH")
    fig, axes = create_subplots(1, len(results), figsize=(6 * len(results), 5))
    for ax, (name, c) in zip(axes, results.items(), strict=True):
        plot_delta_gamma(c, ax=ax)
        ax.set_title(METHOD_VI.get(name, name))
    w.save_figure(fig, "E7e_heatmap_delta_gamma", r"$\Delta\Gamma^L$ giữa hai chế độ theo phương pháp gán nhãn")
    return results


@timed_step()
def stepE7_power(writer: ReportWriter | None = None, *, preset: str = "full", n_jobs: int | None = None,
                 use_cache: bool | None = None, **overrides: object) -> dict[str, pd.DataFrame]:
    """Monte Carlo lực phát hiện: ``E7f_power``, ``E7g_power_tau``, ``E7h_power_delta``. ``preset`` xem ``PRESETS``."""
    w = _w(writer)
    raw = run_power_preset(preset, n_jobs=n_jobs, use_cache=use_cache, **overrides)
    summary = summarize_power(raw)
    w.save_table(summary, "E7f_power",
                 r"Tỷ lệ bác bỏ theo kịch bản, tỷ số $\sigma$, $n$ và chuỗi ($X$ hoặc $Z$ oracle)")
    w.save_figure(plot_power_curves(summary, metric="ty_le_tau"), "E7g_power_tau", "Lực phát hiện của kiểm định thứ tự")
    w.save_figure(plot_power_curves(summary, metric="ty_le_delta"), "E7h_power_delta",
                  r"Lực phát hiện của kiểm định $\Delta\Gamma^L$ theo cạnh (BH)")
    return {"raw": raw, "summary": summary}
