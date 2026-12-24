"""Hình của notebook 11. Tiêu đề là danh từ, không có tiêu đề phụ, không khẳng định kết luận.

Tên biến đặt trong ô; màu giữ quy ước của ``figures``: xanh = chiều VN-Index → mã hoặc phương pháp đề xuất,
đỏ = biên độ, xám = bối cảnh.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, MaxNLocator, MultipleLocator

from .figures import (ALERT, BLUE, GRAY, LIGHT, LINE, MUTED, NAVY, SEQUENTIAL, SKY, _compact_percent, _decimal, _direct_labels, _headline,
                      _log_sizes, _number, _percent)

METHOD_COLORS = (BLUE, SKY, MUTED, ALERT, NAVY)
METHOD_MARKERS = "osD^v"


def _label(ax, name: str, x: float = 0.03, ha: str = "left") -> None:
    ax.text(x, 0.97, name, transform=ax.transAxes, va="top", ha=ha, color=NAVY, weight="bold")


def _shared_legend(fig, ax, columns: int) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=columns, borderaxespad=0.1)  # cùng dòng với tiêu đề, vốn căn trái


# ---------------------------------------------------------------- Histogram của cơ chế biên độ

def return_histograms(y: np.ndarray, limits: np.ndarray, names, title: str) -> plt.Figure:
    """Cột đỏ: các phiên đóng cửa đúng ở biên."""
    fig, axes = plt.subplots(1, len(names), figsize=(16, 4.4), sharex=True, sharey=True, layout="constrained")
    edges = np.arange(-7.75, 7.76, 0.5)
    for ax, column, limit, name in zip(axes, y.T, limits, names):
        wall = np.abs(column) >= limit * (1 - 1e-9)
        weight = np.full(len(column), 1 / len(column))
        ax.hist(100 * column[~wall], edges, weights=weight[~wall], color=GRAY if np.isfinite(limit) else BLUE)
        if wall.any():
            ax.hist(100 * column[wall], edges, weights=weight[wall], color=ALERT)
            ax.text(0.97, 0.97, f"chạm biên\n{_number(100 * wall.mean(), 1)}%", transform=ax.transAxes, va="top", ha="right", color=ALERT, weight="bold", fontsize=12)
        _label(ax, name)
        ax.xaxis.set_major_locator(FixedLocator([-7, 0, 7]))
        ax.xaxis.set_major_formatter(_decimal(0))
    axes[0].set_yscale("log")
    axes[0].set_ylim(top=1.2)
    axes[0].yaxis.set_major_formatter(_compact_percent())
    axes[0].set_ylabel("Tỷ lệ phiên (thang log)")
    fig.supxlabel("Lợi suất ngày (%)", color=MUTED, fontsize=14)
    _headline(fig, title)
    return fig


def compared_histograms(panels: dict[str, tuple[np.ndarray, np.ndarray]], labels: tuple[str, str], colors: tuple[str, str], edges: np.ndarray,
                        xlabel: str, title: str, *, log: bool = False, percent_axis: bool = False, name_right: bool = False, marks: float | None = None) -> plt.Figure:
    """Mỗi ô: nhóm thứ nhất tô kín, nhóm thứ hai vẽ viền, cùng chia theo cỡ nhóm. Giá trị ngoài khoảng dồn vào cột cuối.

    ``marks`` vẽ hai vạch đỏ đứng ở ±giá trị (biên độ).
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.8), sharex=True, sharey=True, layout="constrained")
    for ax, (name, pair) in zip(axes, panels.items()):
        for values, label, color, style in zip(pair, labels, colors, ("stepfilled", "step")):
            inside = np.clip(values, edges[0] + 1e-9, edges[-1] - 1e-9)
            look = {"color": color} if style == "stepfilled" else {"edgecolor": color, "lw": 2.4}
            ax.hist(inside, edges, weights=np.full(len(inside), 1 / len(inside)), histtype=style, label=label, **look)
        if marks is not None:
            for side in (-1, 1):
                ax.axvline(side * marks, color=ALERT, lw=1.6, ls=(0, (4, 3)), label="biên độ" if side == 1 else None)
        _label(ax, name, *((0.97, "right") if name_right else ()))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(_percent() if percent_axis else _decimal(0))
    if log:
        axes[0].set_yscale("log")
    axes[0].margins(y=0.18)
    axes[0].yaxis.set_major_formatter(_compact_percent() if log else _percent())
    axes[0].set_ylabel("Tỷ lệ phiên trong nhóm")
    fig.supxlabel(xlabel, color=MUTED, fontsize=14)
    _shared_legend(fig, axes[0], 3)
    _headline(fig, title)
    return fig


def band_deviation(table: pd.DataFrame, title: str) -> plt.Figure:
    """Hai ô dùng chung trục biên độ: độ lệch của hai hệ số; tỷ lệ phiên chạm biên và phiên giữ lại."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True, layout="constrained")
    panels = ((("lệch Λ", "Λ", BLUE, "o"), ("lệch Ψ", "Ψ", MUTED, "D")),
              (("chạm biên", "phiên chạm biên", ALERT, "^"), ("phiên giữ lại", "phiên Λ dùng được", BLUE, "o")))
    for ax, lines in zip(axes, panels):
        for column, label, color, marker in lines:
            ax.plot(100 * table.index, table[column], color=color, marker=marker, label=label, clip_on=False, **LINE)
        ax.set_xlabel("Biên độ đặt thêm (%)")
        ax.xaxis.set_major_formatter(_decimal(0))
        ax.legend()
        ax.margins(y=0.08)
    axes[0].invert_xaxis()
    axes[0].set_ylabel("Độ lệch lớn nhất do bị chặn")
    axes[0].yaxis.set_major_formatter(_decimal(2))
    axes[1].set_ylabel("Tỷ lệ phiên")
    axes[1].yaxis.set_major_formatter(_percent())
    _headline(fig, title)
    return fig


def index_pull(table: pd.DataFrame, threshold: float, title: str) -> plt.Figure:
    """Trục ngang: mức kéo chỉ số lớn nhất của một phiên kịch biên. Đỏ: mã có Λ(mã → chỉ số) lớn hơn chiều ngược lại."""
    fig, ax = plt.subplots(figsize=(10.5, 6), layout="constrained")
    reverse = table["chênh lệch"] < 0
    ax.axhline(0, color=MUTED, lw=1)
    ax.axvline(100 * threshold, color=LIGHT, lw=3, zorder=0)
    ax.annotate("ngưỡng phản ứng\ncủa VN-Index", (100 * threshold, table["chênh lệch"].max()), xytext=(-8, 0), textcoords="offset points",
                ha="right", va="top", color=MUTED, fontsize=12)
    ax.scatter(100 * table["đẩy tối đa"], table["chênh lệch"], s=75, color=np.where(reverse, ALERT, BLUE), edgecolors="white", zorder=3)
    for name in table.index[reverse | (table["đẩy tối đa"] > 0.4 * threshold)]:
        lower = table["chênh lệch"].idxmin() == name or name == "CTG"  # tránh chồng lên điểm bên cạnh
        ax.annotate(name, (100 * table.loc[name, "đẩy tối đa"], table.loc[name, "chênh lệch"]), xytext=(7, -14 if lower else 6), textcoords="offset points",
                    color=ALERT if reverse[name] else BLUE, fontsize=12, weight="bold")
    ax.xaxis.set_major_formatter(_decimal(1))
    ax.yaxis.set_major_formatter(_decimal(2))
    ax.set(xlabel="Mức kéo VN-Index khi mã kịch biên: sức kéo × 7% (điểm %)", ylabel="Λ(VN-Index → mã) − Λ(mã → VN-Index)")
    _headline(fig, title)
    return fig


# ---------------------------------------------------------------- Kiểm chứng giả định

def slopes_by_group(table: pd.DataFrame, title: str) -> plt.Figure:
    """``table``: chỉ mục (mã, nhóm phiên), cột b, cận dưới, cận trên."""
    names = list(dict.fromkeys(table.index.get_level_values(0)))
    groups = {"ngày thường": GRAY, "sốc tăng": SKY, "sốc giảm": BLUE}
    fig, ax = plt.subplots(figsize=(10.5, 5), layout="constrained")
    for shift, (group, color) in zip((-0.2, 0, 0.2), groups.items()):
        part, x = table.xs(group, level=1).loc[names], np.arange(len(names)) + shift
        ax.vlines(x, part["cận dưới"], part["cận trên"], color=color, lw=2.6)
        ax.scatter(x, part["b"], color=color, s=80, edgecolors="white", zorder=3, label=group)
    ax.set_xticks(range(len(names)), names)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(min(0, 1.05 * table["cận dưới"].min()), 1.05 * table["cận trên"].max())
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(_decimal(1))
    ax.set_ylabel("Độ nhạy với VN-Index (vạch: KTC 95%)")
    ax.legend(loc="lower left", ncols=3)
    _headline(fig, title)
    return fig


def tail_shapes(table: pd.DataFrame, market: str, title: str) -> plt.Figure:
    names = list(dict.fromkeys(table.index.get_level_values(0)))
    fig, ax = plt.subplots(figsize=(10.5, 5), layout="constrained")
    for shift, side, marker in ((-0.13, "dưới", "s"), (0.13, "trên", "o")):
        part, x = table.xs(side, level=1).loc[names], np.arange(len(names)) + shift
        colors = [BLUE if name == market else MUTED for name in names]
        ax.vlines(x, part["ξ"] - 1.96 * part["sai số chuẩn"], part["ξ"] + 1.96 * part["sai số chuẩn"], color=colors, lw=2.6)
        ax.scatter(x, part["ξ"], color=colors, marker=marker, s=80, edgecolors="white", zorder=3)
        ax.scatter([], [], color=MUTED, marker=marker, s=80, label=f"đuôi {side}")
    ax.axhline(0, color=LIGHT, lw=2, zorder=0)
    ax.set_xticks(range(len(names)), names)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(_decimal(1))
    ax.set_ylabel("Tham số đuôi ξ = 1/α (vạch: KTC 95%)")
    ax.legend()
    _headline(fig, title)
    return fig


def yearly_shock_rate(local: pd.DataFrame, fixed: pd.DataFrame, target: float, title: str) -> plt.Figure:
    """Trung bình năm biến; vùng tô: từ nhỏ nhất đến lớn nhất trong năm biến."""
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    ax.axhline(target, color=LIGHT, lw=2.5, zorder=0)
    for table, label, color, marker in ((fixed, "một ngưỡng cho toàn mẫu", MUTED, "D"), (local, "ngưỡng cục bộ", BLUE, "o")):
        ax.fill_between(table.index, table.min(axis=1), table.max(axis=1), color=color, alpha=0.15, lw=0)
        ax.plot(table.index, table.mean(axis=1), color=color, marker=marker, label=label, **LINE)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_formatter(_percent())
    ax.set_ylim(0, None)
    ax.set_ylabel("Tỷ lệ phiên là cú sốc")
    ax.legend(loc="upper left")
    _headline(fig, title)
    return fig


# ---------------------------------------------------------------- Kết quả

def share_heatmap(table: pd.DataFrame, xlabel: str, title: str, *, top: float = 1.0, node: str | None = None) -> plt.Figure:
    """Ma trận tỷ lệ; màu đậm nhất ứng với ``top``. ``node`` đóng khung một cột."""
    values = table.to_numpy(dtype=float)
    longest = max(len(str(name)) for name in table.index)
    fig, ax = plt.subplots(figsize=(2.6 + 0.11 * longest + 1.75 * values.shape[1], 1.8 + 0.55 * len(table)), layout="constrained")
    shade = values / top
    ax.imshow(np.ma.masked_invalid(shade), cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for (row, column), value in np.ndenumerate(values):
        dark = shade[row, column] > 0.5
        text = "–" if np.isnan(value) else f"{_number(100 * value, 0)}%"
        ax.text(column, row, text, ha="center", va="center", fontsize=13, color="white" if dark else MUTED, weight="bold" if dark else "normal")
    if node is not None:
        ax.add_patch(plt.Rectangle((table.columns.get_loc(node) - 0.5, -0.5), 1, len(table), fill=False, ec=NAVY, lw=2.4, clip_on=False))
    ax.set_xticks(range(values.shape[1]), table.columns)
    ax.set_yticks(range(len(table)), table.index)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel(xlabel)
    _headline(fig, title)
    return fig


def two_way(table: pd.DataFrame, floor: float, title: str) -> plt.Figure:
    """``table``: chỉ mục (mã, chiều), cột Λ, dưới, trên. Đường xám: giá trị khi hai biến không liên quan."""
    names = list(dict.fromkeys(table.index.get_level_values(0)))
    fig, ax = plt.subplots(figsize=(10.5, 5), layout="constrained")
    ax.axhline(floor, color=LIGHT, lw=3, zorder=0)
    ax.annotate("không liên quan", (1, floor), xycoords=("axes fraction", "data"), xytext=(0, 5), textcoords="offset points", ha="right", color=MUTED, fontsize=12)
    for shift, direction, color, marker in ((-0.12, "VN-Index → mã", BLUE, "o"), (0.12, "mã → VN-Index", MUTED, "s")):
        part, x = table.xs(direction, level=1).loc[names], np.arange(len(names)) + shift
        ax.vlines(x, part["dưới"], part["trên"], color=color, lw=2.6)
        ax.scatter(x, part["Λ"], color=color, marker=marker, s=80, edgecolors="white", zorder=3, label=direction)
    ax.set_xticks(range(len(names)), names)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(_decimal(2))
    ax.set_ylabel("Λ (vạch: khoảng bootstrap 90%)")
    ax.legend(loc="upper right")
    _headline(fig, title)
    return fig


def method_curves(table: pd.DataFrame, xlabel: str, ylabel: str, title: str, *, sizes: bool = False) -> plt.Figure:
    """Mỗi cột một phương pháp, chỉ mục là trục ngang."""
    if table.shape[1] > len(METHOD_COLORS):
        raise ValueError(f"Chỉ vẽ được tối đa {len(METHOD_COLORS)} phương pháp")
    fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
    ends = {}
    for (method, line), color, marker in zip(table.items(), METHOD_COLORS, METHOD_MARKERS):
        ax.plot(line.index, line, color=color, marker=marker, **LINE)
        ends[method] = (line.iloc[-1], color)
    span = np.nanmax(table.to_numpy())
    _direct_labels(ax, table.index[-1], ends, 0.062 * span)
    if sizes:
        _log_sizes(ax, table.index)
    else:
        ax.xaxis.set_major_formatter(_percent())
    ax.set_ylim(0, 1.05 * span)
    ax.yaxis.set_major_formatter(_percent())
    ax.set(xlabel=xlabel, ylabel=ylabel)
    _headline(fig, title)
    return fig
