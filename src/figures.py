"""Hình cho các notebook: mỗi hàm nhận dữ liệu đã tính và trả về ``Figure``.

Quy ước, theo "Guide to becoming a Data Storyteller":

* tr. 12–14: xám cho bối cảnh, xanh cho thông tin chính, đỏ chỉ để cảnh báo; không ghép đỏ với xanh lá;
* tr. 17–20: tiêu đề nói kết luận, một thông điệp mỗi hình, bỏ mực không mang dữ liệu;
* tr. 28–29, 32, 44: cột bắt đầu từ 0, histogram không khe hở, đường nét liền có điểm đánh dấu, nhãn đặt cạnh đường.

Trong mọi hình, xanh = chiều nguyên nhân → kết quả hoặc phương pháp đề xuất; đỏ = biên độ hoặc kết quả sai.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator, NullFormatter

BLUE, SKY, NAVY = "#0065A4", "#5EAEEB", "#003A5C"
ALERT, PALE_ALERT = "#D7263D", "#FBE4E6"
LIGHT, GRAY, MUTED = "#D5D9DD", "#A3B0BA", "#53616E"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#FFFFFF", "#BADCF2", "#6BA3D0", "#0065A4", "#003A5C"])
DIVERGING = LinearSegmentedColormap.from_list("red_blue", [ALERT, "#F4B9BF", "#F7F7F7", "#B5D6EC", BLUE])
REPORT_DIR = Path(__file__).resolve().parents[1] / "report"
OUTPUT_DIRS = {"png": REPORT_DIR / "figures", "pdf": REPORT_DIR / "pdf"}  # mỗi định dạng một thư mục
LINE = {"lw": 2.6, "ms": 7, "markeredgecolor": "white", "markeredgewidth": 1}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 14, "mathtext.fontset": "dejavusans",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.5,
        "axes.edgecolor": GRAY, "axes.labelcolor": MUTED, "axes.titlesize": 14, "axes.titlecolor": MUTED,
        "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 10,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": 13,
        "legend.labelcolor": MUTED, "figure.facecolor": "white", "figure.dpi": 100, "savefig.dpi": 300,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def save(fig: plt.Figure, name: str) -> plt.Figure:
    """Lưu PNG 300 dpi vào ``report/figures`` và PDF vào ``report/pdf`` rồi trả lại hình để notebook hiển thị."""
    for suffix, folder in OUTPUT_DIRS.items():
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{name}.{suffix}", bbox_inches="tight")
    return fig


def _headline(fig: plt.Figure, title: str) -> None:
    """Thông điệp chính của hình; ngắt dòng theo bề rộng, các dòng dài gần bằng nhau."""
    width = int(fig.get_figwidth() * 72 / (18 * 0.54))
    lines = len(textwrap.wrap(title, width))
    while lines > 1 and len(textwrap.wrap(title, width - 1)) == lines:
        width -= 1
    fig.suptitle(textwrap.fill(title, width), x=0.01, ha="left", weight="bold", fontsize=18, color=NAVY)


def _number(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def _decimal(digits: int):
    return FuncFormatter(lambda value, _: _number(value, digits))


def _percent(digits: int = 0):
    return FuncFormatter(lambda value, _: _number(100 * value, digits) + "%")


def _compact_percent():
    """0,1%; 1%; 10%: bỏ số 0 thừa trên thang log."""
    return FuncFormatter(lambda value, _: f"{100 * value:g}".replace(".", ",") + "%")


def _thousands():
    return FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", "."))


def _log_sizes(ax, sizes) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(list(sizes)))
    ax.xaxis.set_major_formatter(_thousands())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)


def _direct_labels(ax, x, ends: dict[str, tuple[float, str]], gap: float) -> None:
    """Đặt nhãn cạnh cuối đường, giãn theo trục y để không chồng nhau."""
    last = -np.inf
    for label, (y, color) in sorted(ends.items(), key=lambda item: item[1][0]):
        last = max(y, last + gap)
        ax.annotate(label, (x, last), xytext=(10, 0), textcoords="offset points", color=color, va="center",
                    fontsize=13, weight="bold", annotation_clip=False)


# ---------------------------------------------------------------- 01. Dữ liệu và biên độ

def limit_walls(returns: np.ndarray, ceiling_share: float, floor_share: float, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    edges = np.arange(-7.625, 7.626, 0.25)
    share = np.histogram(100 * returns, edges)[0] / returns.size
    centre = (edges[1:] + edges[:-1]) / 2
    wall = np.abs(np.abs(centre) - 6.875) < 0.13
    ax.bar(centre, share, 0.25, color=np.where(wall, ALERT, LIGHT), edgecolor="white", lw=0.4)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(_compact_percent())
    for side, label, total in ((1, "Trần", ceiling_share), (-1, "Sàn", floor_share)):
        height = share[np.argmin(np.abs(centre - 7 * side))]
        ax.annotate(f"{label}: {_number(100 * total, 1)}% số quan sát", (7 * side, height),
                    xytext=(0, 14), textcoords="offset points", ha="right" if side > 0 else "left",
                    color=ALERT, weight="bold")
    ax.set(xlabel="Lợi suất ngày (%), mỗi cột rộng 0,25 điểm %", ylabel="Tỷ lệ quan sát (thang log)")
    _headline(fig, title)
    return fig


def hit_rates(ceiling: pd.Series, floor: pd.Series, title: str, highlight: int = 5) -> plt.Figure:
    total = (ceiling + floor).sort_values()
    fig, ax = plt.subplots(figsize=(9.5, 9), layout="constrained")
    colors = [BLUE] * highlight + [LIGHT] * (len(total) - 2 * highlight) + [ALERT] * highlight
    ax.barh(total.index, total, 0.67, color=colors)
    for row in (*range(highlight), *range(len(total) - highlight, len(total))):
        ax.annotate(f"{_number(100 * total.iloc[row], 1)}%", (total.iloc[row], row), xytext=(6, 0),
                    textcoords="offset points", va="center", color=colors[row], weight="bold")
    ax.xaxis.set_major_formatter(_percent())
    ax.tick_params(axis="y", labelsize=12, length=0)
    ax.margins(y=0.01, x=0.1)
    ax.set_title("Đỏ: năm mã chạm biên nhiều nhất. Xanh: năm mã ít nhất.")
    ax.set(xlabel="Tỷ lệ phiên đóng cửa ở giá trần hoặc sàn")
    _headline(fig, title)
    return fig


def hits_over_time(ceiling: pd.Series, floor: pd.Series, title: str, peaks: int = 4) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.bar(ceiling.index, ceiling, 27, color=GRAY)
    ax.bar(floor.index, -floor, 27, color=ALERT)
    ax.axhline(0, color=MUTED, lw=1)
    labelled: list[pd.Timestamp] = []
    for month in floor.sort_values(ascending=False).index:
        if len(labelled) == peaks:
            break
        if any(abs((month - other).days) < 200 for other in labelled):
            continue  # cùng một đợt khủng hoảng, nhãn sẽ chồng nhau
        labelled.append(month)
        ax.annotate(f"{month:%m/%Y}", (month, -floor[month]), xytext=(0, -5), textcoords="offset points",
                    ha="center", va="top", color=ALERT, fontsize=12, weight="bold")
    ax.text(0.01, 0.97, "Trần (hướng lên)", transform=ax.transAxes, va="top", color=MUTED, weight="bold")
    ax.text(0.01, 0.03, "Sàn (hướng xuống)", transform=ax.transAxes, color=ALERT, weight="bold")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(100 * v):.0f}%"))
    ax.margins(y=0.14)
    ax.set(ylabel="Tỷ lệ chạm biên trong tháng")
    _headline(fig, title)
    return fig


def persistence(table: pd.DataFrame, title: str) -> plt.Figure:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5), layout="constrained")
    rows = np.arange(len(table))
    normal, after = table["P(cùng phía) nói chung"], table["P(lặp lại cùng phía)"]
    for offset, values, color, label in ((-0.18, normal, LIGHT, "một phiên bất kỳ"), (0.18, after, BLUE, "ngay sau phiên chạm biên")):
        left.bar(rows + offset, values, 0.34, color=color, label=label)
        for x, value in zip(rows + offset, values):
            left.text(x, value + 0.003, f"{_number(100 * value, 1)}%", ha="center", color=MUTED, weight="bold")
    left.set_yticks([])
    left.spines["left"].set_visible(False)
    left.set_ylim(0, after.max() * 1.45)
    left.legend(loc="upper left")
    left.set_title("Xác suất chạm biên cùng phía")
    mean = table["Lợi suất TB phiên kế tiếp (%)"]
    right.bar(rows, mean, 0.4, color=BLUE)
    for x, value in zip(rows, mean):
        right.annotate(f"{_number(value, 2)}%", (x, value), xytext=(0, 5 if value > 0 else -5),
                       textcoords="offset points", ha="center", va="bottom" if value > 0 else "top",
                       weight="bold", color=MUTED)
    right.axhline(0, color=MUTED, lw=1)
    right.set_yticks([])
    right.spines[["left", "bottom"]].set_visible(False)
    right.margins(y=0.18, x=0.2)
    right.set_title("Lợi suất trung bình của phiên kế tiếp")
    for ax in (left, right):
        ax.set_xticks(rows, table.index)
        ax.tick_params(axis="x", length=0)
    _headline(fig, title)
    return fig


# ---------------------------------------------------------------- 02–04. Hệ số gốc khi có biên độ

def estimator_by_k(ks, n, curves: dict[str, np.ndarray], hit_share: float, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 5.2), layout="constrained")
    share = np.asarray(ks) / n
    ax.axvspan(share[0], hit_share, color=PALE_ALERT, lw=0)
    ax.text(share[0] * 1.08, 0.5, "ngưỡng rơi vào\nkhối điểm ±7%", va="center", color=ALERT, weight="bold")
    ax.axvline(n**0.4 / n, color=MUTED, lw=1.2)
    ax.annotate(r"$k=n^{0,4}$ của bài báo", (n**0.4 / n, 0.12), xytext=(6, 0), textcoords="offset points", color=MUTED)
    for (name, values), color, marker, width in zip(curves.items(), (GRAY, ALERT, BLUE), "osD", (6, 2.6, 2.6)):
        ax.plot(share, values, color=color, label=name, marker=marker, markevery=4, **LINE | {"lw": width})
    ax.legend(loc="center right")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(_compact_percent())
    ax.yaxis.set_major_formatter(_decimal(1))
    ax.set(xlabel="Tỷ lệ quan sát cực trị k/n (thang log)", ylabel=r"$\hat\Psi_{12}$ (giá trị thật: 1)",
           xlim=(share[0], share[-1]), ylim=(-0.03, 1.1))
    _headline(fig, title)
    return fig


def signal_by_limit(limits, forward, backward, truth_backward, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    for target in (1, truth_backward):
        ax.axhline(target, color=LIGHT, lw=2)
        ax.text(np.mean(limits), target + 0.002, "giá trị thật khi không có biên độ", color=MUTED, fontsize=12)
    for values, color, marker in ((forward, BLUE, "o"), (backward, GRAY, "s")):
        ax.plot(limits, values, color=color, marker=marker, markevery=8, **LINE)
    _direct_labels(ax, limits[-1], {"nguyên nhân → kết quả": (forward[-1], BLUE),
                                    "kết quả → nguyên nhân": (backward[-1], MUTED)}, 0.01)
    ax.yaxis.set_major_formatter(_decimal(2))
    ax.set(xlabel="Biên độ c (bội số của thang nhiễu nguyên nhân)", ylabel="Hệ số Ψ sau khi chặn",
           xlim=(limits[0], limits[-1]), ylim=(None, 1.01))
    _headline(fig, title)
    return fig


def tail_indices(table: pd.DataFrame, pooled: float, title: str) -> plt.Figure:
    table = table.sort_values("đã hiệu chỉnh")
    fig, ax = plt.subplots(figsize=(10, 9.5), layout="constrained")
    rows = np.arange(len(table))
    ax.hlines(rows, table["đã hiệu chỉnh"], table["Hill thường"], color=LIGHT, lw=1.5)
    ax.hlines(rows, table["cận dưới"], table["cận trên"], color=SKY, lw=4)
    ax.scatter(table["đã hiệu chỉnh"], rows, color=BLUE, zorder=3, s=50, label="đã hiệu chỉnh kiểm duyệt (vạch: KTC 95%)")
    ax.scatter(table["Hill thường"], rows, color=ALERT, marker="s", zorder=3, s=40, label="Hill thường, bỏ qua biên độ")
    ax.axvline(pooled, color=MUTED, lw=1.2, zorder=0)
    ax.annotate("trung bình", (pooled, len(rows) - 0.4), ha="center", color=MUTED, fontsize=12, annotation_clip=False)
    ax.set_yticks(rows, table.index, fontsize=12)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(_decimal(1))
    ax.margins(y=0.02)
    ax.legend(loc="upper right")
    ax.set(xlabel="Chỉ số đuôi α (nhỏ hơn = đuôi nặng hơn)")
    _headline(fig, title)
    return fig


def convergence(runs: pd.DataFrame, schemes: dict[str, str], truth: tuple[float, float], title: str) -> plt.Figure:
    fig, axes = plt.subplots(1, len(schemes), figsize=(13, 5.2), sharey=True, layout="constrained")
    for ax, (scheme, label) in zip(axes, schemes.items()):
        group = runs[runs["cơ chế"] == scheme].groupby("n")
        _two_directions(ax, group, truth)
        _log_sizes(ax, (500, 3473, 40_000))
        ax.set_title(label)
        ax.set_xlabel("Số phiên n")
    axes[0].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[0].yaxis.set_major_formatter(_decimal(2))
    axes[0].set_ylabel(r"$\hat\Psi$ (trung vị, dải 10–90%)")
    axes[0].legend(loc="lower right")
    _headline(fig, title)
    return fig


def _two_directions(ax, group, truth: tuple[float, float]) -> None:
    for column, color, marker, target, label in (
        ("xuôi", BLUE, "o", truth[0], "nguyên nhân → kết quả"), ("ngược", MUTED, "s", truth[1], "kết quả → nguyên nhân"),
    ):
        low, mid, high = (group[column].quantile(q) for q in (0.1, 0.5, 0.9))
        ax.axhline(target, color=color, lw=1)
        ax.fill_between(mid.index, low, high, color=color, alpha=0.16, lw=0)
        ax.plot(mid.index, mid, color=color, marker=marker, label=label, **LINE)


def single_shock(latent: np.ndarray, observed: np.ndarray, limit: float, title: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, layout="constrained")
    days = np.arange(len(latent))
    for ax, column, name in zip(axes, (0, 1), ("X₁, nguyên nhân", "X₂, kết quả")):
        ax.bar(days, latent[:, column], 0.8, color=LIGHT, label="cú sốc tiềm ẩn")
        full = observed[:, column] >= limit - 1e-9
        ax.bar(days, observed[:, column], 0.45, color=np.where(full, ALERT, BLUE))
        ax.axhline(limit, color=ALERT, lw=1.2)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_title(name)
        ax.set_xlabel("Phiên")
    axes[1].text(len(latent) - 0.5, limit * 1.06, "giá trần", color=ALERT, ha="right", weight="bold")
    axes[0].bar(0, 0, color=ALERT, label="quan sát được: kịch trần")
    axes[0].bar(0, 0, color=BLUE, label="quan sát được: dưới trần")
    axes[0].legend(loc="upper right")
    axes[0].yaxis.set_major_formatter(_decimal(0))
    axes[0].yaxis.set_major_locator(MultipleLocator(5))
    axes[0].set_ylabel("Lợi suất (đơn vị thang nhiễu)")
    _headline(fig, title)
    return fig


def recovery(table: pd.DataFrame, highlight: dict[str, tuple[str, str]], title: str, marker_n: int,
             ylabel: str = "Tỷ lệ tìm đúng thứ tự", chance: float | None = 0.5) -> plt.Figure:
    """``table``: hàng là phương pháp, cột là n. ``highlight`` = {hàng: (nhãn, màu)}."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4), layout="constrained")
    if chance is not None:
        ax.axhline(chance, color=LIGHT, lw=2)
        ax.text(table.columns[0], chance + 0.015, "tung đồng xu", color=MUTED, fontsize=12)
    ax.axvline(marker_n, color=LIGHT, lw=2, zorder=0)
    ax.text(marker_n, 1.07, "cỡ mẫu HOSE", ha="center", color=MUTED, fontsize=12)
    ends = {}
    for (scheme, (label, color)), marker in zip(highlight.items(), "osD^v"):
        ax.plot(table.columns, table.loc[scheme], color=color, marker=marker, **LINE)
        ends[label] = (table.loc[scheme].iloc[-1], MUTED if color in (LIGHT, GRAY) else color)
    _direct_labels(ax, table.columns[-1], ends, 0.075)
    _log_sizes(ax, table.columns)
    ax.yaxis.set_major_formatter(_percent())
    ax.set(xlabel="Số phiên n (thang log)", ylabel=ylabel, ylim=(-0.04, 1.12))
    _headline(fig, title)
    return fig


def reversal_map(betas, sigmas, gap, boundary, point, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    bound = np.abs(gap).max()
    mesh = ax.pcolormesh(betas, sigmas, gap, cmap=DIVERGING, norm=TwoSlopeNorm(0, -bound, bound), shading="nearest")
    ax.contour(betas, sigmas, gap, levels=[0], colors=[NAVY], linewidths=2.6)
    ax.plot(betas, boundary, color=MUTED, marker="o", **LINE)
    ax.scatter(*point, s=130, color="white", edgecolors=ALERT, linewidths=3, zorder=4)
    ax.annotate("phản ví dụ", point, xytext=(12, -5), textcoords="offset points", color=ALERT, weight="bold")
    ax.plot([], [], color=NAVY, lw=2.6, label="ranh giới đảo chiều, c = 4 (mô phỏng)")
    ax.plot([], [], color=MUTED, marker="o", lw=2.6, label="ranh giới σ*(β) của Định lý 5, c → ∞")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, fontsize=12, borderaxespad=0.2)
    ax.xaxis.set_major_formatter(_decimal(1))
    ax.yaxis.set_major_formatter(_decimal(1))
    bar = fig.colorbar(mesh, format=_decimal(2))
    bar.set_label("Ψ xuôi − Ψ ngược (đỏ: EASE đảo thứ tự)", color=MUTED)
    bar.outline.set_visible(False)
    ax.set(xlabel="Độ nhạy β của kết quả với nguyên nhân", ylabel="Độ lớn nhiễu riêng σ", ylim=(sigmas[0], sigmas[-1]))
    _headline(fig, title)
    return fig


def order_uncertainty(positions: pd.DataFrame, title: str, settled: float = 8) -> plt.Figure:
    """``positions`` có các cột: ước lượng, cận dưới, cận trên (vị trí 1 = nguồn).

    Mã có dải hẹp hơn ``settled`` vị trí được tô xanh, phần còn lại để xám."""
    table = positions.sort_values("ước lượng", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 9.5), layout="constrained")
    rows = np.arange(len(table))
    narrow = (table["cận trên"] - table["cận dưới"]).to_numpy() <= settled
    ax.hlines(rows, table["cận dưới"], table["cận trên"], color=np.where(narrow, SKY, LIGHT), lw=7)
    ax.scatter(table["ước lượng"], rows, color=np.where(narrow, BLUE, MUTED), s=50, zorder=3)
    ax.set_yticks(rows, table.index, fontsize=12)
    ax.tick_params(axis="y", length=0)
    ax.margins(y=0.02)
    ax.set_title(f"Xanh: dải bootstrap 90% rộng không quá {settled:g} bậc ({narrow.sum()}/{len(table)} mã)")
    ax.set(xlabel="Vị trí trong thứ tự (1 = được coi là nguồn)")
    _headline(fig, title)
    return fig


def order_vs_loading(loading: pd.Series, real: pd.Series, placebo: pd.Series, title: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharex=True, sharey=True, layout="constrained")
    panels = ((real, "Dữ liệu HOSE", BLUE), (placebo, "Thị trường giả, không có cạnh nhân quả", GRAY))
    for ax, (position, label, color) in zip(axes, panels):
        ax.scatter(loading, position, color=color, s=60, edgecolors="white")
        ax.set_title(f"{label}\nTương quan hạng {_number(loading.corr(position, method='spearman'), 2)}")
        ax.set_xlabel("Tương quan với phần còn lại của thị trường")
        ax.xaxis.set_major_formatter(_decimal(1))
    for symbol in ("VIC", "DHG", "EIB", "FPT", "SSI", "HCM", "MBB"):
        axes[0].annotate(symbol, (loading[symbol], real[symbol]), xytext=(7, -4), textcoords="offset points", color=MUTED, fontsize=12)
    axes[0].set_ylabel("Vị trí trong thứ tự (1 = nguồn)")
    _headline(fig, title)
    return fig


# ---------------------------------------------------------------- 05. EDA về các lần vượt ngưỡng

def exceedance_curves(grid: np.ndarray, share: pd.DataFrame, limit: float, tail: float, names: tuple[str, str], title: str) -> plt.Figure:
    """``share``: tỷ lệ phiên có |lợi suất| ≥ ngưỡng, hàng là ``grid``, cột là mã."""
    fig, ax = plt.subplots(figsize=(11, 5.8), layout="constrained")
    ax.plot(100 * grid, share, color=LIGHT, lw=1.2)
    for name, color, marker in zip(names, (ALERT, BLUE), "so"):
        ax.plot(100 * grid, share[name], color=color, marker=marker, markevery=6, **LINE)
        ax.annotate(name, (100 * grid[-1], share[name].iloc[-1]), xytext=(9, 0), textcoords="offset points",
                    va="center", color=color, weight="bold", annotation_clip=False)
    ax.axhline(tail, color=MUTED, lw=1.2)
    ax.text(1.02, tail * 0.93, f"{_number(100 * tail, 0)}% số phiên: mức dùng để gọi là cú sốc", va="top", color=MUTED)
    ax.axvspan(100 * limit, 12, color=PALE_ALERT, lw=0)
    ax.text(100 * limit * 1.17, 0.55, "ngoài biên độ:\nkhông biết\nlớn bao nhiêu", color=ALERT, weight="bold", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 7]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(_decimal(0))
    ax.yaxis.set_major_formatter(_compact_percent())
    ax.set(xlabel="Ngưỡng |lợi suất| (%, thang log)", ylabel="Tỷ lệ phiên vượt ngưỡng (thang log)", xlim=(1, 12))
    _headline(fig, title)
    return fig


def threshold_room(thresholds: pd.Series, limit: float, title: str) -> plt.Figure:
    order = thresholds.sort_values()
    capped = order.to_numpy() >= limit * (1 - 1e-6)
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    ax.barh(order.index, 100 * order, 0.67, color=np.where(capped, ALERT, BLUE))
    ax.axvline(100 * limit, color=ALERT, lw=1.5)
    ax.annotate("biên độ 7%", (100 * limit, 0), xytext=(8, 0), textcoords="offset points", color=ALERT, weight="bold", va="center")
    for row in (0, len(order) - 1):
        ax.annotate(f"{_number(100 * order.iloc[row], 1)}%", (100 * order.iloc[row], row), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center", color="white", weight="bold", fontsize=12)
    ax.set_title(f"Đỏ: {capped.sum()} mã có ngưỡng dừng ngay tại biên")
    ax.tick_params(axis="y", labelsize=12, length=0)
    ax.margins(y=0.01)
    ax.set(xlabel="Ngưỡng cú sốc của từng mã: |lợi suất| (%)", xlim=(0, 8.5))
    _headline(fig, title)
    return fig


def shock_memory(lags: np.ndarray, probability: pd.Series, baseline: float, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.bar(lags, probability, 0.67, color=np.where(lags == 1, ALERT, GRAY))
    ax.axhline(baseline, color=NAVY, lw=2)
    ax.set_title(f"Đường xanh: {_number(100 * baseline, 1)}%, mức sẽ thấy nếu các phiên độc lập")
    ax.annotate(f"{_number(100 * probability.iloc[0], 0)}%", (1, probability.iloc[0]), xytext=(0, 5), textcoords="offset points",
                ha="center", color=ALERT, weight="bold")
    ax.yaxis.set_major_formatter(_percent())
    ax.xaxis.set_major_locator(FixedLocator([1, 5, 10, 15, 20]))
    ax.set(xlabel="Số phiên sau một cú sốc", ylabel="Xác suất lại có cú sốc", xlim=(0.3, lags[-1] + 0.7))
    _headline(fig, title)
    return fig


def response_matrix(theta: pd.DataFrame, groups: pd.Series, baseline: float, title: str) -> plt.Figure:
    """``theta``: hàng là mã bị sốc, cột là mã phản ứng; đã xếp theo ``groups``."""
    fig, ax = plt.subplots(figsize=(11.5, 10), layout="constrained")
    values = np.ma.masked_invalid(theta.to_numpy())
    mesh = ax.pcolormesh(values, cmap=SEQUENTIAL.with_extremes(bad=GRAY), vmin=baseline, vmax=1, edgecolors="white", linewidth=0.6)
    ax.invert_yaxis()
    ticks = np.arange(len(theta)) + 0.5
    ax.set_xticks(ticks, theta.columns, rotation=90, fontsize=11)
    ax.set_yticks(ticks, theta.index, fontsize=11)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    start = 0
    for name, size in groups.value_counts(sort=False).items():
        if size > 1:
            ax.add_patch(plt.Rectangle((start, start), size, size, fill=False, ec=ALERT, lw=2.2, clip_on=False))
        start += size
    bar = fig.colorbar(mesh, format=_percent(), shrink=0.7)
    bar.set_label("Xác suất mã ở cột biến động hơn mức trung vị của nó", color=MUTED)
    bar.outline.set_visible(False)
    ax.set(xlabel="Mã phản ứng", ylabel="Mã bị sốc")
    ax.set_title("Khung đỏ: các mã cùng ngành. Trắng: chỉ ngang ngẫu nhiên (50%). Xám: chính mã đó.")
    _headline(fig, title)
    return fig


# ---------------------------------------------------------------- 06–07. Hệ số vượt ngưỡng

def same_events(latent: np.ndarray, observed: np.ndarray, high: float, moderate: float, limit: float, title: str) -> plt.Figure:
    """Cùng các phiên, trước và sau biên độ: số điểm trong mỗi vùng không đổi."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6), layout="constrained")
    for ax, data, name in zip(axes, (latent, observed), ("Lợi suất tiềm ẩn", "Lợi suất quan sát được")):
        shock = np.abs(data[:, 0]) >= high * (1 - 1e-9)
        respond = shock & (np.abs(data[:, 1]) > moderate)
        silent = shock & ~respond
        ax.scatter(*data[~shock].T, s=12, color=LIGHT)
        ax.scatter(*data[respond].T, s=46, color=BLUE, edgecolors="white", lw=0.6, zorder=3)
        ax.scatter(*data[silent].T, s=46, color=ALERT, marker="s", edgecolors="white", lw=0.6, zorder=3)
        ax.axvline(high, color=NAVY, lw=1.2)
        ax.axvline(-high, color=NAVY, lw=1.2)
        ax.set_title(f"{name}\n{shock.sum()} cú sốc của $X_1$, $X_2$ phản ứng {respond.sum()} lần: "
                     rf"$\hat\Theta_{{12}}$ = {_number(respond.sum() / shock.sum(), 3)}")
        ax.set(xlabel="$X_1$", ylabel="$X_2$")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(5, integer=True))
            axis.set_major_formatter(_decimal(0))
    axes[1].add_patch(plt.Rectangle((-limit, -limit), 2 * limit, 2 * limit, fill=False, ec=ALERT, lw=1.6))
    axes[1].set(xlim=(-1.6 * limit, 1.6 * limit), ylim=(-1.25 * limit, 1.25 * limit))
    axes[1].annotate("biên độ", (limit, -limit), xytext=(6, 0), textcoords="offset points", color=ALERT, weight="bold")
    _headline(fig, title)
    return fig


def threshold_limit(tails, forward, backward, truth: tuple[float, float], default: float, title: str) -> plt.Figure:
    """Θ tổng thể khi ngưỡng cú sốc cao dần (đi sang phải)."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4), layout="constrained")
    ax.axvline(default, color=LIGHT, lw=2)
    ax.annotate(f"mức dùng trong đồ án\n({_number(100 * default, 0)}% số phiên)", (default, truth[1]), xytext=(8, -52),
                textcoords="offset points", color=MUTED, va="top")
    for values, target, color, marker in ((forward, truth[0], BLUE, "o"), (backward, truth[1], MUTED, "s")):
        ax.axhline(target, color=color, lw=1)
        ax.plot(tails, values, color=color, marker=marker, **LINE)
    _direct_labels(ax, tails[-1], {"nguyên nhân → kết quả\ngiới hạn: 1": (forward[-1], BLUE),
                                   f"kết quả → nguyên nhân\ngiới hạn: {_number(truth[1], 3)}": (backward[-1], MUTED)}, 0.02)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.xaxis.set_major_formatter(_compact_percent())
    ax.yaxis.set_major_formatter(_decimal(2))
    ax.set(xlabel="Tỷ lệ phiên được coi là cú sốc (ngưỡng cao dần sang phải)", ylabel="Θ tổng thể")
    _headline(fig, title)
    return fig


def band_free_convergence(runs: pd.DataFrame, theta_target: tuple[float, float], psi_target: tuple[float, float], title: str) -> plt.Figure:
    """Hai hệ số trên cùng dữ liệu có biên độ; đường mảnh là đích khi *không* có biên độ."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True, layout="constrained")
    limited = runs[runs["dữ liệu"] == "có biên độ"]
    for ax, name, target, label in (
        (axes[0], "Ψ", psi_target, "Hệ số gốc Ψ: hai chiều đổi chỗ, lệch đích"),
        (axes[1], "Θ", theta_target, "Hệ số vượt ngưỡng Θ: về đúng đích"),
    ):
        _two_directions(ax, limited[limited["hệ số"] == name].groupby("n"), target)
        _log_sizes(ax, (500, 3473, 40_000))
        ax.set_title(label)
        ax.set_xlabel("Số phiên n (thang log)")
    axes[0].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[0].yaxis.set_major_formatter(_decimal(2))
    axes[0].set_ylabel("Giá trị ước lượng (trung vị, dải 10–90%)")
    axes[1].legend(loc="lower right")
    _headline(fig, title)
    return fig


def scenario_dumbbell(success: pd.DataFrame, before: str, after: str, title: str) -> plt.Figure:
    """``success``: hàng là kịch bản, cột là phương pháp."""
    table = success.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 6.2), layout="constrained")
    rows = np.arange(len(table))
    ax.hlines(rows, table[before], table[after], color=LIGHT, lw=5)
    for column, color, marker in ((before, GRAY, "s"), (after, BLUE, "o")):
        ax.scatter(table[column], rows, s=130, color=color, marker=marker, zorder=3, edgecolors="white")
    for row, (old, new) in enumerate(zip(table[before], table[after])):
        for value, other, color in ((old, new, MUTED), (new, old, BLUE)):
            side = 1 if value > other or (value == other and color == BLUE) else -1
            ax.annotate(f"{_number(100 * value, 0)}%", (value, row), xytext=(11 * side, 0), textcoords="offset points",
                        ha="left" if side > 0 else "right", va="center", color=color, weight="bold")
    ax.set_yticks(rows, table.index)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(_percent())
    ax.set_title(f"Ô vuông xám: {before}.  Chấm xanh: {after}.")
    ax.set(xlabel="Tỷ lệ đồ thị được xếp đúng hoàn toàn", xlim=(-0.07, 1.08))
    _headline(fig, title)
    return fig


# ---------------------------------------------------------------- 08. Áp dụng cho HOSE

def link_versus_direction(theta: pd.DataFrame, labels: list[tuple[str, str]], title: str) -> plt.Figure:
    """Mỗi điểm là một cặp mã; càng xa đường chéo thì hai chiều càng khác nhau."""
    values = theta.to_numpy()
    j, k = np.triu_indices(len(theta), 1)
    a, b = np.maximum(values[j, k], values[k, j]), np.minimum(values[j, k], values[k, j])
    low = np.floor(20 * b.min()) / 20
    fig, ax = plt.subplots(figsize=(8.8, 8), layout="constrained")
    ax.plot([low, 1], [low, 1], color=GRAY, lw=1.5)
    ax.annotate("hai chiều như nhau:\ncó liên kết, không có hướng", (0.72, 0.72), xytext=(-14, 14), textcoords="offset points",
                ha="right", color=MUTED)
    ax.scatter(a, b, s=34, color=LIGHT, edgecolors="white", lw=0.5)
    for cause, effect in labels:
        x, y = theta.loc[cause, effect], theta.loc[effect, cause]
        if x < y:
            x, y, cause, effect = y, x, effect, cause
        ax.scatter(x, y, s=70, color=BLUE, zorder=3, edgecolors="white")
        link = "→" if x - y > 0.05 else "–"  # hai chiều gần bằng nhau thì không vẽ mũi tên
        ax.annotate(f"{cause} {link} {effect}", (x, y), xytext=(8, -5), textcoords="offset points", color=BLUE, weight="bold", fontsize=12,
                    annotation_clip=False)
    ax.xaxis.set_major_formatter(_percent())
    ax.yaxis.set_major_formatter(_percent())
    ax.set(xlabel="Chiều mạnh hơn: Θ(j → k)", ylabel="Chiều yếu hơn: Θ(k → j)", xlim=(low, 1.0), ylim=(low, 1.0), aspect="equal")
    _headline(fig, title)
    return fig


def signal_versus_placebo(placebo: np.ndarray, real: int, chance: float, title: str) -> plt.Figure:
    """Số cặp có hướng "có ý nghĩa" ở các thị trường giả so với HOSE."""
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    counts = np.bincount((placebo // 5).astype(int))
    ax.bar(5 * np.arange(len(counts)) + 2.5, counts, 5, color=LIGHT, edgecolor="white")
    ax.axvline(real, color=BLUE, lw=3)
    ax.annotate(f"HOSE: {real} cặp", (real, counts.max() * 1.1), xytext=(8, 0), textcoords="offset points", color=BLUE, weight="bold", va="center")
    ax.axvline(chance, color=GRAY, lw=1.5)
    ax.annotate(f"{_number(chance, 0)} cặp: chỉ do\nngẫu nhiên", (chance, counts.max() * 1.1), xytext=(-8, 0), textcoords="offset points",
                color=MUTED, ha="right", va="center")
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_title(f"Cột xám: {placebo.size} thị trường giả không có quan hệ nhân quả nào giữa các mã")
    ax.set(xlabel="Số cặp mã có hướng khác nhau ở mức 5%", ylabel="Số thị trường giả", ylim=(0, counts.max() * 1.25), xlim=(0, None))
    _headline(fig, title)
    return fig


# ---------------------------------------------------------------- 09. Độ bất định và nhân tố thị trường

def width_by_step(widths: pd.Series, highlight: dict[str, str], chance: float, title: str) -> plt.Figure:
    """``widths``: độ rộng trung bình của dải bootstrap theo từng cách; ``chance`` là mức của thứ tự ngẫu nhiên."""
    table = widths.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 1.6 + 0.62 * len(table)), layout="constrained")
    colors = [highlight.get(name, LIGHT) for name in table.index]
    ax.barh(table.index, table, 0.67, color=colors)
    for row, (value, color) in enumerate(zip(table, colors)):
        ax.annotate(_number(value, 1), (value, row), xytext=(6, 0), textcoords="offset points", va="center",
                    color=MUTED if color == LIGHT else color, weight="bold")
    ax.axvline(chance, color=GRAY, lw=1.5)
    ax.set_title(f"Vạch xám: thứ tự hoàn toàn ngẫu nhiên, {_number(chance, 1)} bậc", loc="right")
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="Độ rộng trung bình của dải bootstrap 90% (bậc, trên 30 vị trí)", xlim=(0, 30))
    _headline(fig, title)
    return fig


def width_before_after(table: pd.DataFrame, chance: float, highlight: str, title: str) -> plt.Figure:
    """``table`` có cột trước/sau (độ rộng dải khi chưa khử và đã khử nhân tố thị trường)."""
    data = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 1.9 + 0.75 * len(data)), layout="constrained")
    for row, (name, (before, after)) in enumerate(data[["trước", "sau"]].iterrows()):
        color = BLUE if name == highlight else MUTED
        if abs(after - before) < 0.5:  # gần như không đổi: một điểm, một nhãn
            ax.scatter(after, row, s=80, color=color, marker="s", zorder=3, edgecolors="white")
            ax.annotate(f"{_number(after, 1)} (không đổi)", (after, row), xytext=(11, 0), textcoords="offset points", va="center", color=color, weight="bold")
            continue
        ax.annotate("", (after, row), (before, row), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.6, "shrinkA": 0, "shrinkB": 0})
        ax.scatter(before, row, s=80, color=GRAY, marker="s", zorder=3, edgecolors="white")
        side = 1 if after >= before else -1
        for value, direction, shade in ((after, side, color), (before, -side, MUTED)):
            ax.annotate(_number(value, 1), (value, row), xytext=(11 * direction, 0), textcoords="offset points", va="center",
                        ha="left" if direction > 0 else "right", color=shade, weight="bold")
    ax.axvline(chance, color=GRAY, lw=1.5)
    ax.set_yticks(range(len(data)), data.index)
    ax.get_yticklabels()[list(data.index).index(highlight)].set(color=BLUE, weight="bold")
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"Ô vuông: chưa khử. Đầu mũi tên: đã khử. Vạch xám: thứ tự ngẫu nhiên, {_number(chance, 1)} bậc")
    ax.set(xlabel="Độ rộng trung bình của dải bootstrap 90% (bậc)", xlim=(0, 30), ylim=(-0.6, len(data) - 0.4))
    _headline(fig, title)
    return fig


# ---------------------------------------------------------------- 10. Năm chiều: bốn cổ phiếu và nhân tố thị trường

def market_lead(gap: pd.Series, chosen: list[str], title: str) -> plt.Figure:
    """``gap`` = Θ(thị trường → mã) − Θ(mã → thị trường), của mọi mã ứng viên."""
    table = gap.sort_values()
    colors = [BLUE if name in chosen else ALERT if value <= 0 else LIGHT for name, value in table.items()]
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    ax.barh(table.index, table, 0.67, color=colors)
    for row, (value, color) in enumerate(zip(table, colors)):
        if color != LIGHT:
            ax.annotate(_number(value, 2), (value, row), xytext=(6 if value > 0 else -6, 0), textcoords="offset points",
                        va="center", ha="left" if value > 0 else "right", color=color, weight="bold", fontsize=12)
    ax.axvline(0, color=MUTED, lw=1)
    ax.xaxis.set_major_formatter(_decimal(2))
    ax.tick_params(axis="y", labelsize=12, length=0)
    ax.margins(y=0.01, x=0.12)
    ax.set_title(f"Xanh: {len(chosen)} mã được chọn. Đỏ: mã mạnh hơn thị trường.")
    ax.set(xlabel="Θ(VN-Index → mã) − Θ(mã → VN-Index)")
    _headline(fig, title)
    return fig


def position_shares(shares: dict[str, pd.DataFrame], node: str, title: str) -> plt.Figure:
    """Mỗi bảng: hàng là biến, cột là vị trí, ô là tỷ lệ mẫu bootstrap. ``node`` được đóng khung."""
    fig, axes = plt.subplots(1, len(shares), figsize=(13, 5.4), sharey=True, layout="constrained")
    for ax, (name, table) in zip(axes, shares.items()):
        values = table.to_numpy()
        ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        for (row, column), value in np.ndenumerate(values):
            ax.text(column, row, f"{_number(100 * value, 0)}%", ha="center", va="center", fontsize=13,
                    color="white" if value > 0.45 else MUTED, weight="bold" if value > 0.45 else "normal")
        ax.add_patch(plt.Rectangle((-0.5, table.index.get_loc(node) - 0.5), values.shape[1], 1, fill=False, ec=NAVY, lw=2.4, clip_on=False))
        ax.set_xticks(range(values.shape[1]), ["1\n(gốc)", *map(str, range(2, values.shape[1] + 1))])
        ax.set_yticks(range(len(table)), table.index)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(name)
        ax.set_xlabel("Vị trí trong thứ tự nhân quả")
    _headline(fig, title)
    return fig


def market_response(market: np.ndarray, stocks: np.ndarray, names, slope: pd.DataFrame, cut: float, title: str) -> plt.Figure:
    """Mỗi ô một mã; hai đường là độ nhạy ước lượng riêng trên ngày thường và ngày thị trường sốc."""
    fig, axes = plt.subplots(1, len(names), figsize=(14, 4.9), sharex=True, sharey=True, layout="constrained")
    shock, reach = np.abs(market) >= cut, 100 * np.abs(market).max()
    for j, (ax, name) in enumerate(zip(axes, names)):
        ax.scatter(100 * market[~shock], 100 * stocks[~shock, j], s=5, color=LIGHT, rasterized=True)
        ax.scatter(100 * market[shock], 100 * stocks[shock, j], s=14, color=GRAY, rasterized=True)
        calm, hard = slope.loc[(name, "ngày thường"), "b"], slope.loc[(name, "ngày thị trường sốc"), "b"]
        ends = np.array([-reach, reach])
        ax.plot(ends, calm * ends, color=MUTED, lw=2.6, label=f"ngày thường: {_number(calm, 2)}")
        ax.plot(ends, hard * ends, color=BLUE, lw=2.6, label=f"ngày sốc: {_number(hard, 2)}")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1, handlelength=1.2)
        ax.text(0.04, 0.96, name, transform=ax.transAxes, va="top", color=NAVY, weight="bold")
        ax.set_xlabel("VN-Index (%)")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MultipleLocator(5))
            axis.set_major_formatter(_decimal(0))
    axes[0].set(ylabel="Lợi suất của mã (%)", ylim=(-9, 9))
    _headline(fig, title)
    return fig


def tail_shapes(table: pd.DataFrame, common: float, node: str, title: str) -> plt.Figure:
    """``table``: chỉ mục (biến, đuôi), cột ``ξ`` và ``sai số chuẩn``."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True, sharey=True, layout="constrained")
    for ax, side in zip(axes, ("trên", "dưới")):
        part = table.xs(side, level=1).iloc[::-1]
        rows, colors = np.arange(len(part)), [BLUE if name == node else MUTED for name in part.index]
        ax.axvline(0, color=ALERT, lw=1.5)
        ax.axvline(common, color=LIGHT, lw=3, zorder=0)
        ax.hlines(rows, part["ξ"] - 1.96 * part["sai số chuẩn"], part["ξ"] + 1.96 * part["sai số chuẩn"], color=colors, lw=2.6)
        ax.scatter(part["ξ"], rows, color=colors, s=70, zorder=3, edgecolors="white")
        ax.set_yticks(rows, part.index)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(_decimal(1))
        ax.set_title("Đuôi tăng giá" if side == "trên" else "Đuôi giảm giá")
        ax.set_xlabel("Tham số đuôi ξ = 1/α (vạch: KTC 95%)")
        ax.margins(y=0.12)
    axes[0].annotate("ξ = 0:\nđuôi nhẹ", (0, len(rows) - 1.5), xytext=(-6, 0), textcoords="offset points", color=ALERT, ha="right", va="center",
                     fontsize=12, weight="bold")
    axes[0].annotate("ξ chung", (common, 0.5), xytext=(8, 0), textcoords="offset points", color=MUTED, fontsize=12, va="center")
    _headline(fig, title)
    return fig


def rising_threshold(path: pd.DataFrame, default: float, title: str) -> plt.Figure:
    """``path`` từ ``assumptions.threshold_path``; ngưỡng cao dần sang phải."""
    names = list(dict.fromkeys(path["mã"]))
    fig, axes = plt.subplots(1, len(names), figsize=(14, 4.8), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes, names):
        ax.axhline(1, color=LIGHT, lw=2)
        ax.axvline(default, color=LIGHT, lw=2, zorder=0)
        for direction, color, marker, label in (("xuôi", BLUE, "o", "VN-Index → mã"), ("ngược", MUTED, "s", "mã → VN-Index")):
            part = path[(path["mã"] == name) & (path["chiều"] == direction)]
            ax.fill_between(part["τ"], part["dưới"], part["trên"], color=color, alpha=0.16, lw=0)
            ax.plot(part["τ"], part["Θ"], color=color, marker=marker, label=label, **LINE)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([0.1, 0.05, 0.02, 0.01]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
        ax.xaxis.set_major_formatter(_compact_percent())
        ax.set_title(name)
    axes[0].invert_xaxis()
    axes[0].yaxis.set_major_locator(MultipleLocator(0.1))
    axes[0].yaxis.set_major_formatter(_decimal(1))
    axes[0].set(ylabel="Θ (dải bootstrap 90%)")
    axes[0].legend(loc="lower right", fontsize=12)
    fig.supxlabel("Tỷ lệ phiên được coi là cú sốc (ngưỡng cao dần sang phải)", color=MUTED, fontsize=14)
    _headline(fig, title)
    return fig


def by_period(table: pd.DataFrame, title: str) -> plt.Figure:
    """Hàng trên: độ nhạy b. Hàng dưới: hiệu hai chiều của Θ. Mỗi cột một mã."""
    names, periods = list(dict.fromkeys(table["mã"])), list(dict.fromkeys(table["giai đoạn"]))
    fig, axes = plt.subplots(2, len(names), figsize=(14, 7.4), sharex=True, sharey="row", layout="constrained")
    x = np.arange(len(periods))
    for column, name in enumerate(names):
        part = table[table["mã"] == name]
        for ax, value in zip(axes[:, column], ("b", "hiệu")):
            low, high, middle = (part[key].to_numpy() for key in (f"{value} dưới", f"{value} trên", value))
            clear = (low > 0) | (high < 0) if value == "hiệu" else np.ones(len(x), bool)
            colors = np.where(clear, BLUE, GRAY)
            ax.vlines(x, low, high, color=colors, lw=2.6)
            ax.scatter(x, middle, color=colors, s=60, zorder=3, edgecolors="white")
            ax.yaxis.set_major_locator(MultipleLocator(0.5 if value == "b" else 0.1))
            ax.yaxis.set_major_formatter(_decimal(1))
            ax.set_xticks(x, [p.replace("–", "–\n") for p in periods], fontsize=12)
        axes[0, column].set_title(name)
        axes[1, column].axhline(0, color=MUTED, lw=1)
    axes[0, 0].set_ylabel("Độ nhạy b với VN-Index")
    axes[0, 0].set_ylim(0, None)
    axes[1, 0].set_ylabel("Θ xuôi − Θ ngược")
    fig.supxlabel("Vạch: khoảng bootstrap 95%. Xám: khoảng có chứa 0.", color=MUTED, fontsize=13, x=0.01, ha="left")
    _headline(fig, title)
    return fig


def by_sample_size(table: pd.DataFrame, colors: dict[str, tuple[str, str]], marker_n: int, panels: dict[str, str], title: str) -> plt.Figure:
    """``table``: chỉ mục (phương pháp, n), mỗi cột của ``panels`` một ô. ``colors`` = {phương pháp: (nhãn, màu)}."""
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 5.2), sharex=True, layout="constrained")
    for ax, (column, label) in zip(axes, panels.items()):
        ax.axvline(marker_n, color=LIGHT, lw=2, zorder=0)
        for (method, (name, color)), marker in zip(colors.items(), "so"):
            line = table.loc[method, column]
            ax.plot(line.index, line, color=color, marker=marker, label=name, **LINE)
        sizes = list(line.index)
        _log_sizes(ax, sizes)
        ax.set_title(label)
        ax.set_xlabel("Số phiên n (thang log)")
        ax.set_ylim(0, None)
        ax.yaxis.set_major_formatter(_percent() if table[column].max() <= 1 else _decimal(1))
    axes[0].legend(loc="lower left")
    _headline(fig, title)
    return fig


def reliability_curve(tables: dict[str, pd.DataFrame], colors: dict[str, tuple[str, str]], title: str) -> plt.Figure:
    """Trục ngang: độ tin cậy bootstrap. Trục dọc: tần suất đúng thật (vạch: KTC 95% của tần suất)."""
    fig, ax = plt.subplots(figsize=(8.6, 7), layout="constrained")
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1.5)
    ax.annotate("bootstrap nói đúng\nmức tin cậy của nó", (0.72, 0.72), xytext=(12, -14), textcoords="offset points", color=MUTED, va="top")
    for (method, table), marker in zip(tables.items(), "so"):
        name, color = colors[method]
        half = 1.96 * np.sqrt(table["đúng"] * (1 - table["đúng"]) / table["số cặp"])
        ax.vlines(table["tin cậy"], np.maximum(table["đúng"] - half, 0), np.minimum(table["đúng"] + half, 1), color=color, lw=1.5, alpha=0.6)
        ax.plot(table["tin cậy"], table["đúng"], color=color, marker=marker, label=name, **LINE)
    ax.xaxis.set_major_formatter(_percent())
    ax.yaxis.set_major_formatter(_percent())
    ax.legend(loc="upper left")
    ax.set(xlabel="Độ tin cậy bootstrap của chiều được chọn", ylabel="Tỷ lệ chiều đó đúng thật", xlim=(0.2, 1.02), ylim=(0, 1.04))
    _headline(fig, title)
    return fig


def false_roots(table: pd.DataFrame, colors: dict[str, tuple[str, str]], truth: dict[str, bool], title: str) -> plt.Figure:
    """Tỷ lệ mẫu mô phỏng mà M được xếp làm gốc. ``truth``: kịch bản nào M thật sự là gốc."""
    data = table.loc[list(truth)].iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 1.6 + 0.95 * len(data)), layout="constrained")
    rows = np.arange(len(data))
    for offset, (method, (name, color)) in zip((0.18, -0.18), colors.items()):
        ax.barh(rows + offset, data[method], 0.34, color=color, label=name)
        for row, value in zip(rows + offset, data[method]):
            ax.annotate(f"{_number(100 * value, 0)}%", (value, row), xytext=(6, 0), textcoords="offset points", va="center", color=MUTED,
                        weight="bold", fontsize=12)
    ax.set_yticks(rows, [name + ("\nM thật sự là gốc" if truth[name] else "\nM KHÔNG phải gốc") for name in data.index])
    for label, name in zip(ax.get_yticklabels(), data.index):
        label.set(color=MUTED if truth[name] else ALERT, weight="normal" if truth[name] else "bold")
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(_percent())
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, borderaxespad=0.2)
    ax.set(xlabel="Tỷ lệ mẫu mô phỏng mà M được xếp làm gốc", xlim=(0, 1.1))
    _headline(fig, title)
    return fig
