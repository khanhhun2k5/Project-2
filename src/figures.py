"""Hình cho các notebook: mỗi hàm nhận dữ liệu đã tính và trả về ``Figure``.

Bảng màu theo "Guide to becoming a Data Storyteller" (tr. 13–14, 28): xanh cho thông tin
chính, xám cho bối cảnh, một màu nhấn cho điều cần chú ý; không ghép đỏ với xanh lá.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, MultipleLocator

BLUE, SKY, NAVY = "#0065A4", "#5EAEEB", "#003A5C"
ACCENT, WINE = "#D1602A", "#82153E"
LIGHT, MUTED = "#C3D1DB", "#53616E"
DIVERGING = LinearSegmentedColormap.from_list("blue_orange", [ACCENT, "#F3D3C2", "#F7F7F7", "#BBD7EA", BLUE])
FIGURE_DIR = Path(__file__).resolve().parents[1] / "report" / "figures"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "mathtext.fontset": "dejavusans",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
        "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "axes.titlesize": 14,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
        "figure.facecolor": "white", "figure.dpi": 110, "savefig.dpi": 300,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def save(fig: plt.Figure, name: str) -> plt.Figure:
    """Lưu PNG 300 dpi và PDF vào ``report/figures`` rồi trả lại hình để notebook hiển thị."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURE_DIR / f"{name}.{suffix}", bbox_inches="tight")
    return fig


def _number(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def _decimal(digits: int):
    return FuncFormatter(lambda value, _: _number(value, digits))


def _percent(digits: int = 0):
    return FuncFormatter(lambda value, _: _number(100 * value, digits) + "%")


def limit_walls(returns: np.ndarray, ceiling_share: float, floor_share: float, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    edges = np.arange(-7.625, 7.626, 0.25)
    share = np.histogram(100 * returns, edges)[0] / returns.size
    centre = (edges[1:] + edges[:-1]) / 2
    wall = np.abs(np.abs(centre) - 6.875) < 0.13
    ax.bar(centre, share, 0.23, color=np.where(wall, ACCENT, LIGHT))
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(_percent(2))
    for side, label, total in ((1, "Trần", ceiling_share), (-1, "Sàn", floor_share)):
        height = share[np.argmin(np.abs(centre - 7 * side))]
        ax.annotate(f"{label}: {_number(100 * total, 1)}% số quan sát", (7 * side, height),
                    xytext=(0, 14), textcoords="offset points", ha="right" if side > 0 else "left",
                    color=ACCENT, weight="bold")
    ax.set(title=title, xlabel="Lợi suất ngày (%)", ylabel="Tỷ lệ quan sát (thang log)")
    return fig


def hit_rates(ceiling: pd.Series, floor: pd.Series, title: str) -> plt.Figure:
    order = (ceiling + floor).sort_values().index
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    ax.barh(order, ceiling[order], color=BLUE, label="Trần")
    ax.barh(order, floor[order], left=ceiling[order], color=SKY, label="Sàn")
    for symbol in (order[0], order[-1]):
        total = ceiling[symbol] + floor[symbol]
        ax.text(total, symbol, f" {_number(100 * total, 1)}%", va="center", color=MUTED, weight="bold")
    ax.xaxis.set_major_formatter(_percent())
    ax.tick_params(axis="y", labelsize=10, length=0)
    ax.margins(y=0.01)
    ax.legend(loc="lower right")
    ax.set(title=title, xlabel="Tỷ lệ phiên đóng cửa ở giá trần hoặc sàn")
    return fig


def hits_over_time(ceiling: pd.Series, floor: pd.Series, title: str, peaks: int = 4) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.bar(ceiling.index, ceiling, 27, color=LIGHT, label="Trần (hướng lên)")
    ax.bar(floor.index, -floor, 27, color=ACCENT, label="Sàn (hướng xuống)")
    labelled: list[pd.Timestamp] = []
    for month in floor.sort_values(ascending=False).index:
        if len(labelled) == peaks:
            break
        if any(abs((month - other).days) < 200 for other in labelled):
            continue  # cùng một đợt khủng hoảng, nhãn sẽ chồng nhau
        labelled.append(month)
        ax.annotate(f"{month:%m/%Y}", (month, -floor[month]), xytext=(0, -5), textcoords="offset points",
                    ha="center", va="top", color=ACCENT, fontsize=10, weight="bold")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(100 * v):.0f}%"))
    ax.margins(y=0.12)
    ax.legend(loc="upper left", ncols=2)
    ax.set(title=title, ylabel="Tỷ lệ mã × phiên trong tháng")
    return fig


def persistence(table: pd.DataFrame, title: str) -> plt.Figure:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    rows = np.arange(len(table))
    left.bar(rows - 0.2, table["P(cùng phía) nói chung"], 0.38, color=LIGHT, label="Một phiên bất kỳ")
    left.bar(rows + 0.2, table["P(lặp lại cùng phía)"], 0.38, color=ACCENT, label="Ngay sau phiên trần/sàn")
    for x, value in zip([*(rows - 0.2), *(rows + 0.2)],
                        [*table["P(cùng phía) nói chung"], *table["P(lặp lại cùng phía)"]]):
        left.text(x, value, f"{_number(100 * value, 1)}%", ha="center", va="bottom", color=MUTED, fontsize=11)
    left.set_yticks([])
    left.spines["left"].set_visible(False)
    left.margins(y=0.25)
    left.legend(loc="upper left", fontsize=10)
    left.set_xlabel("Xác suất chạm biên cùng phía")
    mean = table["Lợi suất TB phiên kế tiếp (%)"]
    right.bar(rows, mean, 0.45, color=[BLUE if v > 0 else ACCENT for v in mean])
    for x, value in zip(rows, mean):
        right.annotate(f"{_number(value, 2)}%", (x, value), xytext=(0, 4 if value > 0 else -4), textcoords="offset points",
                       ha="center", va="bottom" if value > 0 else "top", weight="bold", color=MUTED)
    right.axhline(0, color=MUTED, lw=1)
    right.yaxis.set_major_formatter(_decimal(1))
    right.margins(y=0.15)
    right.set_xlabel("Lợi suất trung bình phiên kế tiếp (%)")
    for ax in (left, right):
        ax.set_xticks(rows, table.index)
    fig.suptitle(title, x=0.01, ha="left", weight="bold", fontsize=14)
    return fig


def _direct_labels(ax, x, ends: dict[str, tuple[float, str]], gap: float) -> None:
    """Đặt nhãn cạnh cuối đường, giãn theo trục y để không chồng nhau."""
    last = -np.inf
    for label, (y, color) in sorted(ends.items(), key=lambda item: item[1][0]):
        last = max(y, last + gap)
        ax.annotate(label, (x, last), xytext=(8, 0), textcoords="offset points", color=color, va="center",
                    fontsize=11, weight="bold", annotation_clip=False)


def estimator_by_k(ks, n, curves: dict[str, np.ndarray], hit_share: float, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    colors = dict(zip(curves, (NAVY, ACCENT, BLUE)))
    share = np.asarray(ks) / n
    ax.axvspan(share[0], hit_share, color="#F3E4DC", lw=0)
    ax.text(hit_share / 1.06, 0.5, "ngưỡng nằm trong\nkhối điểm ±7%", ha="right", va="center", color=ACCENT)
    ax.axvline(n**0.4 / n, color=MUTED, ls=":", lw=1.5)
    ax.annotate(r"$k=n^{0,4}$ của bài báo", (n**0.4 / n, 0.12), xytext=(6, 0), textcoords="offset points", color=MUTED, fontsize=10)
    for name, values in curves.items():
        ax.plot(share, values, color=colors[name], lw=2.6, label=name)
    ax.legend(loc="center right")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(_percent(1))
    ax.yaxis.set_major_formatter(_decimal(1))
    ax.set(title=title, xlabel="Tỷ lệ quan sát cực trị k/n (thang log)", ylabel=r"$\hat\Psi_{12}$ (giá trị thật: 1)",
           xlim=(share[0], share[-1]), ylim=(-0.03, 1.1))
    return fig


def signal_by_limit(limits, forward, backward, truth_backward, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    ax.axhline(1, color=LIGHT, lw=2)
    ax.axhline(truth_backward, color=LIGHT, lw=2)
    ax.fill_between(limits, backward, forward, color=BLUE, alpha=0.1, lw=0)
    ax.plot(limits, forward, color=BLUE, lw=2.6)
    ax.plot(limits, backward, color=ACCENT, lw=2.6)
    ax.text(limits[-1], 1.004, "giá trị thật khi không có biên độ", color=MUTED, ha="right", fontsize=10)
    ax.text(limits[-1], truth_backward - 0.012, "giá trị thật khi không có biên độ", color=MUTED, ha="right", fontsize=10)
    _direct_labels(ax, limits[-1], {"nguyên nhân → kết quả": (forward[-1], BLUE),
                                    "kết quả → nguyên nhân": (backward[-1], ACCENT)}, 0.01)
    ax.yaxis.set_major_formatter(_decimal(2))
    ax.set(title=title, xlabel="Biên độ c (bội số của thang nhiễu nguyên nhân)", ylabel="Hệ số Ψ sau khi chặn",
           xlim=(limits[0], limits[-1]))
    return fig


def tail_indices(table: pd.DataFrame, pooled: float, title: str) -> plt.Figure:
    table = table.sort_values("đã hiệu chỉnh")
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    rows = np.arange(len(table))
    outside = (table["cận dưới"] > pooled) | (table["cận trên"] < pooled)
    ax.hlines(rows, table["cận dưới"], table["cận trên"], color=np.where(outside, ACCENT, SKY), lw=3)
    ax.scatter(table["đã hiệu chỉnh"], rows, color=np.where(outside, ACCENT, BLUE), zorder=3, s=36,
               label="Hiệu chỉnh kiểm duyệt (KTC 95%)")
    ax.scatter(table["Hill thường"], rows, facecolors="white", edgecolors=MUTED, zorder=3, s=36,
               label="Hill thường (bỏ qua biên độ)")
    ax.axvline(pooled, color=MUTED, ls=":", lw=1.5)
    ax.set_yticks(rows, table.index, fontsize=10)
    ax.xaxis.set_major_formatter(_decimal(1))
    ax.margins(y=0.02)
    ax.legend(loc="upper right")
    ax.set(title=title, xlabel="Chỉ số đuôi α (nhỏ hơn = đuôi nặng hơn)")
    return fig


def convergence(runs: pd.DataFrame, schemes: dict[str, str], truth: tuple[float, float], title: str) -> plt.Figure:
    fig, axes = plt.subplots(1, len(schemes), figsize=(12, 4.3), sharey=True, layout="constrained")
    for ax, (scheme, label) in zip(axes, schemes.items()):
        group = runs[runs["cơ chế"] == scheme].groupby("n")
        for column, color, target in (("xuôi", BLUE, truth[0]), ("ngược", ACCENT, truth[1])):
            low, mid, high = (group[column].quantile(q) for q in (0.1, 0.5, 0.9))
            ax.axhline(target, color=color, ls=":", lw=1.5)
            ax.fill_between(mid.index, low, high, color=color, alpha=0.18, lw=0)
            ax.plot(mid.index, mid, color=color, lw=2.6, marker="o", ms=4,
                    label="nguyên nhân → kết quả" if column == "xuôi" else "kết quả → nguyên nhân")
        ax.set_xscale("log")
        ax.set_title(label, fontsize=12)
        ax.set_xlabel("Số phiên n")
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(_decimal(2))
    axes[0].set_ylabel(r"$\hat\Psi$ (trung vị, dải 10–90%)")
    axes[0].legend(loc="lower right", fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", weight="bold", fontsize=14)
    return fig


def single_shock(latent: np.ndarray, observed: np.ndarray, limit: float, title: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, layout="constrained")
    days = np.arange(len(latent))
    for ax, column, name in zip(axes, (0, 1), ("X₁ (nguyên nhân)", "X₂ (kết quả)")):
        ax.bar(days, latent[:, column], 0.8, color=LIGHT, label="cú sốc tiềm ẩn")
        full = observed[:, column] >= limit - 1e-9
        ax.bar(days, observed[:, column], 0.45, color=np.where(full, ACCENT, BLUE))
        ax.axhline(limit, color=ACCENT, ls=":", lw=1.5)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("Phiên")
    axes[0].text(len(latent) - 0.5, limit * 1.04, "giá trần", color=ACCENT, ha="right")
    axes[0].bar(0, 0, color=ACCENT, label="quan sát được: kịch trần")
    axes[0].bar(0, 0, color=BLUE, label="quan sát được: dưới trần")
    axes[0].legend(loc="upper right", fontsize=10)
    axes[0].yaxis.set_major_formatter(_decimal(0))
    axes[0].yaxis.set_major_locator(MultipleLocator(5))
    axes[0].set_ylabel("Lợi suất (đơn vị thang nhiễu)")
    fig.suptitle(title, x=0.01, ha="left", weight="bold", fontsize=14)
    return fig


def recovery(table: pd.DataFrame, highlight: dict[str, tuple[str, str]], title: str, marker_n: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
    ax.axhline(0.5, color=LIGHT, lw=1.5, ls="--")
    ax.text(table.columns[0], 0.515, "tung đồng xu", color=MUTED, fontsize=10)
    ax.axvline(marker_n, color=LIGHT, lw=1.5)
    ax.text(marker_n, 1.07, "cỡ mẫu HOSE", ha="center", color=MUTED, fontsize=10)
    ends = {}
    for scheme, (label, color) in highlight.items():
        ax.plot(table.columns, table.loc[scheme], color=color, lw=2.8, marker="o", ms=5)
        ends[label] = (table.loc[scheme].iloc[-1], color)
    _direct_labels(ax, table.columns[-1], ends, 0.075)
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(_percent())
    ax.set(title=title, xlabel="Số phiên n (thang log)", ylabel="Tỷ lệ EASE tìm đúng thứ tự", ylim=(-0.04, 1.12))
    return fig


def reversal_map(betas, sigmas, gap, boundary, point, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.6, 5), layout="constrained")
    bound = np.abs(gap).max()
    mesh = ax.pcolormesh(betas, sigmas, gap, cmap=DIVERGING, norm=TwoSlopeNorm(0, -bound, bound), shading="gouraud")
    ax.contour(betas, sigmas, gap, levels=[0], colors=[NAVY], linewidths=2)
    ax.plot(betas, boundary, color=NAVY, ls="--", lw=2)
    ax.scatter(*point, s=90, color="white", edgecolors=NAVY, linewidths=2, zorder=4)
    ax.annotate("phản ví dụ", point, xytext=(10, -4), textcoords="offset points", color=NAVY, weight="bold")
    ax.plot([], [], color=NAVY, lw=2, label="ranh giới đảo chiều, c = 4 (mô phỏng)")
    ax.plot([], [], color=NAVY, ls="--", lw=2, label="ranh giới σ*(β) của Định lý 5, c → ∞")
    ax.legend(loc="upper left", fontsize=10)
    ax.xaxis.set_major_formatter(_decimal(1))
    ax.yaxis.set_major_formatter(_decimal(1))
    bar = fig.colorbar(mesh, format=_decimal(2))
    bar.set_label("Ψ xuôi − Ψ ngược (cam: EASE đảo thứ tự)", color=MUTED)
    bar.outline.set_visible(False)
    ax.set(title=title, xlabel="Độ nhạy β của kết quả với nguyên nhân", ylabel="Độ lớn nhiễu riêng σ",
           ylim=(sigmas[0], sigmas[-1]))
    return fig


def order_uncertainty(positions: pd.DataFrame, title: str) -> plt.Figure:
    """``positions`` có các cột: ước lượng, cận dưới, cận trên (vị trí 1 = nguồn)."""
    table = positions.sort_values("ước lượng", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    rows = np.arange(len(table))
    ax.hlines(rows, table["cận dưới"], table["cận trên"], color=LIGHT, lw=6)
    ax.scatter(table["ước lượng"], rows, color=BLUE, s=36, zorder=3)
    ax.set_yticks(rows, table.index, fontsize=10)
    ax.margins(y=0.02)
    ax.set(title=title, xlabel="Vị trí trong thứ tự EASE (1 = được coi là nguồn); dải bootstrap 90%")
    return fig


def order_vs_loading(loading: pd.Series, real: pd.Series, placebo: pd.Series, title: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True, layout="constrained")
    panels = ((real, "Dữ liệu HOSE", BLUE), (placebo, "Thị trường giả, không có cạnh nhân quả", MUTED))
    for ax, (position, label, color) in zip(axes, panels):
        ax.scatter(loading, position, color=color, s=40)
        ax.set_title(f"{label} (Spearman {_number(loading.corr(position, method='spearman'), 2)})", fontsize=12)
        ax.set_xlabel("Tương quan với phần còn lại của thị trường")
        ax.xaxis.set_major_formatter(_decimal(1))
    for symbol in ("VIC", "DHG", "EIB", "FPT", "SSI", "HCM", "MBB"):
        axes[0].annotate(symbol, (loading[symbol], real[symbol]), xytext=(6, -4), textcoords="offset points", color=MUTED, fontsize=10)
    axes[0].set_ylabel("Vị trí EASE (1 = nguồn)")
    fig.suptitle(title, x=0.01, ha="left", weight="bold", fontsize=14)
    return fig
