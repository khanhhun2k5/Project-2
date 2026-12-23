import csv
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .hose_data import PROJECT_ROOT, SYMBOLS

# Guide to become a Data Storyteller, pp. 13, 44–45, 57.
BLUE = "#0065A4"
AXIS_GRAY = "#D2D7DC"
TEXT_GRAY = "#53616E"


def _daily_returns():
    closes = {}
    for symbol in SYMBOLS:
        path = PROJECT_ROOT / "data" / "raw" / f"{symbol}.csv"
        with path.open(encoding="utf-8", newline="") as file:
            closes[symbol] = {
                row["date"]: float(row["close"]) for row in csv.DictReader(file)
            }

    # Dùng lịch hợp của các mã để phát hiện khoảng trống trong từng chuỗi.
    days = sorted(set().union(*closes.values()))
    prices = np.array([
        [series.get(day, np.nan) for day in days] for series in closes.values()
    ]).T
    complete = (np.isfinite(prices) & (prices > 0)).all(axis=1)
    pairs = complete[:-1] & complete[1:]
    if not pairs.any():
        raise ValueError("Không đủ hai phiên liên tiếp có giá đóng cửa của cả năm mã.")

    return (prices[1:][pairs] / prices[:-1][pairs] - 1) * 100


def plot_distribution_matrix():
    """Vẽ xác suất thực nghiệm của lợi suất ngày cho từng mã và từng cặp mã."""
    returns = _daily_returns()
    labels = ["VN-Index" if symbol == "VNINDEX" else symbol for symbol in SYMBOLS]
    count, size = returns.shape
    # Các khoảng rộng 0,5 điểm phần trăm, khoảng giữa có tâm tại 0.
    limit = np.ceil(np.abs(returns).max() * 2) / 2 + 0.25
    edges = np.arange(-limit, limit + 0.25, 0.5)
    weights = np.full(count, 1 / count)
    marginal = [
        np.histogram(values, bins=edges, weights=weights)[0] for values in returns.T
    ]
    joint = {
        (row, col): np.histogram2d(
            returns[:, col], returns[:, row], bins=edges, weights=weights
        )[0].T
        for row in range(size)
        for col in range(row)
    }
    scale = Normalize(0, max(probability.max() for probability in joint.values()))
    palette = LinearSegmentedColormap.from_list(
        "joint_probability", ["#F0F7FC", "#A7CCE6", BLUE, "#003F67"]
    )

    fig, axes = plt.subplots(size, size, figsize=(11, 9.4), dpi=130, facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.14, top=0.97, wspace=0.27, hspace=0.24)

    max_marginal = max(probability.max() for probability in marginal) * 1.08
    for (row, col), ax in np.ndenumerate(axes):
        if row < col:
            ax.set_axis_off()
            continue

        ax.set_facecolor("white")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(AXIS_GRAY)
        ax.tick_params(labelsize=8, color=AXIS_GRAY, labelcolor=TEXT_GRAY, length=3)
        ax.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlim(-limit, limit)
        ax.tick_params(labelbottom=row == size - 1)

        if row == col:
            ax.stairs(marginal[col], edges, fill=True, color=BLUE, linewidth=0)
            ax.set_ylim(0, max_marginal)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        else:
            mesh = ax.pcolormesh(
                edges, edges, np.ma.masked_equal(joint[row, col], 0),
                cmap=palette, norm=scale, shading="flat",
            )
            ax.set_ylim(-limit, limit)
            ax.tick_params(labelleft=col == 0)
            if col == 0:
                ax.set_ylabel(labels[row], fontsize=10)

        if row == size - 1:
            ax.set_xlabel(labels[col], fontsize=10)

    bar_axis = axes[0, -2].inset_axes([0.1, 0.40, 1.65, 0.12])
    colorbar = fig.colorbar(mesh, cax=bar_axis, orientation="horizontal")
    colorbar.locator = MaxNLocator(4)
    colorbar.formatter = PercentFormatter(xmax=1, decimals=1)
    colorbar.update_ticks()
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=8, color=AXIS_GRAY, labelcolor=TEXT_GRAY)
    colorbar.ax.set_title("Xác suất đồng thời", fontsize=10, loc="left")
    axes[0, 0].set_ylabel("Xác suất", fontsize=10)
    fig.supxlabel("Lợi suất (%)", y=0.067, fontsize=10)
    fig.text(
        0.5, 0.023, "Biểu đồ phân phối xác suất của lợi suất ngày",
        ha="center", fontsize=12,
    )
    return fig


def show_distribution_matrix():
    """Hiển thị PNG ngay trong notebook, kể cả khi Matplotlib dùng backend Agg."""
    from IPython.display import Image, display

    fig = plot_distribution_matrix()
    try:
        with BytesIO() as buffer:
            fig.savefig(buffer, format="png")
            display(Image(data=buffer.getvalue(), format="png"))
    finally:
        plt.close(fig)
