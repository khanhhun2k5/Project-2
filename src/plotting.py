"""Phong cách hình kiểu ấn phẩm khoa học — triển khai API của skill ``scientific-figure-making``.

Mọi hình của dự án đi qua module này:

* ``apply_publication_style`` — rcParams (bỏ viền trên/phải, legend không khung, font sans,
  xuất vector giữ chữ). ``create_subplots`` tự gọi nếu chưa áp dụng.
* ``PALETTE`` / ``DEFAULT_COLORS`` / ``CMAPS`` — chỉ dùng họ màu xanh–lục–đỏ–trung tính của skill;
  colormap liên tục cũng dựng từ bảng màu này (không dùng ``Blues``, ``RdBu_r``, ``tab20``...).
* ``finalize_figure`` — ``tight_layout`` + tự xuống dòng tiêu đề quá rộng + lưu PNG 300 dpi / PDF.
* Helper vẽ: ``make_grouped_bar``, ``annotate_bars``, ``make_trend``, ``make_heatmap``,
  ``make_scatter``, ``panel_label``, ``categorical_colors``.
"""
from __future__ import annotations

import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # chạy không cần màn hình
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

# ---------------------------------------------------------------------------
# Hằng số màu
# ---------------------------------------------------------------------------

PALETTE: dict[str, str] = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "neutral_dark": "#767676", "neutral_ink": "#4D4D4D", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E", "ink": "#272727", "white": "#FFFFFF",
}
DEFAULT_COLORS = [PALETTE[c] for c in ("blue_main", "red_strong", "teal", "violet",
                                       "green_3", "neutral_dark")]

# Màu cố định cho kết luận của bộ phát hiện đuôi (dùng nhất quán mọi hình)
VERDICT_COLORS: dict[str, str] = {
    "RV": PALETTE["blue_main"],
    "NOT_RV_BOUNDED": PALETTE["red_strong"],
    "NOT_RV_LIGHT": PALETTE["red_2"],
    "NOT_RV_POOR_FIT": PALETTE["violet"],
    "INCONCLUSIVE": PALETTE["neutral"],
    "INSUFFICIENT_DATA": "#EEEEEE",
}

# Viền cột/hộp in được trên giấy đen trắng (skill: edgecolor đậm, lw 1.5–3 cho cột lớn)
BAR_EDGE: dict[str, object] = {"edgecolor": PALETTE["ink"], "linewidth": 0.8}
HATCHES: tuple[str, ...] = ("", "//", "..", "\\\\", "xx", "--")


def _cmap(name: str, colors: Sequence[str]) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(name, list(colors), N=256).with_extremes(bad=PALETTE["white"])


# Colormap liên tục dựng từ PALETTE (đăng ký tên để dùng ``cmap="pub_blues"``)
CMAPS: dict[str, LinearSegmentedColormap] = {
    "pub_blues": _cmap("pub_blues", [PALETTE["white"], "#C9DAEE", PALETTE["blue_secondary"], PALETTE["blue_main"]]),
    "pub_reds": _cmap("pub_reds", [PALETTE["white"], PALETTE["red_1"], PALETTE["red_2"], PALETTE["red_strong"]]),
    "pub_violets": _cmap("pub_violets", [PALETTE["white"], "#E3CCDF", PALETTE["violet"]]),
    "pub_greens": _cmap("pub_greens", [PALETTE["white"], PALETTE["green_1"], PALETTE["green_2"], PALETTE["green_3"]]),
    # phân kỳ: âm = xanh, 0 = trắng, dương = đỏ (thay RdBu_r)
    "pub_div": _cmap("pub_div", [PALETTE["blue_main"], PALETTE["blue_secondary"], PALETTE["white"],
                                 PALETTE["red_2"], PALETTE["red_strong"]]),
}
for _name, _cm in CMAPS.items():
    if _name not in matplotlib.colormaps:
        matplotlib.colormaps.register(_cm, name=_name)


def categorical_colors(n: int) -> list[tuple[float, float, float]]:
    """``n`` màu phân loại từ bảng màu skill (thay ``tab10/tab20``).

    Lượt đầu dùng màu gốc; mỗi lượt sau pha thêm trắng để vẫn cùng họ màu nhưng phân biệt được.
    """
    base = [PALETTE[c] for c in ("blue_main", "red_strong", "teal", "violet", "green_3",
                                 "neutral_dark", "blue_secondary", "red_2")]
    out = []
    for i in range(n):
        rgb = np.array(to_rgb(base[i % len(base)]))
        mix = 0.4 * (i // len(base)) / max(1, (n - 1) // len(base))
        out.append(tuple(rgb + (1 - rgb) * mix))
    return out


# ---------------------------------------------------------------------------
# Style và bố cục
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FigureStyle:
    """Cỡ chữ/viền theo skill: hình phân tích gọn ``font_size`` 15–16, ``axes_linewidth`` 2."""
    font_size: int = 15
    axes_linewidth: float = 2.0
    use_tex: bool = False   # mathtext đủ cho nhãn; chỉ bật khi đã cài LaTeX
    font_family: tuple[str, ...] = ("Arial", "Helvetica", "DejaVu Sans", "sans-serif")


_STYLE_APPLIED: FigureStyle | None = None


def apply_publication_style(style: FigureStyle | None = None) -> None:
    """Thiết lập rcParams: bỏ viền trên/phải, legend không khung, font hỗ trợ tiếng Việt."""
    global _STYLE_APPLIED
    s = style or FigureStyle()
    fs = s.font_size
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": list(s.font_family),
        "text.usetex": s.use_tex, "mathtext.fontset": "dejavusans",
        "font.size": fs, "axes.titlesize": fs, "axes.titleweight": "normal",
        "axes.labelsize": fs - 1, "legend.fontsize": fs - 3, "legend.title_fontsize": fs - 2,
        "xtick.labelsize": fs - 2, "ytick.labelsize": fs - 2, "figure.titlesize": fs + 1,
        "axes.linewidth": s.axes_linewidth, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": s.axes_linewidth * 0.75, "ytick.major.width": s.axes_linewidth * 0.75,
        "xtick.major.size": 5, "ytick.major.size": 5,
        "axes.prop_cycle": matplotlib.cycler(color=DEFAULT_COLORS),
        "axes.edgecolor": PALETTE["ink"], "axes.labelcolor": PALETTE["ink"],
        "xtick.color": PALETTE["ink"], "ytick.color": PALETTE["ink"], "text.color": PALETTE["ink"],
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False,
        "axes.grid": False, "lines.linewidth": 2.0, "lines.markersize": 5,
        "errorbar.capsize": 3, "image.cmap": "pub_blues",
        "boxplot.medianprops.color": PALETTE["ink"],
    })
    _STYLE_APPLIED = s


def panel_label(ax: plt.Axes, label: str) -> None:
    """Nhãn panel (a), (b), ... ở góc trên trái."""
    ax.text(-0.12, 1.06, f"({label})", transform=ax.transAxes, fontweight="bold",
            va="bottom", ha="left", gid="panel_label")


def create_subplots(nrows: int = 1, ncols: int = 1, figsize: tuple[float, float] | None = None,
                    **kwargs) -> tuple[plt.Figure, np.ndarray]:
    """Tạo lưới subplot (đã áp style xuất bản), trả mảng axes 1 chiều."""
    if _STYLE_APPLIED is None:
        apply_publication_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (5 * ncols, 3.6 * nrows),
                             squeeze=False, **kwargs)
    return fig, axes.ravel()


def legend_panel(ax: plt.Axes, handles, labels, **kwargs) -> None:
    """Panel chỉ chứa legend (skill: tách legend khỏi panel dữ liệu khi legend lớn)."""
    ax.set_axis_off()
    ax.legend(handles, labels, loc=kwargs.pop("loc", "center"), **kwargs)


# ---------------------------------------------------------------------------
# Hoàn thiện và xuất
# ---------------------------------------------------------------------------

_SUPPORTED_FORMATS = {"pdf", "svg", "eps", "png", "jpg", "jpeg", "tif", "tiff"}


def _split_words(text: str) -> list[str]:
    """Tách theo khoảng trắng nhưng giữ nguyên cụm mathtext ``$...$``."""
    words, buf, in_math = [], [], False
    for token in text.split(" "):
        buf.append(token)
        in_math ^= token.count("$") % 2 == 1
        if not in_math:
            words.append(" ".join(buf))
            buf = []
    if buf:
        words.append(" ".join(buf))
    return words


def _wrap_to_width(text_obj, max_px: float, renderer) -> None:
    text = text_obj.get_text()
    if not text or "\n" in text:
        return
    width = text_obj.get_window_extent(renderer).width
    if width <= max_px:
        return
    words = _split_words(text)
    n_chars = max(10, int(len(text) * max_px / width))
    lines, cur = [], ""
    for wd in words:
        cand = f"{cur} {wd}".strip()
        if cur and len(cand) > n_chars:
            lines.append(cur)
            cur = wd
        else:
            cur = cand
    lines.append(cur)
    text_obj.set_text("\n".join(lines))


def wrap_titles(fig: plt.Figure) -> None:
    """Xuống dòng tiêu đề axes/figure khi rộng hơn ô chứa (cỡ chữ lớn của skill dễ tràn)."""
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        ext = ax.get_window_extent(renderer)
        for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label):
            _wrap_to_width(t, ext.width * 1.05, renderer)
        ylab = ax.yaxis.label   # nhãn dọc: so chiều cao chữ (bbox xoay) với chiều cao panel
        if ylab.get_text() and "\n" not in ylab.get_text() and ylab.get_window_extent(renderer).height > ext.height * 1.02:
            rot = ylab.get_rotation()
            ylab.set_rotation(0)
            _wrap_to_width(ylab, ext.height, renderer)
            ylab.set_rotation(rot)
    if fig._suptitle is not None:
        _wrap_to_width(fig._suptitle, fig.bbox.width * 0.95, renderer)


def _tidy_log_axes(fig: plt.Figure) -> None:
    """Trục log có tick chính đặt tay: ẩn nhãn tick phụ (tránh chồng chữ ở cỡ chữ lớn)."""
    from matplotlib.ticker import FixedLocator, NullFormatter
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "log" and isinstance(axis.get_major_locator(), FixedLocator):
                axis.set_minor_formatter(NullFormatter())


def _place_panel_labels(fig: plt.Figure) -> None:
    """Đẩy nhãn (a), (b)... ra mép trái thật của panel (gồm nhãn trục y) để không đè chữ."""
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        labels = [t for t in ax.texts if t.get_gid() == "panel_label"]
        if not labels:
            continue
        for t in labels:
            t.set_visible(False)
        left_px = ax.get_tightbbox(renderer).x0
        for t in labels:
            t.set_visible(True)
        left_ax = ax.transAxes.inverted().transform((left_px, 0))[0]
        for t in labels:
            x, y = t.get_position()
            t.set_position((min(x, left_ax), y))


def finalize_figure(fig: plt.Figure, out_path: str | Path | Sequence[str | Path],
                    formats: Sequence[str] | None = None, dpi: int = 300, close: bool = True,
                    pad: float = 1.0, **kwargs) -> list[Path]:
    """Hoàn thiện (xuống dòng tiêu đề + ``tight_layout``) và lưu hình.

    ``out_path`` là một đường dẫn (định dạng lấy từ ``formats``, đuôi file, hoặc mặc định pdf/svg/eps)
    hoặc danh sách đường dẫn có đuôi (ví dụ PNG và PDF ở hai thư mục khác nhau).
    """
    if isinstance(out_path, (str, Path)):
        base = Path(out_path)
        if formats is None:
            formats = [base.suffix.lstrip(".")] if base.suffix else ["pdf", "svg", "eps"]
        stem = base.with_suffix("") if base.suffix else base
        targets = [stem.with_suffix(f".{f.lower().lstrip('.')}") for f in formats]
    else:
        targets = [Path(p) for p in out_path]
    for p in targets:
        if p.suffix.lstrip(".").lower() not in _SUPPORTED_FORMATS:
            raise ValueError(f"Định dạng không hỗ trợ: {p.suffix} (chỉ {sorted(_SUPPORTED_FORMATS)})")
    _tidy_log_axes(fig)
    for _ in range(2):   # đo lại sau khi dàn trang vì tight_layout làm panel nhỏ đi
        wrap_titles(fig)
        if not fig.get_constrained_layout():
            fig.tight_layout(pad=pad)
    _place_panel_labels(fig)
    kwargs.setdefault("bbox_inches", "tight")
    kwargs.setdefault("pad_inches", 0.05)
    kwargs.setdefault("facecolor", "white")
    for p in targets:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, **kwargs)
    if close:
        plt.close(fig)
    return targets


# ---------------------------------------------------------------------------
# Helper vẽ
# ---------------------------------------------------------------------------

def make_grouped_bar(ax: plt.Axes, categories: Sequence[str], series: Sequence[Sequence[float]],
                     labels: Sequence[str], ylabel: str | None = "Value",
                     colors: Sequence[str] | None = None, annotate: bool = False,
                     errors: Sequence[Sequence[float]] | None = None, hatches: Sequence[str] | None = None,
                     bottom: float = 0.0, width: float = 0.8, fmt: str = "{:.2f}", **bar_kwargs):
    """Cột nhóm: mỗi phần tử ``series`` là một nhóm (độ dài = số ``categories``). Trả BarContainer cuối."""
    data = np.atleast_2d(np.asarray(series, dtype=float))
    if data.shape[1] != len(categories):
        raise ValueError(f"Mỗi series phải có {len(categories)} giá trị, nhận {data.shape[1]}")
    if len(labels) != data.shape[0]:
        raise ValueError("Số nhãn phải bằng số series")
    colors = list(colors) if colors is not None else DEFAULT_COLORS
    x = np.arange(len(categories))
    w = width / data.shape[0]
    style = {**BAR_EDGE, **bar_kwargs}
    bars = None
    for j, (vals, lab) in enumerate(zip(data, labels)):
        err = None if errors is None else np.asarray(errors[j], dtype=float)
        bars = ax.bar(x + (j - (data.shape[0] - 1) / 2) * w, vals - bottom, w, bottom=bottom, label=lab,
                      color=colors[j % len(colors)], yerr=err,
                      hatch=None if hatches is None else hatches[j % len(hatches)], **style)
        if annotate:
            annotate_bars(ax, bars, fmt=fmt)
    ax.set_xticks(x, list(categories))
    if ylabel:
        ax.set_ylabel(ylabel)
    return bars


def annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.2f}", fontsize: float = 10, padding: float = 3) -> None:
    """Ghi giá trị lên đầu mỗi cột."""
    ax.bar_label(bars, labels=[fmt.format(b.get_height() + b.get_y()) for b in bars],
                 fontsize=fontsize, padding=padding)


def make_trend(ax: plt.Axes, x, y_series: Sequence, labels: Sequence[str | None],
               colors: Sequence[str] | None = None, ylabel: str | None = None, xlabel: str | None = None,
               show_shadow: bool = True, lower: Sequence | None = None, upper: Sequence | None = None,
               shadow_alpha: float = 0.18, **line_kwargs) -> list:
    """Nhiều đường xu hướng; dải bất định từ ``lower/upper`` (nếu có) khi ``show_shadow``."""
    x = np.asarray(x)
    colors = list(colors) if colors is not None else DEFAULT_COLORS
    lines = []
    for j, (y, lab) in enumerate(zip(y_series, labels)):
        y = np.asarray(y, dtype=float)
        if y.shape != x.shape:
            raise ValueError(f"Series {j} có độ dài {y.size}, cần {x.size}")
        c = colors[j % len(colors)]
        if show_shadow and lower is not None and upper is not None:
            ax.fill_between(x, np.asarray(lower[j], dtype=float), np.asarray(upper[j], dtype=float),
                            color=c, alpha=shadow_alpha, lw=0)
        lines += ax.plot(x, y, color=c, label=lab, **line_kwargs)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    return lines


def make_scatter(ax: plt.Axes, x, y, label: str | None = None, color: str | None = None,
                 size: float = 50, alpha: float = 0.7, **kwargs):
    """Scatter một nhóm điểm."""
    x, y = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    if x.size != y.size:
        raise ValueError("x và y phải cùng độ dài")
    return ax.scatter(x, y, s=size, alpha=alpha, color=color or PALETTE["blue_main"], label=label,
                      linewidths=0, **kwargs)


def make_heatmap(ax: plt.Axes, matrix: np.ndarray, labels: list[str] | None = None,
                 cmap: str = "pub_div", vmin: float | None = -1, vmax: float | None = 1,
                 cbar_label: str | None = None, tick_step: int = 1, x_labels: list[str] | None = None,
                 y_labels: list[str] | None = None, annotate: bool = False, fmt: str = "{:.2f}",
                 annot_fontsize: float = 8, tick_fontsize: float | None = 6, colorbar: bool = True,
                 rotation: float = 90):
    """Heatmap có colorbar (colormap mặc định lấy từ PALETTE). Trả ``AxesImage``."""
    mat = np.asarray(matrix, dtype=float)
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    xl = x_labels if x_labels is not None else labels
    yl = y_labels if y_labels is not None else labels
    if xl is not None:
        ticks = np.arange(0, len(xl), tick_step)
        ax.set_xticks(ticks, [xl[i] for i in ticks], rotation=rotation, fontsize=tick_fontsize,
                      ha="right" if 0 < rotation < 90 else "center")
    if yl is not None:
        ticks = np.arange(0, len(yl), tick_step)
        ax.set_yticks(ticks, [yl[i] for i in ticks], fontsize=tick_fontsize)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    if annotate:
        lo, hi = im.get_clim()
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isfinite(mat[i, j]):
                    frac = (mat[i, j] - lo) / (hi - lo) if hi > lo else 0
                    dark = abs(frac - 0.5) > 0.3 if cmap == "pub_div" else frac > 0.6
                    ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=annot_fontsize,
                            color="white" if dark else PALETTE["ink"])
    if colorbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.outline.set_visible(False)
        if cbar_label:
            cb.set_label(cbar_label)
    return im
