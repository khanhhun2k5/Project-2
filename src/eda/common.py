"""Tiện ích dùng chung của các bước EDA: ghi báo cáo, trục năm, lợi suất VN-Index, nhãn chuỗi/đuôi."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from .. import config
from ..plotting import apply_publication_style
from ..reporting import ReportWriter


StepResult = dict[str, pd.DataFrame]


def _writer(writer: ReportWriter | None) -> ReportWriter:
    apply_publication_style()
    return writer or ReportWriter(*config.report_dirs("eda"))


def _year_axis(ax: plt.Axes) -> None:
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _vn_returns(processed: dict[str, pd.DataFrame]) -> pd.Series:
    vn = processed["vnindex"]
    return vn.set_index(pd.DatetimeIndex(vn["time"]))["logret"].dropna()


SERIES_VI = {"daily": "Lợi suất ngày", "weekly": "Lợi suất tuần"}
SERIES = tuple(SERIES_VI)
TAIL_VI = {"left": "Đuôi trái (mất mát)", "right": "Đuôi phải (lợi nhuận)"}
