"""Hằng số, nhãn, màu và tiện ích dùng chung của các bước EASE."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config
from ..plotting import PALETTE, apply_publication_style
from ..reporting import ReportWriter


DATASET_VI: dict[str, str] = {
    "daily_raw": "Lợi suất ngày (gốc)",
    "weekly": "Lợi suất tuần (gốc)",
}
MAIN_DATASET = "daily_raw"
DATASET_COLORS = {"daily_raw": PALETTE["blue_main"], "weekly": PALETTE["teal"]}
METHOD_COLORS = {"ease": PALETTE["blue_main"], "ica_lingam": PALETTE["teal"],
                 "pairwise_lingam": PALETTE["violet"], "rank_pc": PALETTE["red_strong"],
                 "random": PALETTE["neutral_dark"]}
ALPHA_COLORS = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["violet"]]
NUS = tuple(np.round(np.arange(0.2, 0.71, 0.05), 2))      # lưới số mũ nu như bài báo
CACHE_VERSION = "2"       # tăng khi thuật toán mô phỏng/benchmark đổi kết quả (là một phần khoá đệm)
ORDER_SEP = r" $\to$ "     # nối thứ tự nhân quả trong bảng/hình (mathtext)
NU_LABEL = r"Số mũ $\nu$ (k = $\lfloor n^{\nu} \rfloor$)"

# Ngành (chỉ để diễn giải; mã không có trong danh sách hiển thị "Khác")
SECTOR_VI: dict[str, str] = {
    **dict.fromkeys(["ACB", "BID", "CTG", "EIB", "HDB", "LPB", "MBB", "MSB", "SHB", "STB", "TCB",
                     "TPB", "VCB", "VIB", "VPB"], "Ngân hàng"),
    **dict.fromkeys(["SSI", "VCI", "HCM", "VND", "FTS", "CTS", "BSI"], "Chứng khoán"),
    **dict.fromkeys(["DXG", "DIG", "KBC", "NVL", "VHM", "VIC", "VRE", "KDH", "PDR", "CII", "HDC",
                     "IJC", "TCH", "DXS"], "Bất động sản & hạ tầng"),
    **dict.fromkeys(["HPG", "HSG", "NKG"], "Thép"),
    **dict.fromkeys(["VNM", "MSN", "SAB", "KDC"], "Hàng tiêu dùng"),
    **dict.fromkeys(["GAS", "PLX", "PVD", "POW", "GEG"], "Năng lượng"),
    "FPT": "Công nghệ", "MWG": "Bán lẻ", "FRT": "Bán lẻ", "HAG": "Nông nghiệp", "GEX": "Thiết bị điện",
    "VJC": "Hàng không", "HVN": "Hàng không", "GVR": "Cao su",
}


def make_writer() -> ReportWriter:
    apply_publication_style()
    return ReportWriter(*config.report_dirs("ease"))


def _w(writer: ReportWriter | None) -> ReportWriter:
    apply_publication_style()
    return writer or make_writer()


def _vn_returns(processed: dict[str, pd.DataFrame]) -> pd.Series:
    vn = processed["vnindex"]
    return vn.set_index(pd.DatetimeIndex(vn["time"]))["logret"].dropna().rename("VNINDEX")


def _band(ax: plt.Axes, x, mid, lo, hi, color: str, label: str | None = None, marker: str = "o") -> None:
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(x, mid, marker=marker, ms=3.5, color=color, label=label)


def _math_vars(text: str) -> str:
    r"""'X1' $\to$ '$X_1$' (font Arial không có chữ số chỉ số dưới Unicode)."""
    import re
    return re.sub(r"X(\d)", r"$X_\1$", text)
