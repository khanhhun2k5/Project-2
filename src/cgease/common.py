r"""Hằng số, nhãn, màu và tiện ích dùng chung của quy trình CGEASE (Censored GARCH + EASE + SEM tuyến tính).

Module này KHÔNG import ``src.ease`` / ``src.eda`` ở mức module (tránh kéo cả gói báo cáo nặng và vòng import);
``load_cgease_data`` import lười ``src.ease.steps_data``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..filtering import price_limit_bounds
from ..plotting import PALETTE, apply_publication_style
from ..reporting import ReportWriter

CGEASE_CACHE_VERSION = "2"     # tăng khi thuật toán lọc/mô phỏng đổi kết quả (là một phần khoá đệm)
GAMMA_VMIN, GAMMA_VMAX = 0.5, 1.0     # thang màu chung của mọi heatmap Gamma^L (0.5 = độc lập tiệm cận)
ORDER_SEP = r" $\to$ "
NUS = tuple(float(v) for v in np.round(np.arange(0.2, 0.61, 0.05), 2))      # lưới số mũ nu của k = floor(n^nu)
NU_LABEL = r"Số mũ $\nu$ ($k=\lfloor n^{\nu}\rfloor$)"

DIST_VI: dict[str, str] = {"normal": "Normal", "t": r"Student-$t$", "ged": "GED"}
DIST_COLORS: dict[str, str] = {"normal": PALETTE["neutral_dark"], "t": PALETTE["blue_main"],
                               "ged": PALETTE["red_strong"]}
MODEL_VI: dict[str, str] = {"censored": "Kiểm duyệt", "plain": "Thường (không kiểm duyệt)"}

VARIANT_VI: dict[str, str] = {
    "cg_normal": "CGEASE Normal", "cg_t": r"CGEASE Student-$t$", "cg_ged": "CGEASE GED",
    "cg_tail": "CGEASE (đuôi trái từng mã)", "cg_bic": "CGEASE (BIC từng mã)", "cg_common": "CGEASE (một phân phối chung)",
    "plain_normal": "GARCH thường Normal", "plain_t": r"GARCH thường Student-$t$", "plain_ged": "GARCH thường GED",
    "raw_X": r"EASE trên $X$ gốc",
}
VARIANT_COLORS: dict[str, str] = {
    "cg_normal": PALETTE["neutral_dark"], "cg_t": PALETTE["blue_main"], "cg_ged": PALETTE["red_strong"],
    "cg_tail": PALETTE["teal"], "cg_bic": PALETTE["green_2"], "cg_common": PALETTE["violet"], "plain_normal": PALETTE["neutral"],
    "plain_t": PALETTE["blue_secondary"], "plain_ged": PALETTE["red_2"], "raw_X": PALETTE["ink"],
}
# >= 12 màu phân biệt được (đường nghiệm có tới 11 biến giải thích); lặp lại kèm kiểu nét khác nhau
COLOR_CYCLE: tuple[str, ...] = (PALETTE["blue_main"], PALETTE["teal"], PALETTE["violet"], PALETTE["red_strong"],
                                PALETTE["neutral_dark"], "#E08A2E", "#6B8E23", "#8C564B", "#D81B60", PALETTE["blue_secondary"],
                                "#00897B", "#B8A100")
LINE_STYLES: tuple[str, ...] = ("-", "--", "-.", ":")
SOLVER_VI: dict[str, str] = {"ista": "ISTA", "fista": "FISTA", "admm": "ADMM", "cd": "CD (tự cài)",
                             "sklearn_cd": "CD (sklearn)", "lars": "LARS"}
SOLVER_COLORS: dict[str, str] = {
    "ista": PALETTE["neutral_dark"], "fista": PALETTE["blue_main"], "admm": PALETTE["red_strong"],
    "cd": PALETTE["teal"], "sklearn_cd": PALETTE["violet"], "lars": PALETTE["highlight"],
}
METHOD_VI: dict[str, str] = {
    "cgease_normal": "CGEASE Normal", "cgease_t": r"CGEASE Student-$t$", "cgease_ged": "CGEASE GED",
    "cgease_tail": "CGEASE (đuôi trái)", "cgease_bic": "CGEASE (BIC)", "plain_normal": "GARCH thường Normal", "plain_t": r"GARCH thường $t$",
    "plain_ged": "GARCH thường GED", "ease_x": r"EASE trên $X$", "ease_oracle": r"EASE trên $Z$ thật",
    "ica_lingam": "ICA-LiNGAM", "pairwise_lingam": "Pairwise/Direct LiNGAM", "rank_pc": "Rank PC",
    "random": "Ngẫu nhiên",
}
METHOD_COLORS: dict[str, str] = {
    "cgease_normal": PALETTE["neutral_dark"], "cgease_t": PALETTE["blue_secondary"], "cgease_ged": PALETTE["red_2"],
    "cgease_tail": PALETTE["blue_main"], "cgease_bic": "#E08A2E", "plain_normal": PALETTE["neutral"], "plain_t": PALETTE["green_2"],
    "plain_ged": PALETTE["red_1"], "ease_x": PALETTE["teal"], "ease_oracle": PALETTE["green_3"],
    "ica_lingam": PALETTE["violet"], "pairwise_lingam": PALETTE["highlight"], "rank_pc": PALETTE["red_strong"],
    "random": PALETTE["ink"],
}


def limits() -> tuple[float, float]:
    r"""Ngưỡng log-return chạm sàn / trần $\pm 6.75\%$ (``config.NEAR_LIMIT_RETURN``)."""
    return price_limit_bounds(config.NEAR_LIMIT_RETURN)


def make_writer() -> ReportWriter:
    apply_publication_style()
    return ReportWriter(*config.report_dirs("cgease"))


def _w(writer: ReportWriter | None) -> ReportWriter:
    apply_publication_style()
    return writer or make_writer()


def load_cgease_data(processed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    r"""Ma trận lợi suất ngày gốc $n \times p$ (12 mã thanh khoản nhất, không thiếu) — cùng dữ liệu với EASE.

    Import lười ``src.ease.steps_data`` để import ``src.cgease`` không kéo cả gói ``src.ease``."""
    from ..ease.steps_data import build_datasets, select_universe
    symbols = select_universe(processed)["symbol"].tolist()
    return build_datasets(processed, symbols)["daily_raw"]
