"""Cấu hình chung: đường dẫn, hằng số thị trường và tham số phân tích."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .core.settings import RunSettings

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_REFERENCE = ROOT / "data" / "reference"
DATA_WAREHOUSE = ROOT / "data" / "warehouse"
SQL_DIR = ROOT / "sql"

REPORT_FIGURE = ROOT / "report" / "figure" / "eda"
REPORT_PDF = ROOT / "report" / "pdf" / "eda"
REPORT_TABLE = ROOT / "report" / "table" / "eda"

# Tên logic -> tên file trong data/raw
RAW_FILES: dict[str, str] = {
    "hose_ohlcv_long": "hose_ohlcv_long.csv",
    "extended_ohlcv_long": "extended_ohlcv_long.csv",
    "market_ohlcv_long": "market_ohlcv_long.csv",
    "vnindex_ohlcv": "vnindex_ohlcv.csv",
    "hose_close_wide": "hose_close_wide.csv",
}

# Thứ tự ưu tiên khi gộp các file dạng long (trùng (symbol, time) giữ nguồn đứng trước)
LONG_SOURCE_PRIORITY: tuple[str, ...] = (
    "hose_ohlcv_long",
    "extended_ohlcv_long",
    "market_ohlcv_long",
)

PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")

# Biên độ dao động giá ngày trên HOSE (±7%) trong suốt giai đoạn dữ liệu 2014–2026
PRICE_LIMIT_HOSE = 0.07
# Sai số làm tròn của giá điều chỉnh (đơn vị nghìn đồng, 2 chữ số thập phân)
PRICE_TICK = 0.01
# Mức thay đổi giá ngày tuyệt đối vượt mọi quy định (kể cả ±20% ngày đầu niêm yết) -> lỗi dữ liệu
HARD_OUTLIER_RETURN = 0.20
# Ngưỡng coi là "chạm trần/sàn" khi đo tỷ lệ phiên chạm biên độ
NEAR_LIMIT_RETURN = 0.0675

TRADING_DAYS_PER_YEAR = 252
MIN_OBS_DESCRIPTIVE = 250
MIN_OBS_TAIL = 750

# Ngày mùng 1 Tết Nguyên đán (âm lịch) 2015–2026
TET_DATES: tuple[pd.Timestamp, ...] = tuple(
    pd.Timestamp(d)
    for d in (
        "2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16",
        "2019-02-05", "2020-01-25", "2021-02-12", "2022-02-01",
        "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17",
    )
)

RANDOM_SEED = 20261202

# --- EASE (khám phá nhân quả đuôi nặng) -------------------------------------
REPORT_FIGURE_EASE = ROOT / "report" / "figure" / "ease"
REPORT_PDF_EASE = ROOT / "report" / "pdf" / "ease"
REPORT_TABLE_EASE = ROOT / "report" / "table" / "ease"
EASE_N_STOCKS = 12                       # số mã thanh khoản nhất có đủ dữ liệu
EASE_START = pd.Timestamp("2015-01-06")  # ngày bắt đầu chung của các mã
EASE_MAX_MISSING = 0.03                  # tỷ lệ ngày thiếu tối đa sau EASE_START
EASE_SEED = 20261203

# --- CGEASE (Censored GARCH + EASE + SEM tuyến tính) ------------------------
REPORT_FIGURE_CGEASE = ROOT / "report" / "figure" / "cgease"
REPORT_PDF_CGEASE = ROOT / "report" / "pdf" / "cgease"
REPORT_TABLE_CGEASE = ROOT / "report" / "table" / "cgease"
CGEASE_SEED = 20261204

# Cấu hình lần chạy hiện tại (CLI/notebook có thể sửa trường của đối tượng này)
RUN = RunSettings()
QUICK_ROOT = ROOT / "report" / "_quick"


def report_dirs(kind: str) -> tuple[Path, Path, Path]:
    """(figure, pdf, table) của ``"eda"``, ``"ease"`` hoặc ``"cgease"``; ``RUN.quick`` ghi vào ``report/_quick``."""
    dirs = {"eda": (REPORT_FIGURE, REPORT_PDF, REPORT_TABLE),
            "ease": (REPORT_FIGURE_EASE, REPORT_PDF_EASE, REPORT_TABLE_EASE),
            "cgease": (REPORT_FIGURE_CGEASE, REPORT_PDF_CGEASE, REPORT_TABLE_CGEASE)}[kind]
    if RUN.quick:
        return tuple(QUICK_ROOT / d.relative_to(ROOT / "report") for d in dirs)
    return dirs


def log_dir() -> Path:
    """Thư mục log và bảng thời gian của CLI."""
    return (QUICK_ROOT if RUN.quick else ROOT / "report") / "logs"


def ensure_output_dirs() -> None:
    """Tạo các thư mục đầu ra nếu chưa có."""
    for path in (DATA_INTERIM, DATA_PROCESSED, DATA_REFERENCE,
                 REPORT_FIGURE, REPORT_PDF, REPORT_TABLE):
        path.mkdir(parents=True, exist_ok=True)
