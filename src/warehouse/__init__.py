r"""Kho dữ liệu DuckDB cho dữ liệu HOSE: staging $\to$ core (dim/fact) $\to$ mart.

Thư mục ``sql/`` chứa các câu lệnh SQL thuần, chạy theo thứ tự tên file:

* ``01_staging``: đọc CSV thô (``stg_ohlcv_long``, ``stg_vnindex``), ép kiểu, gắn nguồn.
* ``02_core``: mô hình sao: ``dim_date`` (lịch giao dịch), ``dim_symbol``, ``fact_price_daily``
  (giá sạch), ``fact_return_daily`` (lợi suất + cờ chất lượng), ``fact_vnindex_daily``.
* ``03_mart``: bảng phục vụ phân tích (lợi suất ngày/tuần/tháng, thanh khoản, phiên chạm trần/sàn).

Logic trùng với ``src.preprocessing.run_preprocessing`` (bản pandas) và được đối chiếu trong
``test/test_warehouse.py``. Hằng số (biên độ, tick, số ngày tối thiểu) truyền từ ``config`` qua
biến DuckDB (``SET VARIABLE``), không lặp lại trong SQL.
"""
from __future__ import annotations

import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .. import config

LAYERS = ("01_staging", "02_core", "03_mart")
DB_NAME = "hose.duckdb"


def default_db_path() -> Path:
    return config.DATA_WAREHOUSE / DB_NAME


def sql_files(sql_dir: Path | None = None) -> list[Path]:
    """Các file SQL theo đúng thứ tự chạy (tầng, rồi tên file)."""
    root = Path(sql_dir or config.SQL_DIR)
    return [f for layer in LAYERS for f in sorted((root / layer).glob("*.sql"))]


def _raw_paths(raw_dir: Path | None) -> dict[str, Path]:
    raw_dir = Path(raw_dir or config.DATA_RAW)
    return {name: raw_dir / config.RAW_FILES[name]
            for name in (*config.LONG_SOURCE_PRIORITY, "vnindex_ohlcv")}


def _variables(raw: dict[str, Path]) -> dict[str, object]:
    longs = [n for n in config.LONG_SOURCE_PRIORITY if raw[n].exists()]
    if not longs:
        raise FileNotFoundError("Không có file OHLCV dạng long nào trong thư mục dữ liệu thô")
    return {
        "long_files": [raw[n].as_posix() for n in longs],
        "long_sources": [{"name": n, "file": raw[n].name, "rank": r}
                         for r, n in enumerate(config.LONG_SOURCE_PRIORITY) if n in longs],
        "vnindex_file": raw["vnindex_ohlcv"].as_posix(),
        "price_limit": config.PRICE_LIMIT_HOSE, "limit_slack": 0.005, "price_tick": config.PRICE_TICK,
        "hard_outlier": config.HARD_OUTLIER_RETURN,
        "near_limit_up": float(np.log1p(config.NEAR_LIMIT_RETURN)),
        "near_limit_down": float(np.log1p(-config.NEAR_LIMIT_RETURN)),
        "min_days_week": 3, "min_days_month": 15,
    }


def _sql_literal(value: object) -> str:
    r"""Giá trị Python $\to$ biểu thức SQL (số, chuỗi, danh sách, struct)."""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(float(value)) if isinstance(value, float) else str(value)
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, dict):
        return "{" + ", ".join(f"'{k}': {_sql_literal(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_sql_literal(v) for v in value) + "]"
    raise TypeError(f"Không chuyển được sang SQL: {value!r}")


def _is_stale(db: Path, inputs: list[Path]) -> bool:
    if not db.exists():
        return True
    built = db.stat().st_mtime
    return any(p.exists() and p.stat().st_mtime > built for p in inputs)


def build_warehouse(db_path: Path | None = None, raw_dir: Path | None = None, force: bool = False,
                    sql_dir: Path | None = None) -> Path:
    """Dựng (hoặc giữ nguyên nếu còn mới) kho DuckDB từ CSV thô.

    Chỉ dựng lại khi ``force``, khi chưa có file DB, hoặc khi một file CSV thô / file SQL mới hơn DB.
    Ghi vào file tạm rồi ``os.replace`` nên DB cũ vẫn dùng được nếu quá trình bị ngắt.
    """
    db = Path(db_path or default_db_path())
    raw = _raw_paths(raw_dir)
    files = sql_files(sql_dir)
    if not force and not _is_stale(db, [*raw.values(), *files]):
        return db
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_name(db.name + ".tmp")
    for leftover in (tmp, tmp.with_name(tmp.name + ".wal")):
        leftover.unlink(missing_ok=True)
    con = duckdb.connect(tmp.as_posix())
    try:
        for name, value in _variables(raw).items():
            con.execute(f"SET VARIABLE {name} = {_sql_literal(value)}")
        for f in files:
            con.execute(f.read_text(encoding="utf-8"))
        con.execute("CHECKPOINT")
    finally:
        con.close()
    os.replace(tmp, db)
    return db


def connect(db_path: Path | None = None, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    """Kết nối tới kho (dựng trước nếu chưa có)."""
    db = build_warehouse(db_path) if db_path is None else Path(db_path)
    return duckdb.connect(db.as_posix(), read_only=read_only)


def query(sql: str, params: list | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """Chạy một câu SELECT trên kho, trả DataFrame."""
    with connect(db_path) as con:
        return con.execute(sql, params or []).df()


def _wide(long: pd.DataFrame) -> pd.DataFrame:
    wide = long.pivot(index="time", columns="symbol", values="logret").sort_index()
    wide.index = pd.DatetimeIndex(wide.index, name="time")
    wide.columns.name = "symbol"
    return wide.sort_index(axis=1)


PANEL_COLUMNS = ["symbol", "time", "open", "high", "low", "close", "volume", "exchange", "source",
                 "flag_ohlc_repaired", "flag_no_trade", "gap", "simple_ret", "logret_raw",
                 "flag_beyond_limit", "flag_hard_outlier", "flag_post_gap", "logret"]


def load_processed(db_path: Path | None = None, rebuild: bool = False) -> dict[str, pd.DataFrame]:
    """Dữ liệu đã tiền xử lý từ kho, cùng cấu trúc với ``src.eda.steps_data.load_processed``.

    Khác biệt duy nhất: ma trận lợi suất tuần/tháng chỉ chứa các kỳ có ít nhất một giá trị
    (``resample`` của pandas giữ cả hàng toàn NaN); các bước phân tích đều ``dropna`` nên kết quả như nhau.
    """
    db = build_warehouse(db_path, force=rebuild) if db_path is None or rebuild else Path(db_path)
    with duckdb.connect(db.as_posix(), read_only=True) as con:
        panel = con.execute("""
            SELECT p.symbol, p.time, p.open, p.high, p.low, p.close, p.volume, p.exchange, p.source,
                   p.flag_ohlc_repaired, p.flag_no_trade, r.gap, r.simple_ret, r.logret_raw,
                   r.flag_beyond_limit, r.flag_hard_outlier, r.flag_post_gap, r.logret
            FROM fact_price_daily AS p JOIN fact_return_daily AS r USING (symbol, time)
            ORDER BY p.symbol, p.time""").df()
        vn = con.execute("SELECT * FROM fact_vnindex_daily ORDER BY time").df()
        daily, weekly, monthly = (con.execute(f"SELECT symbol, time, logret FROM {t}").df()
                                  for t in ("mart_returns_daily", "mart_returns_weekly", "mart_returns_monthly"))
    panel["time"] = pd.to_datetime(panel["time"])
    panel["volume"] = panel["volume"].astype("int64")
    for col in ("symbol", "exchange"):
        panel[col] = panel[col].astype("string")
    vn["time"] = pd.to_datetime(vn["time"])
    vn["volume"] = vn["volume"].astype("int64")
    return {"panel": panel[PANEL_COLUMNS], "vnindex": vn.set_index("time", drop=False),
            "returns_daily": _wide(daily), "returns_weekly": _wide(weekly), "returns_monthly": _wide(monthly)}


def ease_universe(n_stocks: int = config.EASE_N_STOCKS, start: pd.Timestamp = config.EASE_START,
                  max_missing: float = config.EASE_MAX_MISSING, db_path: Path | None = None) -> pd.DataFrame:
    """Quy tắc chọn mã của ``src.ease.steps_data.select_universe`` viết bằng SQL.

    Mã có lợi suất đầu tiên trước ``start`` + 7 ngày và tỷ lệ ngày thiếu (trên lịch các ngày mà ma trận
    lợi suất ngày có từ ``start``) không quá ``max_missing``; xếp theo giá trị giao dịch trung vị từ ``start``.
    """
    sql = """
    WITH days AS (SELECT DISTINCT time FROM mart_returns_daily WHERE time >= $start),
    stats AS (
        SELECT s.symbol,
               (SELECT min(time) FROM mart_returns_daily m WHERE m.symbol = s.symbol) AS first_return,
               1 - count(r.time)::DOUBLE / (SELECT count(*) FROM days) AS missing_share
        FROM (SELECT DISTINCT symbol FROM mart_returns_daily) s
        LEFT JOIN mart_returns_daily r ON r.symbol = s.symbol AND r.time >= $start
        GROUP BY s.symbol),
    eligible AS (
        SELECT * FROM stats
        WHERE first_return <= $start + INTERVAL 7 DAY AND missing_share <= $max_missing),
    liq AS (
        SELECT l.symbol, median(l.traded_value) AS tv
        FROM mart_liquidity l JOIN eligible e USING (symbol)
        WHERE l.time >= $start GROUP BY l.symbol)
    SELECT e.symbol, liq.tv / 1e6 AS median_traded_value_bn, e.missing_share, e.first_return
    FROM eligible e JOIN liq USING (symbol)
    ORDER BY liq.tv DESC, e.symbol
    LIMIT $n
    """
    with connect(db_path) as con:
        out = con.execute(sql, {"start": pd.Timestamp(start).date(), "max_missing": float(max_missing),
                                "n": int(n_stocks)}).df()
    out["first_return"] = pd.to_datetime(out["first_return"]).dt.date
    return out


def price_limit_hits(symbols: list[str], start: pd.Timestamp = config.EASE_START,
                     db_path: Path | None = None) -> pd.DataFrame:
    """Phiên chạm trần/sàn (mart ``mart_price_limit_hits``) của các mã, từ ``start``."""
    with connect(db_path) as con:
        out = con.execute("SELECT * FROM mart_price_limit_hits WHERE symbol IN (SELECT unnest($s)) "
                          "AND time >= $start ORDER BY symbol, time",
                          {"s": list(symbols), "start": pd.Timestamp(start).date()}).df()
    out["time"] = pd.to_datetime(out["time"])
    return out


__all__ = ["LAYERS", "build_warehouse", "connect", "default_db_path", "ease_universe", "load_processed",
           "price_limit_hits", "query", "sql_files"]
