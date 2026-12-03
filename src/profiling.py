"""Bước (2) — Hồ sơ dữ liệu (data profiling): chất lượng, độ phủ, tính nhất quán."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def ohlc_violation_mask(df: pd.DataFrame, tol: float = 1e-9) -> pd.Series:
    """True nếu high < max(open, close, low) hoặc low > min(open, close, high)."""
    prices = df[list(config.PRICE_COLUMNS)]
    upper = prices[["open", "close", "low"]].max(axis=1)
    lower = prices[["open", "close", "high"]].min(axis=1)
    return (df["high"] < upper - tol) | (df["low"] > lower + tol)


def _simple_returns(df: pd.DataFrame) -> pd.Series:
    ordered = df.sort_values(["symbol", "time"])
    close = ordered["close"].where(ordered["close"] > 0)
    prev = close.groupby(ordered["symbol"]).shift(1)
    return (close / prev - 1).reindex(df.index)


def profile_long_table(df: pd.DataFrame, name: str) -> dict[str, object]:
    """Các chỉ số chất lượng cho một bảng OHLCV dạng long (có hoặc không có cột symbol)."""
    has_symbol = "symbol" in df.columns
    key = ["symbol", "time"] if has_symbol else ["time"]
    price_cols = [c for c in config.PRICE_COLUMNS if c in df.columns]
    prof: dict[str, object] = {
        "file": name,
        "n_rows": len(df),
        "n_symbols": int(df["symbol"].nunique()) if has_symbol else 1,
        "start": df["time"].min(),
        "end": df["time"].max(),
        "n_missing_cells": int(df.isna().sum().sum()),
        "n_duplicate_keys": int(df.duplicated(key).sum()),
        "n_unparsed_dates": int(df["time"].isna().sum()),
        "n_weekend_rows": int((df["time"].dt.day_of_week >= 5).sum()),
        "n_nonpositive_price": int((df[price_cols] <= 0).any(axis=1).sum()),
        "n_ohlc_violation": int(ohlc_violation_mask(df).sum()) if len(price_cols) == 4 else 0,
        "n_zero_volume": int((df["volume"] == 0).sum()) if "volume" in df else 0,
        "n_negative_volume": int((df["volume"] < 0).sum()) if "volume" in df else 0,
    }
    if has_symbol:
        ret = _simple_returns(df)
        prof["n_return_beyond_7pct"] = int((ret.abs() > config.PRICE_LIMIT_HOSE + 0.005).sum())
        prof["n_return_beyond_20pct"] = int((ret.abs() > config.HARD_OUTLIER_RETURN).sum())
    return prof


def profile_wide_table(df: pd.DataFrame, name: str) -> dict[str, object]:
    """Chỉ số chất lượng cho bảng giá dạng wide."""
    values = df.drop(columns="time")
    return {
        "file": name, "n_rows": len(df), "n_symbols": values.shape[1],
        "start": df["time"].min(), "end": df["time"].max(),
        "n_missing_cells": int(values.isna().sum().sum()),
        "n_duplicate_keys": int(df.duplicated("time").sum()),
        "n_unparsed_dates": int(df["time"].isna().sum()),
        "n_weekend_rows": int((df["time"].dt.day_of_week >= 5).sum()),
        "n_nonpositive_price": int((values <= 0).sum().sum()),
    }


def profile_all(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bảng hồ sơ tổng quan cho mọi file thô."""
    rows = []
    for name, df in raw.items():
        if "symbol" in df.columns or name == "vnindex_ohlcv":
            rows.append(profile_long_table(df, name))
        else:
            rows.append(profile_wide_table(df, name))
    return pd.DataFrame(rows)


def coverage_by_symbol(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Độ phủ theo mã so với lịch giao dịch chuẩn (VN-Index).

    ``n_expected`` là số phiên của lịch nằm trong [ngày đầu, ngày cuối] của mã;
    ``max_gap`` là số phiên lịch lớn nhất giữa hai quan sát liên tiếp.
    """
    if df.empty:
        return pd.DataFrame(columns=["symbol", "first", "last", "n_obs", "n_expected",
                                     "n_missing_days", "coverage", "max_gap",
                                     "n_off_calendar", "n_zero_volume", "n_nonpositive_close"])
    cal = pd.DatetimeIndex(calendar).sort_values().unique()
    rows = []
    for sym, g in df.groupby("symbol", sort=True):
        times = pd.DatetimeIndex(g["time"]).sort_values()
        first, last = times[0], times[-1]
        in_window = cal[(cal >= first) & (cal <= last)]
        on_cal = times[times.isin(cal)]
        pos = cal.get_indexer(on_cal)
        max_gap = int(np.diff(pos).max()) if pos.size > 1 else 0
        n_exp = len(in_window)
        rows.append({
            "symbol": sym, "first": first.date(), "last": last.date(), "n_obs": len(times),
            "n_expected": n_exp, "n_missing_days": int(n_exp - len(on_cal)),
            "coverage": len(on_cal) / n_exp if n_exp else np.nan,
            "max_gap": max_gap, "n_off_calendar": int((~times.isin(cal)).sum()),
            "n_zero_volume": int((g["volume"] == 0).sum()),
            "n_nonpositive_close": int((g["close"] <= 0).sum()),
        })
    return pd.DataFrame(rows)


def cross_file_consistency(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str,
                           tol: float = 1e-6) -> dict[str, object]:
    """So sánh giá trị của hai bảng long trên phần giao (symbol, time)."""
    merged = a.merge(b, on=["symbol", "time"], suffixes=("_a", "_b"))
    out: dict[str, object] = {"pair": f"{name_a} vs {name_b}", "n_overlap_rows": len(merged),
                              "n_overlap_symbols": int(merged["symbol"].nunique())}
    for col in ("open", "high", "low", "close", "volume"):
        if f"{col}_a" in merged and f"{col}_b" in merged:
            out[f"n_mismatch_{col}"] = int(((merged[f"{col}_a"] - merged[f"{col}_b"]).abs() > tol).sum())
    return out


def wide_to_long(wide: pd.DataFrame, value_name: str = "close") -> pd.DataFrame:
    r"""Chuyển bảng wide (time $\times$ mã) sang long, bỏ ô trống."""
    return (wide.melt(id_vars="time", var_name="symbol", value_name=value_name)
            .dropna(subset=[value_name]).reset_index(drop=True))


def return_magnitude_histogram(df: pd.DataFrame) -> pd.DataFrame:
    r"""Phân bố |thay đổi giá ngày| theo các khoảng quanh biên độ $\pm 7\%$."""
    ret = _simple_returns(df).abs().dropna()
    bins = [0, 0.03, 0.05, 0.065, 0.0675, 0.0705, 0.075, 0.10, 0.15, 0.20, np.inf]
    labels = ["[0,3%]", "(3,5%]", "(5,6.5%]", "(6.5,6.75%]", "(6.75,7.05%]", "(7.05,7.5%]",
              "(7.5,10%]", "(10,15%]", "(15,20%]", ">20%"]
    counts = pd.cut(ret, bins=bins, labels=labels, include_lowest=True).value_counts().reindex(labels)
    return pd.DataFrame({"bin": labels, "count": counts.to_numpy(),
                         "share_pct": (counts / counts.sum() * 100).to_numpy()})
