"""Bước (3) — Tiền xử lý: gộp nguồn, làm sạch giá, tính lợi suất, gắn cờ chất lượng."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


@dataclass
class PreprocessLog:
    """Nhật ký các thao tác tiền xử lý (số bản ghi bị ảnh hưởng ở mỗi bước)."""

    steps: list[dict[str, object]] = field(default_factory=list)

    def add(self, step: str, n_affected: int, note: str) -> None:
        self.steps.append({"step": step, "n_affected": int(n_affected), "note": note})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps, columns=["step", "n_affected", "note"])


def merge_long_sources(raw: dict[str, pd.DataFrame], log: PreprocessLog | None = None,
                       priority: tuple[str, ...] = config.LONG_SOURCE_PRIORITY) -> pd.DataFrame:
    """Gộp các file OHLCV dạng long; trùng (symbol, time) giữ bản ghi của nguồn ưu tiên hơn."""
    log = log or PreprocessLog()
    frames = []
    for rank, name in enumerate(priority):
        if name not in raw:
            continue
        df = raw[name].copy()
        df["source"] = name
        df["_rank"] = rank
        frames.append(df)
    if not frames:
        raise ValueError("Không có nguồn dữ liệu long nào để gộp")
    panel = pd.concat(frames, ignore_index=True)
    n_before = len(panel)
    panel = panel.dropna(subset=["symbol", "time"])
    log.add("drop_missing_key", n_before - len(panel), "Bỏ dòng thiếu symbol/time")
    exch = panel.dropna(subset=["exchange"]).groupby("symbol")["exchange"].first() \
        if "exchange" in panel else pd.Series(dtype="string")
    panel["exchange"] = panel["exchange"].fillna(panel["symbol"].map(exch)).fillna("HOSE") \
        if "exchange" in panel else "HOSE"
    n_before = len(panel)
    panel = (panel.sort_values(["symbol", "time", "_rank"])
             .drop_duplicates(["symbol", "time"], keep="first")
             .drop(columns="_rank").reset_index(drop=True))
    log.add("deduplicate_sources", n_before - len(panel),
            "Bỏ bản ghi trùng (symbol, time) giữa các file, giữ nguồn ưu tiên")
    return panel


def clean_prices(panel: pd.DataFrame, log: PreprocessLog | None = None) -> pd.DataFrame:
    r"""Làm sạch giá: giá $\leq$ 0 -> NaN, bỏ dòng mất giá đóng cửa, sửa high/low không nhất quán."""
    log = log or PreprocessLog()
    df = panel.copy()
    price_cols = list(config.PRICE_COLUMNS)
    nonpos = df[price_cols] <= 0
    log.add("nonpositive_price_to_nan", int(nonpos.any(axis=1).sum()),
            r"Giá $\leq$ 0 (lỗi nguồn) đặt thành NaN")
    df[price_cols] = df[price_cols].mask(nonpos)
    n_before = len(df)
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    log.add("drop_missing_close", n_before - len(df), "Bỏ phiên không có giá đóng cửa hợp lệ")
    # Điền open thiếu bằng close (phiên không có giao dịch thực)
    df["open"] = df["open"].fillna(df["close"])
    hi = df[price_cols].max(axis=1)
    lo = df[price_cols].min(axis=1)
    repaired = (df["high"].isna() | df["low"].isna()
                | (df["high"] < hi - 1e-9) | (df["low"] > lo + 1e-9))
    df["high"] = hi
    df["low"] = lo
    df["flag_ohlc_repaired"] = repaired.to_numpy()
    log.add("repair_ohlc", int(repaired.sum()), "Đặt high = max(O,H,L,C), low = min(O,H,L,C)")
    df["volume"] = df["volume"].clip(lower=0)
    df["flag_no_trade"] = (df["volume"] == 0).to_numpy()
    log.add("flag_no_trade", int(df["flag_no_trade"].sum()), "Gắn cờ phiên khối lượng = 0")
    return df


def limit_tolerance(prev_close: pd.Series | np.ndarray, limit: float = config.PRICE_LIMIT_HOSE,
                    tick: float = config.PRICE_TICK) -> np.ndarray:
    r"""Ngưỡng |thay đổi giá| cho phép: biên độ + sai số làm tròn giá điều chỉnh.

    Hai giá làm tròn đến ``tick`` ($\pm tick/2$ mỗi giá) gây sai số tương đối $\approx$ tick/prev_close.
    Thêm 0.5 điểm phần trăm cho phép làm tròn bước giá của sở.
    """
    prev = np.asarray(prev_close, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return limit + 0.005 + tick / prev


def add_returns(df: pd.DataFrame, calendar: pd.DatetimeIndex,
                log: PreprocessLog | None = None) -> pd.DataFrame:
    """Tính lợi suất log theo mã và gắn cờ chất lượng.

    - ``gap``: số phiên lịch VN-Index giữa hai quan sát (1 = liên tiếp).
    - ``logret``: lợi suất sạch — chỉ giữ khi ``gap == 1`` và không vượt biên độ.
    """
    log = log or PreprocessLog()
    cal = pd.DatetimeIndex(calendar).sort_values().unique()
    out = df.sort_values(["symbol", "time"]).reset_index(drop=True)
    pos = cal.get_indexer(pd.DatetimeIndex(out["time"])).astype(float)
    pos[pos < 0] = np.nan
    out["cal_pos"] = pos
    off_cal = int(np.isnan(pos).sum())
    log.add("off_calendar_rows", off_cal, "Phiên không có trong lịch VN-Index (không tính gap)")
    grp = out.groupby("symbol", sort=False)
    prev_close = grp["close"].shift(1)
    out["gap"] = out["cal_pos"] - grp["cal_pos"].shift(1)
    out["simple_ret"] = out["close"] / prev_close - 1
    out["logret_raw"] = np.log(out["close"] / prev_close)
    tol = limit_tolerance(prev_close)
    out["flag_beyond_limit"] = (out["simple_ret"].abs() > tol).to_numpy()
    out["flag_hard_outlier"] = (out["simple_ret"].abs() > config.HARD_OUTLIER_RETURN).to_numpy()
    out["flag_post_gap"] = (out["gap"] > 1).to_numpy()
    valid = out["logret_raw"].notna() & (out["gap"] == 1) & ~out["flag_beyond_limit"]
    out["logret"] = out["logret_raw"].where(valid)
    log.add("flag_post_gap", int(out["flag_post_gap"].sum()),
            "Lợi suất sau khoảng trống > 1 phiên (lợi suất nhiều ngày) — loại khỏi logret")
    log.add("flag_beyond_limit", int(out["flag_beyond_limit"].sum()),
            r"|$\Delta\%$| vượt biên độ 7% + dung sai làm tròn (nghi lỗi điều chỉnh) — loại khỏi logret")
    log.add("flag_hard_outlier", int(out["flag_hard_outlier"].sum()),
            r"|$\Delta\%$| > 20%: chắc chắn lỗi dữ liệu (tập con của flag_beyond_limit)")
    return out.drop(columns="cal_pos")


def clean_index(vnindex: pd.DataFrame, log: PreprocessLog | None = None) -> pd.DataFrame:
    """Làm sạch VN-Index và tính lợi suất log."""
    log = log or PreprocessLog()
    df = vnindex.dropna(subset=["time", "close"]).sort_values("time")
    n_before = len(df)
    df = df.drop_duplicates("time").reset_index(drop=True)
    log.add("vnindex_deduplicate", n_before - len(df), "Bỏ ngày trùng trong VN-Index")
    df = df[df["close"] > 0].copy()
    df["logret"] = np.log(df["close"]).diff()
    df["flag_no_trade"] = df["volume"] == 0
    log.add("vnindex_zero_volume", int(df["flag_no_trade"].sum()),
            "Ngày VN-Index có khối lượng = 0 (nghi thiếu dữ liệu khối lượng)")
    return df


def returns_wide(panel: pd.DataFrame, value: str = "logret") -> pd.DataFrame:
    r"""Ma trận lợi suất (time $\times$ symbol)."""
    return panel.pivot(index="time", columns="symbol", values=value).sort_index()


def aggregate_returns(wide: pd.DataFrame, rule: str, min_days: int) -> pd.DataFrame:
    """Gộp lợi suất log ngày theo kỳ (``'W-FRI'`` tuần, ``'ME'`` tháng).

    Kỳ có ít hơn ``min_days`` lợi suất hợp lệ được đặt NaN.
    """
    resampled = wide.resample(rule)
    total = resampled.sum(min_count=1)
    counts = resampled.count()
    return total.where(counts >= min_days)


def run_preprocessing(raw: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Chạy toàn bộ tiền xử lý. Trả về panel sạch, VN-Index sạch, ma trận lợi suất và nhật ký."""
    log = PreprocessLog()
    vn = clean_index(raw["vnindex_ohlcv"], log)
    calendar = pd.DatetimeIndex(vn["time"])
    panel = merge_long_sources(raw, log)
    panel = clean_prices(panel, log)
    panel = add_returns(panel, calendar, log)
    wide = returns_wide(panel)
    return {
        "panel": panel,
        "vnindex": vn,
        "returns_daily": wide,
        "returns_weekly": aggregate_returns(wide, "W-FRI", min_days=3),
        "returns_monthly": aggregate_returns(wide, "ME", min_days=15),
        "log": log.to_frame(),
        "calendar": calendar,
    }
