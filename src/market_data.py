"""Tải giá ngày cổ phiếu HOSE: giới hạn lượt gọi, thử lại, lưu đệm theo từng mã.

Hai nguồn có cùng giao diện ``fetch(symbol, start, end) -> DataFrame``:

* ``DnseSource``    – API biểu đồ công khai của DNSE, không cần khóa (mặc định).
* ``VnstockSource`` – vnstock thế hệ 6; cần tự cài và có khóa API của công ty chứng khoán.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "ohlcv"
VN_TIME = timezone(timedelta(hours=7))
COLUMNS = ["open", "high", "low", "close", "volume"]

# HOSE áp dụng biên độ ±7% từ 15/01/2013 (trước đó ±5%).
BAND_START = date(2013, 1, 15)

# 30 mã niêm yết trên HOSE suốt giai đoạn nghiên cứu. Không lấy các mã từng ở HNX
# sau 2013 (ACB, SHB, ...) vì khi đó biên độ của chúng là ±10%.
UNIVERSE: dict[str, str] = {
    "VCB": "Ngân hàng", "CTG": "Ngân hàng", "MBB": "Ngân hàng", "STB": "Ngân hàng", "EIB": "Ngân hàng",
    "SSI": "Chứng khoán", "HCM": "Chứng khoán", "BVH": "Bảo hiểm",
    "VIC": "Bất động sản", "KBC": "Bất động sản", "DIG": "Bất động sản", "DXG": "Bất động sản", "HDG": "Bất động sản",
    "HPG": "Thép", "HSG": "Thép",
    "GAS": "Dầu khí", "PVD": "Dầu khí", "PVT": "Dầu khí",
    "VNM": "Tiêu dùng", "MSN": "Tiêu dùng", "PNJ": "Tiêu dùng",
    "FPT": "Công nghệ", "REE": "Tiện ích", "PPC": "Tiện ích",
    "DPM": "Hóa chất", "DHG": "Dược", "GMD": "Cảng biển",
    "VHC": "Thủy sản", "ANV": "Thủy sản", "TCM": "Dệt may",
}


class DataSourceError(RuntimeError):
    """Nguồn dữ liệu trả lỗi không thể khắc phục bằng cách thử lại."""


class RateLimited(RuntimeError):
    """Nguồn báo vượt hạn mức; ``retry_after`` là số giây nên chờ (nếu biết)."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class PriceSource(Protocol):
    name: str

    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame: ...


class RateLimiter:
    """Giãn đều các lượt gọi, dùng chung an toàn giữa nhiều luồng."""

    def __init__(self, calls_per_minute: float, clock=time.monotonic, sleep=time.sleep):
        if calls_per_minute <= 0:
            raise ValueError("calls_per_minute phải dương")
        self._interval = 60.0 / calls_per_minute
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._next_slot = -np.inf

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        if slot > now:
            self._sleep(slot - now)

    def pause(self, seconds: float) -> None:
        """Dời mọi lượt gọi kế tiếp khi máy chủ yêu cầu chờ."""
        with self._lock:
            self._next_slot = max(self._next_slot, self._clock() + seconds)


class DnseSource:
    """Một lượt gọi trả toàn bộ lịch sử ngày của một mã; giá (nghìn đồng) đã điều chỉnh."""

    name = "dnse"
    _URL = "https://api.dnse.com.vn/chart-api/v2/ohlcs"

    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        midnight = datetime.min.time()
        query = urlencode({
            "symbol": symbol,
            "resolution": "1D",
            "from": int(datetime.combine(start, midnight, VN_TIME).timestamp()),
            "to": int(datetime.combine(end + timedelta(days=1), midnight, VN_TIME).timestamp()) - 1,
        })
        kind = "index" if symbol.startswith("VN") and len(symbol) > 3 else "stock"
        try:
            with urlopen(f"{self._URL}/{kind}?{query}", timeout=30) as response:
                payload = json.load(response)
        except HTTPError as error:
            if error.code == 429:
                wait = error.headers.get("Retry-After", "")
                raise RateLimited(str(error), float(wait) if wait.isdigit() else None) from error
            if error.code < 500:
                raise DataSourceError(f"{symbol}: {error}") from error
            raise
        if not payload.get("t"):
            raise DataSourceError(f"{symbol}: DNSE không trả dữ liệu")
        stamps = pd.to_datetime(payload["t"], unit="s", utc=True).tz_convert(VN_TIME)
        return pd.DataFrame(
            {name: payload[name[0]] for name in COLUMNS},
            index=pd.DatetimeIndex(stamps.tz_localize(None).normalize(), name="date"),
        )


class VnstockSource:
    """Adapter cho vnstock 6. Khóa (vd. ``DNSE_API_KEY``) do vnstock tự đọc từ môi trường."""

    def __init__(self, broker: str = "dnse"):
        try:
            from vnstock import Market
        except ImportError as error:
            raise DataSourceError(
                "Chưa cài vnstock. Gói đang bị PyPI cách ly; xem mục 'Nguồn dữ liệu' trong "
                "notebook 01 trước khi quyết định cài từ kho riêng của tác giả."
            ) from error
        self.name = f"vnstock-{broker}"
        self._market = Market(broker)

    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        try:
            frame = self._market.equity(symbol).ohlcv(
                start=start.isoformat(), end=end.isoformat(), interval="1D"
            )
        except Exception as error:
            if type(error).__name__ == "RateLimitError":
                raise RateLimited(str(error)) from error
            raise DataSourceError(f"{symbol}: {error}") from error
        stamps = pd.DatetimeIndex(pd.to_datetime(frame["time"]))
        if stamps.tz is not None:
            stamps = stamps.tz_convert(VN_TIME).tz_localize(None)
        return frame[COLUMNS].set_axis(stamps.normalize().rename("date"))


def _clean(symbol: str, frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    if not (frame["close"] > 0).all():
        raise DataSourceError(f"{symbol}: có giá đóng cửa không dương")
    return frame


def _fetch_with_retry(source, symbol, start, end, limiter, attempts=5) -> pd.DataFrame:
    for attempt in range(attempts):
        limiter.acquire()
        try:
            return _clean(symbol, source.fetch(symbol, start, end))
        except RateLimited as error:
            limiter.pause(error.retry_after or 15.0 * 2**attempt)
            last = error
        except (URLError, TimeoutError, ConnectionError) as error:
            limiter.pause(2.0**attempt)
            last = error
    raise DataSourceError(f"{symbol}: thất bại sau {attempts} lần thử") from last


def download_prices(
    symbols, start: date, end: date, *, source: PriceSource | None = None,
    calls_per_minute: float = 60, workers: int = 4, cache_dir: Path = CACHE_DIR,
) -> dict[str, pd.DataFrame]:
    """Tải các mã chưa có trong bộ đệm rồi trả về ``{mã: OHLCV}``.

    Mỗi mã được ghi ngay khi tải xong (ghi tạm rồi đổi tên), nên nếu bị ngắt giữa chừng
    thì lần chạy sau chỉ tải phần còn thiếu. Bộ đệm gắn với nguồn và khoảng ngày.
    """
    source = source or DnseSource()
    folder = Path(cache_dir) / f"{source.name}_{start:%Y%m%d}_{end:%Y%m%d}"
    folder.mkdir(parents=True, exist_ok=True)
    limiter = RateLimiter(calls_per_minute)

    def load(symbol: str) -> pd.DataFrame:
        path = folder / f"{symbol}.csv"
        if not path.exists():
            frame = _fetch_with_retry(source, symbol, start, end, limiter)
            partial = path.with_suffix(".part")
            frame.to_csv(partial)
            os.replace(partial, path)
        return pd.read_csv(path, index_col="date", parse_dates=True)

    symbols = list(dict.fromkeys(symbols))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(symbols, pool.map(load, symbols)))


def panel(prices: dict[str, pd.DataFrame], field: str = "close") -> pd.DataFrame:
    """Ghép một trường của mọi mã thành bảng ngày × mã."""
    return pd.concat({symbol: frame[field] for symbol, frame in prices.items()}, axis=1).sort_index()
