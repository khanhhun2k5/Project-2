import csv
import json
from calendar import monthrange
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

SYMBOLS = {
    "PNJ": "stock",      # Vàng bạc, trang sức
    "VHC": "stock",      # Thủy sản
    "TCM": "stock",      # Dệt may
    "ANV": "stock",      # Thủy sản
    "VNINDEX": "index",  # Đại diện thị trường HOSE
}
API_URL = "https://api.dnse.com.vn/chart-api/v2/ohlcs"
VN_TIME = timezone(timedelta(hours=7))
COLUMNS = ("date", "open", "high", "low", "close", "volume")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _download_daily(symbol, asset_type, start_date, end_date):
    sessions = {}
    duplicates = set()
    # Chia theo năm để mỗi yêu cầu chỉ lấy khoảng 250 phiên.
    for year in range(start_date.year, end_date.year + 1):
        start = max(start_date, date(year, 1, 1))
        end = min(end_date, date(year, 12, 31))
        params = urlencode({
            "symbol": symbol,
            "resolution": "1D",
            "from": int(datetime.combine(start, time.min, VN_TIME).timestamp()),
            "to": int(datetime.combine(end + timedelta(days=1), time.min, VN_TIME).timestamp()) - 1,
        })
        try:
            with urlopen(f"{API_URL}/{asset_type}?{params}", timeout=30) as response:
                payload = json.load(response)
            bars = zip(*(payload[key] for key in "tohlcv"), strict=True)
            for timestamp, *ohlcv in sorted(bars):
                session = datetime.fromtimestamp(timestamp, VN_TIME).date()
                if start <= session <= end:
                    # Các bản ghi đã được sắp theo thời điểm, nên bản ghi
                    # đến sau thay thế bản ghi sớm hơn trong cùng phiên.
                    if session in sessions:
                        duplicates.add(session)
                    sessions[session] = ohlcv
        except (URLError, TimeoutError, KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"Không tải được {symbol} từ {start} đến {end}: {error}") from error

    if not sessions:
        raise RuntimeError(f"DNSE không trả dữ liệu cho {symbol} trong khoảng đã chọn.")
    if duplicates:
        days = ", ".join(day.isoformat() for day in sorted(duplicates))
        print(f"{symbol}: giữ bản ghi có thời điểm muộn nhất cho ngày trùng {days}.")
    return sessions


def download_recent_data():
    """Tải năm năm dữ liệu OHLCV gần nhất và lưu mỗi mã vào một tệp CSV."""
    now = datetime.now(VN_TIME)
    # Chờ đến 16:00 giờ Việt Nam để nguồn cập nhật dữ liệu phiên hôm nay.
    end_date = now.date()
    if now.time() < time(16):
        end_date -= timedelta(days=1)
    start_year = end_date.year - 5
    start_day = min(end_date.day, monthrange(start_year, end_date.month)[1])
    start_date = date(start_year, end_date.month, start_day)

    daily_data = {
        symbol: _download_daily(symbol, asset_type, start_date, end_date)
        for symbol, asset_type in SYMBOLS.items()
    }
    output_dir = PROJECT_ROOT / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    for symbol, sessions in daily_data.items():
        path = output_dir / f"{symbol}.csv"
        days = sorted(sessions)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            writer.writerows((day, *sessions[day]) for day in days)
        print(f"{path.relative_to(PROJECT_ROOT)} | {len(days)} phiên | {days[0]} đến {days[-1]}")

    stock_days = set().union(
        *(daily_data[symbol] for symbol, asset_type in SYMBOLS.items() if asset_type == "stock")
    )
    missing_days = sorted(stock_days - daily_data["VNINDEX"].keys())
    if missing_days:
        days = ", ".join(day.isoformat() for day in missing_days)
        print(f"VN-Index thiếu {len(missing_days)} ngày có dữ liệu cổ phiếu ({days}).")


if __name__ == "__main__":
    download_recent_data()
