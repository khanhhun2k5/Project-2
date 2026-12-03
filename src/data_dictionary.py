"""Bước (1) — Từ điển dữ liệu: mô tả file và từng trường."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FieldSpec:
    """Đặc tả nghiệp vụ của một trường."""

    meaning: str
    unit: str
    constraint: str


# Đặc tả các trường dùng chung giữa các file. Giá là giá ĐÃ ĐIỀU CHỈNH
# (giả định từ nguồn tải: giá nhỏ hơn nhiều so với giá thị trường danh nghĩa).
FIELD_SPECS: dict[str, FieldSpec] = {
    "symbol": FieldSpec("Mã chứng khoán (ticker) niêm yết", "—", "3 ký tự in hoa, khác rỗng"),
    "time": FieldSpec("Ngày giao dịch", "ngày (YYYY-MM-DD)", "Ngày làm việc, không trùng trong cùng mã"),
    "open": FieldSpec("Giá mở cửa đã điều chỉnh", "nghìn VND", r"> 0; low $\leq$ open $\leq$ high"),
    "high": FieldSpec("Giá cao nhất phiên đã điều chỉnh", "nghìn VND", "> 0; high = max(O,H,L,C)"),
    "low": FieldSpec("Giá thấp nhất phiên đã điều chỉnh", "nghìn VND", "> 0; low = min(O,H,L,C)"),
    "close": FieldSpec("Giá đóng cửa đã điều chỉnh", "nghìn VND", r"> 0; |$\Delta\%$| $\leq$ 7% (biên độ HOSE)"),
    "volume": FieldSpec("Khối lượng khớp lệnh", "cổ phiếu", r"số nguyên $\geq$ 0"),
    "exchange": FieldSpec("Sàn niêm yết", "—", r"$\in$ {HOSE}"),
}

INDEX_SPECS: dict[str, FieldSpec] = {
    "open": FieldSpec("Điểm mở cửa VN-Index", "điểm", "> 0"),
    "high": FieldSpec("Điểm cao nhất phiên VN-Index", "điểm", "> 0; high = max(O,H,L,C)"),
    "low": FieldSpec("Điểm thấp nhất phiên VN-Index", "điểm", "> 0; low = min(O,H,L,C)"),
    "close": FieldSpec("Điểm đóng cửa VN-Index", "điểm", "> 0"),
    "volume": FieldSpec("Tổng khối lượng khớp toàn sàn HOSE", "cổ phiếu", r"số nguyên $\geq$ 0"),
}

FILE_SPECS: dict[str, dict[str, str]] = {
    "hose_ohlcv_long": {
        "description": "OHLCV ngày của 60 mã HOSE vốn hoá lớn/thanh khoản cao (dạng long)",
        "grain": "(symbol, time)",
    },
    "extended_ohlcv_long": {
        "description": "OHLCV ngày của 90 mã HOSE mở rộng (dạng long), giao với hose_ohlcv_long 40 mã",
        "grain": "(symbol, time)",
    },
    "market_ohlcv_long": {
        "description": "OHLCV ngày của 12 mã trụ, bắt đầu sớm hơn (06/2014)",
        "grain": "(symbol, time)",
    },
    "vnindex_ohlcv": {
        "description": "Chỉ số VN-Index theo ngày — dùng làm lịch giao dịch chuẩn",
        "grain": "(time)",
    },
    "hose_close_wide": {
        "description": "Giá đóng cửa 60 mã HOSE dạng wide (mỗi cột một mã)",
        "grain": "(time)",
    },
}


def _spec_for(file_name: str, column: str) -> FieldSpec:
    if file_name == "vnindex_ohlcv" and column in INDEX_SPECS:
        return INDEX_SPECS[column]
    if file_name == "hose_close_wide" and column != "time":
        return FieldSpec(f"Giá đóng cửa đã điều chỉnh của mã {column}", "nghìn VND",
                         "> 0 hoặc trống (chưa niêm yết)")
    return FIELD_SPECS.get(column, FieldSpec("(chưa mô tả)", "—", "—"))


def _summarize_column(series: pd.Series) -> dict[str, object]:
    non_null = series.dropna()
    summary: dict[str, object] = {
        "dtype": str(series.dtype),
        "n_non_null": int(non_null.size),
        "n_missing": int(series.isna().sum()),
        "pct_missing": float(series.isna().mean() * 100) if len(series) else np.nan,
        "n_unique": int(non_null.nunique()),
        "min": None,
        "max": None,
        "example": None if non_null.empty else str(non_null.iloc[0]),
    }
    if not non_null.empty and (pd.api.types.is_numeric_dtype(series)
                               or pd.api.types.is_datetime64_any_dtype(series)):
        summary["min"] = str(non_null.min())
        summary["max"] = str(non_null.max())
    return summary


def build_field_dictionary(raw: dict[str, pd.DataFrame], wide_max_columns: int = 3) -> pd.DataFrame:
    """Từ điển cấp trường: mỗi dòng là một (file, cột).

    Với file dạng wide chỉ liệt kê ``wide_max_columns`` mã đầu tiên kèm dòng tổng hợp
    để bảng gọn.
    """
    rows: list[dict[str, object]] = []
    for file_name, df in raw.items():
        columns = list(df.columns)
        if file_name == "hose_close_wide":
            columns = ["time"] + [c for c in df.columns if c != "time"][:wide_max_columns]
        for col in columns:
            spec = _spec_for(file_name, col)
            rows.append({"file": file_name, "column": col, "meaning": spec.meaning,
                         "unit": spec.unit, "constraint": spec.constraint,
                         **_summarize_column(df[col])})
        if file_name == "hose_close_wide":
            rest = [c for c in df.columns if c != "time"][wide_max_columns:]
            if rest:
                block = df[rest]
                rows.append({
                    "file": file_name, "column": f"... (+{len(rest)} mã khác)",
                    "meaning": "Giá đóng cửa đã điều chỉnh của các mã còn lại",
                    "unit": "nghìn VND", "constraint": "> 0 hoặc trống",
                    "dtype": "float64", "n_non_null": int(block.notna().sum().sum()),
                    "n_missing": int(block.isna().sum().sum()),
                    "pct_missing": float(block.isna().mean().mean() * 100),
                    "n_unique": np.nan, "min": str(np.nanmin(block.to_numpy())),
                    "max": str(np.nanmax(block.to_numpy())), "example": None,
                })
    return pd.DataFrame(rows)


def build_file_dictionary(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Từ điển cấp file: mô tả, khoá, kích thước, phạm vi thời gian, số mã."""
    rows = []
    for file_name, df in raw.items():
        spec = FILE_SPECS.get(file_name, {"description": "(chưa mô tả)", "grain": "—"})
        if "symbol" in df.columns:
            n_symbols = int(df["symbol"].nunique())
        elif file_name == "hose_close_wide":
            n_symbols = df.shape[1] - 1
        else:
            n_symbols = 1
        rows.append({
            "file": file_name, "description": spec["description"], "grain": spec["grain"],
            "n_rows": len(df), "n_columns": df.shape[1], "n_symbols": n_symbols,
            "start": df["time"].min().date() if df["time"].notna().any() else None,
            "end": df["time"].max().date() if df["time"].notna().any() else None,
        })
    return pd.DataFrame(rows)


DERIVED_FIELDS = pd.DataFrame([
    ("logret_raw", "Lợi suất log ngày chưa làm sạch: ln(C_t / C_{t-1})", "—", "theo từng mã"),
    ("logret", "Lợi suất log ngày đã làm sạch (bỏ phiên sau khoảng trống, vượt biên độ)", "—",
     r"|e^r - 1| $\leq$ 7% + sai số làm tròn"),
    ("gap", "Số phiên của lịch VN-Index giữa hai quan sát liên tiếp", "phiên", r"$\geq$ 1"),
    ("flag_beyond_limit", r"Cờ: thay đổi giá vượt biên độ $\pm 7\%$ (sau dung sai làm tròn)", "bool", "—"),
    ("flag_hard_outlier", "Cờ: |thay đổi giá| > 20% — lỗi dữ liệu", "bool", "—"),
    ("flag_ohlc_repaired", "Cờ: đã sửa high/low cho nhất quán với open/close", "bool", "—"),
    ("flag_no_trade", "Cờ: khối lượng = 0 (không khớp lệnh)", "bool", "—"),
    ("source", "File nguồn của bản ghi sau khi gộp", "—", r"$\in$ LONG_SOURCE_PRIORITY"),
], columns=["column", "meaning", "unit", "constraint"])
