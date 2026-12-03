"""Đọc dữ liệu thô từ data/raw."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


def load_raw(name: str, raw_dir: Path | None = None) -> pd.DataFrame:
    """Đọc một file thô theo tên logic trong ``config.RAW_FILES``.

    Cột ``time`` được chuyển sang ``datetime64``; cột ``symbol``/``exchange`` (nếu có)
    sang chuỗi. Mã hoá ``utf-8-sig`` để bỏ BOM ở đầu một số file.
    """
    if name not in config.RAW_FILES:
        raise KeyError(f"Không có file thô tên '{name}'. Hợp lệ: {sorted(config.RAW_FILES)}")
    path = (raw_dir or config.DATA_RAW) / config.RAW_FILES[name]
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "time" not in df.columns:
        raise ValueError(f"File {path.name} thiếu cột 'time'")
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    for col in ("symbol", "exchange"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
    return df


def load_all_raw(raw_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Đọc toàn bộ file thô, trả về dict tên -> DataFrame."""
    return {name: load_raw(name, raw_dir) for name in config.RAW_FILES}
