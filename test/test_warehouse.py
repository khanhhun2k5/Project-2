"""Kho DuckDB (``sql/`` + ``src.warehouse``) phải cho cùng kết quả với tiền xử lý pandas."""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import pytest

from src import config, preprocessing
from src import warehouse as wh


@pytest.fixture
def tiny_db(tmp_path, tiny_raw):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for name, df in tiny_raw.items():
        if name in config.RAW_FILES:
            df.to_csv(raw_dir / config.RAW_FILES[name], index=False, encoding="utf-8-sig")
    db = wh.build_warehouse(tmp_path / "w.duckdb", raw_dir=raw_dir)
    return db, raw_dir


def _close(a, b):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True, atol=1e-12)


def test_matches_pandas_preprocessing(tiny_db, tiny_raw):
    db, _ = tiny_db
    got = wh.load_processed(db)
    ref = preprocessing.run_preprocessing(tiny_raw)
    pa = got["panel"].reset_index(drop=True)
    pb = ref["panel"].sort_values(["symbol", "time"]).reset_index(drop=True)
    assert len(pa) == len(pb)
    assert (pa["symbol"].astype(str).to_numpy() == pb["symbol"].astype(str).to_numpy()).all()
    for col in ("open", "high", "low", "close", "volume", "gap", "simple_ret", "logret_raw", "logret"):
        _close(pa[col], pb[col])
    for col in ("flag_ohlc_repaired", "flag_no_trade", "flag_beyond_limit", "flag_hard_outlier", "flag_post_gap"):
        assert (pa[col].to_numpy(bool) == pb[col].to_numpy(bool)).all(), col
    assert (pa["exchange"].astype(str).to_numpy() == pb["exchange"].astype(str).to_numpy()).all()
    for key in ("returns_daily", "returns_weekly"):
        a, b = got[key], ref[key].dropna(how="all")
        assert a.index.equals(b.index), key
        _close(a, b[a.columns])
    _close(got["vnindex"]["logret"], ref["vnindex"]["logret"])


def test_known_defects_are_flagged(tiny_db):
    """Các lỗi cố ý trong ``tiny_raw``: giá 0, OHLC sai, khối lượng 0, nhảy giá, khoảng trống."""
    panel = wh.load_processed(tiny_db[0])["panel"]
    aaa, bbb = panel[panel["symbol"] == "AAA"], panel[panel["symbol"] == "BBB"]
    assert len(aaa) == 29                                  # giá đóng cửa = 0 bị loại
    assert aaa["flag_ohlc_repaired"].any() and aaa["flag_no_trade"].sum() == 1
    assert bbb["flag_beyond_limit"].sum() == 1 and bbb["flag_post_gap"].sum() == 1
    assert bbb.loc[bbb["flag_beyond_limit"], "logret"].isna().all()


def test_rebuild_only_when_stale(tiny_db):
    db, raw_dir = tiny_db
    first = db.stat().st_mtime_ns
    time.sleep(0.05)
    wh.build_warehouse(db, raw_dir=raw_dir)
    assert db.stat().st_mtime_ns == first                  # không có gì mới ⇒ giữ nguyên
    wh.build_warehouse(db, raw_dir=raw_dir, force=True)
    assert db.stat().st_mtime_ns != first
    later = time.time() + 5
    csv = raw_dir / config.RAW_FILES["vnindex_ohlcv"]
    os.utime(csv, (later, later))                          # file thô mới hơn ⇒ dựng lại
    before = db.stat().st_mtime_ns
    wh.build_warehouse(db, raw_dir=raw_dir)
    assert db.stat().st_mtime_ns != before


def test_sql_layers_run_in_order():
    files = wh.sql_files()
    layers = [f.parent.name for f in files]
    assert layers == sorted(layers) and set(layers) == set(wh.LAYERS)
    names = [f.stem for f in files]
    assert names.index("10_mart_returns_daily") < names.index("40_mart_price_limit_hits")


REAL = all((config.DATA_RAW / config.RAW_FILES[n]).exists()
           for n in (*config.LONG_SOURCE_PRIORITY, "vnindex_ohlcv"))


@pytest.mark.skipif(not REAL, reason="thiếu dữ liệu thô")
def test_real_data_matches_parquet_and_universe(tmp_path):
    from src.ease.steps_data import select_universe
    from src.eda.steps_data import load_processed as load_parquet
    t0 = time.perf_counter()
    db = wh.build_warehouse(tmp_path / "real.duckdb")
    print(f"dựng kho: {time.perf_counter() - t0:.2f} s")
    got = wh.load_processed(db)
    try:
        ref = load_parquet()
    except FileNotFoundError:
        pytest.skip("chưa có data/processed")
    for key in ("returns_daily", "returns_weekly"):
        a, b = got[key], ref[key].dropna(how="all")
        assert a.index.equals(b.index) and set(a.columns) == set(b.columns)
        _close(a, b[a.columns])
    assert wh.ease_universe(db_path=db)["symbol"].tolist() == select_universe(ref)["symbol"].tolist()
    hits = wh.price_limit_hits(["VCB", "HPG"], db_path=db)
    assert set(hits["symbol"]) == {"VCB", "HPG"} and hits["hit_floor"].any()
    assert (hits.loc[hits["hit_floor"], "logret"] <= np.log1p(-config.NEAR_LIMIT_RETURN)).all()
