"""Test từ điển dữ liệu, hồ sơ dữ liệu và tiền xử lý trên bộ dữ liệu nhỏ có lỗi cài sẵn."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data_dictionary, data_loading, preprocessing, profiling


class TestDataDictionary:
    def test_field_dictionary_covers_all_long_columns(self, tiny_raw) -> None:
        fd = data_dictionary.build_field_dictionary(tiny_raw)
        hose_cols = set(fd.loc[fd["file"] == "hose_ohlcv_long", "column"])
        assert hose_cols == set(tiny_raw["hose_ohlcv_long"].columns)
        assert (fd["meaning"] != "(chưa mô tả)").all()

    def test_wide_file_collapsed(self, tiny_raw) -> None:
        fd = data_dictionary.build_field_dictionary(tiny_raw, wide_max_columns=1)
        wide = fd[fd["file"] == "hose_close_wide"]
        assert wide["column"].str.startswith("...").any()

    def test_file_dictionary(self, tiny_raw) -> None:
        f = data_dictionary.build_file_dictionary(tiny_raw).set_index("file")
        assert f.loc["hose_ohlcv_long", "n_symbols"] == 2
        assert f.loc["vnindex_ohlcv", "n_symbols"] == 1
        assert f.loc["hose_close_wide", "n_symbols"] == 2


class TestLoading:
    def test_unknown_file_raises(self) -> None:
        with pytest.raises(KeyError):
            data_loading.load_raw("khong_ton_tai")

    def test_reads_bom_and_parses_time(self, tmp_path) -> None:
        (tmp_path / "vnindex_ohlcv.csv").write_text(
            "﻿time,open,high,low,close,volume\n2024-01-02,1,1,1,1,10\n", encoding="utf-8")
        df = data_loading.load_raw("vnindex_ohlcv", raw_dir=tmp_path)
        assert list(df.columns)[0] == "time"
        assert pd.api.types.is_datetime64_any_dtype(df["time"])


class TestProfiling:
    def test_profile_counts_injected_errors(self, tiny_raw) -> None:
        p = profiling.profile_long_table(tiny_raw["hose_ohlcv_long"], "hose")
        assert p["n_nonpositive_price"] == 1
        assert p["n_ohlc_violation"] >= 1
        assert p["n_zero_volume"] == 1
        assert p["n_duplicate_keys"] == 0
        assert p["n_return_beyond_7pct"] >= 1

    def test_ohlc_violation_mask(self) -> None:
        df = pd.DataFrame({"open": [10, 10], "high": [11, 9], "low": [9, 9], "close": [10, 10]})
        assert profiling.ohlc_violation_mask(df).tolist() == [False, True]

    def test_coverage_detects_gap(self, tiny_raw, calendar) -> None:
        cov = profiling.coverage_by_symbol(tiny_raw["hose_ohlcv_long"], calendar).set_index("symbol")
        assert cov.loc["BBB", "n_missing_days"] == 2
        assert cov.loc["BBB", "max_gap"] == 3
        assert cov.loc["AAA", "coverage"] == 1.0

    def test_coverage_empty(self, calendar) -> None:
        assert profiling.coverage_by_symbol(pd.DataFrame(), calendar).empty

    def test_cross_file_consistency(self, tiny_raw) -> None:
        c = profiling.cross_file_consistency(tiny_raw["hose_ohlcv_long"], tiny_raw["extended_ohlcv_long"], "a", "b")
        assert c["n_overlap_rows"] == 12
        assert c["n_mismatch_close"] == 0

    def test_wide_to_long_roundtrip(self, tiny_raw) -> None:
        long = profiling.wide_to_long(tiny_raw["hose_close_wide"])
        assert len(long) == len(tiny_raw["hose_ohlcv_long"])

    def test_magnitude_histogram_sums_to_100(self, tiny_raw) -> None:
        h = profiling.return_magnitude_histogram(tiny_raw["hose_ohlcv_long"])
        assert h["share_pct"].sum() == pytest.approx(100)


class TestPreprocessing:
    def test_merge_deduplicates_with_priority(self, tiny_raw) -> None:
        log = preprocessing.PreprocessLog()
        panel = preprocessing.merge_long_sources(tiny_raw, log)
        assert not panel.duplicated(["symbol", "time"]).any()
        assert (panel.loc[panel["symbol"] == "AAA", "source"] == "hose_ohlcv_long").all()
        assert panel["exchange"].notna().all()  # market_long thiếu cột exchange vẫn được điền

    def test_merge_requires_source(self) -> None:
        with pytest.raises(ValueError):
            preprocessing.merge_long_sources({})

    def test_clean_prices_fixes_errors(self, tiny_raw) -> None:
        panel = preprocessing.merge_long_sources(tiny_raw)
        clean = preprocessing.clean_prices(panel)
        assert (clean["close"] > 0).all()
        assert len(clean) == len(panel) - 1
        assert (clean["high"] >= clean[["open", "close", "low"]].max(axis=1)).all()
        assert (clean["low"] <= clean[["open", "close", "high"]].min(axis=1)).all()
        assert clean["flag_ohlc_repaired"].sum() >= 1
        assert clean["flag_no_trade"].sum() == 1

    def test_returns_flags(self, tiny_raw, calendar) -> None:
        panel = preprocessing.clean_prices(preprocessing.merge_long_sources(tiny_raw))
        out = preprocessing.add_returns(panel, calendar)
        bbb = out[out["symbol"] == "BBB"].set_index("time")
        jump_day = calendar[15]
        assert bbb.loc[jump_day, "flag_beyond_limit"]
        assert np.isnan(bbb.loc[jump_day, "logret"])
        assert bbb["flag_post_gap"].sum() == 1
        assert np.isnan(bbb.loc[calendar[22], "logret"])        # lợi suất sau khoảng trống bị loại
        ok = out["logret"].dropna()
        assert (np.expm1(ok).abs() <= 0.07 + 0.005 + 0.01 / 5).all()

    def test_limit_tolerance_larger_for_low_prices(self) -> None:
        tol = preprocessing.limit_tolerance(np.array([1.0, 100.0]))
        assert tol[0] > tol[1] > 0.07

    def test_aggregate_returns_min_days(self) -> None:
        idx = pd.bdate_range("2024-01-01", periods=10)
        wide = pd.DataFrame({"A": [0.01] * 10, "B": [0.01, np.nan, np.nan, np.nan, np.nan] + [0.01] * 5}, index=idx)
        weekly = preprocessing.aggregate_returns(wide, "W-FRI", min_days=3)
        assert weekly["A"].iloc[0] == pytest.approx(0.05)
        assert np.isnan(weekly["B"].iloc[0])

    def test_run_preprocessing_outputs(self, tiny_raw) -> None:
        res = preprocessing.run_preprocessing(tiny_raw)
        assert set(res["returns_daily"].columns) == {"AAA", "BBB"}
        assert not res["log"].empty
        assert res["vnindex"]["logret"].notna().sum() == len(res["vnindex"]) - 1
