"""Khoá đệm, ghi meta.json và hành vi bật/tắt của ``core.cache``."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.core import cache


@pytest.fixture(autouse=True)
def interim(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_INTERIM", tmp_path / "interim")
    monkeypatch.setattr(config.RUN, "cache", True)
    return tmp_path / "interim"


def _compute_factory(calls: list[int]):
    def compute() -> pd.DataFrame:
        calls.append(1)
        return pd.DataFrame({"a": [1.0, 2.0], "s": ["x", "y"]})
    return compute


def test_key_changes_with_spec_and_version():
    base = cache.cache_key("m", {"n": 1}, "v1")
    assert base == cache.cache_key("m", {"n": 1}, "v1")
    assert base != cache.cache_key("m", {"n": 2}, "v1")
    assert base != cache.cache_key("m", {"n": 1}, "v2")
    assert base != cache.cache_key("other", {"n": 1}, "v1")


def test_key_ignores_dict_order_and_handles_numpy():
    assert (cache.cache_key("m", {"a": 1, "b": (1, 2)}, "v") == cache.cache_key("m", {"b": [1, 2], "a": 1}, "v"))
    cache.cache_key("m", {"nus": tuple(np.round(np.arange(0.2, 0.4, 0.05), 2)), "n": np.int64(3)}, "v")


def test_second_call_reads_cache_and_writes_meta(interim):
    calls: list[int] = []
    first = cache.cached_frame("t", {"n": 1}, _compute_factory(calls), "v1")
    second = cache.cached_frame("t", {"n": 1}, _compute_factory(calls), "v1")
    pd.testing.assert_frame_equal(first, second)
    assert len(calls) == 1
    metas = list(interim.glob("t_*.meta.json"))
    assert len(metas) == 1
    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    assert meta["version"] == "v1" and meta["spec"] == {"n": 1}


def test_new_version_or_spec_recomputes():
    calls: list[int] = []
    cache.cached_frame("t", {"n": 1}, _compute_factory(calls), "v1")
    cache.cached_frame("t", {"n": 1}, _compute_factory(calls), "v2")
    cache.cached_frame("t", {"n": 2}, _compute_factory(calls), "v1")
    assert len(calls) == 3


def test_disabled_always_recomputes():
    calls: list[int] = []
    for _ in range(3):
        cache.cached_frame("t", {"n": 1}, _compute_factory(calls), "v1", enabled=False)
    assert len(calls) == 3


def test_default_follows_run_settings(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(config.RUN, "cache", False)
    cache.cached_frame("t", {"n": 1}, _compute_factory(calls), "v1")
    cache.cached_frame("t", {"n": 1}, _compute_factory(calls), "v1")
    assert len(calls) == 2


def test_validate_rejects_stale_cache():
    calls: list[int] = []
    cache.cached_frame("t", {"n": 1}, _compute_factory(calls), "v1")
    cache.cached_frame("t", {"n": 1}, _compute_factory(calls), "v1", validate=lambda df: "missing" in df)
    assert len(calls) == 2


def test_data_fingerprint_detects_changes(tmp_path):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.date_range("2024-01-01", periods=3))
    assert cache.data_fingerprint(df) == cache.data_fingerprint(df.copy())
    changed = df.copy()
    changed.iloc[1, 0] = 2.5
    assert cache.data_fingerprint(df) != cache.data_fingerprint(changed)
    assert cache.data_fingerprint({"a": df}) != cache.data_fingerprint({"b": df})
    f = tmp_path / "f.bin"
    f.write_bytes(b"abc")
    before = cache.data_fingerprint(f)
    f.write_bytes(b"abcd")
    assert cache.data_fingerprint(f) != before


def test_corrupt_cache_is_recomputed(tmp_path, monkeypatch) -> None:
    """File đệm dở (bị ngắt khi ghi) không làm dừng pipeline: đọc lỗi ⇒ tính lại và ghi đè."""
    import pandas as pd
    from src import config
    from src.core import cache
    monkeypatch.setattr(config, "DATA_INTERIM", tmp_path)
    path = cache.cache_path("demo", {"a": 1}, "v1")
    path.write_bytes(b"not a parquet")
    out = cache.cached_frame("demo", {"a": 1}, lambda: pd.DataFrame({"x": [1, 2]}), "v1", enabled=True)
    assert out["x"].tolist() == [1, 2]
    assert pd.read_parquet(path)["x"].tolist() == [1, 2]
    assert not list(tmp_path.glob("*.tmp"))


def test_cli_rejects_nonpositive_reps() -> None:
    import pytest
    from src.cli import parse_args
    with pytest.raises(SystemExit):
        parse_args(["ease", "--reps", "0"])
