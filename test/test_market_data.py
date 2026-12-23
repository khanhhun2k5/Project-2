from datetime import date

import pandas as pd
import pytest

from src.market_data import DataSourceError, RateLimited, RateLimiter, download_prices, panel

DAY0, DAY1 = date(2024, 1, 2), date(2024, 1, 5)


def frame(close=(10.0, 10.5, 10.2)):
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], name="date")
    return pd.DataFrame({c: close for c in ("open", "high", "low", "close")} | {"volume": 1}, index=index)


class FakeSource:
    name = "fake"

    def __init__(self, failures=(), data=None):
        self.failures, self.calls, self.data = list(failures), [], data

    def fetch(self, symbol, start, end):
        self.calls.append(symbol)
        if self.failures:
            raise self.failures.pop(0)
        return frame() if self.data is None else self.data


def load(tmp_path, source, symbols=("AAA",)):
    return download_prices(symbols, DAY0, DAY1, source=source, calls_per_minute=1e9, workers=1, cache_dir=tmp_path)


def test_rate_limiter_spaces_calls_and_honours_pause():
    now, slept = [0.0], []
    limiter = RateLimiter(60, clock=lambda: now[0], sleep=slept.append)
    for _ in range(3):
        limiter.acquire()
    assert slept == pytest.approx([1.0, 2.0])
    limiter.pause(30)
    limiter.acquire()
    assert slept[-1] == pytest.approx(30.0)


def test_second_run_uses_cache_and_only_fetches_missing(tmp_path):
    first = load(tmp_path, FakeSource())
    source = FakeSource()
    again = load(tmp_path, source, ("AAA", "BBB"))
    assert source.calls == ["BBB"]
    pd.testing.assert_frame_equal(first["AAA"], again["AAA"])
    assert panel(again).shape == (3, 2)


def test_retries_after_rate_limit(tmp_path):
    source = FakeSource([RateLimited("429", retry_after=0.01)])
    assert len(load(tmp_path, source)["AAA"]) == 3
    assert source.calls == ["AAA", "AAA"]


def test_permanent_error_is_not_retried_and_leaves_no_file(tmp_path):
    source = FakeSource([DataSourceError("404")])
    with pytest.raises(DataSourceError):
        load(tmp_path, source)
    assert source.calls == ["AAA"] and not list(tmp_path.rglob("*.csv"))


def test_rejects_non_positive_prices(tmp_path):
    with pytest.raises(DataSourceError, match="không dương"):
        load(tmp_path, FakeSource(data=frame((10.0, 0.0, 10.0))))
