"""Cấu hình pytest: thêm thư mục gốc dự án vào sys.path và fixture dữ liệu nhỏ."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def calendar() -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", periods=30)


@pytest.fixture
def tiny_raw(calendar: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Bộ dữ liệu thô tối thiểu có chủ đích chứa các lỗi cần phát hiện."""
    rng = np.random.default_rng(0)

    def ohlcv(sym: str, dates: pd.DatetimeIndex, start: float) -> pd.DataFrame:
        close = start * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        return pd.DataFrame({"symbol": sym, "time": dates, "open": close, "high": close * 1.01,
                             "low": close * 0.99, "close": close,
                             "volume": rng.integers(1_000, 10_000, len(dates))})

    aaa = ohlcv("AAA", calendar, 10.0)
    bbb = ohlcv("BBB", calendar, 20.0)
    aaa.loc[5, "close"] = 0.0                       # giá ≤ 0
    aaa.loc[8, "high"] = aaa.loc[8, "low"] - 0.5    # vi phạm OHLC
    aaa.loc[10, "volume"] = 0                       # không khớp lệnh
    bbb.loc[15:, ["open", "high", "low", "close"]] *= 1.5  # nhảy +50% -> vượt biên độ
    bbb = bbb.drop(index=[20, 21])                  # khoảng trống 3 phiên
    hose = pd.concat([aaa, bbb], ignore_index=True).assign(exchange="HOSE")
    ext = aaa.iloc[:12].assign(exchange="HOSE")     # trùng với hose
    market = bbb.iloc[:5].drop(columns=[])          # không có cột exchange
    vn = pd.DataFrame({"time": calendar, "open": 1000.0, "high": 1010.0, "low": 990.0,
                       "close": 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(calendar)))),
                       "volume": 1_000_000})
    wide = hose.pivot(index="time", columns="symbol", values="close").reset_index()
    wide.columns.name = None
    return {"hose_ohlcv_long": hose, "extended_ohlcv_long": ext, "market_ohlcv_long": market,
            "vnindex_ohlcv": vn, "hose_close_wide": wide}


@pytest.fixture(scope="session", autouse=True)
def _isolated_interim(tmp_path_factory):
    """Đệm parquet của test ghi vào thư mục tạm, không làm bẩn ``data/interim/`` thật (``cache_path`` đọc
    ``config.DATA_INTERIM`` mỗi lần gọi). Phạm vi session để cả fixture mức module cũng được cách ly."""
    from src import config
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "DATA_INTERIM", tmp_path_factory.mktemp("interim"))
    yield config.DATA_INTERIM
    mp.undo()


# ---------------------------------------------------------------------------
# Fixture CGEASE dùng chung (phạm vi session: lọc GARCH chỉ chạy một lần)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def cg_mini() -> pd.DataFrame:
    """400 phiên x 3 mã A, B, C từ SCM + GARCH có kiểm duyệt (giống ``mini`` của test_cgease_pipeline)."""
    from src.causal.simulation import simulate_censored_garch_scm
    from src.filtering import price_limit_bounds
    s = simulate_censored_garch_scm(400, 3, np.random.default_rng(0), limits=price_limit_bounds(0.0675))
    return pd.DataFrame(s.x_obs, index=pd.bdate_range("2020-01-01", periods=400), columns=list("ABC"))


@pytest.fixture(scope="session")
def cg_bundle(cg_mini):
    from src.cgease import fit_filter_bundle
    return fit_filter_bundle(cg_mini, n_jobs=1, use_cache=False)


@pytest.fixture(scope="session")
def cg_fit(cg_bundle, cg_mini):
    from src.causal.sem_regression import fit_ordered_sem
    from src.cgease import z_variants
    return fit_ordered_sem(z_variants(cg_bundle, cg_mini)["cg_tail"], np.array([0, 1, 2]), "ols")
