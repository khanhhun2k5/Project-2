"""Test thống kê khám phá và ghi báo cáo."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import eda_stats
from src.reporting import ReportWriter, build_combined_pdf


@pytest.fixture
def returns_wide() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=800)
    market = rng.normal(0, 0.01, len(idx))
    data = {f"S{i}": 0.8 * market + rng.standard_t(4, len(idx)) * 0.005 for i in range(6)}
    return pd.DataFrame(data, index=idx)


class TestDescriptive:
    def test_describe_returns(self, returns_wide) -> None:
        d = eda_stats.describe_returns(returns_wide)
        assert len(d) == 6
        assert (d["excess_kurtosis"] > 0).all()
        assert (d["q01"] <= d["median"]).all() and (d["median"] <= d["q99"]).all()

    def test_describe_skips_short_series(self, returns_wide) -> None:
        short = returns_wide.copy()
        short.iloc[100:, 0] = np.nan
        assert len(eda_stats.describe_returns(short)) == 5

    def test_stationarity(self, returns_wide) -> None:
        r = returns_wide["S0"]
        assert eda_stats.stationarity_tests(r, "r")["adf_pvalue"] < 0.01
        walk = eda_stats.stationarity_tests(r.cumsum() * 10, "walk")
        assert walk["adf_pvalue"] > 0.05

    def test_fit_distributions_prefers_t_for_t_data(self) -> None:
        x = np.random.default_rng(1).standard_t(3, 3000)
        fits = eda_stats.fit_distributions(x)
        assert fits.iloc[0]["distribution"] in {"student_t", "nig"}
        assert fits.iloc[0]["delta_aic"] == 0


class TestSeasonalityTrend:
    def test_weekday_effect_detects_monday(self) -> None:
        idx = pd.bdate_range("2015-01-01", periods=2000)
        r = pd.Series(np.random.default_rng(2).normal(0, 0.01, len(idx)), index=idx)
        r[idx.day_of_week == 0] -= 0.005
        table, test = eda_stats.calendar_effect(r, "weekday")
        assert test["kruskal_pvalue"] < 0.01
        assert table.loc[table["weekday"] == 0, "mean"].iloc[0] < 0

    def test_calendar_effect_bad_key(self, returns_wide) -> None:
        with pytest.raises(ValueError):
            eda_stats.calendar_effect(returns_wide["S0"], "hour")

    def test_event_window(self, returns_wide) -> None:
        ev = eda_stats.event_window_returns(returns_wide["S0"], [pd.Timestamp("2021-02-12")], 2, 2)
        assert ev["rel_day"].tolist() == [-2, -1, 0, 1, 2]

    def test_mann_kendall(self) -> None:
        assert eda_stats.mann_kendall(np.arange(30.0))["pvalue"] < 1e-6
        assert eda_stats.mann_kendall(np.arange(30.0))["sen_slope"] == pytest.approx(1.0)
        flat = eda_stats.mann_kendall(np.random.default_rng(0).normal(size=30))
        assert abs(flat["tau"]) < 0.4
        with pytest.raises(ValueError):
            eda_stats.mann_kendall([1.0, 2.0])

    def test_stl_seasonal_strength(self) -> None:
        idx = pd.date_range("2010-01-31", periods=120, freq="ME")
        s = pd.Series(np.sin(2 * np.pi * np.arange(120) / 12) + 0.01 * np.arange(120), index=idx)
        _, strength = eda_stats.stl_decomposition(s)
        assert strength["seasonal_strength"] > 0.9

    def test_drawdown_nonpositive(self) -> None:
        dd = eda_stats.drawdown(pd.Series([1, 2, 1, 3, 1.5]))
        assert (dd <= 0).all() and dd.iloc[-1] == pytest.approx(-0.5)


class TestMultivariate:
    def test_pca_detects_market_factor(self, returns_wide) -> None:
        pca = eda_stats.pca_returns(returns_wide)
        assert pca["n_signal"] >= 1
        assert (pca["pc1_loading"] > 0).all()
        assert pca["explained"].sum() == pytest.approx(1)

    def test_cluster_order_is_permutation(self, returns_wide) -> None:
        corr = eda_stats.correlation_matrix(returns_wide)
        assert sorted(eda_stats.cluster_order(corr)) == sorted(returns_wide.columns)

    def test_beta_near_true_value(self, returns_wide) -> None:
        market = returns_wide.mean(axis=1)
        beta = eda_stats.market_beta(returns_wide, market)
        assert beta["beta"].mean() == pytest.approx(1.0, abs=0.05)

    def test_tail_codependence_bounds(self, returns_wide) -> None:
        td = eda_stats.tail_codependence(returns_wide, returns_wide.mean(axis=1))
        assert td[["lower_tail_dep", "upper_tail_dep"]].stack().between(0, 1).all()
        assert (td["lower_tail_dep"] > 0.05).all()

    def test_rolling_mean_correlation(self, returns_wide) -> None:
        rc = eda_stats.rolling_mean_correlation(returns_wide, window=100, step=50, min_assets=3)
        assert rc.between(-1, 1).all() and len(rc) > 5


class TestReporting:
    def test_writer_saves_three_formats_and_manifest(self, tmp_path) -> None:
        w = ReportWriter(tmp_path / "fig", tmp_path / "pdf", tmp_path / "tab")
        fig, ax = plt.subplots()
        ax.plot([1, 2], [3, 4])
        ax.set_title("Tiếng Việt có dấu")
        w.save_figure(fig, "01_test", "Hình thử")
        w.save_table(pd.DataFrame({"mã": ["VCB"], "giá": [1.23456]}), "01_tab", "Bảng thử")
        assert (tmp_path / "fig" / "01_test.png").exists()
        assert (tmp_path / "pdf" / "01_test.pdf").exists()
        assert (tmp_path / "tab" / "01_tab.csv").read_text(encoding="utf-8-sig").startswith("mã")
        assert "booktabs" in (tmp_path / "tab" / "01_tab.tex").read_text(encoding="utf-8") or \
            "toprule" in (tmp_path / "tab" / "01_tab.tex").read_text(encoding="utf-8")
        manifest = json.loads(w.manifest_path.read_text(encoding="utf-8"))
        assert {e["name"] for e in manifest} == {"01_test", "01_tab"}
        w.save_table(pd.DataFrame({"a": [1]}), "01_tab", "Bảng thử lần 2")  # upsert, không trùng
        assert len(w.load_manifest()) == 2
        out = build_combined_pdf(w, "combined", summary_lines=["ok"], key_tables={"T": pd.DataFrame({"a": [1]})})
        assert out.exists() and out.stat().st_size > 1000

    @pytest.mark.parametrize("bad", ["", "có dấu cách", "a/b"])
    def test_invalid_names(self, tmp_path, bad: str) -> None:
        w = ReportWriter(tmp_path / "f", tmp_path / "p", tmp_path / "t")
        with pytest.raises(ValueError):
            w.save_table(pd.DataFrame({"a": [1]}), bad, "x")


class TestReviewRegressions:
    """Test hồi quy cho các lỗi phát hiện qua code review."""

    def test_latex_escapes_special_characters(self, tmp_path) -> None:
        w = ReportWriter(tmp_path / "f", tmp_path / "p", tmp_path / "t")
        df = pd.DataFrame({"ann_return": [0.1], "bin": ["(3,5%]"], "a&b": ["x#y"]})
        w.save_table(df, "esc", "Bảng có _ và %")
        tex = (tmp_path / "t" / "esc.tex").read_text(encoding="utf-8")
        assert r"ann\_return" in tex and r"(3,5\%]" in tex and r"a\&b" in tex and r"x\#y" in tex
        assert "ann_return" not in tex.replace(r"ann\_return", "")

    def test_limit_share_symmetric_in_price_space(self) -> None:
        # -6.5% giá (chưa tới ngưỡng 6.75%) không được tính là chạm sàn; -6.9% thì có
        r = np.log1p(np.r_[[-0.065] * 5, [-0.069] * 5, [0.069] * 5, np.zeros(285)])
        d = eda_stats.describe_returns(pd.DataFrame({"X": r}))
        assert d["share_limit_down"].iloc[0] == pytest.approx(5 / 300)
        assert d["share_limit_up"].iloc[0] == pytest.approx(5 / 300)
