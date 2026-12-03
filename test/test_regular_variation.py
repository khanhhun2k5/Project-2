"""Test bộ phát hiện đuôi không biến thiên chính quy bằng dữ liệu mô phỏng có đáp án lý thuyết."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.tail import regular_variation as rv
from src.tail import (DetectorConfig, RegularVariationDetector, Verdict, diagnose_panel,
                      hill_estimator, hill_path, moment_estimator, tail_sample)

N = 3000
FAST = DetectorConfig(n_boot=40, seed=1)


def pareto(alpha: float, n: int = N, seed: int = 0) -> np.ndarray:
    return (1 - np.random.default_rng(seed).random(n)) ** (-1 / alpha)


def truncated_pareto(alpha: float, upper: float, n: int = N, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).random(n)
    return (1 - v * (1 - upper ** -alpha)) ** (-1 / alpha)


# ---------------------------------------------------------------- ước lượng
class TestEstimators:
    @pytest.mark.parametrize("alpha", [1.0, 2.0, 4.0])
    def test_hill_recovers_pareto_index(self, alpha: float) -> None:
        x = pareto(alpha, n=20000, seed=3)
        gamma = hill_estimator(x, 2000)
        assert 1 / gamma == pytest.approx(alpha, rel=0.08)

    def test_hill_path_matches_pointwise(self) -> None:
        x = pareto(2.0, n=500)
        path = hill_path(x, 50)
        assert path.shape == (50,)
        assert path[29] == pytest.approx(hill_estimator(x, 30))

    def test_moment_estimator_positive_for_pareto(self) -> None:
        assert moment_estimator(pareto(2.0, n=20000, seed=5), 2000) == pytest.approx(0.5, abs=0.08)

    def test_moment_estimator_negative_for_uniform(self) -> None:
        # Phân phối đều: γ = -1 (điểm cuối hữu hạn)
        x = np.random.default_rng(2).random(20000)
        assert moment_estimator(x, 1000) == pytest.approx(-1.0, abs=0.2)

    def test_moment_variance_formula(self) -> None:
        assert rv.moment_asymptotic_variance(0.5) == pytest.approx(1.25)
        assert rv.moment_asymptotic_variance(-0.5) > 0
        assert np.isnan(rv.moment_asymptotic_variance(np.nan))

    @pytest.mark.parametrize("k", [0, 10])
    def test_invalid_k_raises(self, k: int) -> None:
        with pytest.raises(ValueError):
            hill_estimator(np.arange(1.0, 11.0), k)

    def test_estimators_ignore_nonpositive_and_nan(self) -> None:
        x = np.concatenate([pareto(2.0, n=1000), [np.nan, -1.0, 0.0, np.inf]])
        assert hill_estimator(x, 100) == pytest.approx(hill_estimator(pareto(2.0, n=1000), 100))

    def test_hill_path_short_input(self) -> None:
        assert hill_path([5.0]).size == 0

    def test_truncation_pvalue_extremes(self) -> None:
        xs = np.sort(pareto(2.0))[::-1]
        assert 0 <= rv.truncation_pvalue(xs, 100, 2.0) <= 1
        flat = np.ones(50)
        assert rv.truncation_pvalue(flat, 10, 2.0) == 0.0

    def test_vuong_identical_models(self) -> None:
        ll = np.log(np.arange(1.0, 50.0))
        assert rv.vuong_test(ll, ll) == (0.0, 1.0)

    def test_scaling_exponent_close_to_alpha(self) -> None:
        sc = rv.scaling_exponent_path(pareto(3.0, n=20000, seed=8))
        assert sc["alpha_t"].median() == pytest.approx(3.0, rel=0.15)


# ---------------------------------------------------------------- bộ phát hiện
class TestDetector:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_pareto_is_rv(self, seed: int) -> None:
        diag = RegularVariationDetector(FAST).diagnose(pareto(3.0, seed=seed))
        assert diag.verdict is Verdict.RV
        assert diag.alpha_hill == pytest.approx(3.0, rel=0.25)
        assert diag.gamma_ci_low > 0

    def test_student_t_tail_is_rv(self) -> None:
        x = np.abs(np.random.default_rng(4).standard_t(3, N))
        assert RegularVariationDetector(FAST).diagnose(x).verdict is Verdict.RV

    @pytest.mark.parametrize("sampler", [
        lambda r: r.random(N),                                             # đều
        lambda r: np.minimum(np.abs(r.standard_t(3, N)) * 0.02, 0.07),     # cắt tại biên độ 7%
    ], ids=["uniform", "price_limit"])
    def test_bounded_support_detected(self, sampler) -> None:
        diag = RegularVariationDetector(FAST).diagnose(sampler(np.random.default_rng(7)))
        assert diag.verdict is Verdict.BOUNDED
        assert diag.gamma_ci_high < 0

    def test_truncated_pareto_not_rv(self) -> None:
        diag = RegularVariationDetector(FAST).diagnose(truncated_pareto(1.5, 10.0, seed=3))
        assert diag.verdict.is_not_regularly_varying

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_normal_never_rv(self, seed: int) -> None:
        x = np.abs(np.random.default_rng(seed).normal(size=N))
        assert RegularVariationDetector(FAST).diagnose(x).verdict is not Verdict.RV

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_exponential_never_rv(self, seed: int) -> None:
        x = np.random.default_rng(seed).exponential(size=N)
        assert RegularVariationDetector(FAST).diagnose(x).verdict is not Verdict.RV

    def test_insufficient_data(self) -> None:
        diag = RegularVariationDetector(FAST).diagnose(pareto(2.0, n=50))
        assert diag.verdict is Verdict.INSUFFICIENT
        assert diag.n == 50

    def test_empty_and_all_invalid_input(self) -> None:
        det = RegularVariationDetector(FAST)
        assert det.diagnose([]).verdict is Verdict.INSUFFICIENT
        assert det.diagnose([np.nan, -1.0, 0.0]).verdict is Verdict.INSUFFICIENT

    def test_constant_values_insufficient(self) -> None:
        assert RegularVariationDetector(FAST).diagnose(np.full(1000, 0.07)).verdict is Verdict.INSUFFICIENT

    def test_reproducible_with_seed(self) -> None:
        x = pareto(2.5, seed=11)
        a = RegularVariationDetector(FAST).diagnose(x)
        b = RegularVariationDetector(FAST).diagnose(x)
        assert a.gof_pvalue == b.gof_pvalue

    def test_scale_invariance(self) -> None:
        # RV bất biến theo phép co giãn: X và 100·X phải cho cùng α̂ và kết luận
        x = pareto(2.5, seed=12)
        det = RegularVariationDetector(FAST)
        a, b = det.diagnose(x), det.diagnose(100 * x)
        assert a.verdict == b.verdict
        assert a.alpha_hill == pytest.approx(b.alpha_hill)

    def test_skip_bootstrap_when_bounded(self) -> None:
        diag = RegularVariationDetector(FAST).diagnose(np.random.default_rng(0).random(N))
        assert np.isnan(diag.gof_pvalue)

    def test_to_dict_has_vietnamese_label(self) -> None:
        d = RegularVariationDetector(FAST).diagnose(pareto(2.0)).to_dict()
        assert d["verdict"] == "RV"
        assert "biến thiên chính quy" in d["verdict_vi"]
        assert isinstance(d["reasons"], str)

    @pytest.mark.parametrize("kwargs", [{"k_min": 2}, {"k_max_frac": 1.5}, {"level": 0.0},
                                        {"n_boot": -1}, {"n_grid": 1}])
    def test_invalid_config(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            DetectorConfig(**kwargs)


# ---------------------------------------------------------------- tiện ích lợi suất
class TestReturnUtilities:
    def test_tail_sample_signs(self) -> None:
        r = np.array([-0.02, 0.01, 0.0, np.nan, -0.05, 0.03])
        assert sorted(tail_sample(r, "left")) == [0.02, 0.05]
        assert sorted(tail_sample(r, "right")) == [0.01, 0.03]
        with pytest.raises(ValueError):
            tail_sample(r, "middle")

    def test_diagnose_returns_uses_left_tail(self) -> None:
        losses = pareto(3.0, seed=2) * 0.01
        r = np.concatenate([-losses, np.full(100, 0.001)])
        diag = RegularVariationDetector(FAST).diagnose_returns(r, "left")
        assert diag.n == N

    def test_diagnose_panel_shape_and_min_obs(self) -> None:
        df = pd.DataFrame({"A": np.r_[-pareto(3.0, n=1500, seed=1) * 0.01, pareto(3.0, n=1500, seed=2) * 0.01],
                           "B": np.r_[np.full(100, 0.01), np.full(2900, np.nan)]})
        out = diagnose_panel(df, RegularVariationDetector(FAST), min_obs=750, label="test")
        assert len(out) == 4
        assert set(out["series"]) == {"test"}
        assert (out.loc[out["symbol"] == "B", "verdict"] == "INSUFFICIENT_DATA").all()
