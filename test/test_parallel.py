"""``core.parallel``: thứ tự, hạt giống, chống song song lồng; kết quả không phụ thuộc ``n_jobs``."""
from __future__ import annotations

import logging
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src import config
from src.core import logging as core_logging
from src.core import parallel
from src.core.parallel import pmap, resolve_n_jobs, spawn_seeds


def test_spawn_seeds_matches_nested_spawn():
    root = np.random.SeedSequence(123)
    expected = [ss for child in root.spawn(3) for sub in child.spawn(2) for ss in sub.spawn(4)]
    got = spawn_seeds(123, 3, 2, 4)
    assert len(got) == len(expected) == 24
    for a, b in zip(got, expected):
        assert a.spawn_key == b.spawn_key
        np.testing.assert_array_equal(np.random.default_rng(a).random(3), np.random.default_rng(b).random(3))


def test_spawn_seeds_single_level_and_empty():
    assert [s.spawn_key for s in spawn_seeds(1, 5)] == [(i,) for i in range(5)]
    assert spawn_seeds(1, 0) == []


def test_resolve_n_jobs():
    assert resolve_n_jobs(1) == 1
    assert resolve_n_jobs(3) == 3
    assert resolve_n_jobs(-1) >= 1
    with pytest.raises(ValueError):
        resolve_n_jobs(0)


def test_resolve_n_jobs_defaults_to_run_settings(monkeypatch):
    monkeypatch.setattr(config.RUN, "n_jobs", 2)
    assert resolve_n_jobs(None) == 2


def test_pmap_serial_keeps_order():
    assert pmap(math.pow, [(i, 2) for i in range(10)], n_jobs=1) == [float(i * i) for i in range(10)]


def test_pmap_empty():
    assert pmap(math.pow, [], n_jobs=4) == []


@pytest.mark.slow
def test_pmap_parallel_keeps_order_and_matches_serial():
    tasks = [(i, 3) for i in range(24)]
    assert pmap(math.pow, tasks, n_jobs=2) == pmap(math.pow, tasks, n_jobs=1)


def test_pmap_propagates_exceptions():
    with pytest.raises(ValueError):
        pmap(math.sqrt, [(-1.0,)], n_jobs=1)


def test_nested_pmap_runs_serially_inside_tasks():
    assert pmap(resolve_n_jobs, [(8,)] * 4, n_jobs=1) == [1, 1, 1, 1]
    assert resolve_n_jobs(8) == 8                       # cờ được trả về sau khi xong


@pytest.mark.slow
def test_nested_pmap_runs_serially_inside_workers():
    assert pmap(resolve_n_jobs, [(8,)] * 8, n_jobs=2) == [1] * 8


def test_timed_step_logs_and_keeps_signature(caplog):
    @core_logging.timed_step("demo")
    def step(a: int, b: int = 2) -> int:
        """doc"""
        return a + b

    core_logging.TIMINGS.clear()
    logger = core_logging.get_logger()
    logger.propagate = True
    with caplog.at_level(logging.INFO, logger=core_logging.LOGGER_NAME):
        assert step(1) == 3
    assert core_logging.TIMINGS[-1]["step"] == "demo"
    assert step.__name__ == "step" and step.__doc__ == "doc"
    assert "demo xong" in caplog.text


def test_write_timings(tmp_path):
    core_logging.TIMINGS[:] = [{"step": "a", "seconds": 1.5}]
    out = core_logging.write_timings(tmp_path / "t" / "timings.csv")
    assert out.read_text(encoding="utf-8-sig").splitlines() == ["step,seconds", "a,1.5"]


def test_parallel_module_does_not_import_matplotlib():
    code = "import sys; import src.core.parallel; sys.exit('matplotlib' in sys.modules or 'pandas' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=config.ROOT).returncode == 0


# ---------------------------------------------------------------------------
# Kết quả không phụ thuộc n_jobs (n_jobs=1 so với n_jobs=2, so khớp chính xác)
# ---------------------------------------------------------------------------

def _returns(p: int = 3, n: int = 1200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.standard_t(3.0, (n, p)) * 0.01, columns=[f"S{j}" for j in range(p)])


@pytest.mark.slow
def test_diagnose_panel_independent_of_n_jobs():
    from src.tail import DetectorConfig, RegularVariationDetector, diagnose_panel
    det = RegularVariationDetector(DetectorConfig(n_boot=5, seed=1))
    data = _returns()
    one = diagnose_panel(data, det, min_obs=750, label="x", n_jobs=1)
    two = diagnose_panel(data, det, min_obs=750, label="x", n_jobs=2)
    pd.testing.assert_frame_equal(one, two, check_exact=True)
    assert len(one) == 6


def test_diagnose_panel_insufficient_rows_keep_position():
    from src.tail import DetectorConfig, RegularVariationDetector, diagnose_panel
    data = _returns(2)
    data.iloc[300:, 0] = np.nan                                  # S0 chỉ có 300 quan sát
    out = diagnose_panel(data, RegularVariationDetector(DetectorConfig(n_boot=0)), min_obs=750, n_jobs=1)
    assert list(zip(out["symbol"], out["tail"])) == [("S0", "left"), ("S0", "right"), ("S1", "left"), ("S1", "right")]
    assert out["verdict"].tolist()[:2] == ["INSUFFICIENT_DATA"] * 2


@pytest.mark.slow
def test_gpd_table_independent_of_n_jobs():
    from src.tail import gpd_table
    data = _returns(3)
    pd.testing.assert_frame_equal(gpd_table(data, n_jobs=1), gpd_table(data, n_jobs=2), check_exact=True)


def test_gpd_table_short_series_gives_note_row():
    from src.tail import gpd_table
    out = gpd_table(_returns(1, n=100), n_jobs=1)
    assert out["note"].notna().all() and len(out) == 2


@pytest.mark.slow
def test_student_t_df_independent_of_n_jobs():
    from src import eda_stats
    data = _returns(6, n=400)
    pd.testing.assert_frame_equal(eda_stats.student_t_df_by_symbol(data, n_jobs=1),
                                  eda_stats.student_t_df_by_symbol(data, n_jobs=2), check_exact=True)


def test_student_t_df_skips_short_columns():
    from src import eda_stats
    data = _returns(2, n=400)
    data.iloc[100:, 1] = np.nan
    assert eda_stats.student_t_df_by_symbol(data, min_obs=250, n_jobs=1)["symbol"].tolist() == ["S0"]


@pytest.mark.slow
def test_run_violation_experiment_independent_of_n_jobs():
    from src.causal import experiments as ex
    kw = dict(scenarios=["baseline", "market_factor"], n_reps=2, n=300, p=4, alpha=3.0, n_boot=10, n_perm=19)
    one = ex.run_violation_experiment(**kw, n_jobs=1)
    two = ex.run_violation_experiment(**kw, n_jobs=2)
    pd.testing.assert_frame_equal(one, two, check_exact=True)
    assert one["scenario"].tolist() == ["baseline"] * 2 + ["market_factor"] * 2
    assert one["rep"].tolist() == [0, 1, 0, 1]


@pytest.mark.slow
def test_run_consistency_experiment_independent_of_n_jobs():
    from src.causal import experiments as ex
    kw = dict(ns=(200, 300), p=4, alphas=(1.5, 3.0), n_reps=2, prob_connect=0.3, seed=11)
    one = ex.run_consistency_experiment(**kw, n_jobs=1)
    two = ex.run_consistency_experiment(**kw, n_jobs=2)
    pd.testing.assert_frame_equal(one, two, check_exact=True)
    assert list(zip(one["alpha"], one["n"]))[::2] == [(1.5, 200), (1.5, 300), (3.0, 200), (3.0, 300)]


@pytest.mark.slow
def test_k_exponent_sweep_independent_of_n_jobs():
    from src.causal import benchmark as bm
    kw = dict(ns=(300,), ps=(4,), alphas=(1.5, 2.5), nus=(0.3, 0.4), n_reps=4, seed=3)
    pd.testing.assert_frame_equal(bm.run_k_exponent_sweep(**kw, n_jobs=1), bm.run_k_exponent_sweep(**kw, n_jobs=2),
                                  check_exact=True)


@pytest.mark.slow
def test_method_benchmark_independent_of_n_jobs():
    from src.causal import benchmark as bm
    kw = dict(ns=(300,), ps=(4,), alpha=1.5, n_reps=4, settings=("linear",),
              methods=("ease", "ica_lingam", "random"), seed=5)
    pd.testing.assert_frame_equal(bm.run_method_benchmark(**kw, n_jobs=1), bm.run_method_benchmark(**kw, n_jobs=2),
                                  check_exact=True)


def test_method_benchmark_replays_worker_warnings(monkeypatch):
    from src.causal import benchmark as bm

    def boom(x, rng):
        raise RuntimeError("hỏng")

    monkeypatch.setitem(bm.METHODS, "ease", boom)
    with pytest.warns(UserWarning, match="ease lỗi"):
        out = bm.run_method_benchmark(ns=(200,), ps=(3,), n_reps=1, settings=("linear",), methods=("ease",),
                                      n_jobs=1)
    assert out["sid"].isna().all()


def _real_like(n: int = 500, p: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    z = rng.standard_t(2.5, (n, p))
    z[:, 1] += 0.6 * z[:, 0]
    return pd.DataFrame(z, columns=list("ABCD")[:p])


@pytest.mark.slow
def test_bootstrap_orders_independent_of_n_jobs():
    from src.causal import diagnostics as dg
    data = _real_like()
    np.testing.assert_array_equal(dg.bootstrap_orders(data, n_boot=8, seed=1, n_jobs=1),
                                  dg.bootstrap_orders(data, n_boot=8, seed=1, n_jobs=2))


@pytest.mark.slow
def test_tail_coeff_path_independent_of_n_jobs():
    from src.causal import benchmark as bm
    data = _real_like()
    kw = dict(pairs=[("A", "B")], nus=(0.3, 0.4), tails=("both", "upper"), n_boot=8, seed=2)
    pd.testing.assert_frame_equal(bm.tail_coeff_path(data, **kw, n_jobs=1), bm.tail_coeff_path(data, **kw, n_jobs=2),
                                  check_exact=True)


@pytest.mark.slow
def test_bootstrap_sid_path_independent_of_n_jobs():
    from src.causal import benchmark as bm
    from src.causal.ease import ease
    from src.causal.sid import complete_dag_from_order
    data = _real_like()
    ref = complete_dag_from_order(ease(data).order)
    kw = dict(nus=(0.3, 0.4), n_boot=3, seed=7)
    pd.testing.assert_frame_equal(bm.bootstrap_sid_path(data, ref, **kw, n_jobs=1),
                                  bm.bootstrap_sid_path(data, ref, **kw, n_jobs=2), check_exact=True)
