"""Chọn mã, các phép kiểm chứng và thị trường mô phỏng của notebook 11."""
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from src import figures, local_checks
from src.assumptions import slopes
from src.five_dim import REALISTIC, Calibration, World, simulate_five
from src.local_tail import local_coefficients
from src.local_study import LOCAL, METHODS, _lagged_rows, bootstrap_orders, linear_with_visible_band, orders, scores_of, simulation_study, tighter_band

SETTING = Calibration(np.array([1.1, 1.3, 1.1, 0.9]), np.full(4, 0.010), 0.006, 0.07)


def sample(world=REALISTIC, seed=0, n=3000):
    return simulate_five(np.random.default_rng(seed), world, SETTING, n)[0]


def slope_table(changes: dict) -> pd.DataFrame:
    rows = {}
    for name, (low, high) in changes.items():
        rows[name, "ngày thường"] = {"b": 1.0, "cận dưới": 0.9, "cận trên": 1.1}
        rows[name, "sốc trừ thường"] = {"b": (low + high) / 2, "cận dưới": low, "cận trên": high}
    return pd.DataFrame(rows).T


def test_screen_needs_linearity_a_visible_band_and_distinct_sectors():
    profile = pd.DataFrame({"ngành": list("aabcd"), "chạm biên": [0.05, 0.05, 0.05, 0.001, 0.05]}, index=list("ABCDE"))
    slope = slope_table({"A": (-0.1, 0.12), "B": (-0.1, 0.3), "C": (0.1, 0.5), "D": (-0.1, 0.1), "E": (-0.2, 0.6)})
    table = linear_with_visible_band(profile, slope, count=2)
    assert set(table.index[table["chọn"]]) == {"A", "E"}  # B trùng ngành, C không tuyến tính, D hiếm khi chạm biên
    with pytest.raises(ValueError):
        linear_with_visible_band(profile, slope, count=3)


def test_regimes_and_asymmetry_scale_the_right_parts():
    calm = World(limited=False, edge_probability=0.0)
    base, moved = sample(calm), sample(replace(calm, regimes=((1.0, 1.0), (3.0, 1.0))))
    ratio = moved.y[:, -1] / base.y[:, -1]
    assert np.allclose(ratio[:1500], 1) and np.allclose(ratio[1500:], 3)
    skew = sample(replace(calm, asymmetry=0.5))
    down = base.y[:, -1] < 0
    extra = (skew.y - base.y)[:, :4]
    assert np.allclose(extra[~down], 0)
    assert np.allclose(extra[down], 0.5 * base.y[down][:, [-1]] * SETTING.beta)


def test_narrower_band_leaves_lambda_unchanged_but_moves_psi():
    table = local_checks.band_experiment(sample(), np.array([0.07, 0.05, 0.035]))
    assert (table["lệch Λ"] == 0).all()
    assert table["lệch Ψ"].iloc[-1] > 0.05
    assert table["chạm biên"].is_monotonic_increasing


def test_tighter_band_never_widens():
    data = sample()
    narrow = tighter_band(data, 0.04)
    assert np.abs(narrow.y[:, :4]).max() == pytest.approx(0.04)
    assert np.array_equal(narrow.y[:, 4], data.y[:, 4])
    assert np.array_equal(tighter_band(data, 0.5).y, data.y)


def test_sign_gap_finds_asymmetry():
    draws = np.random.default_rng(1).integers(0, 6000, (60, 6000))
    world = World(limited=False, edge_probability=0.0)
    skewed = local_checks.sign_gap(sample(replace(world, asymmetry=0.8), n=6000), draws)
    assert (skewed["cận dưới"] > 0).all()
    even = local_checks.sign_gap(sample(world, n=6000), draws)
    assert ((even["cận dưới"] < 0) & (even["cận trên"] > 0)).sum() >= 3


def test_heavier_tail_test_is_one_sided():
    shapes = pd.DataFrame({"ξ": [0.5, 0.0, 0.2], "sai số chuẩn": 0.05}, index=pd.MultiIndex.from_tuples([("A", "trên"), ("B", "trên"), ("M", "trên")]))
    p = local_checks.heavier_than_market(shapes, "M")["p một phía"]
    assert p["A", "trên"] > 0.99 and p["B", "trên"] < 0.01


def test_joint_shocks_of_independent_series_match_the_tail():
    table = local_checks.joint_shocks(np.random.default_rng(2).standard_t(3, (100_000, 3)))
    assert np.allclose(table["trung bình"], table.index, atol=0.008)


def test_bootstrap_keeps_the_original_order_for_the_identity_sample():
    data = sample(n=1200)
    rows = np.tile(np.arange(1200), (3, 1))
    found, boot = orders(data, np.arange(1200)), bootstrap_orders(data, rows, batch=2)
    for method in METHODS:
        assert np.array_equal(boot[method], np.tile(found[method], (3, 1)))


def test_simulation_is_reproducible_and_finds_the_root():
    run = lambda workers: simulation_study({"a": REALISTIC}, SETTING, 3000, 4, draws=5, seed=1, workers=workers)
    first = run(2)
    pd.testing.assert_frame_equal(first, run(1))
    assert first[first["phương pháp"] == LOCAL]["gốc"].all()


def test_formats_are_saved_in_separate_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(figures, "OUTPUT_DIRS", {"png": tmp_path / "figures", "pdf": tmp_path / "pdf"})
    figures.save(figures.plt.figure(), "x")
    assert [p.relative_to(tmp_path).as_posix() for p in sorted(tmp_path.rglob("x.*"))] == ["figures/x.png", "pdf/x.pdf"]


def test_band_does_not_fake_nonlinearity():
    """Thị trường tuyến tính chặt, chạm biên nhiều: khoảng 95% phải chứa 0 ở hầu hết các mã."""
    world, rng = World(volatility=0.4, alpha=(4.0, 4.0), edge_probability=0.0, tightness=0.6), np.random.default_rng(3)
    kept = []
    for seed in range(4):
        table = slopes(sample(world, seed, 3400), rng.integers(0, 3400, (100, 3400)), within_band=True).xs("sốc trừ thường", level=1)
        kept += ((table["cận dưới"] <= 0) & (table["cận trên"] >= 0)).tolist()
    assert np.mean(kept) >= 0.8


def test_sign_gap_is_not_shrunk_by_the_band():
    world = replace(REALISTIC, asymmetry=0.8, edge_probability=0.0)
    gap = local_checks.sign_gap(sample(world, n=20_000), np.arange(20_000)[None])["giảm trừ tăng"]
    assert np.allclose(gap, 0.8 * SETTING.beta, atol=0.12)


def test_missing_shocks_raise_instead_of_ordering():
    data = sample(replace(REALISTIC, tightness=0.12))
    with pytest.raises(ValueError):
        local_coefficients(scores_of(data))


def test_a_silent_method_counts_as_wrong():
    table = simulation_study({"a": replace(REALISTIC, tightness=0.24)}, SETTING, 3000, 2, workers=1).set_index("phương pháp")
    assert table.loc[LOCAL, "không trả lời"].all() and not table.loc[LOCAL, "gốc"].any() and (table.loc[LOCAL, "lỗi"] == 0.5).all()


def test_var_pairs_skip_gaps():
    data = sample(n=1000)
    follows = np.ones(1000, bool)
    follows[[0, 500]] = False
    gapped = replace(data, follows=follows)
    assert set(np.arange(1000)) - set(_lagged_rows(gapped, np.arange(1000))) == {0, 500}
    batch = _lagged_rows(gapped, np.array([[0, 500, 7], [999, 1, 500]]))
    assert batch.tolist() == [[1, 501, 7], [999, 1, 501]]
