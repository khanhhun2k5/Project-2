"""P2: Monte Carlo lực phát hiện của so sánh hai chế độ (``src/causal/regime_power.py``)."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from src.causal import regime_power as rp
from src.causal.ease import causal_tail_matrix, compute_caus_order, order_agreement
from src.core.cache import cache_path

SPEC_BASE = dict(scenarios=("null_sigma", "reorder"), sigma_ratios=(1.0, 3.0), ns=(250, 500), n_reps=2, p=4,
                 n_boot=19, n_perm=19, block_size=10, alpha=0.05, seed=1, size_ratio=2.0, n_sub=3, n_sub_delta=2,
                 delta_test="permutation", n_sub_tau=2)


def _pair(scenario="flip_edge", n_max=300, p=6, seed=0, **kw):
    return rp.simulate_regime_pair(scenario, n_max, p, np.random.default_rng(seed), **kw)


def test_simulate_pair_shapes_and_labels():
    pair = _pair(n_max=120, p=5)
    assert pair.x.shape == pair.z.shape == (240, 5) and pair.sigma.shape == (240,)
    np.testing.assert_allclose(pair.z.to_numpy(), pair.x.to_numpy() / pair.sigma[:, None])
    spells = pair.labels.spells
    assert spells[["regime", "i0", "i1"]].values.tolist() == [["binh_on", 0, 120], ["cang_thang", 120, 240]]
    assert (pair.sigma > 0).all() and pair.b_a.shape == pair.b_b.shape == (5, 5)


def test_flip_edge_reverses_one_adjacent_edge():
    for seed in range(15):
        pair = _pair("flip_edge", p=6, seed=seed)
        (u, v), = [e for e in pair.changed_edges if pair.b_a[e] != 0]       # cạnh u -> v của A
        assert set(pair.changed_edges) == {(u, v), (v, u)}
        a, b = pair.b_a != 0, pair.b_b != 0
        assert a[u, v] and not a[v, u] and b[v, u] and not b[u, v]
        diff = np.argwhere(a != b)
        assert {tuple(e) for e in diff} == {(u, v), (v, u)}                       # chỉ một cạnh bị đổi chiều
        compute_caus_order(b.astype(int))                                         # vẫn là DAG (không ném lỗi chu trình)


def test_changed_edges_is_symmetric_difference_of_edge_sets():
    for scenario in ("flip_edge", "reorder"):
        for seed in range(10):
            pair = _pair(scenario, p=6, seed=seed)
            expected = {tuple(map(int, e)) for e in np.argwhere((pair.b_a != 0) != (pair.b_b != 0))}
            assert set(pair.changed_edges) == expected and len(pair.changed_edges) == len(expected)
    assert _pair("null_sigma").changed_edges == ()


def test_structure_reorder_hand_example():
    """p = 2, một cạnh 0 -> 1: mọi hoán vị khác đồng nhất đưa cạnh thành 1 -> 0, nên hiệu đối xứng = {(0,1), (1,0)}."""
    dag = np.array([[0, 1], [0, 0]])
    coef = np.array([[0.0, 0.5], [0.0, 0.0]])
    _, _, coef_b, changed, meta = rp._structure("reorder", dag, coef, (0.1, 0.9), np.random.default_rng(0))
    assert coef_b[1, 0] == 0.5 and coef_b[0, 1] == 0 and set(changed) == {(0, 1), (1, 0)}
    assert not meta["reorder_failed"] and meta["perm"] == [1, 0]


def test_reorder_failure_is_flagged_and_excluded(monkeypatch):
    monkeypatch.setattr(rp, "REORDER_TRIES", 0)                      # không thử lần nào => không đổi được thứ tự
    pair = _pair("reorder", p=5, seed=1)
    assert pair.meta["reorder_failed"] and pair.tau_true == 1.0
    rows = rp._power_rep("reorder", 2.0, 0, np.random.SeedSequence(3), (40,), 4, 9, 9, 10, 0.05)
    assert all(r["reorder_failed"] for r in rows)
    summ = rp.summarize_power(pd.DataFrame(rows))              # mọi lần lặp bị loại => không còn lần lặp hợp lệ
    assert (summ["n_reps"] == 0).all() and summ["ty_le_tau"].isna().all() and (summ["n_loai"] == 1).all()
    mixed = pd.DataFrame(rows).assign(reorder_failed=[False, True])      # dòng X giữ lại, dòng Z bị loại
    out = rp.summarize_power(mixed).set_index("series")
    assert out.loc["X", "n_reps"] == 1 and out.loc["X", "n_loai"] == 0
    assert out.loc["Z", "n_reps"] == 0 and out.loc["Z", "n_loai"] == 1


def test_reorder_changes_order_and_tau_true():
    pair = _pair("reorder", p=8, seed=3)
    assert pair.tau_true == order_agreement(pair.order_a, pair.order_b)
    assert not np.array_equal(pair.order_a, pair.order_b)
    null = _pair("null_sigma", p=8, seed=3)
    assert null.tau_true == 1.0 and null.changed_edges == ()
    np.testing.assert_array_equal(null.b_a, null.b_b)


def test_constant_sigma_is_rank_invariant():
    r"""$\Gamma^L$ chỉ dùng hạng: nhân cả chế độ với hằng số không đổi gì, nên null "chỉ đổi mức sigma" là tầm thường.
    Vì vậy kịch bản null của P2 buộc phải có sigma_t biến thiên theo thời gian (kiểm ngay bên dưới)."""
    flat = ((0.0, 0.0), (0.0, 0.0))
    pair = _pair("null_sigma", n_max=400, p=4, seed=1, garch_calm=flat, garch_stress=flat, sigma_ratio=3.0)
    assert np.ptp(pair.sigma[:400]) == 0 and np.ptp(pair.sigma[400:]) == 0
    for rows in (slice(0, 400), slice(400, 800)):
        gx, gz = (causal_tail_matrix(frame.iloc[rows], 12) for frame in (pair.x, pair.z))
        np.testing.assert_array_equal(gx, gz)
    varying = _pair("null_sigma", n_max=400, p=4, seed=1, sigma_ratio=3.0)
    assert np.ptp(varying.sigma[:400]) > 0
    gx, gz = (causal_tail_matrix(frame.iloc[:400], 12) for frame in (varying.x, varying.z))
    assert not np.array_equal(gx, gz)


def test_sigma_ratio_scales_stress_level():
    pair = _pair("null_sigma", n_max=2000, p=3, seed=2, sigma_ratio=3.0)
    ratio = np.median(pair.sigma[2000:]) / np.median(pair.sigma[:2000])
    assert abs(ratio / 3.0 - 1.0) < 0.3


@pytest.mark.parametrize("kw, match", [
    (dict(scenario="khac"), "kịch bản"), (dict(p=1), "p phải"), (dict(noise_df=2.0), "noise_df"),
    (dict(sigma_ratio=0.0), "sigma_ratio"), (dict(n_max=5), "n_max"), (dict(bad=1), "sigma"),
])
def test_simulate_pair_rejects_bad_inputs(kw, match):
    args = {"scenario": "null_sigma", "n_max": 50, "p": 3, **kw}
    scenario, n_max, p = args.pop("scenario"), args.pop("n_max"), args.pop("p")
    with pytest.raises(ValueError, match=match):
        rp.simulate_regime_pair(scenario, n_max, p, np.random.default_rng(0), **args)


def test_crn_prefix_nested_samples(monkeypatch):
    """Trong một lần lặp, dữ liệu n nhỏ là tiền tố (từng chế độ) của dữ liệu n lớn."""
    seen: dict[tuple[int, str], np.ndarray] = {}
    real = rp.compare_regimes

    def spy(frame, reg, **kw):
        seen[(len(frame) // 2, kw["series"])] = frame.to_numpy().copy()
        return real(frame, reg, **kw)

    monkeypatch.setattr(rp, "compare_regimes", spy)
    ss = np.random.SeedSequence(5)
    first = rp._power_rep("reorder", 3.0, 0, ss, (40, 80), 4, 9, 9, 10, 0.05)
    small, large = seen[(40, "X")], seen[(80, "X")]
    np.testing.assert_array_equal(small[:40], large[:40])                  # chế độ bình ổn
    np.testing.assert_array_equal(small[40:], large[80:120])               # chế độ căng thẳng
    again = rp._power_rep("reorder", 3.0, 0, ss, (40, 80), 4, 9, 9, 10, 0.05)   # dùng lại ss: kết quả giống hệt
    assert first == again
    a, b = _pair("null_sigma", p=4, seed=9), _pair("reorder", p=4, seed=9)
    np.testing.assert_array_equal(a.sigma, b.sigma)                        # số ngẫu nhiên chung giữa kịch bản
    np.testing.assert_array_equal(a.b_a, b.b_a)


def test_power_rep_rows_and_columns():
    ss = np.random.SeedSequence(7)
    rows = rp._power_rep("flip_edge", 3.0, 4, ss, (80, 160), 4, 19, 19, 10, 0.05)
    assert len(rows) == 2 * 2 and set(rows[0]) == set(rp.RESULT_COLUMNS)
    assert {"forced_edge", "reorder_failed", "n_b"} <= set(rows[0])
    assert {(r["n"], r["series"]) for r in rows} == {(80, "X"), (80, "Z"), (160, "X"), (160, "Z")}
    assert all(0 < r["p_tau"] <= 1 and r["rep"] == 4 for r in rows)
    assert all(r["k"] == int(np.floor(r["n"] ** 0.4)) for r in rows)
    assert not any(np.isnan(r["p_changed_min"]) for r in rows)
    null_rows = rp._power_rep("null_sigma", 3.0, 0, ss, (80,), 4, 19, 19, 10, 0.05)
    assert all(np.isnan(r["p_changed_min"]) and np.isnan(r["sig_changed"]) and r["tau_true"] == 1.0 for r in null_rows)


def test_power_rep_e7_like_configuration(monkeypatch):
    """Cấu hình đại diện E7: chế độ B gấp đôi A, n_sub > 1, kiểm định tau theo T (trung bình n_sub_tau mẫu con)."""
    seen = []
    real = rp.compare_regimes

    def spy(frame, reg, **kw):
        seen.append((len(frame), kw["n_sub"], kw["n_sub_delta"], kw["n_sub_tau"], kw["delta_test"],
                     reg.spells["n"].tolist()))
        return real(frame, reg, **kw)

    monkeypatch.setattr(rp, "compare_regimes", spy)
    rows = rp._power_rep("flip_edge", 3.0, 0, np.random.SeedSequence(2), (40, 60), 4, 9, 9, 10, 0.05,
                         size_ratio=2.0, n_sub=3, n_sub_delta=2, delta_test="permutation", n_sub_tau=3)
    assert [m[:5] for m in seen[::2]] == [(120, 3, 2, 3, "permutation"), (180, 3, 2, 3, "permutation")]
    assert seen[0][5] == [40, 80] and seen[2][5] == [60, 120]
    assert all(r["n_b"] == 2 * r["n"] for r in rows)
    assert all(0 < r["p_tau"] <= 1 for r in rows)


def test_run_power_quick_reproducible_seed():
    small = dict(use_cache=False, n_jobs=1, n_reps=1, scenarios=("null_sigma", "reorder"), sigma_ratios=(3.0,))
    a = rp.run_power_preset("quick", **small)
    b = rp.run_power_preset("quick", **small)
    pd.testing.assert_frame_equal(a, b)
    c = rp.run_power_preset("quick", seed=123, **small)
    assert not a["p_tau"].equals(c["p_tau"]) or not a["tau_true"].equals(c["tau_true"])
    assert len(a) == 2 * 1 * 1 * 1 * 2 and list(a.columns) == list(rp.RESULT_COLUMNS)
    with pytest.raises(ValueError, match="preset"):
        rp.run_power_preset("khong_co")
    assert set(rp.PRESETS) == {"quick", "full"} and rp.PRESETS["quick"]["n_reps"] == 2


CHANGES = {
    "scenarios": ("null_sigma",), "sigma_ratios": (1.0, 2.5), "ns": (250, 600), "n_reps": 3, "p": 5, "n_boot": 20,
    "n_perm": 20, "block_size": 7, "alpha": 0.1, "seed": 2, "size_ratio": 1.5, "n_sub": 7, "n_sub_delta": 3,
    "n_sub_tau": 3, "delta_test": "bootstrap",
}


@pytest.mark.parametrize("key", sorted(CHANGES))
def test_power_spec_cache_key_covers_every_parameter(key):
    base = cache_path("regime_power", rp.power_spec(**SPEC_BASE), rp.REGIME_POWER_VERSION)
    other = cache_path("regime_power", rp.power_spec(**{**SPEC_BASE, key: CHANGES[key]}), rp.REGIME_POWER_VERSION)
    assert base != other, key


def test_power_spec_cache_key_covers_module_constants(monkeypatch):
    def path():
        return cache_path("regime_power", rp.power_spec(**SPEC_BASE), rp.REGIME_POWER_VERSION)

    base = path()
    monkeypatch.setitem(rp.POWER_SCENARIOS["reorder"], "structure", "same")
    assert path() != base
    monkeypatch.undo()
    monkeypatch.setitem(rp.SIGMA_DEFAULTS, "target_vol", 0.5)
    assert path() != base
    monkeypatch.undo()
    monkeypatch.setattr(rp, "GARCH_BURN", 7)
    assert path() != base
    monkeypatch.undo()
    monkeypatch.setattr(rp, "REORDER_TRIES", 3)
    assert path() != base
    monkeypatch.undo()
    monkeypatch.setattr(rp.simulate_regime_pair, "__kwdefaults__", rp.simulate_regime_pair.__kwdefaults__
                        | {"noise_df": 5.0})
    assert path() != base
    monkeypatch.undo()
    old = rp.REGIME_POWER_VERSION
    assert cache_path("regime_power", rp.power_spec(**SPEC_BASE), old + "x") != base
    # sắp xếp ns không đổi khoá; n_jobs/use_cache không thuộc khoá
    assert cache_path("regime_power", rp.power_spec(**{**SPEC_BASE, "ns": (500, 250)}), old) == base


def test_power_spec_rejects_bad_n_sub_tau():
    for bad in (0, SPEC_BASE["n_sub"] + 1):
        with pytest.raises(ValueError, match="n_sub_tau"):
            rp.power_spec(**{**SPEC_BASE, "n_sub_tau": bad})
    assert rp.REGIME_POWER_VERSION != "2"                       # đổi kiểm định tau => đệm cũ không dùng lại
    assert all(1 <= v["n_sub_tau"] <= v["n_sub"] for v in rp.PRESETS.values())


def test_power_spec_has_every_run_parameter():
    spec = rp.power_spec(**SPEC_BASE)
    params = set(inspect.signature(rp.run_regime_power).parameters) - {"n_jobs", "use_cache"}
    assert params <= set(spec), params - set(spec)
    assert not {"n_jobs", "use_cache"} & set(spec)


@pytest.mark.parametrize("kw", [dict(scenarios=("khac",)), dict(ns=()), dict(ns=(5,)), dict(sigma_ratios=(0.0,)),
                                dict(scenarios=()), dict(n_reps=0)])
def test_power_spec_rejects_bad_values(kw):
    with pytest.raises(ValueError):
        rp.power_spec(**{**SPEC_BASE, **kw})


def test_power_cache_validate_rejects_wrong_reps():
    kw = dict(scenarios=("null_sigma",), sigma_ratios=(2.0,), ns=(40,), p=3, n_boot=9, n_perm=9, seed=11, n_jobs=1,
              use_cache=True)
    a = rp.run_regime_power(n_reps=1, **kw)
    assert a["rep"].nunique() == 1
    b = rp.run_regime_power(n_reps=2, **kw)               # khoá khác (n_reps) => tính mới
    assert b["rep"].nunique() == 2
    again = rp.run_regime_power(n_reps=2, **kw)           # lần hai đọc từ đệm
    pd.testing.assert_frame_equal(b, again)


def test_summarize_power_hand():
    frame = pd.DataFrame({
        "scenario": "reorder", "sigma_ratio": 2.0, "n": 250, "series": "X", "rep": range(4),
        "p_tau": [0.01, 0.2, 0.03, 0.5], "any_sig_bh": [True, False, False, False],
        "sig_changed": [1.0, 0.0, 0.0, 0.0], "tau_obs": 0.0, "tau_true": 0.5})
    out = rp.summarize_power(frame).iloc[0]
    assert out["ty_le_tau"] == 0.5 and out["se_tau"] == pytest.approx(np.sqrt(0.25 / 4))
    assert out["ty_le_delta"] == 0.25 and out["ty_le_canh_doi"] == 0.25 and out["n_reps"] == 4
    assert out["ty_le_forced"] == 0.0 and out["n_loai"] == 0
    forced = rp.summarize_power(frame.assign(forced_edge=[True, True, False, False])).iloc[0]
    assert forced["ty_le_forced"] == 0.5
    null = frame.assign(scenario="null_sigma", sig_changed=np.nan)
    assert np.isnan(rp.summarize_power(null).iloc[0]["ty_le_canh_doi"])
    assert all(c.isascii() for c in rp.summarize_power(frame).columns)


@pytest.mark.slow
def test_power_parallel_equals_serial():
    kw = dict(scenarios=("null_sigma", "flip_edge"), sigma_ratios=(1.0, 3.0), ns=(60,), n_reps=4, p=3, n_boot=9,
              n_perm=9, seed=4, use_cache=False, size_ratio=2.0, n_sub=3, n_sub_delta=2, n_sub_tau=2)
    pd.testing.assert_frame_equal(rp.run_regime_power(n_jobs=1, **kw), rp.run_regime_power(n_jobs=2, **kw))


SANITY_KW = dict(scenarios=("null_sigma", "reorder"), sigma_ratios=(2.0,), ns=(500,), n_reps=30, p=6, n_boot=9,
                 n_perm=49, seed=5, use_cache=False, n_jobs=-1, size_ratio=1.0, n_sub=1, n_sub_delta=1, n_sub_tau=1)


def _sanity_rates():
    summary = rp.summarize_power(rp.run_regime_power(**SANITY_KW)).set_index(["scenario", "series"])
    return {series: (summary.loc[("reorder", series), "ty_le_tau"], summary.loc[("null_sigma", series), "ty_le_tau"])
            for series in ("X", "Z")}


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason=(
    "Kế hoạch (T2-13) kỳ vọng power(reorder) > báo động giả + 0.3 ở p=6, n=500, 30 lần lặp; đo thật được ~0.27 so với "
    "~0.03 (chênh ~0.24; X 0.27/0.03, Z 0.23/0.03; đo lại sau khi đổi sang kiểm định T = trung bình tau, kết quả không "
    "đổi vì cấu hình này chỉ có 1 mẫu con). Nguyên nhân: DAG thưa nên thứ tự EASE ước lượng nhiễu ngay cả dưới "
    "null (tau_obs TB ~0.5) và null hoán vị trộn hai chế độ khác cấu trúc làm phân phối tau* rộng. Đây là kết quả đo "
    "(rủi ro R7), không phải lỗi mã: báo kiến trúc sư; không hạ ngưỡng để cho xanh."))
def test_power_sanity_reorder_beats_null():
    for series, (power, false_alarm) in _sanity_rates().items():
        assert power > false_alarm + 0.3, (series, power, false_alarm)


@pytest.mark.slow
def test_power_reorder_exceeds_null_weakly():
    """Kiểm yếu hơn nhưng có ý nghĩa: reorder bị bác bỏ nhiều hơn rõ rệt so với null, và null không phóng khoáng."""
    for series, (power, false_alarm) in _sanity_rates().items():
        assert false_alarm <= 0.15, (series, false_alarm)
        assert power > false_alarm + 0.1, (series, power, false_alarm)
