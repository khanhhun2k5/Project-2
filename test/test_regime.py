"""P1: nhãn chế độ, lấy mẫu theo đoạn, Benjamini-Hochberg và so sánh hai chế độ (``src/causal/regime.py``)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.causal.diagnostics import moving_block_indices
from src.causal.ease import causal_tail_coeff, causal_tail_matrix, default_k
from src.causal.regime import (
    SPELL_COLUMNS,
    RegimeLabels,
    align_labels,
    benjamini_hochberg,
    block_subsample,
    compare_regimes,
    drop_short_spells,
    event_regimes,
    markov_regimes,
    permutation_split,
    rv_regimes,
    spell_block_bootstrap,
    spells_from_labels,
)

B, C, N = "binh_on", "cang_thang", np.nan


def _labels(values, start="2020-01-01"):
    return pd.Series(np.array(values, dtype=object), index=pd.bdate_range(start, periods=len(values)))


def _spells(*pairs):
    rows = [{"spell_id": i, "regime": B, "start": pd.NaT, "end": pd.NaT, "i0": a, "i1": b, "n": b - a}
            for i, (a, b) in enumerate(pairs)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Nhãn và đoạn
# ---------------------------------------------------------------------------

def test_spells_hand_example():
    sp = spells_from_labels(_labels([B, B, N, B, C, C, B]))
    assert list(sp.columns) == list(SPELL_COLUMNS)
    assert sp[["regime", "i0", "i1", "n"]].values.tolist() == [[B, 0, 2, 2], [B, 3, 4, 1], [C, 4, 6, 2], [B, 6, 7, 1]]
    assert sp["spell_id"].tolist() == [0, 1, 2, 3]


def test_spells_empty_and_all_nan():
    for labels in (pd.Series([], dtype=object, index=pd.DatetimeIndex([])), _labels([N, N, N])):
        sp = spells_from_labels(labels)
        assert len(sp) == 0 and list(sp.columns) == list(SPELL_COLUMNS)


def test_spells_reject_bad_index_or_label():
    good = _labels([B, C, B])
    with pytest.raises(ValueError, match="DatetimeIndex"):
        spells_from_labels(good.iloc[::-1])
    with pytest.raises(ValueError, match="DatetimeIndex"):
        spells_from_labels(pd.Series(good.to_numpy(), index=[good.index[0]] * 3))
    with pytest.raises(ValueError, match="nhãn"):
        spells_from_labels(_labels([B, "khac", B]))


def test_drop_short_spells():
    labels = _labels([B, B, N, B, C, C, B])
    out = drop_short_spells(labels, 2)
    assert out.isna().to_numpy().tolist() == [False, False, True, True, False, False, True]
    assert drop_short_spells(labels, 1).equals(labels)
    with pytest.raises(ValueError):
        drop_short_spells(labels, 0)


def test_align_labels_recomputes_spells():
    labels = _labels([B] * 6)
    reg = RegimeLabels(labels, spells_from_labels(labels), "events")
    calendar = labels.index.delete(3)                                    # lịch X thiếu một ngày giữa đoạn
    # đoạn cũ [0, 6) vẫn liền nhau trong lịch mới (liên tục theo lịch phân tích): 5 phiên
    out = align_labels(reg, calendar)
    assert out.spells[["i0", "i1"]].values.tolist() == [[0, 5]]
    # ngày X có mà nhãn không có => NaN, và đoạn bị cắt làm hai
    wider = labels.index.insert(3, pd.Timestamp("2020-01-04"))           # thứ Bảy, không có nhãn
    out2 = align_labels(reg, wider)
    assert out2.labels.isna().sum() == 1
    assert out2.spells[["i0", "i1"]].values.tolist() == [[0, 3], [4, 7]]
    assert reg.labels.notna().all()                                       # đối tượng gốc không bị sửa


def test_event_regimes_hand():
    index = pd.bdate_range("2020-01-01", periods=10)          # ngày làm việc: 01-01, 02, 03, 06, 07, 08, ...
    ev = {C: [("2020-01-03", "2020-01-07")]}
    reg = event_regimes(index, ev, other=B)
    assert reg.labels.tolist() == [B, B, C, C, C, B, B, B, B, B]
    assert reg.method == "events" and reg.score is None
    assert event_regimes(index, ev).labels.isna().sum() == 7
    with pytest.raises(ValueError, match="chồng"):
        event_regimes(index, {C: [("2020-01-03", "2020-01-07")], B: [("2020-01-07", "2020-01-09")]})
    with pytest.raises(ValueError, match="đầu"):
        event_regimes(index, {C: [("2020-01-07", "2020-01-03")]})
    with pytest.raises(ValueError, match="trùng"):
        event_regimes(index, {C: [("2019-01-01", "2019-02-01")]})
    with pytest.raises(ValueError, match="khoá"):
        event_regimes(index, {"khac": [("2020-01-03", "2020-01-07")]})
    cut = event_regimes(index, {C: [("2019-12-20", "2020-01-02")]})
    assert cut.meta["cat_bien"] and cut.labels.notna().sum() == 2


def _rv_series(values):
    return pd.Series(np.array(values, dtype=float), index=pd.bdate_range("2020-01-01", periods=len(values)))


def test_rv_regimes_hand_numbers():
    # r = [0,0,3,0,0,4,0,0], window=2: RV = [nan,0,3,3,0,4,4,0]; trễ 1: s = [nan,nan,0,3,3,0,4,4]
    # ngưỡng (trung vị của 6 giá trị còn lại [0,3,3,0,4,4]) = 3  =>  s > 3 là căng thẳng
    reg = rv_regimes(_rv_series([0, 0, 3, 0, 0, 4, 0, 0]), window=2, q=0.5, lag=1)
    np.testing.assert_allclose(reg.score.to_numpy(), [N, N, 0, 3, 3, 0, 4, 4])
    assert reg.labels.tolist() == [N, N, B, B, B, B, C, C]
    assert reg.meta["threshold"] == 3.0
    assert reg.spells[["regime", "i0", "i1"]].values.tolist() == [[B, 2, 6], [C, 6, 8]]


def test_rv_regimes_no_lookahead():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(200) * 0.01
    t = 120
    changed = r.copy()
    changed[t] *= 50
    for mode in ("expanding", "full"):
        a = rv_regimes(_rv_series(r), window=5, q=0.7, lag=1, threshold_mode=mode)
        b = rv_regimes(_rv_series(changed), window=5, q=0.7, lag=1, threshold_mode=mode)
        # điểm: không nhìn trước
        np.testing.assert_array_equal(a.score.to_numpy()[:t + 1], b.score.to_numpy()[:t + 1])
        if mode == "expanding":
            assert a.labels.iloc[:t + 1].equals(b.labels.iloc[:t + 1])
            assert a.labels.iloc[:2 * 5 + 1].isna().all()          # min_periods = 2 * window
        else:
            assert a.meta["threshold"] != b.meta["threshold"]      # chỉ ngưỡng toàn mẫu đổi


@pytest.mark.parametrize("kw", [dict(lag=0), dict(window=1), dict(q=1.0), dict(q=0.0), dict(threshold_mode="x")])
def test_rv_regimes_reject_bad_params(kw):
    with pytest.raises(ValueError):
        rv_regimes(_rv_series(np.arange(50.0)), **{"window": 5, "q": 0.5, "lag": 1, **kw})
    with pytest.raises(ValueError):
        rv_regimes(_rv_series(np.arange(50.0)), window=1, q=1, lag=0)


@pytest.fixture(scope="module")
def ms_data():
    rng = np.random.default_rng(1)
    r = np.r_[rng.normal(0, 1, 300), rng.normal(0, 4, 200), rng.normal(0, 1, 300)] * 0.01
    truth = np.r_[np.zeros(300), np.ones(200), np.zeros(300)]
    return pd.Series(r, index=pd.bdate_range("2015-01-01", periods=800)), truth


@pytest.mark.parametrize("reverse", [False, True])
def test_markov_recovers_variance_regimes(ms_data, reverse):
    returns, truth = ms_data
    if reverse:                                  # đoạn phương sai lớn đứng trước: nhãn không phụ thuộc thứ tự 0/1
        returns, truth = returns.iloc[::-1].set_axis(returns.index), truth[::-1]
    reg = markov_regimes(returns, seed=0)
    ok = reg.labels.notna().to_numpy()
    predicted = (reg.labels[ok] == C).to_numpy().astype(float)
    assert (predicted == truth[ok]).mean() >= 0.9
    assert ok.mean() > 0.9 and reg.meta["converged"]
    assert reg.meta["sigma2"][C] > 2 * reg.meta["sigma2"][B]
    assert reg.score.between(0, 1).all()


def test_markov_threshold_controls_ambiguity(ms_data):
    returns = ms_data[0]
    loose = markov_regimes(returns, threshold=0.8, seed=0).labels.isna().sum()
    strict = markov_regimes(returns, threshold=0.99, seed=0).labels.isna().sum()
    assert strict >= loose
    for bad in (0.5, 1.0):
        with pytest.raises(ValueError, match="threshold"):
            markov_regimes(returns, threshold=bad)
    with pytest.raises(ValueError, match="NaN"):
        markov_regimes(returns.where(np.arange(len(returns)) != 5), seed=0)
    with pytest.raises(ValueError, match="quan sát"):
        markov_regimes(returns.iloc[:50])
    with pytest.raises(ValueError, match="prob"):
        markov_regimes(returns, prob="x")


def test_markov_reproducible(ms_data):
    a = markov_regimes(ms_data[0], seed=3)
    b = markov_regimes(ms_data[0], seed=3)
    assert a.labels.equals(b.labels)
    np.testing.assert_array_equal(a.score.to_numpy(), b.score.to_numpy())


def test_markov_variance_only_by_default(ms_data):
    names = markov_regimes(ms_data[0], seed=0).meta["param_names"]
    assert "const" in names and not any(n.startswith("const[") for n in names)
    assert sum(n.startswith("sigma2") for n in names) == 2
    names_mean = markov_regimes(ms_data[0], seed=0, switching_mean=True).meta["param_names"]
    assert any(n.startswith("const[") for n in names_mean)


# ---------------------------------------------------------------------------
# Lấy mẫu theo đoạn
# ---------------------------------------------------------------------------

SPELLS = _spells((0, 5), (10, 13), (20, 40))


def _member(positions):
    spell_set = set(range(0, 5)) | set(range(10, 13)) | set(range(20, 40))
    return set(positions.tolist()) <= spell_set


def test_block_subsample_properties():
    pos = block_subsample(SPELLS, 15, 4, np.random.default_rng(0))
    assert len(pos) == 15 and len(set(pos)) == 15 and (np.diff(pos) > 0).all() and _member(pos)
    everything = block_subsample(SPELLS, 28, 4, np.random.default_rng(0))
    assert everything.tolist() == sorted(set(range(0, 5)) | set(range(10, 13)) | set(range(20, 40)))
    with pytest.raises(ValueError, match="lớn hơn"):
        block_subsample(SPELLS, 29, 4, np.random.default_rng(0))
    with pytest.raises(ValueError):
        block_subsample(SPELLS, 0, 4, np.random.default_rng(0))


def test_spell_bootstrap_never_crosses_spell_boundary():
    which = np.full(60, -1)
    for sid, (a, b) in enumerate([(0, 5), (10, 13), (20, 40)]):
        which[a:b] = sid
    for seed in range(50):
        pos, blk = spell_block_bootstrap(SPELLS, 200, 4, np.random.default_rng(seed), return_blocks=True)
        assert len(pos) == len(blk) == 200 and _member(pos)
        for b in np.unique(blk):
            inside = pos[blk == b]
            assert (np.diff(inside) == 1).all() and len(set(which[inside])) == 1


def test_spell_bootstrap_single_spell_matches_moving_block():
    for n, b in [(40, 7), (37, 5), (20, 20), (15, 1)]:
        got = spell_block_bootstrap(_spells((0, n)), n, b, np.random.default_rng(11))
        np.testing.assert_array_equal(got, moving_block_indices(n, b, np.random.default_rng(11)))


def test_spell_bootstrap_short_spells_and_errors():
    short = _spells((0, 3), (10, 12))                      # cả hai ngắn hơn block_size = 5: khối = cả đoạn
    pos, blk = spell_block_bootstrap(short, 30, 5, np.random.default_rng(0), return_blocks=True)
    assert len(pos) == 30 and set(pos.tolist()) <= {0, 1, 2, 10, 11}
    mixed = _spells((0, 3), (10, 30))
    a = spell_block_bootstrap(mixed, 50, 5, np.random.default_rng(4))
    assert len(a) == 50 and np.array_equal(a, spell_block_bootstrap(mixed, 50, 5, np.random.default_rng(4)))
    empty = SPELLS.iloc[0:0]
    for args in ((empty, 5, 2), (SPELLS, 0, 2), (SPELLS, 5, 0)):
        with pytest.raises(ValueError):
            spell_block_bootstrap(*args, np.random.default_rng(0))


def test_permutation_split_disjoint_equal_n():
    a, b = _spells((0, 30)), _spells((40, 80))
    for seed in range(20):
        pa, pb = permutation_split(a, b, 25, 4, np.random.default_rng(seed))
        assert len(pa) == len(pb) == 25 and not set(pa) & set(pb)
        assert set(pa) | set(pb) <= set(range(0, 30)) | set(range(40, 80))
    with pytest.raises(ValueError, match="nhỏ hơn"):
        permutation_split(_spells((0, 10)), _spells((20, 29)), 10, 3, np.random.default_rng(0))


# ---------------------------------------------------------------------------
# Benjamini-Hochberg
# ---------------------------------------------------------------------------

def test_benjamini_hochberg_hand():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    reject, q = benjamini_hochberg(p, 0.05)
    assert reject.tolist() == [True, False, False, False]
    np.testing.assert_allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.20])
    from statsmodels.stats.multitest import multipletests
    ref_reject, ref_q = multipletests(p, alpha=0.05, method="fdr_bh")[:2]
    np.testing.assert_allclose(q, ref_q)
    assert reject.tolist() == ref_reject.tolist()
    reject_nan, q_nan = benjamini_hochberg(np.array([0.01, np.nan, 0.03]), 0.05)
    assert np.isnan(q_nan[1]) and not reject_nan[1]
    np.testing.assert_allclose(q_nan[[0, 2]], [0.02, 0.03])


# ---------------------------------------------------------------------------
# compare_regimes
# ---------------------------------------------------------------------------

def _two_regime_frame(a_rows: np.ndarray, b_rows: np.ndarray, cols=("a", "b")):
    values = np.vstack([a_rows, b_rows])
    index = pd.bdate_range("2020-01-01", periods=len(values))
    labels = np.array([B] * len(a_rows) + [C] * len(b_rows), dtype=object)
    reg = RegimeLabels(pd.Series(labels, index=index), spells_from_labels(pd.Series(labels, index=index)), "events")
    return pd.DataFrame(values, index=index, columns=list(cols)), reg


def _chain(n, rng, flip=False, df=1.5):
    """Chuỗi nhân quả a -> b (hoặc b -> a nếu flip), nhiễu t(df)."""
    eps = rng.standard_t(df, size=(n, 2))
    cause = eps[:, 0]
    effect = 0.8 * cause + eps[:, 1]
    return np.column_stack([effect, cause]) if flip else np.column_stack([cause, effect])


def test_compare_delta_gamma_hand_example():
    a = np.column_stack([[-4.0, -3, -1, -2], [-1.0, -2, -4, -3]])
    b = np.column_stack([[-4.0, -3, -1, -2], [-4.0, -3, -1, -2]])
    assert causal_tail_coeff(a[:, 0], a[:, 1], 2) == pytest.approx(0.375)
    assert causal_tail_coeff(b[:, 0], b[:, 1], 2) == pytest.approx(0.875)
    data, reg = _two_regime_frame(a, b)
    cmp = compare_regimes(data, reg, n=4, k=2, block_size=1, n_sub=1, n_boot=9, n_perm=9, seed=0)
    row = cmp.delta[(cmp.delta["nguyen_nhan"] == "a") & (cmp.delta["ket_qua"] == "b")].iloc[0]
    assert (row["gamma_a"], row["gamma_b"], row["chenh_lech"]) == (0.375, 0.875, 0.5)
    assert cmp.k == 2 and cmp.n == 4 and cmp.meta["n_sub_hieu_dung"] == 1


def test_compare_identical_regimes():
    rows = _chain(200, np.random.default_rng(0))
    data, reg = _two_regime_frame(rows, rows.copy())
    cmp = compare_regimes(data, reg, n_sub=3, n_boot=19, n_perm=19, seed=1)
    np.testing.assert_array_equal(cmp.delta["chenh_lech"].to_numpy(), 0.0)
    assert (cmp.tau["tau"] == 1.0).all() and cmp.tau_summary["p_tau"] >= 0.5


def test_compare_reversed_order_gives_negative_tau():
    rng = np.random.default_rng(5)
    data, reg = _two_regime_frame(_chain(600, rng), _chain(600, rng, flip=True))
    cmp = compare_regimes(data, reg, n_sub=3, n_boot=19, n_perm=49, seed=2)
    assert cmp.tau_summary["tau_median"] == -1.0
    # p = 2 chỉ có tau thuộc {-1, 1}: null hoán vị (trộn hai chế độ) cũng cho tau = -1 cỡ nửa số lần,
    # nên không kiểm p ở đây


def test_compare_equal_n_and_same_k():
    rng = np.random.default_rng(6)
    data, reg = _two_regime_frame(_chain(500, rng), _chain(300, rng))
    cmp = compare_regimes(data, reg, n_sub=4, n_boot=9, n_perm=9, seed=3)
    assert cmp.n == 300 and cmp.k == default_k(300)
    assert (cmp.meta["n_a"], cmp.meta["n_b"]) == (500, 300) and cmp.meta["n_sub_hieu_dung"] == 4
    assert cmp.orders["binh_on"].shape == cmp.orders["cang_thang"].shape == (4, 2)
    # chế độ nhỏ hơn dùng đúng cả 300 phiên của nó: gamma_b khớp tính trực tiếp với cùng k
    expected = causal_tail_matrix(data.iloc[500:].to_numpy(), cmp.k)
    np.testing.assert_allclose(cmp.gamma["cang_thang"].to_numpy(), expected, equal_nan=True)


def test_compare_reproducible_and_streams_independent():
    rng = np.random.default_rng(7)
    data, reg = _two_regime_frame(_chain(300, rng), _chain(300, rng))
    kw = dict(n=200, n_sub=3, n_perm=19, seed=4)
    a = compare_regimes(data, reg, n_boot=9, **kw)
    b = compare_regimes(data, reg, n_boot=9, **kw)
    c = compare_regimes(data, reg, n_boot=29, **kw)
    pd.testing.assert_frame_equal(a.delta, b.delta)
    np.testing.assert_array_equal(a.tau_null, b.tau_null)
    pd.testing.assert_frame_equal(a.tau, c.tau)                         # đổi n_boot không đổi bảng tau
    np.testing.assert_array_equal(a.tau_null, c.tau_null)
    assert not a.delta["ci_025"].equals(c.delta["ci_025"])


@pytest.fixture(scope="module")
def small():
    rng = np.random.default_rng(8)
    return _two_regime_frame(_chain(100, rng), _chain(100, rng))


@pytest.mark.parametrize("kw, match", [
    (dict(regimes=(B, B)), "KHÁC"),
    (dict(regimes=(B, "x")), "KHÁC"),
    (dict(n=101), "vượt"),
    (dict(k=100), "k"),
    (dict(k=1), "k"),
    (dict(n=2), "lớn hơn số cột"),
    (dict(edges=[("a", "zz")]), "edges"),
    (dict(edges=[("a", "a")]), "edges"),
    (dict(delta_test="x"), "delta_test"),
    (dict(block_size=0), "block_size"),
    (dict(n_boot=0), "n_boot"),
])
def test_compare_rejects_bad_inputs(small, kw, match):
    data, reg = small
    with pytest.raises(ValueError, match=match):
        compare_regimes(data, reg, **{"n_sub": 1, "n_boot": 3, "n_perm": 3, **kw})


def test_compare_rejects_missing_regime_and_nan(small):
    data, reg = small
    only_a = RegimeLabels(reg.labels.where(reg.labels == B), spells_from_labels(reg.labels.where(reg.labels == B)),
                          "events")
    with pytest.raises(ValueError, match="thiếu"):
        compare_regimes(data, only_a, n_sub=1, n_boot=3, n_perm=3)
    broken = data.copy()
    broken.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compare_regimes(broken, reg, n_sub=1, n_boot=3, n_perm=3)


def test_compare_bh_columns_consistent():
    rng = np.random.default_rng(9)
    cols = list("abcd")
    data, reg = _two_regime_frame(rng.standard_t(2, (150, 4)), rng.standard_t(2, (150, 4)), cols)
    cmp = compare_regimes(data, reg, n_sub=2, n_boot=29, n_perm=29, seed=5, delta_test="bootstrap")
    d = cmp.delta
    assert len(d) == 4 * 3
    assert (d["co_y_nghia"] == (d["q_bh"] <= 0.05)).all() and (d["q_bh"] >= d["p"] - 1e-12).all()
    perm = compare_regimes(data, reg, n_sub=2, n_boot=29, n_perm=29, seed=5, delta_test="permutation")
    assert len(perm.delta) == 12 and perm.delta["chenh_lech"].equals(d["chenh_lech"])
    sub = compare_regimes(data, reg, n_sub=2, n_boot=9, n_perm=9, edges=[("a", "b")])
    assert len(sub.delta) == 1


def test_compare_default_edges_count_and_speed():
    import time
    rng = np.random.default_rng(10)
    cols = [f"s{i}" for i in range(12)]
    data, reg = _two_regime_frame(rng.standard_t(3, (1000, 12)), rng.standard_t(3, (1000, 12)), cols)
    t0 = time.perf_counter()
    cmp = compare_regimes(data, reg, n_sub=20, n_boot=50, n_perm=50, seed=0)
    assert len(cmp.delta) == 132 and time.perf_counter() - t0 < 5


# ---------------------------------------------------------------------------
# Hình và bước E7 (src/ease/steps_regime.py)
# ---------------------------------------------------------------------------

class _StubWriter:
    """Ghi lại tên bảng/hình thay vì vẽ PDF (mathtext tốn vài giây mỗi hình)."""

    def __init__(self):
        self.tables, self.figures = {}, []

    def save_table(self, df, name, caption, **kwargs):
        assert all(str(c).isascii() for c in df.columns), name
        self.tables[name] = df
        return []

    def save_figure(self, fig, name, caption, **kwargs):
        import matplotlib.pyplot as plt
        self.figures.append(name)
        plt.close(fig)
        return []


@pytest.fixture(scope="module")
def synthetic_market():
    """600 phiên: phương sai lớn trong nửa đầu 2018; panel 3 mã cùng chỉ số."""
    rng = np.random.default_rng(12)
    index = pd.bdate_range("2017-01-02", periods=600)
    sigma = np.where((index >= "2018-01-01") & (index <= "2018-06-30"), 0.04, 0.01)
    vn = pd.Series(rng.standard_normal(600) * sigma, index=index, name="VNINDEX")
    panel = pd.DataFrame(rng.standard_t(3, (600, 3)) * 0.01, index=index, columns=list("abc"))
    events = {"cang_thang": [("2018-01-01", "2018-06-30")], "binh_on": [("2017-01-02", "2017-12-29")]}
    processed = {"vnindex": pd.DataFrame({"time": index, "logret": vn.to_numpy()})}
    return vn, panel, events, processed


def test_regime_plots_render(tmp_path, synthetic_market):
    import matplotlib.pyplot as plt

    from src.ease.steps_regime import plot_delta_gamma, plot_power_curves, plot_regime_labels
    vn, panel, events, _ = synthetic_market
    regs = {"markov": markov_regimes(vn, seed=0), "events": event_regimes(vn.index, events),
            "rv": rv_regimes(vn, q=0.8)}
    fig = plot_regime_labels(vn, regs)
    fig.savefig(tmp_path / "labels.png", dpi=50)
    plt.close(fig)
    rows = [{"scenario": sc, "sigma_ratio": s, "n": n, "series": ser, "ty_le_tau": 0.1 * n / 250,
             "se_tau": 0.05, "ty_le_delta": 0.2, "se_delta": 0.05, "ty_le_canh_doi": 0.3, "se_canh_doi": 0.05}
            for sc in ("null_sigma", "reorder") for s in (1.0, 3.0) for n in (250, 500) for ser in ("X", "Z")]
    summary = pd.DataFrame(rows)
    many = summary[summary["scenario"] == "reorder"].assign(sigma_ratio=lambda d: d["sigma_ratio"] + d["n"] * 0)
    extra = pd.concat([many.assign(sigma_ratio=many["sigma_ratio"] * f) for f in (1, 1.5, 2, 2.5, 3)])
    fig = plot_power_curves(extra)                      # nhiều tỷ lệ hơn số màu cơ bản: không được bỏ rơi tỷ lệ nào
    assert len(fig.axes[0].lines) >= 2 * extra["sigma_ratio"].nunique()
    plt.close(fig)
    for metric in ("ty_le_tau", "ty_le_delta", "ty_le_canh_doi"):
        fig = plot_power_curves(summary, metric=metric)
        fig.savefig(tmp_path / f"{metric}.png", dpi=50)
        plt.close(fig)
    with pytest.raises(ValueError, match="thiếu"):
        plot_power_curves(summary.drop(columns="se_tau"))
    cmp = compare_regimes(panel, regs["events"], n_sub=2, n_boot=9, n_perm=9, seed=0)
    fig = plot_delta_gamma(cmp)
    fig.savefig(tmp_path / "delta.png", dpi=50)
    plt.close(fig)
    assert {p.name for p in tmp_path.glob("*.png")} == {"labels.png", "ty_le_tau.png", "ty_le_delta.png",
                                                       "ty_le_canh_doi.png", "delta.png"}


def test_step_e7_functions_write_expected_names(synthetic_market):
    from src import ease
    vn, panel, events, processed = synthetic_market
    assert ease.stepE7_regimes.__name__ == "stepE7_regimes" and ease.stepE7_power.__name__ == "stepE7_power"
    w = _StubWriter()
    regs = ease.stepE7_regimes(processed, w, events=events, rv_q=0.8)
    assert set(regs) == {"markov", "events", "rv"} and w.figures == ["E7b_che_do_vnindex"]
    assert set(w.tables["E7a_che_do"]["phuong_phap"]) == {"markov", "events", "rv"}
    t = w.tables["E7a_che_do"].drop_duplicates("phuong_phap").set_index("phuong_phap")
    assert t.loc["markov", "prob"] == "smoothed" and t.loc["rv", "threshold_mode"] == "full"
    assert t.loc["events", "prob"] == "" and t.loc["events", "threshold_mode"] == ""
    results = ease.stepE7_compare(panel, regs, w, n_sub=2, n_boot=9, n_perm=9, seed=0)
    assert set(results) == set(regs) and {"E7c_tau", "E7d_delta_gamma"} <= set(w.tables)
    assert "E7e_heatmap_delta_gamma" in w.figures and len(w.tables["E7d_delta_gamma"]) == 3 * 6
    out = ease.stepE7_power(w, preset="quick", use_cache=False, n_jobs=1, n_reps=1, scenarios=("null_sigma",),
                            sigma_ratios=(2.0,))
    assert set(out) == {"raw", "summary"} and "E7f_power" in w.tables
    assert {"E7g_power_tau", "E7h_power_delta"} <= set(w.figures)


# ---------------------------------------------------------------------------
# Vòng sửa 2: kiểm định dGamma khớp ước lượng, bootstrap/hoán vị cùng đại lượng
# ---------------------------------------------------------------------------

def test_compare_delta_default_is_permutation_and_matches_estimate_subsamples():
    rng = np.random.default_rng(21)
    data, reg = _two_regime_frame(_chain(300, rng), _chain(300, rng))
    one = compare_regimes(data, reg, n=200, n_sub=1, n_boot=9, n_perm=9, seed=3)
    many = compare_regimes(data, reg, n=200, n_sub=4, n_sub_delta=1, n_boot=9, n_perm=9, seed=3)
    assert one.meta["delta_test"] == "permutation"
    # n_sub_delta = 1: Delta-hat là của mẫu con đầu tiên, trùng với chạy n_sub = 1 cùng hạt giống
    np.testing.assert_array_equal(one.delta["chenh_lech"], many.delta["chenh_lech"])
    assert many.meta["n_sub_delta_hieu_dung"] == 1 and many.tau.shape[0] == 4
    more = compare_regimes(data, reg, n=200, n_sub=4, n_sub_delta=3, n_boot=9, n_perm=9, seed=3)
    assert more.meta["n_sub_delta_hieu_dung"] == 3
    assert not np.array_equal(more.delta["chenh_lech"], many.delta["chenh_lech"])
    # gamma báo cáo là trung bình đúng các mẫu con của Delta-hat
    diff = (more.gamma["cang_thang"] - more.gamma["binh_on"]).to_numpy()
    got = more.delta.pivot(index="nguyen_nhan", columns="ket_qua", values="chenh_lech").reindex(
        index=list("ab"), columns=list("ab")).to_numpy()
    np.testing.assert_allclose(diff[0, 1], got[0, 1])


def test_compare_delta_ci_matches_reported_quantity():
    rng = np.random.default_rng(22)
    data, reg = _two_regime_frame(_chain(250, rng), _chain(500, rng))
    cmp = compare_regimes(data, reg, n_sub=6, n_sub_delta=3, n_boot=60, n_perm=60, seed=1)
    d = cmp.delta
    assert (d["ci_025"] <= d["ci_975"]).all() and ((d["p"] > 0) & (d["p"] <= 1)).all()
    assert cmp.n == 250 and cmp.meta["n_b"] == 500


def test_compare_rejects_bad_n_sub_delta(small):
    data, reg = small
    for bad in (0, 5):
        with pytest.raises(ValueError, match="n_sub_delta"):
            compare_regimes(data, reg, n_sub=2, n_sub_delta=bad, n_boot=3, n_perm=3)


def _h0_rejection_rate(na, nb, reps, n_sub, n_sub_delta, n_perm=99):
    """Tỷ lệ p <= 0.05 của MỘT cạnh (a -> c) mỗi lần lặp dưới H0 (cùng SCM, nhiễu t3): các lần lặp độc lập."""
    hits = 0
    coef = np.zeros((3, 3))
    coef[0, 1], coef[1, 2] = 0.7, 0.7
    mix = np.linalg.inv(np.eye(3) - coef)
    index = pd.bdate_range("2000-01-03", periods=na + nb)
    labels = pd.Series(np.array([B] * na + [C] * nb, dtype=object), index=index)
    reg = RegimeLabels(labels, spells_from_labels(labels), "events")
    for r in range(reps):
        data = np.random.default_rng(1000 + r).standard_t(3, size=(na + nb, 3)) @ mix
        cmp = compare_regimes(pd.DataFrame(data, index=index, columns=list("abc")), reg, n_sub=n_sub,
                              n_sub_delta=n_sub_delta, n_boot=1, n_perm=n_perm, block_size=10, seed=r,
                              edges=[("a", "c")])
        hits += int(cmp.delta["p"].iloc[0] <= 0.05)
    return hits / reps


@pytest.mark.slow
@pytest.mark.parametrize("na, nb, n_sub, n_sub_delta", [(300, 300, 1, 1), (300, 900, 30, 5)])
def test_compare_delta_is_calibrated_under_h0(na, nb, n_sub, n_sub_delta):
    """Hiệu chuẩn dưới H0. Với M hoán vị, p = (1 + c)/(1 + M) nên P(p <= 0.05) = floor(0.05 (M+1))/(M+1) = 0.05 (M = 99)
    nếu null hoán vị chính xác. Dùng MỘT cạnh mỗi lần lặp (các lần lặp độc lập) nên số lần bác bỏ ~ Binomial(N, 0.05);
    khoảng hai phía 99% (z = 2.576) dựng theo lý thuyết TRƯỚC khi nhìn kết quả. Bản bootstrap cũ (0.004) nằm ngoài."""
    reps, level = 200, 0.05
    half = 2.576 * np.sqrt(level * (1 - level) / reps)
    rate = _h0_rejection_rate(na, nb, reps, n_sub, n_sub_delta)
    assert level - half <= rate <= level + half, (rate, level - half, level + half)


def test_spell_bootstrap_short_spell_share_is_proportional_to_length():
    """Phần mẫu thuộc mỗi đoạn kỳ vọng tỉ lệ ĐỘ DÀI đoạn (đoạn 100 và 3 phiên, L = 10: 3/103 = 0.0291).
    Dung sai tuyệt đối 0.006: sai số MC cỡ 0.001 với ~20000 khối; bản rút đều ứng viên cho 0.009 nên bị bắt."""
    spells = _spells((0, 100), (200, 203))
    rng = np.random.default_rng(0)
    pos = np.concatenate([spell_block_bootstrap(spells, 1000, 10, rng) for _ in range(200)])
    share = float(np.mean(pos >= 200))
    assert abs(share - 3 / 103) < 0.006, share
    three = _spells((0, 50), (100, 104), (200, 202))                    # nhiều đoạn ngắn: 50/56, 4/56, 2/56
    pos = np.concatenate([spell_block_bootstrap(three, 1000, 10, rng) for _ in range(200)])
    for lo, hi, expected in ((0, 50, 50 / 56), (100, 104, 4 / 56), (200, 202, 2 / 56)):
        assert abs(np.mean((pos >= lo) & (pos < hi)) - expected) < 0.008


# ---------------------------------------------------------------------------
# Vòng 4: kiểm định tau theo T = trung bình tau qua n_sub_tau mẫu con (phương án A)
# ---------------------------------------------------------------------------

def test_tau_test_pvalue_formula_and_statistic():
    rng = np.random.default_rng(31)
    data, reg = _two_regime_frame(_chain(300, rng), _chain(600, rng, flip=True))
    cmp = compare_regimes(data, reg, n=250, n_sub=6, n_sub_delta=1, n_sub_tau=3, n_boot=3, n_perm=39, seed=5)
    t = cmp.tau["tau"].to_numpy()[:3].mean()
    assert cmp.tau_summary["tau_stat"] == pytest.approx(t) and cmp.tau_summary["n_sub_tau"] == 3
    assert cmp.meta["n_sub_tau_hieu_dung"] == 3 and cmp.tau_null.shape == (39,)
    expected = (1 + np.sum(cmp.tau_null <= t + 1e-12)) / 40
    assert cmp.tau_summary["p_tau"] == pytest.approx(expected)
    assert cmp.tau_null.min() >= -1 and cmp.tau_null.max() <= 1


def test_tau_test_identical_regimes_has_p_one_and_hand_value():
    # hai chế độ giống hệt, 2 cột: tau = 1 ở mọi mẫu con => T = 1 và T* <= 1 luôn đúng => p = (1 + M)/(1 + M) = 1
    rows = _chain(120, np.random.default_rng(32))
    data, reg = _two_regime_frame(rows, rows.copy())
    cmp = compare_regimes(data, reg, n_sub=3, n_sub_tau=3, n_boot=3, n_perm=9, seed=1)
    assert cmp.tau_summary["tau_stat"] == 1.0 and cmp.tau_summary["p_tau"] == 1.0


def test_tau_test_reversed_hand_p_value_is_count_over_m_plus_one():
    # T = -1 (thứ tự đảo); p = (1 + #{T* <= -1})/(1 + M) tính tay từ tau_null trả về
    rng = np.random.default_rng(5)
    data, reg = _two_regime_frame(_chain(600, rng), _chain(600, rng, flip=True))
    cmp = compare_regimes(data, reg, n_sub=3, n_sub_tau=3, n_boot=3, n_perm=49, seed=2)
    assert cmp.tau_summary["tau_stat"] == -1.0
    assert cmp.tau_summary["p_tau"] == pytest.approx((1 + np.sum(cmp.tau_null <= -1.0)) / 50)


def test_tau_test_reproducible_and_independent_of_n_boot():
    rng = np.random.default_rng(33)
    data, reg = _two_regime_frame(_chain(300, rng), _chain(500, rng))
    kw = dict(n=200, n_sub=4, n_sub_tau=3, n_perm=19, seed=6)
    a, b = (compare_regimes(data, reg, n_boot=5, **kw) for _ in range(2))
    c = compare_regimes(data, reg, n_boot=17, **kw)
    np.testing.assert_array_equal(a.tau_null, b.tau_null)
    assert a.tau_summary == b.tau_summary
    np.testing.assert_array_equal(a.tau_null, c.tau_null)                 # đổi n_boot không đổi null tau
    assert a.tau_summary["p_tau"] == c.tau_summary["p_tau"]


def test_tau_test_single_subsample_coincides_with_n_sub_one():
    rng = np.random.default_rng(34)
    data, reg = _two_regime_frame(_chain(300, rng), _chain(300, rng))
    one = compare_regimes(data, reg, n=200, n_sub=1, n_boot=3, n_perm=29, seed=7)
    many = compare_regimes(data, reg, n=200, n_sub=4, n_sub_tau=1, n_sub_delta=1, n_boot=3, n_perm=29, seed=7)
    assert many.tau_summary["n_sub_tau"] == 1.0
    assert many.tau_summary["tau_stat"] == one.tau_summary["tau_stat"]
    np.testing.assert_array_equal(many.tau_null, one.tau_null)
    assert many.tau_summary["p_tau"] == one.tau_summary["p_tau"]


def test_tau_test_more_subsamples_changes_statistic_and_default_is_five(small):
    data, reg = small
    two = compare_regimes(data, reg, n=60, n_sub=6, n_sub_tau=2, n_sub_delta=1, n_boot=3, n_perm=9, seed=1)
    dflt = compare_regimes(data, reg, n=60, n_sub=8, n_sub_delta=1, n_boot=3, n_perm=9, seed=1)
    assert two.meta["n_sub_tau_hieu_dung"] == 2 and dflt.meta["n_sub_tau_hieu_dung"] == 5
    assert "p_r" in dflt.tau.columns                                        # chỉ tham khảo, không dùng để quyết định


def test_compare_rejects_bad_n_sub_tau(small):
    data, reg = small
    for bad in (0, 5):
        with pytest.raises(ValueError, match="n_sub_tau"):
            compare_regimes(data, reg, n_sub=2, n_sub_tau=bad, n_boot=3, n_perm=3)


def _tau_h0_pvalues(na, nb, reps, n_sub, n_sub_tau, n_perm=99, p=4):
    """Dưới H0 (cùng SCM chuỗi x0 -> ... -> x3, nhiễu t3): MỘT thống kê T mỗi lần lặp; trả (p thường, p ngẫu nhiên)."""
    coef = np.zeros((p, p))
    for i in range(p - 1):
        coef[i, i + 1] = 0.7
    mix = np.linalg.inv(np.eye(p) - coef)
    index = pd.bdate_range("2000-01-03", periods=na + nb)
    labels = pd.Series(np.array([B] * na + [C] * nb, dtype=object), index=index)
    reg = RegimeLabels(labels, spells_from_labels(labels), "events")
    plain, smooth = [], []
    for r in range(reps):
        data = np.random.default_rng(2000 + r).standard_t(3, size=(na + nb, p)) @ mix
        cmp = compare_regimes(pd.DataFrame(data, index=index, columns=[f"x{i}" for i in range(p)]), reg, n_sub=n_sub,
                              n_sub_delta=1, n_sub_tau=n_sub_tau, n_boot=1, n_perm=n_perm, block_size=10, seed=r,
                              edges=[("x0", "x1")])
        t, nul = cmp.tau_summary["tau_stat"], cmp.tau_null
        lo, eq = int(np.sum(nul < t - 1e-12)), int(np.sum(np.abs(nul - t) <= 1e-12))
        u = np.random.default_rng(r).random()
        plain.append(cmp.tau_summary["p_tau"])
        smooth.append((lo + 1 + int(u * (eq + 1))) / (n_perm + 1))        # vị thứ ngẫu nhiên trong nhóm bằng nhau
    return np.array(plain), np.array(smooth)


@pytest.mark.slow
@pytest.mark.parametrize("na, nb, n_sub, n_sub_tau", [(300, 300, 1, 1), (300, 900, 6, 3)])
def test_tau_test_is_calibrated_under_h0(na, nb, n_sub, n_sub_tau):
    """Hiệu chuẩn H0 của kiểm định tau, cận dựng theo lý thuyết TRƯỚC khi chạy. Mỗi lần lặp cho đúng MỘT thống kê T
    nên các lần lặp độc lập. Hoán vị chính xác => vị thứ của T trong (M+1) giá trị là đều trên {1..M+1}, p = vị/(M+1)
    và P(p <= 0.05) = floor(0.05 (M+1))/(M+1) = 0.05 (M = 99). Tau rời rạc nên có đồng hạng: (i) p NGẪU NHIÊN HOÁ
    (xếp ngẫu nhiên trong nhóm bằng nhau) có đúng mức 0.05: số bác bỏ ~ Binomial(N, 0.05), khoảng hai phía 99%
    (z = 2.576) kiểm tính đúng của việc DỰNG null; (ii) p thường (không ngẫu nhiên hoá) chỉ bảo thủ hơn nên cần
    <= cận trên của khoảng đó (kiểm tính hợp lệ)."""
    reps, level = 200, 0.05
    half = 2.576 * np.sqrt(level * (1 - level) / reps)
    plain, smooth = _tau_h0_pvalues(na, nb, reps, n_sub, n_sub_tau)
    rate_smooth, rate_plain = float(np.mean(smooth <= level)), float(np.mean(plain <= level))
    assert level - half <= rate_smooth <= level + half, (rate_smooth, level - half, level + half)
    assert rate_plain <= level + half, (rate_plain, level + half)


# ---------------------------------------------------------------------------
# Vòng 5: bootstrap không tính null dGamma; cả hai chế độ đều rút mẫu con
# ---------------------------------------------------------------------------

def _wide_frame(na, nb, seed):
    rng = np.random.default_rng(seed)

    def block(m):
        return np.column_stack([_chain(m, rng), _chain(m, rng)])

    return _two_regime_frame(block(na), block(nb), cols=("a", "b", "c", "d"))


# Golden của chế độ bootstrap (ghi từ bản trước khi bỏ tính null_delta): tau phải giữ nguyên bit-by-bit
_GOLDEN_TAU_NULL = [0.4444444444444445, 0.3333333333333334, 0.5555555555555555, 0.5555555555555555,
                    -9.251858538542972e-17, 0.4444444444444445, 0.5555555555555555, 0.3333333333333333,
                    -0.4444444444444446, -7.401486830834377e-17, 0.5555555555555555, 1.0, 1.0,
                    -0.3333333333333334, 0.22222222222222218, -1.1102230246251565e-16, 0.5555555555555555,
                    0.11111111111111105, 0.5555555555555555]


def test_bootstrap_mode_tau_unchanged_bit_by_bit():
    data, reg = _wide_frame(300, 500, 41)
    cmp = compare_regimes(data, reg, n=150, n_sub=4, n_sub_tau=3, n_sub_delta=2, delta_test="bootstrap",
                          n_boot=5, n_perm=19, seed=9)
    np.testing.assert_array_equal(cmp.tau_null, np.array(_GOLDEN_TAU_NULL))
    assert cmp.tau_summary["p_tau"] == 0.35 and cmp.tau_summary["tau_stat"] == 0.11111111111111104


def test_both_regimes_subsampled_pvalues_seed_and_n_k():
    data, reg = _wide_frame(300, 500, 42)                                    # n < N_A < N_B: cả hai bên đều rút
    kw = dict(n=150, n_sub=4, n_sub_tau=2, n_sub_delta=2, n_boot=5, n_perm=19, seed=3)
    a = compare_regimes(data, reg, **kw)
    b = compare_regimes(data, reg, **kw)
    assert a.n == 150 and a.k == default_k(150) and (a.meta["n_a"], a.meta["n_b"]) == (300, 500)
    assert a.orders["binh_on"].shape == (4, 4) and a.orders["cang_thang"].shape == (4, 4)
    lo = 1 / 20
    assert lo <= a.tau_summary["p_tau"] <= 1
    assert ((a.delta["p"] >= lo) & (a.delta["p"] <= 1)).all()
    pd.testing.assert_frame_equal(a.delta, b.delta)
    np.testing.assert_array_equal(a.tau_null, b.tau_null)
    assert a.tau_summary == b.tau_summary
