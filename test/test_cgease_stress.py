"""P0: test cho ``src/cgease/steps_stress.py`` (``stepC6_stress``, ``_moving_block_indices``, ``_tail_diagnostics``)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.causal.ease import causal_tail_matrix
from src.cgease import assemble, select_dist, stepC6_stress, z_variants
from src.cgease.steps_stress import _moving_block_indices, _tail_diagnostics
from src.reporting import ReportWriter

REFERENCE = ("2020-01-01", "2020-07-31")
STRESS = ("2020-09-01", "2021-03-31")
EDGES = (("A", "B"), ("B", "C"))
FAST = dict(k=12, block_size=10, n_boot=5, n_sim=2, rolling_window=126, rolling_step=25)
LIGHT = dict(FAST, n_sim=1, rolling_step=100)      # cho test chạy C6 nhiều lần


@pytest.fixture(scope="module")
def run(cg_fit, cg_bundle, tmp_path_factory):
    base = tmp_path_factory.mktemp("c6")
    writer = ReportWriter(base / "figure", base / "pdf", base / "table")
    out = stepC6_stress(cg_fit, cg_bundle, REFERENCE, STRESS, EDGES, writer, **FAST)
    return out, writer


# ---------------------------------------------------------------------------
# _moving_block_indices
# ---------------------------------------------------------------------------

def test_moving_block_indices_golden():
    """Giá trị chép từ code hiện tại TRƯỚC khi chuyển hàm sang diagnostics (bảo đảm kết quả C6 không đổi)."""
    np.testing.assert_array_equal(_moving_block_indices(10, 3, np.random.default_rng(0)),
                                  [6, 7, 8, 5, 6, 7, 4, 5, 6, 2])
    np.testing.assert_array_equal(_moving_block_indices(7, 2, np.random.default_rng(3)), [4, 5, 0, 1, 1, 2, 1])


def test_moving_block_indices_properties():
    n, b = 23, 5
    idx = _moving_block_indices(n, b, np.random.default_rng(1))
    assert len(idx) == n and idx.min() >= 0 and idx.max() < n
    for start in range(0, n - n % b, b):                      # mọi khối đầy đủ là dãy liên tiếp tăng 1
        np.testing.assert_array_equal(np.diff(idx[start:start + b]), 1)
    assert len(_moving_block_indices(n, 1, np.random.default_rng(1))) == n
    np.testing.assert_array_equal(_moving_block_indices(n, n, np.random.default_rng(1)), np.arange(n))


@pytest.mark.parametrize("n, b", [(10, 0), (10, 11)])
def test_moving_block_indices_rejects_bad_block(n, b):
    """Sau khi chuyển sang diagnostics, hàm tự kiểm 1 <= block_size <= n (kiểm TRƯỚC khi gọi rng)."""
    from src.causal.diagnostics import moving_block_indices
    with pytest.raises(ValueError, match="block_size"):
        moving_block_indices(n, b, np.random.default_rng(0))


def test_alias_is_same_function():
    from src.causal.diagnostics import moving_block_indices
    assert _moving_block_indices is moving_block_indices


# ---------------------------------------------------------------------------
# _tail_diagnostics
# ---------------------------------------------------------------------------

def test_tail_diagnostics_hand_example():
    data = pd.DataFrame({"a": [5.0, 1.0, 3.0, 1.0, 2.0]})
    row = _tail_diagnostics(data, 2, "r", "X")[0]
    assert (row["nguong_thu_k"], row["n_duoi_nguong"], row["n_bang_nguong"], row["tie_cat_qua_k"]) == (1.0, 0, 2, False)
    row1 = _tail_diagnostics(data, 1, "r", "X")[0]
    assert row1["tie_cat_qua_k"] is True or bool(row1["tie_cat_qua_k"])
    assert (row1["giai_doan"], row1["chuoi"], row1["ma"]) == ("r", "X", "a")


# ---------------------------------------------------------------------------
# stepC6_stress
# ---------------------------------------------------------------------------

def test_c6_writes_tables_and_figures(run):
    _, w = run
    for name in ("C6a_mau", "C6b_ties", "C6c_chenh_lech_gamma", "C6d_chenh_lech_beta_z", "C6e_gamma_truot"):
        assert (w.table_dir / f"{name}.csv").exists() and (w.table_dir / f"{name}.tex").exists(), name
    for name in ("C6f_heatmap_delta_gamma", "C6g_gamma_truot"):
        assert (w.figure_dir / f"{name}.png").exists() and (w.pdf_dir / f"{name}.pdf").exists(), name


def test_c6_equal_n_and_same_k(run, cg_mini):
    sample = run[0]["sample"].set_index("giai_doan")
    ref_n = len(cg_mini.loc[REFERENCE[0]:REFERENCE[1]])
    stress_n = len(cg_mini.loc[STRESS[0]:STRESS[1]])
    n = min(ref_n, stress_n)
    assert sample["n"].tolist() == [n, n] and sample["k"].tolist() == [FAST["k"]] * 2
    ref_dates = cg_mini.loc[REFERENCE[0]:REFERENCE[1]].index
    stress_dates = cg_mini.loc[STRESS[0]:STRESS[1]].index
    assert sample.loc["tham_chieu", "tu_ngay"] == ref_dates[-n]
    assert sample.loc["tham_chieu", "den_ngay"] == ref_dates[-1]
    assert sample.loc["cang_thang", "tu_ngay"] == stress_dates[0]
    assert sample.loc["cang_thang", "den_ngay"] == stress_dates[n - 1]


def test_c6_delta_matches_direct_computation(run, cg_mini, cg_bundle):
    out = run[0]
    sample = out["sample"].set_index("giai_doan")
    Z = assemble(cg_bundle, select_dist(cg_bundle, "tail"))[0]
    k = FAST["k"]
    spans = {r: slice(sample.loc[r, "tu_ngay"], sample.loc[r, "den_ngay"]) for r in sample.index}
    for key, data in (("X", cg_mini), ("Z", Z)):
        expected = (causal_tail_matrix(data.loc[spans["cang_thang"]], k)
                    - causal_tail_matrix(data.loc[spans["tham_chieu"]], k))
        np.testing.assert_allclose(out["delta_gamma"][key], expected, equal_nan=True)


def test_c6_comparisons_table_layout(run):
    comp = run[0]["comparisons"]
    assert len(comp) == 3 * len(EDGES)
    assert list(comp.columns) == ["nguyen_nhan", "ket_qua", "chuoi", "tham_chieu", "cang_thang", "chenh_lech",
                                  "ci_diem_025", "ci_diem_975"]
    ctrl = comp[comp["chuoi"] == "doi_chung_sigma"]
    assert ctrl[["ci_diem_025", "ci_diem_975"]].isna().all().all()
    real = comp[comp["chuoi"].isin(["X", "Z"])]
    assert np.isfinite(real[["ci_diem_025", "ci_diem_975"]].to_numpy()).all()
    assert (real["ci_diem_025"] <= real["ci_diem_975"]).all()


def test_c6_reproducible_and_seed_sensitive(cg_fit, cg_bundle):
    base = stepC6_stress(cg_fit, cg_bundle, REFERENCE, STRESS, EDGES, _tmp_writer(), **LIGHT)
    again = stepC6_stress(cg_fit, cg_bundle, REFERENCE, STRESS, EDGES, _tmp_writer(), **LIGHT)
    pd.testing.assert_frame_equal(base["comparisons"], again["comparisons"])
    other = stepC6_stress(cg_fit, cg_bundle, REFERENCE, STRESS, EDGES, _tmp_writer(), seed=7, **LIGHT)
    a, b = base["comparisons"], other["comparisons"]
    xz = a["chuoi"].isin(["X", "Z"])
    pd.testing.assert_frame_equal(a.loc[xz, ["tham_chieu", "cang_thang"]], b.loc[xz, ["tham_chieu", "cang_thang"]])
    assert not np.allclose(a.loc[xz, ["ci_diem_025", "ci_diem_975"]], b.loc[xz, ["ci_diem_025", "ci_diem_975"]])


class _NullWriter:
    """Bỏ qua việc ghi bảng/hình (vẽ PDF mathtext tốn ~5 s mỗi lần gọi) khi test chỉ cần số liệu trả về."""

    def save_table(self, *args, **kwargs):
        return []

    def save_figure(self, fig, *args, **kwargs):
        import matplotlib.pyplot as plt
        plt.close(fig)
        return []


def _tmp_writer() -> _NullWriter:
    return _NullWriter()


def test_c6_rolling_index_and_columns(run, cg_mini):
    rolling = run[0]["rolling"]
    assert rolling.index[-1] == cg_mini.index[-1]
    assert len(rolling) == len(set(range(126, 401, 25)) | {400})
    assert list(rolling.columns) == ["A->B", "B->C"]


def test_c6_beta_delta_shape(run):
    bd = run[0]["delta_beta_z"]
    assert list(bd.index) == list("ABC") and list(bd.columns) == list("ABC")


@pytest.mark.parametrize("override, match", [
    ({"reference": ("2020-01-01", "2020-09-30")}, "chồng"),
    ({"k": 400}, "k"),
    ({"block_size": 400}, "block_size"),
    ({"n_boot": 1}, "n_boot"),
    ({"edges": (("A", "A"),)}, "edges"),
    ({"edges": (("A", "ZZZ"),)}, "edges"),
    ({"edges": ()}, "edges"),
    ({"rolling_window": 401}, "rolling_window"),
])
def test_c6_rejects_bad_inputs(cg_fit, cg_bundle, override, match):
    kw = dict(reference=REFERENCE, stress=STRESS, edges=EDGES, **FAST)
    kw.update(override)
    reference, stress, edges = kw.pop("reference"), kw.pop("stress"), kw.pop("edges")
    with pytest.raises(ValueError, match=match):
        stepC6_stress(cg_fit, cg_bundle, reference, stress, edges, _tmp_writer(), **kw)


def test_c6_rejects_sem_fitted_on_raw_x(cg_bundle, cg_mini):
    from src.causal.sem_regression import fit_ordered_sem
    wrong = fit_ordered_sem(z_variants(cg_bundle, cg_mini)["raw_X"], np.array([0, 1, 2]), "ols")
    with pytest.raises(ValueError, match="SEM phải được ước lượng"):
        stepC6_stress(wrong, cg_bundle, REFERENCE, STRESS, EDGES, _tmp_writer(), **FAST)
