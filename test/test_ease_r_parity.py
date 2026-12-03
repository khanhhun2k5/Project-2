"""Đối chiếu bản port Python với mã R gốc của causalXtreme (bỏ qua nếu máy không có Rscript)."""
from __future__ import annotations

import glob
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.causal import causal_tail_coeff, causal_tail_matrix, ease

FIXTURE = Path(__file__).parent / "fixtures" / "causalxtreme_ease.R"


def _rscript() -> str | None:
    found = shutil.which("Rscript")
    if found:
        return found
    candidates = sorted(glob.glob(r"C:/Program Files/R/R-*/bin/Rscript.exe"))
    return candidates[-1] if candidates else None


RSCRIPT = _rscript()
pytestmark = pytest.mark.skipif(RSCRIPT is None, reason="Không tìm thấy Rscript")


def _run_r(tmp_path: Path, data: np.ndarray, k: int, both_tails: bool) -> tuple[np.ndarray, np.ndarray, float]:
    csv = tmp_path / "x.csv"
    np.savetxt(csv, data, delimiter=",", fmt="%.17g")
    bt = "TRUE" if both_tails else "FALSE"
    script = tmp_path / "run.R"
    script.write_text(
        f'source("{FIXTURE.as_posix()}")\n'
        f'x <- as.matrix(read.csv("{csv.as_posix()}", header = FALSE))\n'
        f'm <- causal_tail_matrix(x, k = {k}, both_tails = {bt})\n'
        f'o <- ease(x, k = {k}, both_tails = {bt})\n'
        f'c12 <- causal_tail_coeff(x[, 1], x[, 2], k = {k}, both_tails = {bt})\n'
        'm[is.na(m)] <- -1\n'
        'cat(format(as.vector(m), digits = 17), sep = "\\n"); cat("ORDER\\n")\n'
        'cat(o, sep = "\\n"); cat("COEF\\n"); cat(format(c12, digits = 17), "\\n")\n',
        encoding="utf-8")
    out = subprocess.run([RSCRIPT, str(script)], capture_output=True, text=True, timeout=120, check=True)
    head, rest = out.stdout.split("ORDER")
    order_txt, coef_txt = rest.split("COEF")
    p = data.shape[1]
    mat = np.array(head.split(), dtype=float).reshape(p, p, order="F")
    mat[mat == -1] = np.nan
    order = np.array(order_txt.split(), dtype=int) - 1
    return mat, order, float(coef_txt.split()[0])


@pytest.mark.parametrize("both_tails", [True, False])
@pytest.mark.parametrize("seed,n,p,k", [(0, 500, 4, 15), (1, 1200, 7, 17), (2, 300, 5, 9)])
def test_matches_r(tmp_path: Path, seed: int, n: int, p: int, k: int, both_tails: bool) -> None:
    rng = np.random.default_rng(seed)
    x = rng.standard_t(2.5, size=(n, p)) @ np.triu(rng.uniform(0.2, 0.9, (p, p)))
    r_mat, r_order, r_coef = _run_r(tmp_path, x, k, both_tails)
    np.testing.assert_allclose(causal_tail_matrix(x, k, both_tails), r_mat, rtol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(ease(x, k, both_tails).order, r_order)
    assert causal_tail_coeff(x[:, 0], x[:, 1], k, both_tails=both_tails) == pytest.approx(r_coef, rel=1e-12)


def test_matches_r_with_ties(tmp_path: Path) -> None:
    """Dữ liệu có hoà (cắt cụt) — quy tắc xếp hạng ``ties.method = "first"`` phải trùng R."""
    rng = np.random.default_rng(7)
    x = np.clip(rng.standard_t(3, size=(400, 4)).cumsum(axis=1), -2, 2)
    r_mat, r_order, _ = _run_r(tmp_path, x, 20, True)
    np.testing.assert_allclose(causal_tail_matrix(x, 20, both_tails=True), r_mat, rtol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(ease(x, 20, both_tails=True).order, r_order)
