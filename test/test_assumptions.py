"""Bộ chẩn đoán giả định (``src.causal.assumptions``) và biểu đồ (``src.diag_plots``)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.causal import assumptions as asm
from src.causal.simulation import garch_volatility

ROOT = Path(__file__).resolve().parents[1]


def linear_scm(n=3000, seed=0, df=3.0):
    rng = np.random.default_rng(seed)
    e = rng.standard_t(df, (n, 4))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    x[:, 1] = 0.7 * x[:, 0] + e[:, 1]
    x[:, 2] = 0.5 * x[:, 1] + e[:, 2]
    x[:, 3] = 0.6 * x[:, 0] + 0.4 * x[:, 2] + e[:, 3]
    return pd.DataFrame(x, columns=list("ABCD"))


@pytest.fixture(scope="module")
def good_suite():
    return asm.assumption_suite(linear_scm(), "scm", n_perm=99, n_mc=99)


def test_suite_on_valid_model(good_suite):
    row = good_suite.summary_row()
    assert row["share_lb_sq_pass"] >= 0.75 and row["share_theta_pass"] >= 0.75
    assert row["share_pairs_dependent"] <= 1 / 6
    assert row["share_von_mises_pass"] >= 0.75 and row["share_ties"] == 0
    assert good_suite.rv_summary["i2"] < 0.5
    assert good_suite.order[0] == "A"


def test_hill_matches_pareto():
    rng = np.random.default_rng(1)
    y = rng.pareto(2.5, 20000) + 1
    assert asm.lower_tail_hill(-y, 1000) == pytest.approx(2.5, rel=0.15)


def test_clipping_breaks_von_mises():
    x = linear_scm(seed=2)
    clipped = x.clip(lower=x.quantile(0.02), axis=1)
    vm, _ = asm.von_mises_check(clipped, n_mc=99)
    assert (vm["tie_fraction"] > 0).all() and not vm["pass_von_mises"].any()


def test_garch_noise_flagged_serially_dependent():
    rng = np.random.default_rng(3)
    eps = pd.DataFrame({f"G{j}": np.prod(garch_volatility(3000, rng), axis=0) for j in range(3)})
    tab = asm.serial_independence(eps)
    assert (tab["arch_lm_p"] < 0.01).all() and (tab["extremal_index"] < 1).all()


def test_hidden_factor_creates_cross_dependence():
    rng = np.random.default_rng(4)
    f = rng.standard_t(3, (3000, 1))
    eps = pd.DataFrame(rng.standard_t(3, (3000, 4)) + 1.5 * f, columns=list("ABCD"))
    _, summ = asm.cross_independence(eps, n_perm=99)
    assert summ["share_significant"] == 1.0 and summ["mean_chi"] > 3 * summ["expected_independent"]


def test_plots_render(good_suite, tmp_path):
    import matplotlib.pyplot as plt

    from src import diag_plots as dp
    figs = [dp.plot_noise_independence(good_suite), dp.plot_noise_regular_variation(good_suite),
            dp.plot_von_mises(good_suite),
            dp.plot_suite_comparison(pd.DataFrame([good_suite.summary_row(),
                                                   {**good_suite.summary_row(), "name": "khác"}])),
            dp.plot_order_agreement({"a": list("ABCD"), "b": list("BACD")})]
    for i, fig in enumerate(figs):
        fig.savefig(tmp_path / f"f{i}.png", dpi=60)          # lỗi mathtext sẽ nổ ở đây
        plt.close(fig)
    assert len(list(tmp_path.glob("*.png"))) == len(figs)


def test_math_label_checker(tmp_path):
    script = ROOT / ".claude" / "skills" / "bieu-do-chan-doan" / "scripts" / "check_math_labels.py"
    bad, good = tmp_path / "bad.py", tmp_path / "good.py"
    bad.write_text('LABEL = "hệ số α"\n', encoding="utf-8")
    good.write_text('LABEL = r"hệ số $\\alpha$ tiếng Việt có dấu"\n', encoding="utf-8")
    run = lambda p: subprocess.run([sys.executable, str(script), str(p)], capture_output=True)  # noqa: E731
    assert run(bad).returncode == 1
    assert run(good).returncode == 0
