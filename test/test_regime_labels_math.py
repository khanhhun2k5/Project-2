"""Mã nguồn phần chế độ không dùng ký tự toán Unicode (phải viết $...$ trong chuỗi raw) và tên cột bảng là ASCII."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILES = ("src/causal/regime.py", "src/causal/regime_power.py", "src/ease/steps_regime.py")
BLOCKS = ((0x0370, 0x03FF, "Hy Lạp"), (0x2070, 0x209F, "chỉ số trên/dưới"), (0x2190, 0x21FF, "mũi tên"),
          (0x2200, 0x22FF, "toán tử"))


def test_new_modules_have_no_unicode_math():
    bad = []
    for name in FILES:
        for lineno, line in enumerate((ROOT / name).read_text(encoding="utf-8").splitlines(), start=1):
            for ch in line:
                for lo, hi, label in BLOCKS:
                    if lo <= ord(ch) <= hi:
                        bad.append(f"{name}:{lineno}: {ch!r} ({label})")
    assert not bad, "\n".join(bad)


def test_modules_do_not_import_matplotlib():
    """Lõi chế độ (worker pmap, cgease) không được kéo matplotlib hay ``src.plotting``."""
    pattern = re.compile(r"^\s*(?:import|from)\s+(?:matplotlib|\.+plotting|src\.plotting)", re.MULTILINE)
    for name in FILES[:2]:
        assert not pattern.search((ROOT / name).read_text(encoding="utf-8")), name


def test_table_column_names_are_ascii():
    from src.causal import regime as rg
    from src.causal import regime_power as rp
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2020-01-01", periods=120)
    labels = pd.Series(np.array(["binh_on"] * 60 + ["cang_thang"] * 60, dtype=object), index=index)
    reg = rg.RegimeLabels(labels, rg.spells_from_labels(labels), "events")
    data = pd.DataFrame(rng.standard_t(3, (120, 3)), index=index, columns=list("abc"))
    cmp = rg.compare_regimes(data, reg, n_sub=1, n_boot=5, n_perm=5)
    for frame in (cmp.delta, cmp.tau, reg.sizes(), reg.spells, rp.summarize_power(rp.run_power_preset(
            "quick", use_cache=False, n_jobs=1, n_reps=1, sigma_ratios=(2.0,)))):
        assert all(str(c).isascii() for c in frame.columns), list(frame.columns)
