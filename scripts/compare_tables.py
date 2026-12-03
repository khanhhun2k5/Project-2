"""So sánh hai thư mục bảng CSV (đệ quy) theo dung sai số học; cột chuỗi/cờ phải giống hệt.

Ví dụ::

    python scripts/compare_tables.py --base baseline/table --new report/table \
        --rtol 1e-9 --atol 1e-12 --override "*rv*|*tail*:1e-6"

Mã thoát: 0 nếu không có khác biệt, 1 nếu có.
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=True)


def _tolerance(rel: str, overrides: list[tuple[list[str], float]]) -> float | None:
    for patterns, tol in overrides:
        if any(fnmatch.fnmatch(rel, p) for p in patterns):
            return tol
    return None


def parse_overrides(items: list[str] | None) -> list[tuple[list[str], float]]:
    """``"*rv*|*tail*:1e-6"`` → ([``*rv*``, ``*tail*``], 1e-6)."""
    out = []
    for item in items or []:
        pats, _, tol = item.rpartition(":")
        out.append((pats.split("|"), float(tol)))
    return out


def compare_frames(a: pd.DataFrame, b: pd.DataFrame, rtol: float, atol: float) -> list[str]:
    """Danh sách mô tả khác biệt (rỗng nếu hai bảng khớp)."""
    problems: list[str] = []
    if list(a.columns) != list(b.columns):
        only_a, only_b = set(a.columns) - set(b.columns), set(b.columns) - set(a.columns)
        return [f"cột khác nhau: chỉ ở base {sorted(only_a)}, chỉ ở new {sorted(only_b)}"
                if only_a or only_b else "thứ tự cột khác nhau"]
    if len(a) != len(b):
        return [f"số dòng khác nhau: {len(a)} vs {len(b)}"]
    for col in a.columns:
        x, y = a[col], b[col]
        numeric = (pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)
                   and not pd.api.types.is_bool_dtype(x) and not pd.api.types.is_bool_dtype(y))
        if numeric:
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            bad = ~np.isclose(xv, yv, rtol=rtol, atol=atol, equal_nan=True)
            if bad.any():
                diff = np.abs(xv - yv)[bad]
                problems.append(f"cột '{col}': {int(bad.sum())} dòng lệch, max |Δ| = {np.nanmax(diff):.3g}"
                                f" (dòng đầu: {int(np.flatnonzero(bad)[0])})")
        else:
            bad = ~((x.astype(str) == y.astype(str)) | (x.isna() & y.isna()))
            if bad.any():
                i = int(np.flatnonzero(bad.to_numpy())[0])
                problems.append(f"cột '{col}': {int(bad.sum())} dòng khác (ví dụ dòng {i}: {x.iloc[i]!r} vs {y.iloc[i]!r})")
    return problems


def compare_dirs(base: Path, new: Path, rtol: float = 1e-12, atol: float = 1e-12,
                 overrides: list[tuple[list[str], float]] | None = None) -> dict[str, list[str]]:
    """Trả về {đường dẫn tương đối: [khác biệt]}; chỉ chứa các file có khác biệt."""
    overrides = overrides or []
    files_a = {p.relative_to(base).as_posix() for p in base.rglob("*.csv")}
    files_b = {p.relative_to(new).as_posix() for p in new.rglob("*.csv")}
    report: dict[str, list[str]] = {}
    for rel in sorted(files_a - files_b):
        report[rel] = ["thiếu ở new"]
    for rel in sorted(files_b - files_a):
        report[rel] = ["thiếu ở base"]
    for rel in sorted(files_a & files_b):
        tol = _tolerance(rel, overrides)
        problems = compare_frames(_read(base / rel), _read(new / rel),
                                  rtol if tol is None else tol, atol if tol is None else tol)
        if problems:
            report[rel] = problems
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--rtol", type=float, default=1e-12)
    ap.add_argument("--atol", type=float, default=1e-12)
    ap.add_argument("--override", action="append", help='"mẫu1|mẫu2:dung_sai" cho các file khớp mẫu')
    ap.add_argument("--ignore", action="append", default=[], help="mẫu đường dẫn bỏ qua (fnmatch)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    report = compare_dirs(args.base, args.new, args.rtol, args.atol, parse_overrides(args.override))
    report = {k: v for k, v in report.items() if not any(fnmatch.fnmatch(k, pat) for pat in args.ignore)}
    n_files = len(list(args.base.rglob("*.csv")))
    if not report:
        print(f"OK: {n_files} bảng khớp (rtol={args.rtol:g}, atol={args.atol:g}), 0 khác biệt")
        return 0
    for rel, problems in report.items():
        print(f"KHÁC {rel}")
        for p in problems:
            print(f"    {p}")
    print(f"{len(report)}/{n_files} bảng có khác biệt")
    return 1


if __name__ == "__main__":
    sys.exit(main())
