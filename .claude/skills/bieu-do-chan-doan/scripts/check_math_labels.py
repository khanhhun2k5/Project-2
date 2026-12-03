r"""Tìm ký tự Unicode toán (α, ε, ≥, →, ², ̂ …) trong mã nguồn và notebook — phải viết LaTeX thay thế.

Quét:
* ``.py``: token chuỗi (nhãn hình, chú thích bảng, docstring) và chú thích ``#``;
* ``.ipynb``: ô markdown và chú thích trong ô code.

Bỏ qua tiếng Việt có dấu: chỉ bắt các khối Unicode toán (Hy Lạp, toán tử, mũi tên, chỉ số trên/dưới,
dấu mũ kết hợp, ±, ×, ·, ℓ, ′, ⌊ ⌋). Dùng::

    python .claude/skills/bieu-do-chan-doan/scripts/check_math_labels.py src notebook [--strings-only]

Mã thoát 1 nếu có vi phạm.
"""
from __future__ import annotations

import io
import json
import sys
import tokenize
from pathlib import Path

SINGLE = {0x00B1, 0x00B2, 0x00B3, 0x00B7, 0x00B9, 0x00D7, 0x0302, 0x2032, 0x2113, 0x230A, 0x230B, 0x221E}
RANGES = ((0x0370, 0x03FF), (0x2070, 0x209F), (0x2190, 0x21FF), (0x2200, 0x22FF), (0x1D400, 0x1D7FF))


def is_math(ch: str) -> bool:
    c = ord(ch)
    return c in SINGLE or any(lo <= c <= hi for lo, hi in RANGES)


def bad_chars(text: str) -> str:
    return "".join(sorted({ch for ch in text if is_math(ch)}))


def scan_py(path: Path, strings_only: bool) -> list[str]:
    out = []
    src = path.read_text(encoding="utf-8")
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, SyntaxError) as err:
        return [f"{path}: không tách token được ({err})"]
    kinds = {tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", -1)}
    if not strings_only:
        kinds.add(tokenize.COMMENT)
    for tok in toks:
        if tok.type in kinds and (chars := bad_chars(tok.string)):
            out.append(f"{path}:{tok.start[0]}: {chars}")
    return out


def scan_ipynb(path: Path, strings_only: bool) -> list[str]:
    out = []
    nb = json.loads(path.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb.get("cells", [])):
        text = "".join(cell.get("source", []))
        if cell.get("cell_type") == "markdown":
            lines = text.splitlines()
        elif cell.get("cell_type") == "code" and not strings_only:
            lines = [ln for ln in text.splitlines() if ln.lstrip().startswith("#")]
        else:
            lines = []
        for j, line in enumerate(lines):
            if chars := bad_chars(line):
                out.append(f"{path}: ô {i}, dòng {j + 1}: {chars}")
    return out


def main(argv: list[str]) -> int:
    strings_only = "--strings-only" in argv
    targets = [Path(a) for a in argv if not a.startswith("--")] or [Path(".")]
    problems = []
    for t in targets:
        files = [t] if t.is_file() else sorted([*t.rglob("*.py"), *t.rglob("*.ipynb")])
        for f in files:
            if ".ipynb_checkpoints" in f.parts:
                continue
            problems += scan_py(f, strings_only) if f.suffix == ".py" else scan_ipynb(f, strings_only)
    for p in problems:
        print(p)
    print(f"{len(problems)} vị trí dùng ký tự Unicode toán" if problems else "Sạch: không có ký tự Unicode toán")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
