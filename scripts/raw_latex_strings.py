r"""Thêm tiền tố ``r`` cho các chuỗi Python chứa lệnh LaTeX (``\alpha``, ``\Gamma``…) mà chưa là chuỗi thô.

Chỉ đổi khi chuỗi không chứa escape thật (``\n``, ``\t``, ``\"``…) ngoài các lệnh LaTeX,
để ý nghĩa của chuỗi giữ nguyên. Dùng: ``python scripts/raw_latex_strings.py src/a.py src/b.py``.
"""
from __future__ import annotations

import io
import re
import sys
import tokenize
from pathlib import Path

LATEX_CMD = re.compile(r"\\[A-Za-z]{2,}|\\[{}|,;! ]")
REAL_ESCAPE = re.compile(r"\\(?![A-Za-z]{2,}|[{}|,;! ])")
FSTRING_START = getattr(tokenize, "FSTRING_START", -1)
FSTRING_MIDDLE = getattr(tokenize, "FSTRING_MIDDLE", -2)
FSTRING_END = getattr(tokenize, "FSTRING_END", -3)


def fix_source(src: str) -> tuple[str, int]:
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    lines = src.splitlines(keepends=True)
    edits = []
    for i, tok in enumerate(toks):
        if tok.type not in (tokenize.STRING, FSTRING_START):
            continue
        prefix = re.match(r"[A-Za-z]*", tok.string).group(0).lower()
        if "r" in prefix or "b" in prefix:
            continue
        if tok.type == tokenize.STRING:
            body = tok.string
        else:                                   # f-string: ghép phần chữ tới FSTRING_END
            j, parts = i, []
            while toks[j].type != FSTRING_END:
                if toks[j].type == FSTRING_MIDDLE:
                    parts.append(toks[j].string)
                j += 1
            body = "".join(parts)
        if LATEX_CMD.search(body) and not REAL_ESCAPE.search(body.replace("\\\\", "")):
            edits.append(tok.start)
    for row, col in sorted(edits, reverse=True):
        line = lines[row - 1]
        lines[row - 1] = line[:col] + "r" + line[col:]
    return "".join(lines), len(edits)


def main(paths: list[str]) -> None:
    for p in paths:
        path = Path(p)
        new, n = fix_source(path.read_text(encoding="utf-8"))
        if n:
            path.write_text(new, encoding="utf-8")
            print(f"{path}: {n} chuỗi → chuỗi thô")


if __name__ == "__main__":
    main(sys.argv[1:])
