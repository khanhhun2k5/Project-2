r"""Chuyển ký tự Unicode toán trong **chuỗi** Python (nhãn hình, chú thích bảng, docstring) và markdown notebook
sang LaTeX ``$...$``.

* Chỉ sửa phần literal của chuỗi; biểu thức trong ``{...}`` của f-string giữ nguyên, ngoặc nhọn LaTeX sinh ra
  trong f-string được nhân đôi.
* Chuỗi thường không có escape: thêm tiền tố ``r``; còn lại nhân đôi dấu ``\``.
* Một "cụm toán" = chuỗi liền nhau (không khoảng trắng) gồm ký tự toán Unicode và chữ/số/``_^``; mỗi cụm thành
  một ``$...$``.

Dùng::

    python scripts/unicode_math_to_latex.py --dry-run src notebook/EDA
    python scripts/unicode_math_to_latex.py src notebook/EDA
"""
from __future__ import annotations

import io
import json
import re
import sys
import tokenize
from pathlib import Path

BS = chr(7)                     # giữ chỗ cho dấu gạch chéo ngược, thay khi ghi ra
REAL_BS = chr(92)
GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "varepsilon", "ζ": "zeta", "η": "eta",
    "θ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi",
    "ρ": "rho", "σ": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
    "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda", "Ξ": "Xi", "Π": "Pi", "Σ": "Sigma", "Φ": "Phi",
    "Ψ": "Psi", "Ω": "Omega",
}
SYMBOL = {
    "≥": "geq", "≤": "leq", "≈": "approx", "≠": "neq", "±": "pm", "×": "times", "·": "cdot", "→": "to",
    "←": "leftarrow", "⇒": "Rightarrow", "⇔": "Leftrightarrow", "↔": "leftrightarrow", "∞": "infty", "∈": "in",
    "∉": "notin", "∑": "sum", "∏": "prod", "√": "sqrt", "∝": "propto", "∼": "sim", "ℓ": "ell", "⌊": "lfloor",
    "⌋": "rfloor", "⌈": "lceil", "⌉": "rceil", "∩": "cap", "∪": "cup", "∀": "forall", "∃": "exists",
    "∂": "partial", "∫": "int", "⊥": "perp", "≡": "equiv", "↑": "uparrow", "↓": "downarrow", "∧": "wedge",
    "∨": "vee", "¬": "neg", "∅": "emptyset", "⊂": "subset", "⊆": "subseteq", "⊇": "supseteq", "∖": "setminus",
    "≪": "ll", "≫": "gg", "∣": "mid", "∗": "ast", "∘": "circ", "⋯": "cdots", "≅": "cong", "≺": "prec",
}
PLAIN = {"−": "-", "′": "'", "∶": ":"}
SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ", "0123456789+-=()ni"))
SUB = dict(zip("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₙₖₘₚₛₜ", "0123456789+-=()aeoxnkmpst"))
HAT, BAR, TILDE = "̂", "̄", "̃"
COMBINING = {HAT: "hat", BAR: "bar", TILDE: "tilde"}


def is_math(ch: str) -> bool:
    return (ch in GREEK or ch in SYMBOL or ch in PLAIN or ch in SUP or ch in SUB or ch in COMBINING)


RUN = re.compile(r"[A-Za-z0-9_^.()/]*(?:[" + "".join(re.escape(c) for c in
                 [*GREEK, *SYMBOL, *PLAIN, *SUP, *SUB, *COMBINING]) + r"][A-Za-z0-9_^.()/%]*)+")
ASCII = {"≥": ">=", "≤": "<=", "→": "->", "←": "<-", "⇒": "=>", "⇔": "<=>", "×": " x ", "−": "-", "≠": "!=",
         "≈": "~", "±": "+/-", "·": "*", "∈": "in", "∞": "inf"}


def _wrap(run: str) -> str:
    """Bọc một cụm thành $...$, đẩy dấu câu / ngoặc không cân bằng ở hai đầu ra ngoài."""
    pre, post = "", ""
    while run and run[0] in "(./" and (run[0] != "(" or run.count("(") > run.count(")")):
        pre, run = pre + run[0], run[1:]
    while run and (run[-1] in ".,;:/" or (run[-1] == ")" and run.count(")") > run.count("("))):
        post, run = run[-1] + post, run[:-1]
    if not run:
        return pre + post
    if all(not is_math(c) or c in PLAIN for c in run):            # chỉ có dấu trừ/phẩy: thay thẳng, không $
        return pre + "".join(PLAIN.get(c, c) for c in run) + post
    return pre + "$" + latex_of(run) + "$" + post


def ascii_text(text: str) -> str:
    """Thông báo lỗi / help của CLI: thay bằng ASCII thay vì LaTeX."""
    out = "".join(ASCII.get(c, c) for c in text)
    return RUN.sub(lambda m: "$" + latex_of(m.group(0)) + "$", out) if any(is_math(c) for c in out) else out


def _cmd(name: str, nxt: str) -> str:
    return BS + name + (" " if nxt[:1].isalpha() else "")


def latex_of(run: str) -> str:
    """Một cụm Unicode -> nội dung LaTeX (không có $)."""
    out: list[str] = []
    i = 0
    while i < len(run):
        ch = run[i]
        nxt_comb = run[i + 1] if i + 1 < len(run) else ""
        if nxt_comb in COMBINING:                       # x̂ -> \hat x / \hat{\alpha}
            base = (BS + GREEK[ch]) if ch in GREEK else ch
            out.append(BS + COMBINING[nxt_comb] + "{" + base + "}")
            i += 2
            continue
        if ch in SUP or ch in SUB:
            table, mark = (SUP, "^") if ch in SUP else (SUB, "_")
            j = i
            while j < len(run) and run[j] in table:
                j += 1
            s = "".join(table[c] for c in run[i:j])
            out.append(mark + (s if len(s) == 1 else "{" + s + "}"))
            i = j
            continue
        rest = run[i + 1:]
        if ch in GREEK:
            out.append(_cmd(GREEK[ch], rest))
        elif ch in SYMBOL:
            out.append(_cmd(SYMBOL[ch], rest) if ch not in "→≥≤≈±×⇒⇔∈" else " " + BS + SYMBOL[ch] + " ")
        elif ch in PLAIN:
            out.append(PLAIN[ch])
        elif ch == "%":
            out.append(BS + "%")
        else:
            out.append(ch)
        i += 1
    text = "".join(out)
    text = re.sub(r" +", " ", text).strip()
    return text


def convert_text(text: str) -> str:
    """Thay mọi cụm Unicode toán trong văn bản thường bằng ``$...$`` (không đụng phần đã ở trong $...$)."""
    parts = re.split(r"(\$\$.*?\$\$|\$[^$]*\$)", text, flags=re.S)
    for k in range(0, len(parts), 2):
        parts[k] = RUN.sub(lambda m: _wrap(m.group(0)), parts[k])
    for k in range(1, len(parts), 2):                   # đã là LaTeX: chỉ thay ký tự bên trong
        inner = parts[k]
        parts[k] = RUN.sub(lambda m: latex_of(m.group(0)), inner)
    return "".join(parts)


# ---------------------------------------------------------------------------
# Python
# ---------------------------------------------------------------------------
PREFIX = re.compile(r"^([rRbBuUfF]*)(['\"]{3}|['\"])")


def _split_fstring_body(body: str) -> list[tuple[bool, str]]:
    """Tách thân f-string thành (là_literal, đoạn)."""
    segs, buf, i, depth = [], [], 0, 0
    while i < len(body):
        c = body[i]
        if depth == 0:
            if body.startswith("{{", i) or body.startswith("}}", i):
                buf.append(body[i:i + 2]); i += 2; continue
            if c == "{":
                segs.append((True, "".join(buf))); buf = [c]; depth = 1; i += 1; continue
            buf.append(c); i += 1
        else:
            buf.append(c)
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    segs.append((False, "".join(buf))); buf = []
            i += 1
    segs.append((depth == 0, "".join(buf)))
    return segs


def convert_string_literal(src: str, ascii_mode: bool = False) -> str:
    m = PREFIX.match(src)
    if not m:
        return src
    prefix, quote = m.group(1), m.group(2)
    body = src[len(prefix) + len(quote):-len(quote)]
    if not any(is_math(c) for c in body):
        return src
    is_f, is_raw = "f" in prefix.lower(), "r" in prefix.lower()
    if "b" in prefix.lower():
        return src
    add_raw = not is_raw and REAL_BS not in body
    raw = is_raw or add_raw

    def lit(seg: str) -> str:
        new = ascii_text(seg) if ascii_mode else convert_text(seg)
        if is_f:                                       # ngoặc nhọn LaTeX phải nhân đôi trong f-string
            new = _double_new_braces(seg, new)
        return new.replace(BS, REAL_BS if raw else REAL_BS * 2)

    if is_f:
        body = "".join(lit(s) if is_lit else s for is_lit, s in _split_fstring_body(body))
    else:
        body = lit(body)
    new_prefix = ("r" + prefix) if add_raw else prefix
    return new_prefix + quote + body + quote


def _double_new_braces(old: str, new: str) -> str:
    """Nhân đôi { } mới sinh (giữ {{ }} vốn có của f-string)."""
    out, i = [], 0
    while i < len(new):
        if new.startswith("{{", i) or new.startswith("}}", i):
            out.append(new[i:i + 2]); i += 2
        elif new[i] in "{}":
            out.append(new[i] * 2); i += 1
        else:
            out.append(new[i]); i += 1
    return "".join(out)


def convert_py(text: str) -> str:
    toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    lines = text.splitlines(keepends=True)
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))
    pos = lambda rc: offs[rc[0] - 1] + rc[1]          # noqa: E731
    spans = []
    fstart, depth = None, 0
    for tok in toks:
        name = tokenize.tok_name[tok.type]
        if tok.type == tokenize.STRING and depth == 0:          # chuỗi lồng trong f-string: bỏ qua
            spans.append((pos(tok.start), pos(tok.end)))
        elif name == "FSTRING_START":
            if depth == 0:
                fstart = pos(tok.start)
            depth += 1
        elif name == "FSTRING_END":
            depth -= 1
            if depth == 0:
                spans.append((fstart, pos(tok.end)))
                fstart = None
    out, last = [], 0
    for a, b in spans:
        out.append(text[last:a])
        line_start = text.rfind("\n", 0, a) + 1
        ctx = text[max(line_start - 200, 0):a]
        ascii_mode = bool(re.search(r"(Error|Warning)\(\s*$|help=\s*$|\.error\(\s*$|warn\(\s*$|print\(\s*$",
                                    ctx.split("\n")[-1]) or re.search(r"(Error|Warning)\(\s*$", ctx))
        out.append(convert_string_literal(text[a:b], ascii_mode))
        last = b
    out.append(text[last:])
    return "".join(out)


def convert_ipynb(path: Path) -> tuple[str, int]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        src = "".join(cell["source"])
        new = convert_text(src).replace(BS, REAL_BS)
        if new != src:
            n += 1
            cell["source"] = new.splitlines(keepends=True)
    return json.dumps(nb, ensure_ascii=False, indent=1) + "\n", n


def main(argv: list[str]) -> int:
    dry = "--dry-run" in argv
    targets = [Path(a) for a in argv if not a.startswith("--")]
    for t in targets:
        files = [t] if t.is_file() else sorted([*t.rglob("*.py"), *t.rglob("*.ipynb")])
        for f in files:
            if ".ipynb_checkpoints" in f.parts or f.name == Path(__file__).name:
                continue
            old = f.read_text(encoding="utf-8")
            if f.suffix == ".py":
                new = convert_py(old)
                if new != old:
                    compile(new, str(f), "exec")       # phải còn biên dịch được
            else:
                new, _ = convert_ipynb(f)
                if json.loads(new) == json.loads(old):
                    new = old
            if new != old:
                if dry:
                    for a, b in zip(old.splitlines(), new.splitlines()):
                        if a != b:
                            print(f"{f}:\n  - {a.strip()[:150]}\n  + {b.strip()[:150]}")
                else:
                    f.write_text(new, encoding="utf-8")
                    print("sửa", f)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
