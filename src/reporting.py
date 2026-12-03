"""Lưu kết quả 3 dạng: figure (PNG), pdf (PDF từng hình + báo cáo gộp), table (CSV + LaTeX)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfReader, PdfWriter

from . import config
from .plotting import PALETTE, finalize_figure

MANIFEST_NAME = "manifest.json"


class ReportWriter:
    """Ghi hình và bảng vào ``report/{figure,pdf,table}/eda`` và cập nhật manifest.

    Manifest (JSON trong thư mục pdf) lưu tên, chú thích, bước của từng sản phẩm để
    ghép báo cáo PDF tổng hợp theo đúng thứ tự quy trình.
    """

    def __init__(self, figure_dir: Path = config.REPORT_FIGURE, pdf_dir: Path = config.REPORT_PDF,
                 table_dir: Path = config.REPORT_TABLE, dpi: int = 300) -> None:
        self.figure_dir, self.pdf_dir, self.table_dir = Path(figure_dir), Path(pdf_dir), Path(table_dir)
        self.dpi = dpi
        for d in (self.figure_dir, self.pdf_dir, self.table_dir):
            d.mkdir(parents=True, exist_ok=True)

    # -- manifest ------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.pdf_dir / MANIFEST_NAME

    def load_manifest(self) -> list[dict[str, str]]:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return []

    def _upsert(self, entry: dict[str, str]) -> None:
        items = [e for e in self.load_manifest()
                 if not (e["name"] == entry["name"] and e["kind"] == entry["kind"])]
        items.append(entry)
        items.sort(key=lambda e: (e["name"], e["kind"]))
        self.manifest_path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")

    # -- ghi -----------------------------------------------------------
    def save_figure(self, fig: plt.Figure, name: str, caption: str, close: bool = True) -> list[Path]:
        """Lưu PNG (figure/) và PDF vector (pdf/). ``name`` nên có tiền tố số thứ tự bước."""
        _validate_name(name)
        paths = finalize_figure(fig, [self.figure_dir / f"{name}.png", self.pdf_dir / f"{name}.pdf"],
                                dpi=self.dpi, close=close, pad=1.0)
        self._upsert({"name": name, "kind": "figure", "caption": caption})
        return paths

    def save_table(self, df: pd.DataFrame, name: str, caption: str, index: bool = False,
                   float_format: str = "{:.4g}") -> list[Path]:
        """Lưu CSV (UTF-8 BOM, mở được bằng Excel) và LaTeX (booktabs)."""
        _validate_name(name)
        csv = self.table_dir / f"{name}.csv"
        tex = self.table_dir / f"{name}.tex"
        df.to_csv(csv, index=index, encoding="utf-8-sig")
        latex = _to_latex(df, caption, name, index, float_format)
        tex.write_text(latex, encoding="utf-8")
        self._upsert({"name": name, "kind": "table", "caption": caption})
        return [csv, tex]


def _validate_name(name: str) -> None:
    if not name or any(ch in name for ch in '\\/:*?"<>| '):
        raise ValueError(f"Tên file không hợp lệ: '{name}'")


_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                  "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def latex_escape(text: object) -> str:
    """Escape ký tự đặc biệt của LaTeX (_ % & # $ { } ~ ^ \\)."""
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in str(text))


def _to_latex(df: pd.DataFrame, caption: str, label: str, index: bool, float_format: str) -> str:
    def fmt(v: object) -> str:
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else latex_escape(float_format.format(v))
        return latex_escape(v)

    shown = df.copy()
    shown.columns = [latex_escape(c) for c in shown.columns]
    shown.index = [latex_escape(i) for i in shown.index]
    for col in shown.columns:
        shown[col] = shown[col].map(fmt)
    styler = shown.style
    if not index:
        styler = styler.hide(axis="index")
    return styler.to_latex(caption=latex_escape(caption), label=f"tab:{label}", hrules=True,
                           position="htbp", position_float="centering")


# ---------------------------------------------------------------------------
# Báo cáo PDF tổng hợp
# ---------------------------------------------------------------------------

def table_page(df: pd.DataFrame, title: str, max_rows: int = 28, max_cols: int = 10,
               float_format: str = "{:.4g}") -> plt.Figure:
    """Vẽ một bảng (cắt bớt) thành trang A4 ngang để chèn vào PDF tổng hợp."""
    shown = df.iloc[:max_rows, :max_cols].copy()
    for col in shown.columns:
        shown[col] = shown[col].map(
            lambda v: (float_format.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v)
                       else ("" if isinstance(v, (float, np.floating)) else str(v)[:38])))
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0.03, 0.03, 0.94, 0.86])
    ax.axis("off")
    fig.text(0.03, 0.95, title, fontsize=13, fontweight="bold", va="top")
    if len(df) > max_rows or df.shape[1] > max_cols:
        fig.text(0.03, 0.915, f"(Hiển thị {shown.shape[0]}/{len(df)} dòng, {shown.shape[1]}/{df.shape[1]} cột"
                 " — bảng đầy đủ trong report/table/eda)", fontsize=9, va="top", color=PALETTE["neutral_dark"])
    tbl = ax.table(cellText=shown.to_numpy(), colLabels=[str(c) for c in shown.columns],
                   loc="upper left", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    tbl.scale(1, 1.25)
    for (r, _), cell in tbl.get_celld().items():
        cell.set_edgecolor(PALETTE["neutral"])
        if r == 0:
            cell.set_facecolor(PALETTE["green_1"])
            cell.set_text_props(fontweight="bold")
    return fig


def text_page(title: str, lines: list[str]) -> plt.Figure:
    """Trang văn bản (trang bìa, tóm tắt phát hiện)."""
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.06, 0.92, title, fontsize=18, fontweight="bold", va="top")
    y = 0.84
    for line in lines:
        fig.text(0.06, y, line, fontsize=11, va="top", wrap=True)
        y -= 0.045 if line else 0.025
    return fig


def build_combined_pdf(writer: ReportWriter, out_name: str = "EDA_report",
                       summary_lines: list[str] | None = None,
                       key_tables: dict[str, pd.DataFrame] | None = None,
                       title: str = "Báo cáo phân tích khám phá dữ liệu (EDA) — HOSE & VN-Index",
                       intro_lines: list[str] | None = None) -> Path:
    """Ghép trang bìa + tóm tắt + bảng chính + toàn bộ hình (theo thứ tự tên) thành một PDF."""
    manifest = writer.load_manifest()
    figures = [e for e in manifest if e["kind"] == "figure"]
    front = writer.pdf_dir / f"_{out_name}_front.pdf"
    intro = intro_lines if intro_lines is not None else [
        r"Quy trình: (1) Từ điển dữ liệu $\to$ (2) Hồ sơ dữ liệu $\to$ (3) Tiền xử lý $\to$",
        "(4) Khám phá: mô tả, phân phối, mùa vụ, xu hướng, đa biến, phần đuôi (RV)."]
    with PdfPages(front) as pp:
        cover = ([f"Ngày tạo: {datetime.now():%Y-%m-%d %H:%M}", ""] + intro + ["", "Danh mục hình:"]
                 + [f"  • {e['name']}: {e['caption']}" for e in figures])
        pp.savefig(text_page(title, cover[:16]))
        if len(cover) > 16:
            pp.savefig(text_page("Danh mục hình (tiếp)", cover[16:]))
        if summary_lines:
            pp.savefig(text_page("Tóm tắt phát hiện chính", summary_lines))
        for title, df in (key_tables or {}).items():
            pp.savefig(table_page(df, title))
        plt.close("all")
    merger = PdfWriter()
    for page in PdfReader(front).pages:
        merger.add_page(page)
    for e in figures:
        path = writer.pdf_dir / f"{e['name']}.pdf"
        if path.exists():
            for page in PdfReader(path).pages:
                merger.add_page(page)
    out = writer.pdf_dir / f"{out_name}.pdf"
    with out.open("wb") as fh:
        merger.write(fh)
    front.unlink(missing_ok=True)
    return out
