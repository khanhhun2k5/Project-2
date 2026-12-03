"""Bước (5) của EDA: tóm tắt từ bảng đã lưu, báo cáo PDF tổng hợp và ``run_all``."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config
from ..core.logging import timed_step
from ..reporting import ReportWriter, build_combined_pdf
from .common import SERIES, SERIES_VI, _writer
from .steps_data import load_processed, step1_data_dictionary, step2_profiling, step3_preprocessing
from .steps_explore import step4a_descriptive_distribution, step4b_seasonality_trend, step4c_multivariate
from .steps_tail import step4d_tail, step4e_extremal_dependence


# ===========================================================================
# (5) Báo cáo tổng hợp
# ===========================================================================

def summary_lines_from_tables(table_dir: Path = config.REPORT_TABLE) -> list[str]:
    """Rút các phát hiện chính từ bảng đã lưu (dùng cho trang tóm tắt PDF)."""
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(table_dir / f"{name}.csv", encoding="utf-8-sig")

    lines: list[str] = []
    prof = read("02_profile_overview")
    mag = read("02_return_magnitude_bins")
    log = read("03_preprocessing_log").set_index("step")["n_affected"]
    desc = read("04a_descriptive_stocks")
    fit = read("04a_distribution_fit_vnindex")
    tests = read("04b_calendar_tests")
    pca = read("04c_pca_eigen")
    tail = read("04d_tail_detector_full")
    near = mag.loc[mag["bin"].isin(["(6.5,6.75%]", "(6.75,7.05%]"]), "count"].sum()
    cons = read("02_cross_file_consistency")
    n_mismatch = int(cons.filter(like="n_mismatch_").sum().sum())
    n_overlap = int(cons["n_overlap_rows"].sum())
    agree = ("khớp hoàn toàn" if n_mismatch == 0
             else f"có {n_mismatch:,} giá trị lệch — xem 02_cross_file_consistency")
    lines.append(f"• Dữ liệu: {int(prof['n_rows'].sum()):,} dòng thô, {len(prof)} file; "
                 f"{n_overlap:,} dòng trùng giữa các file {agree}.")
    lines.append(rf"• Tiền xử lý: {log.get('nonpositive_price_to_nan', 0)} phiên giá $\leq$ 0, {log.get('repair_ohlc', 0)} phiên sửa OHLC, "
                 f"{log.get('flag_beyond_limit', 0)} lợi suất vượt biên độ bị loại.")
    lines.append(rf"• {near:,} phiên có |$\Delta\%$| trong (6.5%, 7.05%] — lợi suất ngày bị cắt cụt bởi biên độ $\pm 7\%$.")
    lines.append(f"• Độ nhọn vượt chuẩn trung vị = {desc['excess_kurtosis'].median():.1f}; "
                 f"{(desc['jb_pvalue'] < 0.01).mean()*100:.0f}% mã bác bỏ chuẩn (JB, 1%).")
    lines.append(f"• VN-Index: phân phối khớp tốt nhất theo AIC là '{fit.iloc[0]['distribution']}'.")
    for _, r in tests.iterrows():
        lines.append(f"• {r['test']}: Kruskal–Wallis p = {r['kruskal_pvalue']:.3f}.")
    lines.append(f"• PCA: PC1 giải thích {pca['explained'].iloc[0]*100:.1f}% phương sai; "
                 f"{int(pca['above_marchenko_pastur'].sum())} thành phần vượt cận Marchenko–Pastur.")
    for series in SERIES:
        for t in ("left", "right"):
            d = tail[(tail["series"] == series) & (tail["tail"] == t) & (tail["verdict"] != "INSUFFICIENT_DATA")]
            if d.empty:
                continue
            not_rv = d["verdict"].str.startswith("NOT_RV").mean() * 100
            rv_share = (d["verdict"] == "RV").mean() * 100
            lines.append(f"• Đuôi {('trái' if t == 'left' else 'phải')} — {SERIES_VI[series]}: "
                         f"{not_rv:.0f}% không RV, {rv_share:.0f}% tương thích RV (n = {len(d)} chuỗi).")
    return lines


@timed_step()
def step5_report(writer: ReportWriter | None = None) -> Path:
    w = _writer(writer)
    lines = summary_lines_from_tables(w.table_dir)
    key = {}
    for name, title in (("01_file_dictionary", "Từ điển dữ liệu cấp file"),
                        ("02_profile_overview", "Hồ sơ dữ liệu"),
                        ("03_preprocessing_log", "Nhật ký tiền xử lý"),
                        ("04d_tail_verdict_summary", "Tổng hợp bộ phát hiện đuôi")):
        df = pd.read_csv(w.table_dir / f"{name}.csv", encoding="utf-8-sig")
        if name == "02_profile_overview":
            df = df.set_index("file").T.reset_index().rename(columns={"index": "metric"})
        key[title] = df
    return build_combined_pdf(w, "EDA_report", summary_lines=lines, key_tables=key)


def run_all(raw: dict[str, pd.DataFrame] | None = None, writer: ReportWriter | None = None) -> Path:
    r"""Chạy trọn quy trình (1) $\to$ (5)."""
    from ..data_loading import load_all_raw
    config.ensure_output_dirs()
    w = _writer(writer)
    raw = raw or load_all_raw()
    step1_data_dictionary(raw, w)
    step2_profiling(raw, w)
    step3_preprocessing(raw, w)
    processed = load_processed()
    step4a_descriptive_distribution(processed, w)
    step4b_seasonality_trend(processed, w)
    step4c_multivariate(processed, w)
    step4d_tail(processed, w)
    step4e_extremal_dependence(processed, w)
    return step5_report(w)
