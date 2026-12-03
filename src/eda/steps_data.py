"""Bước (1)–(3) của EDA: từ điển dữ liệu, hồ sơ dữ liệu, tiền xử lý, lưu/đọc dữ liệu đã xử lý."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, data_dictionary, preprocessing, profiling
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, make_grouped_bar, panel_label
from ..reporting import ReportWriter
from .common import StepResult, _writer, _year_axis


# ===========================================================================
# (1) Từ điển dữ liệu
# ===========================================================================

@timed_step()
def step1_data_dictionary(raw: dict[str, pd.DataFrame], writer: ReportWriter | None = None) -> StepResult:
    w = _writer(writer)
    files = data_dictionary.build_file_dictionary(raw)
    fields = data_dictionary.build_field_dictionary(raw)
    derived = data_dictionary.DERIVED_FIELDS
    w.save_table(files, "01_file_dictionary", "Từ điển dữ liệu cấp file")
    w.save_table(fields, "01_field_dictionary", "Từ điển dữ liệu cấp trường")
    w.save_table(derived, "01_derived_fields", "Các trường dẫn xuất sau tiền xử lý")

    # Hình: giao nhau tập mã giữa các nguồn + phạm vi thời gian
    sets = {name: set(df["symbol"].unique()) if "symbol" in df else set(df.columns.drop("time"))
            for name, df in raw.items() if name != "vnindex_ohlcv"}
    names = list(sets)
    overlap = np.array([[len(sets[a] & sets[b]) for b in names] for a in names])
    fig, axes = create_subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    im = ax.imshow(overlap, cmap="pub_blues")
    short = [n.replace("_ohlcv", "").replace("_long", "").replace("_wide", "") for n in names]
    ax.set_xticks(range(len(names)), short, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), short)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, overlap[i, j], ha="center", va="center",
                    color="white" if overlap[i, j] > overlap.max() * 0.6 else PALETTE["ink"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Số mã chung giữa các file")
    panel_label(ax, "a")
    ax = axes[1]
    for i, row in files.iterrows():
        start, end = pd.Timestamp(row["start"]), pd.Timestamp(row["end"])
        ax.barh(i, (end - start).days, left=start, color=PALETTE["blue_secondary"], height=0.55)
        ax.text(end, i, f"  {row['n_rows']:,} dòng", va="center", fontsize=9)
    ax.set_yticks(range(len(files)), files["file"])
    ax.invert_yaxis()
    ax.set_title("Phạm vi thời gian từng file")
    _year_axis(ax)
    ax.set_xlim(right=pd.Timestamp("2030-06-01"))
    panel_label(ax, "b")
    w.save_figure(fig, "01_dataset_overview", "Tổng quan các file: giao tập mã và phạm vi thời gian")
    return {"file_dictionary": files, "field_dictionary": fields, "derived_fields": derived}


# ===========================================================================
# (2) Hồ sơ dữ liệu
# ===========================================================================

@timed_step()
def step2_profiling(raw: dict[str, pd.DataFrame], writer: ReportWriter | None = None) -> StepResult:
    w = _writer(writer)
    overview = profiling.profile_all(raw)
    calendar = pd.DatetimeIndex(raw["vnindex_ohlcv"]["time"].dropna().unique())
    consistency = pd.DataFrame([
        profiling.cross_file_consistency(raw["hose_ohlcv_long"], raw["extended_ohlcv_long"],
                                         "hose_long", "extended_long"),
        profiling.cross_file_consistency(raw["hose_ohlcv_long"], raw["market_ohlcv_long"],
                                         "hose_long", "market_long"),
        profiling.cross_file_consistency(raw["extended_ohlcv_long"], raw["market_ohlcv_long"],
                                         "extended_long", "market_long"),
        profiling.cross_file_consistency(raw["hose_ohlcv_long"],
                                         profiling.wide_to_long(raw["hose_close_wide"]),
                                         "hose_long", "hose_close_wide"),
    ])
    merged = preprocessing.merge_long_sources(raw)
    coverage = profiling.coverage_by_symbol(merged, calendar)
    magnitude = profiling.return_magnitude_histogram(merged)
    viol = merged[profiling.ohlc_violation_mask(merged) | (merged[list(config.PRICE_COLUMNS)] <= 0).any(axis=1)]
    w.save_table(overview, "02_profile_overview", "Hồ sơ chất lượng từng file thô")
    w.save_table(consistency, "02_cross_file_consistency", "Đối chiếu giá trị giữa các file trên phần giao")
    w.save_table(coverage, "02_coverage_by_symbol", "Độ phủ dữ liệu theo mã so với lịch VN-Index")
    w.save_table(magnitude, "02_return_magnitude_bins", r"Phân bố |thay đổi giá ngày| quanh biên độ $\pm 7\%$")
    w.save_table(viol, "02_anomaly_rows", r"Các dòng có giá $\leq$ 0 hoặc vi phạm ràng buộc OHLC")

    # Hình 1: độ phủ theo mã × năm
    m = merged.assign(year=merged["time"].dt.year)
    cal_year = pd.Series(1, index=calendar).groupby(calendar.year).sum()
    obs = m.groupby(["symbol", "year"]).size().unstack(fill_value=0)
    cov = (obs / cal_year.reindex(obs.columns).to_numpy()).clip(upper=1)
    cov = cov.loc[coverage.sort_values("first")["symbol"]]
    fig, axes = create_subplots(1, 1, figsize=(9, 15))
    ax = axes[0]
    im = ax.imshow(cov.to_numpy(), aspect="auto", cmap="pub_blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(cov.shape[1]), cov.columns, rotation=90)
    ax.set_yticks(range(cov.shape[0]), cov.index, fontsize=6)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Tỷ lệ phiên có dữ liệu")
    ax.set_title(f"Độ phủ dữ liệu theo mã và năm ({cov.shape[0]} mã, sắp theo ngày bắt đầu)")
    w.save_figure(fig, "02_coverage_heatmap", r"Độ phủ dữ liệu theo mã $\times$ năm")

    # Hình 2: vấn đề chất lượng & dồn tụ tại biên độ
    fig, axes = create_subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    issues = overview.set_index("file")[["n_nonpositive_price", "n_ohlc_violation", "n_zero_volume",
                                         "n_return_beyond_7pct"]].fillna(0)
    labels_vi = [r"Giá $\leq$ 0", "Vi phạm OHLC", "KL = 0", r"|$\Delta\%$| > 7.5%"]
    colors = [PALETTE["red_strong"], PALETTE["violet"], PALETTE["neutral_dark"], PALETTE["teal"]]
    make_grouped_bar(ax, [n.replace("_ohlcv", "").replace("_long", "") for n in issues.index],
                     [issues[col].to_numpy() + 1 for col in issues.columns], labels_vi,
                     ylabel="Số dòng + 1 (thang log)", colors=colors)
    ax.set_yscale("log")
    ax.tick_params(axis="x", labelrotation=25)
    for lab in ax.get_xticklabels():
        lab.set_horizontalalignment("right")
    ax.set_title("Vấn đề chất lượng theo file")
    ax.legend(ncol=2, fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    ret = merged.sort_values(["symbol", "time"])
    ret = ret.assign(r=ret["close"].where(ret["close"] > 0).groupby(ret["symbol"]).pct_change())
    absr = ret["r"].abs().dropna()
    absr = absr[absr <= 0.15]
    ax.hist(absr * 100, bins=np.arange(0, 15.1, 0.1), color=PALETTE["blue_secondary"])
    ax.axvline(7, color=PALETTE["red_strong"], ls="--", lw=1.4, label=r"Biên độ $\pm 7\%$")
    ax.set_yscale("log")
    ax.set_xlabel("|Thay đổi giá ngày| (%)")
    ax.set_ylabel("Số phiên (thang log)")
    ax.set_title("Dồn tụ tại biên độ giá — dấu hiệu cắt cụt")
    ax.legend()
    panel_label(ax, "b")
    w.save_figure(fig, "02_quality_and_limit", r"Vấn đề chất lượng dữ liệu và dồn tụ lợi suất tại biên độ $\pm 7\%$")
    return {"overview": overview, "consistency": consistency, "coverage": coverage,
            "magnitude": magnitude, "anomalies": viol}


# ===========================================================================
# (3) Tiền xử lý
# ===========================================================================

PROCESSED_FILES = {
    "panel": "panel_clean.parquet",
    "vnindex": "vnindex_clean.parquet",
    "returns_daily": "returns_daily.parquet",
    "returns_weekly": "returns_weekly.parquet",
    "returns_monthly": "returns_monthly.parquet",
}


def save_processed(result: dict[str, object], out_dir: Path = config.DATA_PROCESSED) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, fname in PROCESSED_FILES.items():
        tmp = out_dir / f"{fname}.tmp"                   # ghi tạm rồi thay ⇒ bên đọc không thấy file dở
        result[key].to_parquet(tmp)
        os.replace(tmp, out_dir / fname)


def load_processed(in_dir: Path = config.DATA_PROCESSED) -> dict[str, pd.DataFrame]:
    """Đọc dữ liệu đã tiền xử lý (chạy bước 3 trước)."""
    missing = [f for f in PROCESSED_FILES.values() if not (in_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Thiếu {missing} — hãy chạy bước 3 (tiền xử lý) trước")
    out = {key: pd.read_parquet(in_dir / fname) for key, fname in PROCESSED_FILES.items()}
    out["vnindex"] = out["vnindex"].set_index("time", drop=False)
    return out


@timed_step()
def step3_preprocessing(raw: dict[str, pd.DataFrame], writer: ReportWriter | None = None) -> dict[str, object]:
    w = _writer(writer)
    result = preprocessing.run_preprocessing(raw)
    if not config.RUN.quick:                             # --quick không ghi đè data/processed
        save_processed(result)
    panel: pd.DataFrame = result["panel"]
    flags = ["flag_ohlc_repaired", "flag_no_trade", "flag_post_gap", "flag_beyond_limit", "flag_hard_outlier"]
    by_symbol = panel.groupby("symbol").agg(
        n_obs=("close", "size"), n_valid_returns=("logret", "count"),
        **{f: (f, "sum") for f in flags}).reset_index()
    by_year = panel.assign(year=panel["time"].dt.year).groupby("year")[flags].sum()
    w.save_table(result["log"], "03_preprocessing_log", "Nhật ký tiền xử lý (số bản ghi ảnh hưởng)")
    w.save_table(by_symbol, "03_flags_by_symbol", "Số cờ chất lượng theo mã sau tiền xử lý")
    w.save_table(by_year.reset_index(), "03_flags_by_year", "Số cờ chất lượng theo năm")

    fig, axes = create_subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    bottom = np.zeros(len(by_year))
    labels = {"flag_ohlc_repaired": "Sửa OHLC", "flag_no_trade": "KL = 0",
              "flag_post_gap": "Sau khoảng trống", "flag_beyond_limit": "Vượt biên độ"}
    colors = [PALETTE["violet"], PALETTE["neutral_dark"], PALETTE["teal"], PALETTE["red_strong"]]
    for (col, lab), c in zip(labels.items(), colors):
        ax.bar(by_year.index, by_year[col], bottom=bottom, label=lab, color=c, edgecolor=PALETTE["ink"], lw=0.4)
        bottom += by_year[col].to_numpy()
    ax.set_title("Cờ chất lượng theo năm")
    ax.set_ylabel("Số phiên")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    raw_r = panel["logret_raw"].replace([np.inf, -np.inf], np.nan).dropna()
    clean_r = panel["logret"].dropna()
    bins = np.linspace(-0.5, 0.5, 201)
    ax.hist(raw_r.clip(-0.5, 0.5), bins=bins, color=PALETTE["red_2"], label="Trước làm sạch", alpha=0.9)
    ax.hist(clean_r, bins=bins, color=PALETTE["blue_main"], label="Sau làm sạch", alpha=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Lợi suất log ngày")
    ax.set_ylabel("Số phiên (thang log)")
    ax.set_title("Phân phối lợi suất trước/sau làm sạch")
    ax.legend()
    panel_label(ax, "b")
    w.save_figure(fig, "03_preprocessing_effect", "Cờ chất lượng theo năm và tác động của làm sạch")
    return {**result, "flags_by_symbol": by_symbol, "flags_by_year": by_year}
