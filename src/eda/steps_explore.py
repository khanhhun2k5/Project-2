"""Bước (4a)–(4c) của EDA: thống kê mô tả & phân phối, mùa vụ & xu hướng, đa biến."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf

from .. import config, eda_stats
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, make_grouped_bar, make_heatmap, panel_label
from ..reporting import ReportWriter
from .common import StepResult, _vn_returns, _writer, _year_axis


@timed_step()
def step4a_descriptive_distribution(processed: dict[str, pd.DataFrame],
                                    writer: ReportWriter | None = None) -> StepResult:
    w = _writer(writer)
    daily = processed["returns_daily"]
    vn_r = _vn_returns(processed)
    vn = processed["vnindex"].set_index(pd.DatetimeIndex(processed["vnindex"]["time"]))
    desc = eda_stats.describe_returns(daily)
    vn_desc = pd.concat([
        eda_stats.describe_returns(vn_r.to_frame("VNINDEX_daily"), periods_per_year=252),
        # min_count: kỳ không có phiên nào (nghỉ Tết) là NaN, không phải lợi suất 0
        eda_stats.describe_returns(vn_r.resample("W-FRI").sum(min_count=1).to_frame("VNINDEX_weekly"),
                                   periods_per_year=52),
        eda_stats.describe_returns(vn_r.resample("ME").sum(min_count=1).to_frame("VNINDEX_monthly"),
                                   min_obs=100, periods_per_year=12),
    ], ignore_index=True)
    station = pd.DataFrame([
        eda_stats.stationarity_tests(np.log(vn["close"]), "log VN-Index"),
        eda_stats.stationarity_tests(vn_r, "Lợi suất VN-Index"),
        eda_stats.stationarity_tests(np.log(vn["volume"].replace(0, np.nan)), "log khối lượng VN-Index"),
    ])
    fits = eda_stats.fit_distributions(vn_r)
    tdf = eda_stats.student_t_df_by_symbol(daily)
    desc = desc.merge(tdf, on="symbol", how="left")
    w.save_table(desc, "04a_descriptive_stocks", "Thống kê mô tả lợi suất log ngày theo mã")
    w.save_table(vn_desc, "04a_descriptive_vnindex", "Thống kê mô tả lợi suất VN-Index theo tần suất")
    w.save_table(station, "04a_stationarity_tests", "Kiểm định tính dừng ADF/KPSS")
    w.save_table(fits.drop(columns="params").assign(params=fits["params"].astype(str)),
                 "04a_distribution_fit_vnindex", "So sánh phân phối khớp cho lợi suất VN-Index")

    # Hình: phân phối lợi suất VN-Index
    fig, axes = create_subplots(1, 3, figsize=(15, 4.3))
    x = vn_r.to_numpy()
    grid = np.linspace(x.min(), x.max(), 600)
    params = {r["distribution"]: r["params"] for _, r in fits.iterrows()}
    dens = {"Chuẩn": stats.norm.pdf(grid, *params["normal"]),
            "Student-t": stats.t.pdf(grid, *params["student_t"]),
            "NIG": stats.norminvgauss.pdf(grid, *params["nig"])}
    dcolors = [PALETTE["red_strong"], PALETTE["blue_main"], PALETTE["teal"]]
    for k, ax in enumerate(axes[:2]):
        ax.hist(x, bins=120, density=True, color=PALETTE["neutral"], label="Thực nghiệm")
        for (lab, d), c in zip(dens.items(), dcolors):
            ax.plot(grid, d, color=c, label=lab)
        ax.set_xlabel("Lợi suất log ngày")
        if k == 1:
            ax.set_yscale("log")
            ax.set_ylim(bottom=1e-2)
            ax.set_title("Mật độ (thang log) — phần đuôi")
        else:
            ax.set_title("Mật độ lợi suất VN-Index")
            ax.set_ylabel("Mật độ")
            ax.legend()
        panel_label(ax, "ab"[k])
    ax = axes[2]
    probs = (np.arange(1, x.size + 1) - 0.5) / x.size
    xs = np.sort((x - x.mean()) / x.std())
    ax.scatter(stats.norm.ppf(probs), xs, s=6, color=PALETTE["red_strong"], label="so với Chuẩn")
    nu = params["student_t"][0]
    tq = stats.t.ppf(probs, nu) * np.sqrt((nu - 2) / nu) if nu > 2 else stats.t.ppf(probs, nu)
    ax.scatter(tq, xs, s=6, color=PALETTE["blue_main"], label=rf"so với t ($\nu$={nu:.1f})")
    lim = np.abs(xs).max()
    ax.plot([-lim, lim], [-lim, lim], color=PALETTE["ink"], lw=1)
    ax.set_xlabel("Phân vị lý thuyết (chuẩn hoá)")
    ax.set_ylabel("Phân vị thực nghiệm (chuẩn hoá)")
    ax.set_title("Q–Q plot")
    ax.legend()
    panel_label(ax, "c")
    w.save_figure(fig, "04a_vnindex_distribution", "Phân phối lợi suất ngày VN-Index: chuẩn vs Student-t vs NIG")

    # Hình: mô men chéo các mã
    fig, axes = create_subplots(2, 2, figsize=(12, 8.5))
    ax = axes[0]
    ax.scatter(desc["ann_vol"] * 100, desc["ann_return"] * 100, s=18, color=PALETTE["blue_secondary"])
    for _, r in desc.nlargest(6, "ann_vol").iterrows():
        ax.annotate(r["symbol"], (r["ann_vol"] * 100, r["ann_return"] * 100), fontsize=8)
    ax.axhline(0, color=PALETTE["neutral_dark"], lw=0.8)
    ax.set_xlabel("Độ biến động năm hoá (%)")
    ax.set_ylabel("Lợi suất log năm hoá (%)")
    ax.set_title("Rủi ro – lợi suất theo mã")
    panel_label(ax, "a")
    ax = axes[1]
    ax.hist(desc["excess_kurtosis"].clip(upper=30), bins=30, color=PALETTE["blue_main"])
    ax.axvline(0, color=PALETTE["red_strong"], ls="--", label="Chuẩn (= 0)")
    ax.set_xlabel("Độ nhọn vượt chuẩn (cắt ở 30)")
    ax.set_ylabel("Số mã")
    ax.set_title("Độ nhọn: đuôi dày hơn chuẩn")
    ax.legend()
    panel_label(ax, "b")
    ax = axes[2]
    ax.hist(desc["skew"], bins=30, color=PALETTE["teal"])
    ax.axvline(0, color=PALETTE["red_strong"], ls="--")
    ax.set_xlabel("Độ lệch")
    ax.set_ylabel("Số mã")
    ax.set_title("Độ lệch lợi suất")
    panel_label(ax, "c")
    ax = axes[3]
    order = desc.sort_values("share_limit_down", ascending=False)
    ax.bar(np.arange(len(order)), order["share_limit_down"] * 100, color=PALETTE["red_strong"],
           label="Chạm sàn")
    ax.bar(np.arange(len(order)), -order["share_limit_up"] * 100, color=PALETTE["green_3"],
           label="Chạm trần (âm để so sánh)")
    ax.set_xticks([])
    ax.set_xlabel("Mã (sắp theo tỷ lệ chạm sàn)")
    ax.set_ylabel("% phiên")
    ax.set_title(r"Tỷ lệ phiên chạm biên độ $\pm 7\%$")
    ax.legend(fontsize=8)
    panel_label(ax, "d")
    w.save_figure(fig, "04a_cross_section_moments", "Mô men, độ nhọn, độ lệch và tỷ lệ chạm biên độ theo mã")
    return {"descriptive": desc, "vnindex_descriptive": vn_desc, "stationarity": station,
            "distribution_fit": fits}


# ===========================================================================
# (4b) Mùa vụ & xu hướng
# ===========================================================================

@timed_step()
def step4b_seasonality_trend(processed: dict[str, pd.DataFrame],
                             writer: ReportWriter | None = None) -> StepResult:
    w = _writer(writer)
    vn = processed["vnindex"].set_index(pd.DatetimeIndex(processed["vnindex"]["time"]))
    vn_r = vn["logret"].dropna()
    daily = processed["returns_daily"]
    ew = daily.mean(axis=1, skipna=True).dropna()  # danh mục đồng tỷ trọng

    wd_vn, wd_vn_test = eda_stats.calendar_effect(vn_r, "weekday")
    wd_ew, wd_ew_test = eda_stats.calendar_effect(ew, "weekday")
    mo_vn, mo_vn_test = eda_stats.calendar_effect(vn_r.resample("ME").sum(min_count=1), "month")
    weekday = pd.concat([wd_vn.assign(series="VN-Index"), wd_ew.assign(series="Đồng tỷ trọng")])
    weekday["weekday"] = weekday["weekday"].map(eda_stats.WEEKDAY_VI)
    tests = pd.DataFrame([{"test": "Thứ trong tuần — VN-Index", **wd_vn_test},
                          {"test": "Thứ trong tuần — Đồng tỷ trọng", **wd_ew_test},
                          {"test": "Tháng trong năm — VN-Index (lợi suất tháng)", **mo_vn_test}])
    tet = eda_stats.event_window_returns(vn_r, config.TET_DATES, before=10, after=10)
    tet_avg = tet.groupby("rel_day")["ret"].agg(["mean", "std", "count"]).reset_index()
    tet_avg["se"] = tet_avg["std"] / np.sqrt(tet_avg["count"])
    # Lũy kế theo TỪNG sự kiện rồi mới lấy trung bình và sai số chuẩn giữa các sự kiện
    tet_cum = tet.sort_values(["event", "rel_day"]).assign(
        cum=lambda d: d.groupby("event")["ret"].cumsum())
    cum_stats = tet_cum.groupby("rel_day")["cum"].agg(["mean", "std", "count"])
    tet_avg["cum_mean"] = cum_stats["mean"].to_numpy()
    tet_avg["cum_se"] = (cum_stats["std"] / np.sqrt(cum_stats["count"])).to_numpy()

    monthly_close = np.log(vn["close"].resample("ME").last())
    monthly_vol = np.log(vn["volume"].replace(0, np.nan).resample("ME").sum(min_count=1)).dropna()
    stl_price, s_price = eda_stats.stl_decomposition(monthly_close, period=12)
    stl_volume, s_volume = eda_stats.stl_decomposition(monthly_vol, period=12)
    strength = pd.DataFrame([{"series": "log VN-Index (tháng)", **s_price},
                             {"series": "log khối lượng (tháng)", **s_volume}])
    annual = pd.DataFrame({"ret": vn_r.resample("YE").sum(),
                           "vol": vn_r.resample("YE").std() * np.sqrt(252)})
    n_sessions = vn_r.resample("YE").count()
    annual = annual[n_sessions >= 240]  # bỏ năm đầu/cuối không đủ phiên
    mk = pd.DataFrame([
        {"series": "log VN-Index (tháng)", **eda_stats.mann_kendall(monthly_close)},
        {"series": "log khối lượng (tháng)", **eda_stats.mann_kendall(monthly_vol)},
        {"series": "Độ biến động năm", **eda_stats.mann_kendall(annual["vol"])},
        {"series": "Lợi suất năm", **eda_stats.mann_kendall(annual["ret"])},
    ])
    dep = eda_stats.dependence_tests(pd.concat([vn_r.rename("VNINDEX"), daily], axis=1, sort=True))

    w.save_table(weekday, "04b_weekday_effect", "Hiệu ứng ngày trong tuần")
    w.save_table(mo_vn, "04b_month_effect", "Hiệu ứng tháng (lợi suất tháng VN-Index)")
    w.save_table(tests, "04b_calendar_tests", "Kiểm định Kruskal–Wallis/ANOVA cho hiệu ứng lịch")
    w.save_table(tet_avg, "04b_tet_effect", "Lợi suất trung bình quanh Tết Nguyên đán (phiên 0 = phiên đầu sau Tết)")
    w.save_table(strength, "04b_stl_strength", "Độ mạnh xu hướng và mùa vụ (STL)")
    w.save_table(mk, "04b_mann_kendall", "Kiểm định xu hướng Mann–Kendall và độ dốc Sen")
    w.save_table(dep, "04b_dependence_tests", r"Ljung–Box cho r và $r^2$ (tự tương quan, cụm biến động)")

    # Hình: xu hướng VN-Index
    fig, axes = create_subplots(3, 1, figsize=(12, 9.5), sharex=True)
    ax = axes[0]
    ax.plot(vn.index, vn["close"], color=PALETTE["ink"], lw=1.0, label="VN-Index")
    ax.plot(vn.index, vn["close"].rolling(50).mean(), color=PALETTE["blue_secondary"], label="MA50")
    ax.plot(vn.index, vn["close"].rolling(200).mean(), color=PALETTE["red_strong"], label="MA200")
    ax.set_yscale("log")
    ax.set_ylabel("Điểm (thang log)")
    ax.set_title("Xu hướng VN-Index")
    ax.legend(ncol=3)
    panel_label(ax, "a")
    ax = axes[1]
    dd = eda_stats.drawdown(vn["close"])
    ax.fill_between(dd.index, dd * 100, 0, color=PALETTE["red_2"])
    ax.set_ylabel("Sụt giảm từ đỉnh (%)")
    panel_label(ax, "b")
    ax = axes[2]
    rv21 = eda_stats.rolling_volatility(vn_r, 21)
    ax.plot(rv21.index, rv21 * 100, color=PALETTE["teal"], lw=1.0, label="21 phiên")
    ax.plot(rv21.index, eda_stats.rolling_volatility(vn_r, 252) * 100, color=PALETTE["violet"],
            label="252 phiên")
    ax.set_ylabel("Biến động năm hoá (%)")
    ax.legend(ncol=2)
    _year_axis(ax)
    panel_label(ax, "c")
    w.save_figure(fig, "04b_vnindex_trend", "Xu hướng, sụt giảm và biến động trượt của VN-Index")

    # Hình: hiệu ứng lịch + Tết
    fig, axes = create_subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    groups = list(weekday.groupby("series", sort=False))
    make_grouped_bar(ax, list(eda_stats.WEEKDAY_VI.values()), [g["mean"].to_numpy() * 1e4 for _, g in groups],
                     [name for name, _ in groups], ylabel="Lợi suất TB (điểm cơ bản)",
                     colors=[PALETTE["blue_main"], PALETTE["green_3"]], width=0.76,
                     errors=[1.96 * g["se"].to_numpy() * 1e4 for _, g in groups])
    ax.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_title(f"Ngày trong tuần (KW p = {wd_vn_test['kruskal_pvalue']:.3f})")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    ax.bar(mo_vn["month"], mo_vn["mean"] * 100, yerr=1.96 * mo_vn["se"] * 100, color=PALETTE["blue_secondary"],
           edgecolor=PALETTE["ink"], lw=0.5, capsize=3)
    ax.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Tháng")
    ax.set_ylabel("Lợi suất tháng TB (%)")
    ax.set_title(f"Tháng trong năm (KW p = {mo_vn_test['kruskal_pvalue']:.3f})")
    panel_label(ax, "b")
    ax = axes[2]
    ax.plot(tet_avg["rel_day"], tet_avg["cum_mean"] * 100, marker="o", ms=3, color=PALETTE["red_strong"])
    ax.fill_between(tet_avg["rel_day"], (tet_avg["cum_mean"] - 1.96 * tet_avg["cum_se"]) * 100,
                    (tet_avg["cum_mean"] + 1.96 * tet_avg["cum_se"]) * 100, color=PALETTE["red_1"],
                    label="CI 95% (giữa các năm)")
    ax.axvline(-0.5, color=PALETTE["ink"], ls="--", lw=1)
    ax.axhline(0, color=PALETTE["neutral_dark"], lw=0.8)
    ax.set_xticks(range(-10, 11, 2))
    ax.set_xlabel("Phiên so với Tết (0 = phiên đầu năm mới)")
    ax.set_ylabel("Lợi suất lũy kế TB (%)")
    ax.set_title(f"Hiệu ứng Tết ({len(config.TET_DATES)} năm)")
    panel_label(ax, "c")
    w.save_figure(fig, "04b_calendar_effects", "Hiệu ứng ngày trong tuần, tháng và Tết Nguyên đán")

    # Hình: STL
    fig, axes = create_subplots(4, 2, figsize=(13, 9), sharex="col")
    for col, (comp, title) in enumerate(((stl_price, "log VN-Index (tháng)"),
                                         (stl_volume, "log khối lượng (tháng)"))):
        for row, (key, lab) in enumerate((("observed", "Quan sát"), ("trend", "Xu hướng"),
                                          ("seasonal", "Mùa vụ"), ("resid", "Phần dư"))):
            ax = axes[row * 2 + col]
            if key == "resid":
                ax.bar(comp.index, comp[key], width=20, color=PALETTE["neutral_dark"])
            else:
                ax.plot(comp.index, comp[key], color=[PALETTE["ink"], PALETTE["blue_main"],
                                                      PALETTE["teal"]][row])
            ax.set_ylabel(lab)
            if row == 0:
                ax.set_title(title)
            if row == 3:
                _year_axis(ax)
    w.save_figure(fig, "04b_stl_decomposition", "Phân rã STL xu hướng – mùa vụ – phần dư (theo tháng)")

    # Hình: cụm biến động
    fig, axes = create_subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    lags = np.arange(1, 41)
    band = 1.96 / np.sqrt(vn_r.size)
    for series, lab, c in ((vn_r, "r", PALETTE["blue_main"]), (vn_r.abs(), "|r|", PALETTE["red_strong"]),
                           (vn_r ** 2, r"$r^2$", PALETTE["teal"])):
        ax.plot(lags, acf(series, nlags=40, fft=True)[1:], marker="o", ms=3, label=lab, color=c)
    ax.axhspan(-band, band, color=PALETTE["neutral"], alpha=0.6, label=r"$\pm 1.96/\sqrt{T}$")
    ax.set_xlabel("Độ trễ (phiên)")
    ax.set_ylabel("ACF")
    ax.set_title(r"Tự tương quan VN-Index: r vs |r|, $r^2$")
    ax.legend()
    panel_label(ax, "a")
    ax = axes[1]
    d = dep[dep["symbol"] != "VNINDEX"]
    ax.scatter(d["acf1_r"], d["acf1_abs_r"], s=16, color=PALETTE["blue_secondary"])
    ax.axvline(0, color=PALETTE["neutral_dark"], lw=0.8)
    ax.set_xlabel("ACF(1) của r")
    ax.set_ylabel("ACF(1) của |r|")
    share = (d["lb_r2_pvalue"] < 0.05).mean() * 100
    ax.set_title(rf"Theo mã: {share:.0f}% mã có cụm biến động (LB $r^2$, p<0.05)")
    panel_label(ax, "b")
    w.save_figure(fig, "04b_volatility_clustering", "Tự tương quan và cụm biến động")
    return {"weekday": weekday, "month": mo_vn, "calendar_tests": tests, "tet": tet_avg,
            "stl_strength": strength, "mann_kendall": mk, "dependence": dep}


# ===========================================================================
# (4c) Đa biến
# ===========================================================================

@timed_step()
def step4c_multivariate(processed: dict[str, pd.DataFrame], writer: ReportWriter | None = None) -> StepResult:
    w = _writer(writer)
    daily = processed["returns_daily"]
    vn_r = _vn_returns(processed)
    eligible = daily.columns[daily.notna().sum() >= config.MIN_OBS_TAIL]
    daily = daily[eligible]
    corr = eda_stats.correlation_matrix(daily)
    order = eda_stats.cluster_order(corr)
    corr_ord = corr.loc[order, order]
    pca = eda_stats.pca_returns(daily)
    eig = pd.DataFrame({"component": np.arange(1, len(pca["eigenvalues"]) + 1),
                        "eigenvalue": pca["eigenvalues"], "explained": pca["explained"],
                        "cum_explained": np.cumsum(pca["explained"]),
                        "above_marchenko_pastur": pca["eigenvalues"] > pca["mp_upper"]})
    beta = eda_stats.market_beta(daily, vn_r)
    taildep = eda_stats.tail_codependence(daily, vn_r, q=0.05)
    volvol = eda_stats.volume_volatility_link(processed["panel"])
    rolling = eda_stats.rolling_mean_correlation(daily, window=126, step=21)
    w.save_table(corr_ord.reset_index().rename(columns={"index": "symbol", "symbol": "symbol"}),
                 "04c_correlation_matrix", "Ma trận tương quan lợi suất (sắp theo phân cụm)")
    w.save_table(eig.head(20), "04c_pca_eigen", rf"PCA: trị riêng và cận Marchenko–Pastur $\lambda$+ = {pca['mp_upper']:.3f}")
    w.save_table(beta.merge(taildep, on="symbol", how="left"), "04c_beta_tail_dependence",
                 "Beta thị trường và phụ thuộc đuôi với VN-Index (q = 5%)")
    w.save_table(volvol, "04c_volume_volatility", "Tương quan Spearman |r| – log khối lượng theo mã")

    fig, axes = create_subplots(1, 1, figsize=(12, 10.5))
    make_heatmap(axes[0], corr_ord.to_numpy(), labels=order, cbar_label="Hệ số tương quan Pearson")
    iu = np.triu_indices_from(corr.to_numpy(), 1)
    axes[0].set_title(f"Ma trận tương quan lợi suất ngày ({len(order)} mã, sắp theo phân cụm; "
                      rf"$\rho$ TB = {np.nanmean(corr.to_numpy()[iu]):.2f})")
    w.save_figure(fig, "04c_correlation_heatmap", "Ma trận tương quan sắp theo phân cụm phân cấp")

    fig, axes = create_subplots(2, 2, figsize=(12, 8.5))
    ax = axes[0]
    m = 20
    ax.bar(eig["component"][:m], eig["eigenvalue"][:m], color=np.where(
        eig["above_marchenko_pastur"][:m], PALETTE["blue_main"], PALETTE["neutral"]), edgecolor=PALETTE["ink"], lw=0.5)
    ax.axhline(pca["mp_upper"], color=PALETTE["red_strong"], ls="--", label=rf"$\lambda$+ MP = {pca['mp_upper']:.2f}")
    ax.set_yscale("log")
    ax.set_xlabel("Thành phần chính")
    ax.set_ylabel("Trị riêng (thang log)")
    ax.set_title(f"PCA: {pca['n_signal']} thành phần vượt nhiễu; PC1 giải thích {pca['explained'][0]*100:.1f}%")
    ax.legend()
    panel_label(ax, "a")
    ax = axes[1]
    ax.plot(rolling.index, rolling, color=PALETTE["blue_main"], label=r"$\rho$ trung bình (126 phiên)")
    ax2 = ax.twinx()
    rv126 = eda_stats.rolling_volatility(vn_r, 126)
    ax2.plot(rv126.index, rv126 * 100, color=PALETTE["red_strong"], lw=1, label="Biến động VN-Index")
    ax2.spines["right"].set_visible(True)
    ax2.set_ylabel("Biến động năm hoá (%)", color=PALETTE["red_strong"])
    ax.set_ylabel("Tương quan TB", color=PALETTE["blue_main"])
    ax.set_title("Đồng pha thị trường theo thời gian")
    _year_axis(ax)
    panel_label(ax, "b")
    ax = axes[2]
    bt = beta.merge(taildep, on="symbol")
    ax.scatter(bt["beta"], bt["lower_tail_dep"], s=18, color=PALETTE["red_strong"], label="Đuôi dưới")
    ax.scatter(bt["beta"], bt["upper_tail_dep"], s=18, color=PALETTE["green_3"], label="Đuôi trên")
    ax.axhline(0.05, color=PALETTE["neutral_dark"], ls=":", label="Độc lập (q = 5%)")
    ax.set_xlabel("Beta với VN-Index")
    ax.set_ylabel("P(cực trị mã | cực trị thị trường)")
    ax.set_title("Beta và phụ thuộc đuôi")
    ax.legend(fontsize=8)
    panel_label(ax, "c")
    ax = axes[3]
    pc1 = pca["pc1_loading"].sort_values()
    ax.barh(np.arange(len(pc1)), pc1, color=PALETTE["blue_secondary"])
    ax.set_yticks(np.arange(len(pc1))[::4], pc1.index[::4], fontsize=6)
    ax.set_xlabel("Hệ số tải PC1")
    ax.set_title(r"PC1 $\approx$ nhân tố thị trường (mọi hệ số cùng dấu)")
    panel_label(ax, "d")
    w.save_figure(fig, "04c_pca_beta_taildep", "PCA so với Marchenko–Pastur, tương quan trượt, beta và phụ thuộc đuôi")
    return {"correlation": corr_ord, "pca": eig, "beta": beta, "tail_dependence": taildep,
            "volume_volatility": volvol, "rolling_corr": rolling.to_frame()}
