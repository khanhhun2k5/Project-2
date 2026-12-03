"""Bước (4d)–(4e) của EDA: bộ phát hiện biến thiên chính quy (có đệm) và phụ thuộc cực trị đa biến."""
from __future__ import annotations

from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .. import config, eda_stats
from ..core.cache import cached_frame, data_fingerprint
from ..core.logging import timed_step
from ..plotting import PALETTE, VERDICT_COLORS, categorical_colors, create_subplots, make_heatmap, panel_label
from ..reporting import ReportWriter
from ..tail import gpd_table
from ..tail import regular_variation as rv
from .common import SERIES, SERIES_VI, TAIL_VI, StepResult, _vn_returns, _writer, _year_axis


# ===========================================================================
# (4d) Phần đuôi: bộ phát hiện biến thiên chính quy
# ===========================================================================

def run_tail_detection(processed: dict[str, pd.DataFrame],
                       config_det: rv.DetectorConfig | None = None,
                       n_jobs: int | None = None) -> pd.DataFrame:
    """Chạy bộ phát hiện trên biến gốc: lợi suất ngày và lợi suất tuần (không lọc phần dư).

    Kết quả được đệm theo (dữ liệu, ``DetectorConfig``, ``rv.ALGO_VERSION``); ``--no-cache`` để tính lại."""
    det_cfg = config_det or rv.DetectorConfig(seed=config.RANDOM_SEED)
    det = rv.RegularVariationDetector(det_cfg)
    daily = processed["returns_daily"]
    vn_r = _vn_returns(processed).rename("VNINDEX")

    def compute() -> pd.DataFrame:
        daily_all = pd.concat([vn_r, daily], axis=1, sort=True)
        weekly = pd.concat([vn_r.resample("W-FRI").sum(min_count=3), processed["returns_weekly"]],
                           axis=1, sort=True)
        weekly.columns = daily_all.columns
        parts = [
            rv.diagnose_panel(daily_all, det, min_obs=config.MIN_OBS_TAIL, label="daily", n_jobs=n_jobs),
            rv.diagnose_panel(weekly, det, min_obs=250, label="weekly", n_jobs=n_jobs),
        ]
        return pd.concat(parts, ignore_index=True)

    spec = {"data": data_fingerprint({"daily": daily, "weekly": processed["returns_weekly"], "vn": vn_r}),
            "detector": asdict(det_cfg), "min_obs": [config.MIN_OBS_TAIL, 250]}
    return cached_frame("tail_detection", spec, compute, rv.ALGO_VERSION)


def _pick_examples(res: pd.DataFrame) -> list[tuple[str, str]]:
    """Ví dụ (mã, chuỗi): VN-Index ngày, mã ngày bị chặn có nhiều dữ liệu nhất, mã tuần tương thích RV."""
    left = res[(res["tail"] == "left") & (res["symbol"] != "VNINDEX")]
    picks: list[tuple[str, str]] = [("VNINDEX", "daily")]
    for series, verdicts in (("daily", ("NOT_RV_BOUNDED", "NOT_RV_LIGHT")),
                             ("weekly", ("RV", "INCONCLUSIVE"))):
        for verdict in verdicts:
            cand = left[(left["series"] == series) & (left["verdict"] == verdict)]
            cand = cand[~cand["symbol"].isin([p[0] for p in picks])].sort_values("n", ascending=False)
            if not cand.empty:
                picks.append((cand.iloc[0]["symbol"], series))
                break
    return picks


def _robust_ylim(ax: plt.Axes, values: np.ndarray, lo_floor: float | None = None) -> None:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size:
        lo, hi = np.percentile(v, [2, 98])
        pad = 0.15 * (hi - lo + 1e-9)
        ax.set_ylim(lo - pad if lo_floor is None else max(lo_floor, lo - pad), hi + pad)


def _plot_tail_examples(w: ReportWriter, res: pd.DataFrame, processed: dict[str, pd.DataFrame]) -> None:
    examples = _pick_examples(res)
    vn = _vn_returns(processed).rename("VNINDEX")
    frames = {"daily": pd.concat([vn, processed["returns_daily"]], axis=1, sort=True),
              "weekly": pd.concat([vn.resample("W-FRI").sum(min_count=3), processed["returns_weekly"]],
                                  axis=1, sort=True)}
    fig, axes = create_subplots(len(examples), 3, figsize=(15, 3.9 * len(examples)))
    letters = "abcdefghijkl"
    for i, (sym, series) in enumerate(examples):
        r = frames[series][sym].dropna()
        xs = np.sort(rv.tail_sample(r, "left"))[::-1]
        row = res[(res["symbol"] == sym) & (res["series"] == series) & (res["tail"] == "left")].iloc[0]
        k_opt = int(row["k"])
        # (1) Hill + moment theo k (bỏ k < 20: rất nhiễu, nhiều giá trị trùng tại biên độ)
        kmax = int(0.3 * xs.size)
        ks = np.arange(1, kmax + 1)
        alpha_path = 1 / rv.hill_path(xs, kmax)
        sel = ks >= 20
        ax = axes[3 * i]
        ax.plot(ks[sel], alpha_path[sel], color=PALETTE["blue_main"])
        _robust_ylim(ax, alpha_path[sel], lo_floor=0)
        k_mom = ks[sel][::3]
        mom = np.array([rv.moment_estimator(xs, int(k)) for k in k_mom])
        ax2 = ax.twinx()
        ax2.plot(k_mom, mom, color=PALETTE["red_strong"], lw=1.2)
        ax2.axhline(0, color=PALETTE["red_strong"], ls=":", lw=1)
        _robust_ylim(ax2, np.append(mom, 0))
        ax2.spines["right"].set_visible(True)
        ax2.set_ylabel(r"$\hat\gamma_M$ (moment)", color=PALETTE["red_strong"])
        if k_opt > 0:
            ax.axvline(k_opt, color=PALETTE["neutral_dark"], ls="--", lw=1)
        ax.set_xlabel("k (số thống kê thứ tự)")
        ax.set_ylabel(r"$\hat\alpha$ Hill", color=PALETTE["blue_main"])
        ax.set_title(f"{sym} — {SERIES_VI[series]}\n{row['verdict_vi']}", fontsize=10)
        panel_label(ax, letters[3 * i])
        # (2) hàm sống sót log–log
        ax = axes[3 * i + 1]
        surv = np.arange(1, xs.size + 1) / xs.size
        ax.loglog(xs, surv, ".", ms=2.5, color=PALETTE["ink"], label="Thực nghiệm")
        if k_opt > 0:
            u, a = row["threshold"], row["alpha_hill"]
            xx = np.geomspace(u, xs[0] * 1.5, 50)
            ax.loglog(xx, (k_opt / xs.size) * (xx / u) ** (-a), color=PALETTE["blue_main"],
                      label=rf"Pareto $\hat\alpha$ = {a:.2f}")
            ax.axvline(u, color=PALETTE["neutral_dark"], ls="--", lw=1, label="Ngưỡng u")
        if sym != "VNINDEX" and series == "daily":
            ax.axvline(-np.log(1 - config.PRICE_LIMIT_HOSE), color=PALETTE["red_strong"], ls=":",
                       label="Biên độ 7%")
        ax.set_ylim(bottom=0.5 / xs.size)
        ax.set_xlabel("Mức lỗ x (log-return)")
        ax.set_ylabel(r"$P(X > x)$")
        ax.set_title("Hàm sống sót thực nghiệm (log–log)", fontsize=10)
        ax.legend(fontsize=8, loc="lower left")
        panel_label(ax, letters[3 * i + 1])
        # (3) ℓ̂(x) và số mũ tỷ lệ α_2(u)
        ax = axes[3 * i + 2]
        if k_opt > 0:
            a = row["alpha_hill"]
            ntop = min(xs.size - 1, 3 * k_opt)
            ell = xs[:ntop] ** a * surv[:ntop]
            ax.semilogx(xs[:ntop], ell / ell[k_opt - 1], color=PALETTE["teal"])
            ax.axvline(row["threshold"], color=PALETTE["neutral_dark"], ls="--", lw=1)
            sc = rv.scaling_exponent_path(xs)
            ax3 = ax.twinx()
            ax3.semilogx(sc["u"], sc["alpha_t"], color=PALETTE["violet"], lw=1.2)
            ax3.axhline(a, color=PALETTE["violet"], ls=":", lw=1)
            ax3.spines["right"].set_visible(True)
            ax3.set_ylabel(r"Số mũ tỷ lệ $\alpha_2(u)$", color=PALETTE["violet"])
        ax.axhline(1, color=PALETTE["neutral_dark"], lw=0.8)
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("x")
        ax.set_ylabel(r"$\hat\ell(x)/\hat\ell(u)$", color=PALETTE["teal"])
        ax.set_title(r"Kiểm tra $\ell \in RV_0$ (phẳng $\to$ biến thiên chậm)", fontsize=10)
        panel_label(ax, letters[3 * i + 2])
    w.save_figure(fig, "04d_tail_examples",
                  r"Đường Hill/moment, hàm sống sót log–log và $\ell(x)$ ước lượng cho các chuỗi ví dụ (đuôi trái)")


@timed_step()
def step4d_tail(processed: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                config_det: rv.DetectorConfig | None = None,
                results: pd.DataFrame | None = None) -> StepResult:
    """Chạy bộ phát hiện (hoặc dùng ``results`` có sẵn) rồi lưu bảng và hình."""
    w = _writer(writer)
    res = run_tail_detection(processed, config_det) if results is None else results.copy()
    cols = ["symbol", "series", "tail", "verdict", "verdict_vi", "n", "k", "threshold", "alpha_hill",
            "alpha_se", "gamma_moment", "gamma_ci_low", "gamma_ci_high", "truncation_pvalue",
            "vuong_exp_z", "vuong_exp_p", "vuong_lognorm_z", "vuong_lognorm_p", "ks_distance",
            "gof_pvalue", "hill_cv", "ell_slope", "max_value", "reasons"]
    res = res[cols]
    summary = (res.groupby(["series", "tail", "verdict"]).size().unstack(fill_value=0)
               .reindex(columns=list(VERDICT_COLORS), fill_value=0).reset_index())
    wide_verdict = res.pivot_table(index="symbol", columns=["series", "tail"], values="verdict",
                                   aggfunc="first")
    wide_verdict.columns = [f"{s}_{t}" for s, t in wide_verdict.columns]
    wide_verdict = wide_verdict.reset_index()
    not_rv = res[res["verdict"].str.startswith("NOT_RV")]
    w.save_table(res, "04d_tail_detector_full", "Kết quả bộ phát hiện đuôi cho mọi mã, chuỗi và đuôi")
    w.save_table(summary, "04d_tail_verdict_summary", "Số mã theo kết luận của bộ phát hiện")
    w.save_table(wide_verdict, "04d_tail_verdict_by_symbol", "Kết luận theo mã (cột = chuỗi_đuôi)")
    w.save_table(not_rv[["symbol", "series", "tail", "verdict_vi", "alpha_hill", "gamma_moment",
                         "gamma_ci_high", "truncation_pvalue", "reasons"]],
                 "04d_non_rv_tails", "Danh sách đuôi KHÔNG biến thiên chính quy và lý do")

    # Hình 1: tổng hợp kết luận
    fig, axes = create_subplots(1, 1, figsize=(11, 4.6))
    ax = axes[0]
    labels = [f"{SERIES_VI[s]}\n{TAIL_VI[t].split(' (')[0]}" for s, t in zip(summary["series"], summary["tail"])]
    left = np.zeros(len(summary))
    for verdict, color in VERDICT_COLORS.items():
        vals = summary[verdict].to_numpy()
        ax.barh(np.arange(len(summary)), vals, left=left, color=color, edgecolor=PALETTE["ink"], lw=0.4,
                label=rv.VERDICT_LABEL_VI[rv.Verdict(verdict)])
        for i, v in enumerate(vals):
            if v >= 4:
                ax.text(left[i] + v / 2, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if verdict in ("RV", "NOT_RV_BOUNDED", "NOT_RV_POOR_FIT") else PALETTE["ink"])
        left += vals
    ax.set_yticks(np.arange(len(summary)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Số chuỗi (mã + VN-Index)")
    ax.set_title("Kết luận bộ phát hiện biến thiên chính quy theo chuỗi và đuôi")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    w.save_figure(fig, "04d_verdict_summary", "Tổng hợp kết luận bộ phát hiện đuôi")

    # Hình 2: ví dụ Hill/moment, log–log, ℓ̂(x)
    _plot_tail_examples(w, res, processed)

    # Hình 3: γ̂ moment với CI cho từng mã — lợi suất ngày và tuần
    fig, axes = create_subplots(1, len(SERIES), figsize=(5 * len(SERIES) + 1, 9), sharey=False)
    for j, series in enumerate(SERIES):
        ax = axes[j]
        d = res[(res["series"] == series) & (res["tail"] == "left") & (res["k"] > 0)]
        d = d.sort_values("gamma_moment").reset_index(drop=True)
        colors = d["verdict"].map(VERDICT_COLORS)
        ax.hlines(np.arange(len(d)), d["gamma_ci_low"], d["gamma_ci_high"], colors=colors, lw=1.4)
        ax.scatter(d["gamma_moment"], np.arange(len(d)), c=colors, s=10, zorder=3)
        ax.axvline(0, color=PALETTE["ink"], lw=1)
        ax.set_yticks(np.arange(len(d))[::3], d["symbol"][::3], fontsize=6)
        ax.set_xlabel(r"$\hat\gamma_M$ (CI 95%)")
        ax.set_title(f"{SERIES_VI[series]} — đuôi trái", fontsize=10)
        panel_label(ax, "abc"[j])
    handles = [Patch(color=c, label=rv.VERDICT_LABEL_VI[rv.Verdict(v)]) for v, c in VERDICT_COLORS.items()
               if v != "INSUFFICIENT_DATA"]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03), fontsize=9)
    w.save_figure(fig, "04d_gamma_forest", r"Chỉ số cực trị $\hat{\gamma}$ (moment) và CI 95% theo mã: $\gamma$<0 $\to$ bị chặn, $\gamma$>0 $\to$ Fréchet/RV")

    # Hình 4: α̂ trái vs phải
    fig, axes = create_subplots(1, len(SERIES), figsize=(5.5 * len(SERIES), 4.6))
    for j, series in enumerate(SERIES):
        ax = axes[j]
        d = res[res["series"] == series].pivot(index="symbol", columns="tail",
                                               values=["alpha_hill", "verdict"])
        both_rv = (d[("verdict", "left")] == "RV") & (d[("verdict", "right")] == "RV")
        ax.scatter(d[("alpha_hill", "left")], d[("alpha_hill", "right")], s=18,
                   c=np.where(both_rv, PALETTE["blue_main"], PALETTE["red_2"]))
        lim = np.nanpercentile(d[["alpha_hill"]].to_numpy(dtype=float), 98)
        ax.plot([0, lim], [0, lim], color=PALETTE["neutral_dark"], ls="--", lw=1)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel(r"$\hat\alpha$ đuôi trái")
        ax.set_ylabel(r"$\hat\alpha$ đuôi phải")
        ax.set_title(SERIES_VI[series], fontsize=10)
        panel_label(ax, "abc"[j])
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=PALETTE["blue_main"], label="Cả hai đuôi RV"),
                        Line2D([], [], marker="o", ls="", color=PALETTE["red_2"], label="Ít nhất một đuôi không RV")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    w.save_figure(fig, "04d_alpha_left_right", r"Chỉ số đuôi Hill $\hat{\alpha}$ đuôi trái so với đuôi phải")
    return {"tail_results": res, "tail_summary": summary, "tail_by_symbol": wide_verdict}


# ===========================================================================
# (4e) Phụ thuộc cực trị đa biến — kiểm tra điều kiện cho phân tích nhân quả đuôi nặng
# ===========================================================================

@timed_step()
def step4e_extremal_dependence(processed: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                               quantile: float = 0.95) -> StepResult:
    r"""Đuôi và phụ thuộc cực trị trên BIẾN GỐC: $\hat{\xi}$ GPD hai đuôi (mọi mã), đường Hill, $\chi(u)$ với
    VN-Index, ma trận $\hat{\chi}$, đồng vượt ngưỡng, extremogram, $\hat{\alpha}$ trượt và cắt cụt theo năm.
    Nhóm mã chính = 12 mã EASE dùng (thanh khoản cao nhất, đủ dữ liệu)."""
    from ..ease.steps_data import select_universe
    from ..tail import gpd_table
    w = _writer(writer)
    daily = processed["returns_daily"]
    vn = _vn_returns(processed).rename("VNINDEX")
    eligible = daily.columns[daily.notna().sum() >= config.MIN_OBS_TAIL]
    core = select_universe(processed)["symbol"].tolist()
    start = config.EASE_START

    # (i) ξ̂ GPD hai đuôi cho mọi mã (ngày) + VN-Index
    gpd = gpd_table(pd.concat([vn, daily[eligible]], axis=1, sort=True), quantile)
    gpd_w = gpd.pivot(index="variable", columns="tail", values=["xi", "xi_se"])
    gpd_w.columns = [f"{a}_{b}" for a, b in gpd_w.columns]
    gpd_w = gpd_w.reset_index()
    gpd_w["nhom_EASE"] = gpd_w["variable"].isin(core)
    # (ii) χ(u) với VN-Index, ma trận χ̂, đồng vượt ngưỡng, extremogram
    us = np.round(np.arange(0.80, 0.996, 0.005), 3)
    chi_rows = []
    for sym in core:
        for tail in ("lower", "upper"):
            chi_rows.append(eda_stats.chi_curve(daily[sym].loc[start:], vn.loc[start:], us, tail)
                            .assign(symbol=sym, tail=tail))
    chi = pd.concat(chi_rows, ignore_index=True)
    chi_mat = eda_stats.chi_matrix(pd.concat([daily[core], vn], axis=1).loc[start:].dropna(), u=quantile)
    coex = eda_stats.coexceedance_counts(daily[eligible].loc[start:], q=1 - quantile)
    extr = pd.concat([eda_stats.extremogram(daily[s].loc[start:], 20, quantile).assign(symbol=s)
                      for s in core] + [eda_stats.extremogram(vn.loc[start:], 20, quantile).assign(symbol="VNINDEX")],
                     ignore_index=True)
    # (iii) α̂ trượt 2 năm và tỷ lệ cực trị bị cắt cụt theo năm
    roll = pd.concat({**{s: eda_stats.rolling_hill_alpha(daily[s].loc[start:]) for s in core},
                      "VNINDEX": eda_stats.rolling_hill_alpha(vn.loc[start:])}, axis=1)
    lim = np.log1p(config.NEAR_LIMIT_RETURN)
    cens_rows = []
    for year, g in daily[core].loc[start:].groupby(daily[core].loc[start:].index.year):
        a = g.abs()
        top = a.ge(a.quantile(quantile))
        cens_rows.append({"nam": int(year), "ty_le_cuc_tri_cham_bien": float((a.ge(lim) & top).sum().sum()
                                                                            / max(top.sum().sum(), 1)),
                          "ty_le_phien_cham_bien": float(a.ge(lim).mean().mean())})
    cens = pd.DataFrame(cens_rows)

    w.save_table(gpd_w, "04e_gpd_shape", rf"$\hat{{\xi}}$ GPD ($\pm$ SE) đuôi trên/dưới, phần vượt phân vị {quantile:.0%}, lợi suất ngày gốc")
    chi_sum = (chi[chi["u"].isin([0.9, 0.95, 0.99])].pivot_table(index=["symbol", "tail"], columns="u", values="chi")
               .reset_index())
    chi_sum.columns = [c if isinstance(c, str) else f"chi_u{c:g}" for c in chi_sum.columns]
    w.save_table(chi_sum, "04e_chi_vnindex", r"$\hat{\chi}(u)$ giữa từng mã nhóm EASE và VN-Index (độc lập: 1 - u)")
    w.save_table(chi_mat.reset_index(names="symbol"), "04e_chi_matrix", rf"Ma trận $\hat{{\chi}}(${quantile}) trên |r| — nhóm EASE + VN-Index")
    w.save_table(coex, "04e_coexceedance", "Phân phối số mã cùng rơi vào đuôi dưới 5% trong một phiên")
    w.save_table(extr, "04e_extremogram", "Extremogram của |r|: P(|r_{t+h}| > c | |r_t| > c)")
    w.save_table(cens, "04e_censoring_by_year", "Tỷ lệ cực trị (top 5% |r|) chạm biên độ theo năm — nhóm EASE")

    # Hình 1: ξ̂ GPD + đường Hill
    fig, axes = create_subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    g = gpd_w.dropna(subset=["xi_upper", "xi_lower"])
    other = g[~g["nhom_EASE"] & (g["variable"] != "VNINDEX")]
    ax.scatter(other["xi_lower"], other["xi_upper"], s=12, color=PALETTE["neutral_dark"], alpha=0.6, label="Mã khác")
    sel = g[g["nhom_EASE"]]
    ax.errorbar(sel["xi_lower"], sel["xi_upper"], xerr=2 * sel["xi_se_lower"], yerr=2 * sel["xi_se_upper"],
                fmt="o", ms=4, color=PALETTE["blue_main"], lw=0.8, capsize=0, label=r"Nhóm EASE ($\pm$ 2SE)")
    vnr = g[g["variable"] == "VNINDEX"]
    ax.scatter(vnr["xi_lower"], vnr["xi_upper"], marker="*", s=160, color=PALETTE["red_strong"], zorder=4,
               label="VN-Index")
    lo, hi = np.nanpercentile(g[["xi_lower", "xi_upper"]].to_numpy(), [1, 99])
    ax.plot([lo, hi], [lo, hi], color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_xlabel(r"$\hat{\xi}$ đuôi dưới (mất mát)")
    ax.set_ylabel(r"$\hat{\xi}$ đuôi trên (lợi nhuận)")
    ax.set_title(rf"$\hat{{\xi}}$ GPD hai đuôi ({len(g)} chuỗi; $\xi$ < 0: đuôi bị chặn)")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    cmap = categorical_colors(len(core))
    for i, sym in enumerate(core):
        x = daily[sym].loc[start:].dropna()
        n = len(x)
        for tail, ls in (("left", "-"), ("right", ":")):
            xs = np.sort(rv.tail_sample(x, tail))[::-1]
            kmax = int(0.15 * xs.size)
            path = 1 / rv.hill_path(xs, kmax)
            ax.plot(np.arange(1, kmax + 1)[9:], path[9:], ls=ls, lw=1, color=cmap[i],
                    label=sym if tail == "left" else None)
    k_ease = int(np.floor(len(daily[core].loc[start:].dropna()) ** 0.4)) // 2
    ax.axvline(k_ease, color=PALETTE["ink"], ls="--", lw=1)
    ax.text(k_ease * 1.05, 0.97, "k/2 của EASE", transform=ax.get_xaxis_transform(), fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(0, 8)
    ax.set_xlabel("k (số thống kê thứ tự, thang log)")
    ax.set_ylabel(r"$\hat{\alpha}$ Hill")
    ax.set_title("Đường Hill nhóm EASE (liền: đuôi trái, chấm: đuôi phải)")
    ax.legend(fontsize=6.5, ncol=3, loc="upper right")
    panel_label(ax, "b")
    w.save_figure(fig, "04e_gpd_hill", r"$\hat{\xi}$ GPD hai đuôi cho mọi mã và đường Hill của nhóm mã dùng cho EASE")

    # Hình 2: phụ thuộc cực trị
    fig, axes = create_subplots(2, 2, figsize=(13, 10))
    ax = axes[0]
    for tail, color in (("lower", PALETTE["red_strong"]), ("upper", PALETTE["blue_main"])):
        piv = chi[chi["tail"] == tail].pivot(index="u", columns="symbol", values="chi")
        ax.fill_between(piv.index, piv.quantile(0.1, axis=1), piv.quantile(0.9, axis=1), color=color, alpha=0.18, lw=0)
        ax.plot(piv.index, piv.median(axis=1), color=color,
                label=f"Đuôi {'dưới' if tail == 'lower' else 'trên'} (trung vị, dải 10–90%)")
    ax.plot(us, 1 - us, color=PALETTE["neutral_dark"], ls="--", label=r"Độc lập: 1 - u")
    ax.set_xlabel("Ngưỡng u (phân vị)")
    ax.set_ylabel(r"$\hat{\chi}(u)$ = P(mã cực trị | VN-Index cực trị)")
    ax.set_title("Phụ thuộc cực trị với VN-Index (nhóm EASE)")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    labs = list(chi_mat.index)
    make_heatmap(ax, chi_mat.to_numpy(), labs, cmap="pub_reds", vmin=0, vmax=float(np.nanmax(chi_mat.to_numpy())),
                 cbar_label=rf"$\hat{{\chi}}(${quantile}) trên |r|")
    ax.set_xticks(range(len(labs)), labs, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labs)), labs, fontsize=8)
    ax.set_title(rf"Ma trận $\hat{{\chi}}$ (độc lập $\approx$ {1 - quantile:.2f})")
    panel_label(ax, "b")
    ax = axes[2]
    ax.bar(coex["so_ma"], coex["ty_le_quan_sat"], color=PALETTE["blue_secondary"], label="Quan sát")
    ax.plot(coex["so_ma"], coex["ty_le_doc_lap"], "o-", ms=3, color=PALETTE["red_strong"], label="Nhị thức (độc lập)")
    ax.set_yscale("log")
    ax.set_ylim(0.5 / coex["n_phien"].iloc[0], 1)
    ax.set_xlabel(f"Số mã cùng ở đuôi dưới 5% trong phiên (trên {coex['n_ma'].iloc[0]} mã)")
    ax.set_ylabel("Tỷ lệ phiên (thang log)")
    ax.set_title(r"Cực trị xảy ra đồng loạt $\to$ nhân tố chung")
    ax.legend(fontsize=8)
    panel_label(ax, "c")
    ax = axes[3]
    piv = extr[extr["symbol"] != "VNINDEX"].pivot(index="lag", columns="symbol", values="rho")
    ax.fill_between(piv.index, piv.quantile(0.1, axis=1), piv.quantile(0.9, axis=1), color=PALETTE["blue_main"],
                    alpha=0.18, lw=0)
    ax.plot(piv.index, piv.median(axis=1), "o-", ms=3, color=PALETTE["blue_main"], label="Nhóm EASE (trung vị)")
    vx = extr[extr["symbol"] == "VNINDEX"]
    ax.plot(vx["lag"], vx["rho"], "s-", ms=3, color=PALETTE["red_strong"], label="VN-Index")
    ax.axhline(1 - quantile, color=PALETTE["neutral_dark"], ls="--", label="Độc lập")
    ax.set_xlabel("Độ trễ h (phiên)")
    ax.set_ylabel(r"$\hat{\rho}(h)$")
    ax.set_title("Extremogram |r|: cực trị theo cụm thời gian")
    ax.legend(fontsize=8)
    panel_label(ax, "d")
    w.save_figure(fig, "04e_extremal_dependence", "Phụ thuộc cực trị chéo và theo thời gian trên lợi suất ngày gốc")

    # Hình 3: tính ổn định theo thời gian
    fig, axes = create_subplots(1, 2, figsize=(13, 4.4))
    ax = axes[0]
    stocks = roll.drop(columns="VNINDEX")
    ax.fill_between(stocks.index, stocks.quantile(0.25, axis=1), stocks.quantile(0.75, axis=1),
                    color=PALETTE["blue_main"], alpha=0.2, lw=0, label="Nhóm EASE (IQR)")
    ax.plot(stocks.index, stocks.median(axis=1), color=PALETTE["blue_main"], label="Nhóm EASE (trung vị)")
    ax.plot(roll.index, roll["VNINDEX"], color=PALETTE["red_strong"], label="VN-Index")
    ax.set_ylabel(r"$\hat{\alpha}$ Hill của |r| (cửa sổ 2 năm, k = 5%)")
    ax.set_title("Chỉ số đuôi thay đổi theo thời gian?")
    ax.legend(fontsize=8)
    _year_axis(ax)
    panel_label(ax, "a")
    ax = axes[1]
    ax.bar(cens["nam"], cens["ty_le_cuc_tri_cham_bien"] * 100, color=PALETTE["red_2"], label="Trong top 5% |r|")
    ax.plot(cens["nam"], cens["ty_le_phien_cham_bien"] * 100, "o-", color=PALETTE["ink"], label="Trên mọi phiên")
    ax.set_xlabel("Năm")
    ax.set_ylabel(r"% chạm biên độ $\pm 7\%$")
    ax.set_title("Cắt cụt ở đuôi theo năm (nhóm EASE)")
    ax.legend(fontsize=8)
    panel_label(ax, "b")
    w.save_figure(fig, "04e_tail_stability", "Độ ổn định chỉ số đuôi và mức cắt cụt theo năm")
    return {"gpd": gpd_w, "chi_vnindex": chi_sum, "chi_matrix": chi_mat, "coexceedance": coex,
            "extremogram": extr, "rolling_alpha": roll, "censoring_by_year": cens}
