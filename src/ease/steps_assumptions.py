r"""(E4) Kiểm tra giả định của EASE ($\Gamma^L$, đuôi trái) trên dữ liệu thật.

* ``stepE4_assumptions``: các chỉ số tóm tắt dùng chung quy tắc phát hiện với thí nghiệm mô phỏng (E5).
* ``stepE4_noise_suite``: giả định của bài báo cho nhiễu $\varepsilon$ (độc lập, cùng biến thiên chính quy)
  và điều kiện von Mises của mật độ $f_j = F_j'$ — bộ ``src.causal.assumptions`` + hình ``src.diag_plots``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .. import diag_plots as dp
from ..causal import assumptions as asm
from ..causal import diagnostics as dg
from ..causal import experiments as ex
from ..causal.ease import ease
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, make_heatmap, panel_label
from ..reporting import ReportWriter
from ..tail import regular_variation as rv
from .common import DATASET_COLORS, DATASET_VI, MAIN_DATASET, _w


# ===========================================================================
# (E4) Kiểm tra giả định trên dữ liệu thật
# ===========================================================================

def assumption_diagnostics(datasets: dict[str, pd.DataFrame],
                           censored: dict[str, pd.DataFrame | None] | None = None,
                           seed: int = config.EASE_SEED, n_boot: int = ex.DIAG_N_BOOT,
                           n_perm: int = ex.DIAG_N_PERM) -> dict[str, object]:
    """Chạy toàn bộ chẩn đoán (cùng quy tắc VÀ cùng cấu hình với thí nghiệm mô phỏng), đuôi trái.

    ``censored`` (tuỳ chọn, chỉ notebook biên độ giá 05 dùng): mặt nạ cắt cụt theo bộ dữ liệu; khi có,
    bảng tóm tắt thêm ``censored_fraction`` và cờ thêm quy tắc ``ex.CENSORING_RULE``."""
    censored = censored or {}
    det = rv.RegularVariationDetector(rv.DetectorConfig(seed=config.RANDOM_SEED))
    summaries, alpha_tbls, serial_tbls, pair_tbls, reset_tbls, rv_tbls = {}, [], [], [], [], []
    for name, df in datasets.items():
        order = ease(df).order
        mask = censored.get(name)
        summaries[name] = ex.diagnostic_summary(df.to_numpy(), order, seed, n_boot=n_boot,
                                                n_perm=n_perm, rv_detector=ex.FAST_RV,
                                                censored=None if mask is None else mask.to_numpy())
        if mask is None:
            summaries[name].pop("censored_fraction", None)
        a_tbl, hom = dg.tail_index_homogeneity(df, n_boot=n_boot, seed=seed)
        summaries[name].update({"alpha_wald": hom["wald"], "alpha_min": hom["alpha_min"],
                                "alpha_max": hom["alpha_max"]})
        alpha_tbls.append(a_tbl.assign(dataset=name))
        serial_tbls.append(dg.serial_dependence_table(df).assign(
            dataset=name, tie_fraction=dg.tail_tie_fraction(df).to_numpy()))
        resid = dg.sequential_residuals(df, order)
        pairs, _ = dg.extremal_independence_test(resid, n_perm=n_perm, seed=seed, names=list(df.columns))
        pair_tbls.append(pairs.assign(dataset=name))
        reset_tbls.append(dg.reset_linearity(df, order).assign(dataset=name))
        rv_tbls.append(rv.diagnose_panel(df, det, tails=("left",), min_obs=200, label=name)
                       [["symbol", "tail", "series", "verdict", "alpha_hill", "gamma_moment"]])
    summary = pd.DataFrame(summaries)
    rules = {**ex.DETECTION_RULES, **(ex.CENSORING_RULE if censored else {})}
    flags = pd.DataFrame({name: ex.apply_detection_rules(vals, rules) for name, vals in summaries.items()})
    return {"summary": summary, "flags": flags, "alpha": pd.concat(alpha_tbls, ignore_index=True),
            "serial": pd.concat(serial_tbls, ignore_index=True),
            "pairs": pd.concat(pair_tbls, ignore_index=True),
            "reset": pd.concat(reset_tbls, ignore_index=True),
            "rv": pd.concat(rv_tbls, ignore_index=True)}


def _offsets(m: int, width: float = 0.6) -> np.ndarray:
    return (np.arange(m) - (m - 1) / 2) * width / max(m, 1)


@timed_step()
def stepE4_assumptions(datasets: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                       censored: dict[str, pd.DataFrame | None] | None = None, **kwargs) -> dict[str, object]:
    w = _w(writer)
    res = assumption_diagnostics(datasets, censored, **kwargs)
    w.save_table(res["summary"].reset_index(names="chi_so"), "E4_diagnostic_summary",
                 "Chỉ số chẩn đoán giả định theo bộ dữ liệu (đuôi trái)", float_format="{:.3g}")
    w.save_table(res["flags"].map(lambda b: "VI PHẠM" if b else "ổn").reset_index(names="quy_tac"),
                 "E4_assumption_flags", "Quy tắc phát hiện vi phạm áp dụng cho dữ liệu thật")
    w.save_table(res["alpha"], "E4_tail_index",
                 r"Chỉ số đuôi trái Hill $\hat\alpha$ ($k$ = 2% $n$) và KTC 95% bootstrap khối")
    w.save_table(res["serial"], "E4_serial_dependence",
                 r"Ljung–Box, chỉ số cực trị $\hat\theta$ đuôi trái và tỷ lệ hoà trong tập cực trị EASE theo mã")
    w.save_table(res["pairs"].sort_values("chi_u", ascending=False).head(30), "E4_residual_pairs",
                 r"30 cặp phần dư hồi quy tuần tự (chỉ để kiểm định A3/A4) phụ thuộc đuôi trái mạnh nhất "
                 r"($\hat\chi^L$, $u = 0.95$)")
    w.save_table(res["reset"], "E4_reset", "Kiểm định RESET (HC3) cho hồi quy tuần tự theo thứ tự EASE")
    w.save_table(res["rv"], "E4_rv_verdicts", "Kết luận của bộ phát hiện biến thiên chính quy cho đuôi trái")

    ds_list = list(datasets)
    offs = _offsets(len(ds_list))
    hgt = 0.6 / len(ds_list)
    fig, axes = create_subplots(2, 2, figsize=(13, 9))
    ax = axes[0]
    a = res["alpha"]
    names = a.loc[a["dataset"] == MAIN_DATASET, "variable"].tolist()
    y = np.arange(len(names))
    for off, ds in zip(offs, ds_list):
        sub = a[a["dataset"] == ds].set_index("variable").loc[names]
        # KTC phần trăm có thể lệch khỏi ước lượng điểm (chệch bootstrap) => kẹp về >= 0 khi vẽ
        err_lo = np.clip(sub["alpha_hill"] - sub["alpha_ci_low"], 0, None)
        err_hi = np.clip(np.minimum(sub["alpha_ci_high"], 20) - sub["alpha_hill"], 0, None)
        ax.errorbar(sub["alpha_hill"], y + off, xerr=[err_lo, err_hi], fmt="o", ms=4,
                    color=DATASET_COLORS[ds], label=DATASET_VI[ds], capsize=2, lw=1)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel(r"$\hat\alpha$ Hill đuôi trái (KTC 95%)")
    ax.set_title("A2 — cùng chỉ số đuôi?")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    s = res["serial"]
    for off, ds in zip(offs, ds_list):
        sub = s[s["dataset"] == ds].set_index("variable").loc[names]
        ax.barh(y + off, sub["extremal_index"], hgt, color=DATASET_COLORS[ds], label=DATASET_VI[ds])
    ax.axvline(1.0, color=PALETTE["ink"], lw=1)
    ax.axvline(0.8, color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel(r"Chỉ số cực trị đuôi trái $\hat\theta$ (1 = không cụm)")
    ax.set_title("A5 — cực trị độc lập theo thời gian?")
    panel_label(ax, "b")
    ax = axes[2]
    for off, ds in zip(offs, ds_list):
        sub = s[s["dataset"] == ds].set_index("variable").loc[names]
        ax.barh(y + off, sub["lb_sq_p"].clip(lower=1e-6), hgt, color=DATASET_COLORS[ds], label=DATASET_VI[ds])
    ax.set_xscale("log")
    ax.axvline(0.05, color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel(r"p-value Ljung–Box của $X^{2}$ (10 trễ, thang log)")
    ax.set_title("A5 — cụm biến động?")
    panel_label(ax, "c")
    ax = axes[3]
    pairs = res["pairs"][res["pairs"]["dataset"] == MAIN_DATASET]
    chi = pd.DataFrame(np.nan, index=names, columns=names)
    for _, r in pairs.iterrows():
        chi.loc[r["var_i"], r["var_j"]] = chi.loc[r["var_j"], r["var_i"]] = r["chi_u"]
    make_heatmap(ax, chi.to_numpy(), names, cmap="pub_reds", vmin=0, vmax=max(0.2, float(np.nanmax(chi.to_numpy()))),
                 cbar_label=r"$\hat\chi^L(0.95)$ phần dư hồi quy tuần tự")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title(r"A3/A4 — còn phụ thuộc đuôi sau khi trừ tổ tiên? (độc lập $\approx 0.05$)")
    panel_label(ax, "d")
    w.save_figure(fig, "E4_assumption_checks", "Kiểm tra giả định của EASE trên các bộ dữ liệu gốc (đuôi trái)")
    return res


@timed_step()
def stepE4_noise_suite(datasets: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                       seed: int = config.EASE_SEED, n_perm: int = 199, n_mc: int = 199) -> dict[str, object]:
    r"""Giả định của bài báo trên dữ liệu thật: (1) nhiễu $\hat\varepsilon$ độc lập (theo thời gian và chéo),
    cùng biến thiên chính quy ở đuôi trái; (2) mật độ $f_j = F_j'$ tồn tại và thoả điều kiện von Mises."""
    w = _w(writer)
    suites = {name: asm.assumption_suite(df, DATASET_VI[name], seed=seed, n_perm=n_perm, n_mc=n_mc)
              for name, df in datasets.items()}
    summary = pd.DataFrame([s.summary_row() for s in suites.values()])
    w.save_table(summary, "E4b_noise_summary",
                 r"Tóm tắt giả định nhiễu $\hat\varepsilon$ và von Mises theo bộ dữ liệu", float_format="{:.3g}")
    for name, s in suites.items():
        w.save_table(s.serial, f"E4b_serial_{name}",
                     r"Độc lập theo thời gian của $\hat\varepsilon$: Ljung–Box, ARCH-LM, $\hat\theta$ — " + DATASET_VI[name])
        w.save_table(s.rv_table, f"E4b_rv_{name}",
                     r"Biến thiên chính quy đuôi trái của $\hat\varepsilon$ — " + DATASET_VI[name])
        w.save_table(s.von_mises, f"E4b_von_mises_{name}", "Điều kiện von Mises của $X_j$ — " + DATASET_VI[name])
        w.save_figure(dp.plot_noise_independence(s), f"E4b_noise_independence_{name}",
                      r"Độc lập của nhiễu $\hat\varepsilon$ — " + DATASET_VI[name])
        w.save_figure(dp.plot_noise_regular_variation(s), f"E4b_noise_rv_{name}",
                      r"Biến thiên chính quy (đuôi trái) của nhiễu $\hat\varepsilon$ — " + DATASET_VI[name])
        w.save_figure(dp.plot_von_mises(s), f"E4b_von_mises_{name}",
                      r"Mật độ $f_j$ và điều kiện von Mises — " + DATASET_VI[name])
    return {"suites": suites, "summary": summary}
