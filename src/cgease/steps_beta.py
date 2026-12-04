r"""(C3) $\beta^Z$ của SEM tuyến tính theo thứ tự $\hat\pi^Z$: OLS, Ridge, Lasso (6 solver), chọn $\lambda$, $R^2$ ngoài mẫu."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..causal import sem_regression as sr
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, legend_panel, make_heatmap, panel_label
from ..reporting import ReportWriter
from .common import COLOR_CYCLE, LINE_STYLES, SOLVER_COLORS, SOLVER_VI, _w

METHOD_VI = {"ols": "OLS", "ridge": "Ridge", "lasso": "Lasso", "enet": "Elastic Net"}
METHOD_COLORS = {"ols": PALETTE["neutral_dark"], "ridge": PALETTE["teal"], "lasso": PALETTE["blue_main"],
                 "enet": PALETTE["violet"]}
PATH_EPS = 1e-4                 # lưới $\lambda$ kéo xuống tới $10^{-4}\lambda_{\max}$ (CV hay chạm biên dưới của lưới 1e-3)
RIDGE_SUPPORT_TOL = 0.05        # |b| > tol mới coi là có cạnh khi dùng Ridge (Ridge không cho hệ số bằng 0)
OLS_ALPHA = 0.01                # mức ý nghĩa HC3 để lấy support của OLS


def demo_node(order: np.ndarray) -> int:
    """Nút minh hoạ cho phân tích thuật toán: nút CUỐI của thứ tự (có $p-1$ biến giải thích)."""
    order = np.asarray(order, dtype=int)
    if order.size < 2:
        raise ValueError("order cần ít nhất 2 nút")
    return int(order[-1])


def fit_main_sem(Z: pd.DataFrame, order: np.ndarray, rule: str = "1se", solver: str = "sklearn_cd") -> sr.SemFit:
    r"""SEM của pipeline chính: Lasso, $\lambda$ chọn bởi CV chuỗi thời gian (quy tắc ``rule``), solver CD của sklearn.

    Lý do: cùng mục tiêu $F$ như 5 solver còn lại (khớp ở C3b, cột ``coef_maxdiff``) và chạy một lần fit duy nhất
    (``record=False``) nên thời gian ``time_fit`` (C3b) thấp; 1SE (thay cho min) vì MSE-CV với nhiễu đuôi nặng bị vài ngày cực trị
    chi phối. Thời gian ở C3a đo ở chế độ GHI LỊCH SỬ (mỗi vòng một lần ``fit``), không dùng để so tốc độ thực tế."""
    return sr.fit_ordered_sem(Z, np.asarray(order, dtype=int), "lasso", lam="cv", rule=rule, solver=solver)


def _problem(Z: pd.DataFrame, order: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    j = demo_node(order)
    parents = np.asarray(order, dtype=int)[:-1]
    names = [str(c) for c in Z.columns]
    arr = Z.to_numpy(dtype=float)
    return arr[:, parents], arr[:, j], [names[i] for i in parents], names[j]


def _fit_times(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int, repeats: int = 5) -> dict[str, float]:
    """Trung vị thời gian (giây) của một lần chạy mỗi solver; sklearn_cd dùng ``record=False`` (một lần fit duy nhất)."""
    out = {}
    for name, fn in sr.LASSO_SOLVERS.items():
        kw = {"max_iter": max_iter} if "max_iter" in fn.__code__.co_varnames[:fn.__code__.co_argcount] else {}
        if name == "sklearn_cd":
            kw["record"] = False
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn(X, y, lam, **kw)
            ts.append(time.perf_counter() - t0)
        out[name] = float(np.median(ts))
    return out


def _log_gap(obj: np.ndarray, fstar: float) -> np.ndarray:
    return np.log10(np.maximum(np.asarray(obj) - fstar, 0.0) + 1e-16)


@timed_step()
def stepC3_solvers(Z: pd.DataFrame, order: np.ndarray, writer: ReportWriter | None = None, lam_frac: float = 0.1,
                   max_iter: int = 5000) -> dict[str, object]:
    r"""So sánh 6 solver Lasso trên nút cuối của thứ tự: hội tụ theo vòng lặp và theo thời gian (C3a–C3d).

    $\lambda=$ ``lam_frac`` $\cdot\lambda_{\max}$. $F^\star$ = nhỏ nhất của $F$ trên mọi nghiệm (tham chiếu: CD ``tol=1e-14``)."""
    w = _w(writer)
    X, y, parents, node = _problem(Z, order)
    lam = lam_frac * sr.lambda_max(X, y)
    tab, res, fstar = sr.compare_lasso_solvers(X, y, lam, max_iter=max_iter)
    L = sr.lipschitz(sr.center(X, y)[0])
    tab = tab.rename(columns={"time": "time_record"})
    tab["time_fit"] = pd.Series(_fit_times(X, y, lam, max_iter))
    tab = tab.rename_axis("solver").reset_index().assign(
        ten=lambda d: d["solver"].map(SOLVER_VI), nut=node, lam=lam, lam_frac=lam_frac, F_star=fstar)
    w.save_table(tab, "C3b_doi_chieu_solver",
                 rf"Đối chiếu 6 solver Lasso trên nút {node} ($\lambda={lam_frac}\lambda_{{\max}}$): sai khác hệ số lớn nhất "
                 r"so với CD tham chiếu, khoảng cách mục tiêu $F-F^\star$, số vòng; ``time_record`` = thời gian ở chế độ ghi lịch sử "
                 r"(dùng cho C3a), ``time_fit`` = trung vị 5 lần chạy một lần fit (sklearn: ``record=False``; solver tự cài vẫn ghi mục tiêu mỗi vòng)")
    xlab, ylab_it = "Số vòng lặp $k$", r"$\log_{10}(F(b^k)-F^\star)$"

    def curves(ax_it, ax_t, runs: dict[str, tuple[sr.SolverResult, str, str]]) -> None:
        for name, (r, color, ls) in runs.items():
            gap = _log_gap(r.objective, fstar)
            ax_it.plot(np.arange(gap.size), gap, ls, color=color, label=name)
            if r.solver == "lars":          # LARS không có đường theo thời gian: mọi điểm gãy cùng một mốc thời gian
                ax_t.plot([max(float(r.times[-1]), 1e-6)], [gap[-1]], "*", ms=12, color=color)
            else:
                ax_t.plot(np.maximum(r.times, 1e-6), gap, ls, color=color)
        ax_it.set_xscale("symlog", linthresh=1)
        ax_t.set_xscale("log")
        ax_it.set_xlabel(xlab)
        ax_it.set_ylabel(ylab_it)
        ax_t.set_xlabel("Thời gian chạy (giây)")
        ax_t.set_ylabel(ylab_it)

    fig, axes = create_subplots(1, 2, figsize=(13, 4.8))
    curves(axes[0], axes[1], {SOLVER_VI[s]: (r, SOLVER_COLORS[s], "-") for s, r in res.items()})
    axes[0].legend(fontsize=9, loc="upper right")
    axes[0].set_title("Theo vòng lặp")
    axes[1].set_title("Theo thời gian")
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    w.save_figure(fig, "C3a_hoi_tu",
                  rf"Hội tụ của 6 solver Lasso (nút {node}): $\log_{{10}}(F-F^\star)$ theo (a) vòng lặp, (b) thời gian")
    ista, ista_bt = res["ista"], sr.lasso_ista(X, y, lam, max_iter=max_iter, backtracking=True)
    fista, fista_rs = res["fista"], sr.lasso_fista(X, y, lam, max_iter=max_iter, restart=True)
    fig, axes = create_subplots(1, 2, figsize=(13, 4.8))
    curves(axes[0], axes[1], {"ISTA": (ista, PALETTE["neutral_dark"], "-"),
                              "ISTA + backtracking": (ista_bt, PALETTE["neutral_dark"], "--"),
                              "FISTA": (fista, PALETTE["blue_main"], "-"),
                              "FISTA + restart": (fista_rs, PALETTE["blue_main"], "--")})
    axes[0].legend(fontsize=9, loc="upper right")
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    w.save_figure(fig, "C3c_fista_restart",
                  r"Tác dụng của backtracking (ISTA) và restart (FISTA) lên tốc độ hội tụ: (a) theo vòng, (b) theo thời gian")
    mults = (0.1, 0.3, 1.0, 3.0, 10.0)
    admm = {m: sr.lasso_admm(X, y, lam, rho=m * L, max_iter=max_iter) for m in mults}
    fig, axes = create_subplots(1, 2, figsize=(13, 4.8))
    for m, color in zip(mults, [PALETTE["neutral"], PALETTE["teal"], PALETTE["blue_main"], PALETTE["violet"],
                                PALETTE["red_strong"]]):
        gap = _log_gap(admm[m].objective, fstar)
        axes[0].plot(np.arange(gap.size), gap, color=color, label=rf"$\rho={m:g}L$")
    axes[0].set_xscale("symlog", linthresh=1)
    axes[0].set_xlabel(xlab)
    axes[0].set_ylabel(ylab_it)
    axes[0].legend(fontsize=9)
    axes[1].bar([f"{m:g}" for m in mults], [admm[m].n_iter for m in mults], color=PALETTE["blue_secondary"])
    axes[1].set_xlabel(r"$\rho / L$")
    axes[1].set_ylabel("Số vòng tới khi dừng")
    axes[1].set_yscale("log")
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    w.save_figure(fig, "C3d_admm_rho", r"Độ nhạy của ADMM theo tham số phạt $\rho$: (a) hội tụ, (b) số vòng")
    return {"table": tab.set_index("solver"), "results": res, "fstar": fstar, "lam": lam, "node": node,
            "parents": parents, "L": L, "extra": {"ista_bt": ista_bt, "fista_restart": fista_rs, "admm": admm}}


@timed_step()
def stepC3_paths(Z: pd.DataFrame, order: np.ndarray, writer: ReportWriter | None = None,
                 rule: str = "1se") -> dict[str, object]:
    r"""Đường nghiệm Lasso / Ridge / Elastic Net theo $\lambda$ của nút cuối, kèm $\lambda_\mathrm{CV}$, $\lambda_\mathrm{1SE}$,
    $\lambda_\mathrm{BIC}$ (C3e)."""
    w = _w(writer)
    X, y, parents, node = _problem(Z, order)
    fig, axes = create_subplots(1, 4, figsize=(21, 5.0), gridspec_kw={"width_ratios": [1, 1, 1, 0.45]})
    sels = {}
    for ax, method, letter in zip(axes[:3], ("lasso", "ridge", "enet"), "abc"):
        lams, coefs = sr.penalized_path(X, y, method, eps=PATH_EPS)
        for j, name in enumerate(parents):
            ax.plot(lams, coefs[:, j], color=COLOR_CYCLE[j % len(COLOR_CYCLE)], ls=LINE_STYLES[j % len(LINE_STYLES)],
                    lw=1.6, label=name)
        _label_right_edge(ax, coefs[-1], lams[-1], parents)
        marks = {"min": sr.select_lambda_cv(X, y, method, rule="min"), "1se": sr.select_lambda_cv(X, y, method, rule="1se")}
        if method == "lasso":
            marks["bic"] = sr.select_lambda_bic(X, y)
        sels[method] = marks
        for key, sel, ls in zip(marks, marks.values(), ("--", "-.", ":")):
            ax.axvline(sel.lam, color=PALETTE["ink"], ls=ls, lw=1.2,
                       label={"min": r"$\lambda_{\mathrm{CV}}$", "1se": r"$\lambda_{\mathrm{1SE}}$",
                              "bic": r"$\lambda_{\mathrm{BIC}}$"}[key])
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.axhline(0, color=PALETTE["neutral_dark"], lw=0.8)
        ax.set_xlabel(r"$\lambda$ (log, giảm dần sang phải)")
        ax.set_ylabel(rf"Hệ số $\hat\beta$ lên {node}")
        ax.set_title(sr_name(method))
        panel_label(ax, letter)
    handles, labels = axes[0].get_legend_handles_labels()
    legend_panel(axes[3], handles, labels, fontsize=9, ncol=1)
    w.save_figure(fig, "C3e_lasso_path",
                  rf"Đường nghiệm theo $\lambda$ của nút {node}: (a) Lasso, (b) Ridge, (c) Elastic Net ($\rho=0.5$); vạch: $\lambda$ chọn bởi CV, 1SE, BIC")
    return {"selections": sels, "node": node, "parents": parents, "rule": rule}


def _label_right_edge(ax, last: np.ndarray, x_last: float, names: list[str], top: int = 4) -> None:
    """Nhãn tên biến ở mép phải của đường nghiệm cho ``top`` hệ số lớn nhất (dời dọc để không chồng chữ)."""
    idx = np.argsort(-np.abs(last))[:top]
    ys = sorted(((float(last[i]), names[i]) for i in idx))
    span = float(np.ptp(last)) or 1.0
    adj, prev = [], -np.inf
    for y, name in ys:
        y_txt = max(y, prev + 0.06 * span)
        adj.append((y, y_txt, name))
        prev = y_txt
    for y, y_txt, name in adj:
        ax.annotate(name, xy=(x_last, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                    annotation_clip=False)


def sr_name(method: str) -> str:
    return {"lasso": "Lasso", "ridge": "Ridge", "enet": r"Elastic Net ($\rho=0.5$)", "ols": "OLS"}[method]


@timed_step()
def stepC3_selection(Z: pd.DataFrame, order: np.ndarray, writer: ReportWriter | None = None) -> dict[str, object]:
    r"""Đường CV (MSE $\pm$ SE) của nút cuối và bảng $\lambda$ chọn được cho từng nút theo CV / 1SE / BIC (C3f, C3g)."""
    w = _w(writer)
    X, y, parents, node = _problem(Z, order)
    fig, axes = create_subplots(1, 3, figsize=(17, 4.8))
    sels = {}
    for ax, method, letter in zip(axes, ("lasso", "ridge", "enet"), "abc"):
        s_min = sr.select_lambda_cv(X, y, method, rule="min")
        s_1se = sr.select_lambda_cv(X, y, method, rule="1se")
        sels[method] = (s_min, s_1se)
        ax.errorbar(s_min.lambdas, s_min.cv_mean, yerr=s_min.cv_se, fmt="o-", ms=3, color=METHOD_COLORS[method],
                    ecolor=PALETTE["neutral"], capsize=2)
        ax.axvline(s_min.lam, color=PALETTE["ink"], ls="--", lw=1.2, label=r"$\lambda_{\mathrm{CV}}$ (min)")
        ax.axvline(s_1se.lam, color=PALETTE["ink"], ls="-.", lw=1.2, label=r"$\lambda_{\mathrm{1SE}}$")
        ax.set_xscale("log")
        ax.set_xlabel(r"$\lambda$ (log)")
        ax.set_ylabel(r"MSE kiểm tra (TimeSeriesSplit, trung bình $\pm$ SE)")
        ax.set_title(sr_name(method))
        panel_label(ax, letter)
    axes[0].legend(fontsize=9)
    w.save_figure(fig, "C3f_cv_curve", rf"Đường CV chuỗi thời gian của nút {node}: (a) Lasso, (b) Ridge, (c) Elastic Net")
    rows = []
    names = [str(c) for c in Z.columns]
    arr = Z.to_numpy(dtype=float)
    for m, j in enumerate(np.asarray(order, dtype=int)):
        if m == 0:
            continue
        Xj, yj = arr[:, order[:m]], arr[:, j]
        row = {"nut": names[j], "so_cha": m, "lam_max": sr.lambda_max(Xj, yj)}
        for key, sel in (("cv", sr.select_lambda_cv(Xj, yj, "lasso", rule="min")),
                         ("1se", sr.select_lambda_cv(Xj, yj, "lasso", rule="1se")),
                         ("bic", sr.select_lambda_bic(Xj, yj))):
            coef = sr._fit_penalized(Xj, yj, "lasso", sel.lam)[0]        # lam <= 0 tự chuyển sang OLS
            row[f"lam_{key}"], row[f"so_canh_{key}"] = sel.lam, int((coef != 0).sum())
            if key == "cv":
                row["lam_min_luoi"] = float(sel.lambdas.min())
                row["cv_cham_bien_duoi"] = bool(sel.lam <= sel.lambdas.min() * (1 + 1e-9))
        row["lam_ridge_cv"] = sr.select_lambda_cv(Xj, yj, "ridge", rule="min").lam
        rows.append(row)
    tab = pd.DataFrame(rows)
    w.save_table(tab, "C3g_lambda",
                 r"$\lambda$ của Lasso chọn bởi CV (min), 1SE và BIC cho từng nút (số biến giải thích = số nút đứng trước) và số cạnh khác 0; "
                 r"$\lambda$ của Ridge theo CV; ``cv_cham_bien_duoi``: $\lambda_{\mathrm{CV}}$ nằm đúng biên dưới của lưới "
                 r"($10^{-4}\lambda_{\max}$)")
    return {"selections": sels, "table": tab}


@timed_step()
def stepC3_sem(Z: pd.DataFrame, order: np.ndarray, writer: ReportWriter | None = None,
               rule: str = "1se", lasso_solver: str = "sklearn_cd") -> dict[str, object]:
    r"""SEM theo $\hat\pi^Z$ bằng OLS, Ridge và Lasso ($\lambda$ chọn bởi CV chuỗi thời gian, quy tắc ``rule``) (C3h, C3i).

    Pipeline chính dùng Lasso với CD của sklearn (``record=False``): cùng mục tiêu như 5 solver còn lại (đã đối chiếu ở C3b);
    xem cột ``time_fit`` của C3b cho thời gian thực."""
    w = _w(writer)
    order = np.asarray(order, dtype=int)
    fits = {"ols": sr.fit_ordered_sem(Z, order, "ols"),
            "ridge": sr.fit_ordered_sem(Z, order, "ridge", lam="cv", rule=rule),
            "lasso": fit_main_sem(Z, order, rule=rule, solver=lasso_solver)}
    names = [str(c) for c in Z.columns]
    labels = [names[i] for i in order]
    fig, axes = create_subplots(1, 3, figsize=(18, 5.6))
    lim = max(float(np.abs(f.B.to_numpy()).max()) for f in fits.values()) or 1.0
    for ax, (m, f), letter in zip(axes, fits.items(), "abc"):
        mat = f.B.to_numpy()[np.ix_(order, order)]
        make_heatmap(ax, mat, labels, cmap="pub_div", vmin=-lim, vmax=lim, cbar_label=r"$\hat\beta^Z_{ij}$",
                     tick_fontsize=8, annotate=len(labels) <= 6)
        ax.set_xlabel("Kết quả $j$")
        ax.set_ylabel("Nguyên nhân $i$")
        ax.set_title(sr_name(m))
        panel_label(ax, letter)
    w.save_figure(fig, "C3h_B_heatmap",
                  r"Ma trận hệ số $\hat\beta^Z$ (hàng = nguyên nhân, cột = kết quả) theo thứ tự EASE: (a) OLS, (b) Ridge, (c) Lasso")
    rows = []
    sup_ols = fits["ols"].support(alpha=OLS_ALPHA)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a, b = order[i], order[j]
            lasso_b = float(fits["lasso"].B.iat[a, b])
            rows.append({"nguyen_nhan": names[a], "ket_qua": names[b], "beta_ols": float(fits["ols"].B.iat[a, b]),
                         "p_hc3_ols": float(fits["ols"].pvalues.iat[a, b]), "beta_ridge": float(fits["ridge"].B.iat[a, b]),
                         "beta_lasso": lasso_b, "canh_ols": bool(sup_ols.iat[a, b]),
                         "canh_ridge": bool(abs(fits["ridge"].B.iat[a, b]) > RIDGE_SUPPORT_TOL), "canh_lasso": lasso_b != 0.0})
    edges = pd.DataFrame(rows)
    edges = edges[edges[["canh_ols", "canh_ridge", "canh_lasso"]].any(axis=1)].sort_values(
        "beta_lasso", key=lambda s: -s.abs()).reset_index(drop=True)
    w.save_table(edges, "C3i_canh",
                 rf"Các cạnh khác 0 theo OLS (p HC3 $<{OLS_ALPHA}$), Ridge ($|\hat\beta|>{RIDGE_SUPPORT_TOL}$) hoặc Lasso ($\hat\beta\neq0$)")
    return {"fits": fits, "edges": edges, "order": order, "rule": rule}


@timed_step()
def stepC3_oos(Z: pd.DataFrame, order: np.ndarray, writer: ReportWriter | None = None, n_splits: int = 5,
               rule: str = "1se") -> dict[str, object]:
    r"""$R^2$ ngoài mẫu theo nút và phương pháp (C3j). Không kiểm chứng chiều nhân quả: tổng log-likelihood Gauss của SEM đầy đủ
    như nhau với mọi thứ tự, nên chỉ phản ánh độ thưa / điều chuẩn. LƯU Ý: thứ tự $\hat\pi$ và bộ lọc GARCH được ước lượng trên
    TOÀN mẫu (kể cả các đoạn kiểm tra của TimeSeriesSplit), nên $R^2$ ngoài mẫu ở đây không phải đánh giá dự báo thật sự."""
    w = _w(writer)
    order = np.asarray(order, dtype=int)
    methods = ("ols", "ridge", "lasso")
    r2 = sr.oos_r2(Z, order, methods=methods, n_splits=n_splits, rule=rule)
    r2 = r2.loc[[str(Z.columns[i]) for i in order]]
    w.save_table(r2.reset_index(names="nut"), "C3j_r2_oos",
                 r"$R^2$ ngoài mẫu (TimeSeriesSplit) theo nút và phương pháp; nút gốc không có biến giải thích (NaN)")
    fig, axes = create_subplots(1, 1, figsize=(12.5, 4.8))
    ax = axes[0]
    x = np.arange(len(r2))
    width = 0.8 / len(methods)
    for k, m in enumerate(methods):
        ax.bar(x + (k - (len(methods) - 1) / 2) * width, r2[m], width, color=METHOD_COLORS[m], label=sr_name(m))
    ax.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_xticks(x, r2.index, rotation=45)
    ax.set_xlabel("Nút (theo thứ tự EASE)")
    ax.set_ylabel(r"$R^2$ ngoài mẫu")
    ax.set_title(r"Thứ tự và bộ lọc ước lượng trên toàn mẫu", fontsize=10)
    ax.legend(fontsize=9, ncol=3)
    panel_label(ax, "a")
    w.save_figure(fig, "C3j_r2_oos",
                  r"$R^2$ ngoài mẫu của hồi quy theo thứ tự EASE (đánh giá độ thưa / điều chuẩn, không kiểm chứng chiều nhân quả; thứ tự và bộ lọc ước lượng trên toàn mẫu)")
    return {"table": r2}
