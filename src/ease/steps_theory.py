"""(E0) Lý thuyết và mô phỏng theo Mục 2–5.1 bài báo: sáu cấu hình, tính nhất quán, số mũ k, so sánh phương pháp."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..causal import benchmark as bm
from ..causal import experiments as ex
from ..causal.ease import causal_tail_matrix, get_ancestors
from ..causal.simulation import linear_scm, simulate_noise
from ..core.cache import cached_frame
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, make_heatmap, panel_label
from ..reporting import ReportWriter
from .common import ALPHA_COLORS, CACHE_VERSION, METHOD_COLORS, NU_LABEL, NUS, _math_vars, _w


# ===========================================================================
# (E0) Lý thuyết và mô phỏng (Mục 2–5.1 bài báo)
# ===========================================================================

# Sáu cấu hình của Hình 1 bài báo: (mô tả, hệ số X0->X1, X0->X2, X1->X2, X2->X1)
CONFIGURATIONS: list[tuple[str, str, tuple[float, float, float, float]]] = [
    ("a-1", r"X1 $\to$ X2", (0, 0, 0.8, 0)),
    ("a-2", r"X1 $\to$ X2, X0 ẩn", (0.8, 0.8, 0.8, 0)),
    ("b-1", r"X2 $\to$ X1", (0, 0, 0, 0.8)),
    ("b-2", r"X2 $\to$ X1, X0 ẩn", (0.8, 0.8, 0, 0.8)),
    ("c", "độc lập", (0, 0, 0, 0)),
    ("d", "chỉ có X0 ẩn", (0.8, 0.8, 0, 0)),
]
G12, G21 = r"$\hat\Gamma^L_{12}$", r"$\hat\Gamma^L_{21}$"


def simulate_configuration(coefs: tuple[float, float, float, float], n: int, alpha: float,
                           rng: np.random.Generator) -> np.ndarray:
    r"""$(X_1, X_2)$ theo một cấu hình của Hình 1, nhiễu $t(\alpha)$ độc lập, hệ số dương (đuôi trái của $X$
    là ảnh gương của đuôi phải nên $\Gamma^L$ có cùng tính chất lý thuyết)."""
    a01, a02, a12, a21 = coefs
    e0, e1, e2 = rng.standard_t(alpha, (3, n))
    x0 = e0
    if a21:                                                 # X2 là nguyên nhân
        x2 = a02 * x0 + e2
        x1 = a01 * x0 + a21 * x2 + e1
    else:
        x1 = a01 * x0 + e1
        x2 = a02 * x0 + a12 * x1 + e2
    return np.column_stack([x1, x2])


def diamond_example(n: int, alpha: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    r"""DAG "kim cương" $1 \to \{2, 3\} \to 4$ của Hình 2 bài báo, hệ số dương."""
    dag = np.zeros((4, 4), dtype=int)
    dag[0, [1, 2]] = 1
    dag[[1, 2], 3] = 1
    adj = dag * 0.7
    return linear_scm(adj, simulate_noise(n, 4, rng, "student_t", alpha)), dag


@timed_step()
def stepE0_configurations(writer: ReportWriter | None = None, n: int = 5000, alpha: float = 1.5,
                          seed: int = config.EASE_SEED) -> pd.DataFrame:
    r"""Hình 1–2 + Bảng 1 bài báo: $\Gamma^L_{12}, \Gamma^L_{21}$ trong sáu cấu hình hai biến và ma trận
    $\Gamma^L$ của DAG kim cương."""
    w = _w(writer)
    rng = np.random.default_rng(seed)
    k = int(np.floor(n ** 0.4))
    sims = {code: simulate_configuration(c, n, alpha, rng) for code, _, c in CONFIGURATIONS}
    rows = []
    for code, label, _ in CONFIGURATIONS:
        g = causal_tail_matrix(sims[code], k, tail="lower")
        rows.append({"cau_hinh": code, "mo_ta": label, "gamma_12": g[0, 1], "gamma_21": g[1, 0]})
    table = pd.DataFrame(rows)
    g_ok, g_lt = r"$\Gamma^L_{12} = 1, \Gamma^L_{21} < 1$", r"$\Gamma^L_{12} < 1, \Gamma^L_{21} = 1$"
    theory = {"a-1": g_ok, "a-2": g_ok, "b-1": g_lt, "b-2": g_lt,
              "c": r"$\Gamma^L_{12} = \Gamma^L_{21} = 1/2$", "d": r"$\Gamma^L_{12}, \Gamma^L_{21} \in (1/2, 1)$"}
    table["ly_thuyet"] = table["cau_hinh"].map(theory)
    w.save_table(table, "E0a_configurations", r"$\hat\Gamma^L$ (đuôi trái) trong sáu cấu hình " + f"(n = {n}, k = {k}, nhiễu t({alpha}))")

    fig, axes = create_subplots(2, 4, figsize=(17, 8.2))
    for ax, (code, label, _), letter in zip(axes, CONFIGURATIONS, "abcdef"):
        x = sims[code]
        u = (np.argsort(np.argsort(x, axis=0), axis=0) + 1) / (n + 1)
        top1, top2 = u[:, 0] > 1 - k / n, u[:, 1] > 1 - k / n
        ax.scatter(u[:, 0], u[:, 1], s=1, color=PALETTE["neutral"], rasterized=True)
        ax.scatter(u[top1, 0], u[top1, 1], s=9, color=PALETTE["red_strong"], label=_math_vars("X1 cực trị"))
        ax.scatter(u[top2, 0], u[top2, 1], s=9, color=PALETTE["blue_main"], marker="s",
                   label=_math_vars("X2 cực trị"))
        r = table.set_index("cau_hinh").loc[code]
        ax.set_title(f"({code}) {_math_vars(label)}\n{G12} = {r['gamma_12']:.2f}, {G21} = {r['gamma_21']:.2f}",
                     fontsize=10)
        ax.set_xlabel(r"$F_1(X_1)$")
        ax.set_ylabel(r"$F_2(X_2)$")
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.01)
        panel_label(ax, letter)
    axes[0].legend(fontsize=8, loc="lower left", markerscale=1.5)
    ax = axes[6]
    xd, dag = diamond_example(n, alpha, rng)
    g = causal_tail_matrix(xd, k, tail="lower")
    labels = ["1", "2", "3", "4"]
    make_heatmap(ax, g, labels, cmap="pub_blues", vmin=0.5, vmax=1.0, cbar_label=r"$\hat\Gamma^L$ (hàng $\to$ cột)")
    ax.set_xticks(range(4), labels, fontsize=10)
    ax.set_yticks(range(4), labels, fontsize=10)
    anc = get_ancestors(dag)
    for i in range(4):
        for j in range(4):
            if i != j:
                ax.text(j, i, f"{g[i, j]:.2f}" + ("\n(tổ tiên)" if anc[i, j] else ""), ha="center",
                        va="center", fontsize=7, color="white" if g[i, j] > 0.85 else PALETTE["ink"])
    ax.set_title(r"Kim cương $1 \to \{2, 3\} \to 4$" + "\n" + r"$\hat\Gamma^L_{ij} \approx 1$ khi và chỉ khi i là tổ tiên của j",
                 fontsize=10)
    panel_label(ax, "g")
    ax = axes[7]
    ns = np.array([250, 500, 1000, 2000, 5000, 10000, 20000])
    for code, color in (("a-1", PALETTE["blue_main"]), ("d", PALETTE["violet"])):
        coefs = dict((c, v) for c, _, v in CONFIGURATIONS)[code]
        g12, g21 = [], []
        for m in ns:
            gm = np.mean([causal_tail_matrix(simulate_configuration(coefs, int(m), alpha, rng),
                                             int(np.floor(m ** 0.4)), tail="lower")[[0, 1], [1, 0]]
                          for _ in range(20)], axis=0)
            g12.append(gm[0])
            g21.append(gm[1])
        ax.plot(ns, g12, "o-", color=color, label=f"({code}) {G12}")
        ax.plot(ns, g21, "s--", color=color, label=f"({code}) {G21}")
    ax.axhline(1, color=PALETTE["ink"], lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"Cỡ mẫu n (k = $n^{0.4}$)")
    ax.set_ylabel(r"$\hat\Gamma^L$ (trung bình 20 lần)")
    ax.set_title(r"Hội tụ của $\hat\Gamma^L$ khi n tăng", fontsize=10)
    ax.legend(fontsize=7)
    panel_label(ax, "h")
    w.save_figure(fig, "E0a_configurations",
                  r"Hệ số đuôi nhân quả trái $\Gamma^L$ trong sáu cấu hình hai biến (Hình 1 bài báo) và DAG kim cương (Hình 2)")
    return table


@timed_step()
def stepE0_validation(writer: ReportWriter | None = None, ns: tuple[int, ...] = (250, 500, 1000, 2000, 4000),
                      p: int = 12, alphas: tuple[float, ...] = (1.5, 3.0, 4.5), n_reps: int = 20,
                      prob_connect: float = 0.3, seed: int = config.EASE_SEED,
                      n_jobs: int | None = None) -> pd.DataFrame:
    r"""SID và tỷ lệ đảo chiều tổ tiên của EASE theo n và $\alpha$ (giả định thoả): phải giảm về 0."""
    w = _w(writer)
    res = ex.run_consistency_experiment(ns, p, alphas, n_reps, prob_connect, seed, n_jobs)
    table = res.groupby(["alpha", "n"]).agg(inv_mean=("inv_ease", "mean"), inv_se=("inv_ease", "sem"),
                                            random_mean=("inv_random", "mean"),
                                            sid_mean=("sid_ease", "mean"), sid_se=("sid_ease", "sem"),
                                            sid_random=("sid_random", "mean")).reset_index()
    w.save_table(table, "E0_consistency", f"EASE trên dữ liệu thoả giả định (p={p}, {n_reps} lần/ô)")
    fig, axes = create_subplots(1, 2, figsize=(12, 4.2))
    for ax, col, se, rnd, ylab, letter in ((axes[0], "inv_mean", "inv_se", "random_mean",
                                            "Tỷ lệ quan hệ tổ tiên bị đảo chiều", "a"),
                                           (axes[1], "sid_mean", "sid_se", "sid_random", "SID chuẩn hoá", "b")):
        for alpha, c in zip(alphas, ALPHA_COLORS):
            sub = table[table["alpha"] == alpha]
            ax.errorbar(sub["n"], sub[col], yerr=1.96 * sub[se], fmt="o-", color=c, capsize=3,
                        label=r"Nhiễu $t(\alpha$ = " + f"{alpha:g})")
        ax.axhline(table[rnd].mean(), color=PALETTE["neutral_dark"], ls="--", lw=1)
        ax.text(ns[0], table[rnd].mean(), "thứ tự ngẫu nhiên", fontsize=8, color=PALETTE["neutral_dark"], va="bottom")
        ax.set_xscale("log")
        ax.set_xticks(list(ns), [str(n) for n in ns])
        ax.set_xlabel("Cỡ mẫu n")
        ax.set_ylabel(ylab)
        ax.set_ylim(bottom=-0.02)
        panel_label(ax, letter)
    axes[0].legend()
    axes[0].set_title("Tính nhất quán của EASE (k = n^0.4)")
    axes[1].set_title("Cùng thí nghiệm, đo bằng SID")
    w.save_figure(fig, "E0_consistency", "EASE hội tụ về thứ tự đúng khi mọi giả định thoả")
    return table


@timed_step()
def stepE0_k_exponent(writer: ReportWriter | None = None, ns: tuple[int, ...] = (500, 1000, 3000),
                      ps: tuple[int, ...] = (4, 7, 12), alphas: tuple[float, ...] = (1.5, 2.5, 3.5),
                      n_reps: int = 10, cache: bool = True, seed: int = config.EASE_SEED,
                      n_jobs: int | None = None) -> pd.DataFrame:
    r"""Hình 3 bài báo: SID của EASE theo số mũ $\nu$ của $k = \lfloor n^{\nu} \rfloor$, theo $\alpha$, n, p."""
    w = _w(writer)
    spec = {"ns": ns, "ps": ps, "alphas": alphas, "nus": NUS, "reps": n_reps, "seed": seed, "v": 2}
    res = cached_frame("ease_kexp", spec, lambda: bm.run_k_exponent_sweep(ns, ps, alphas, NUS, n_reps, seed, n_jobs),
                       CACHE_VERSION, cache and config.RUN.cache)
    table = bm.summarize_sid(res, ["alpha", "n", "p", "nu"])
    best = (table.loc[table.groupby(["alpha", "n", "p"])["sid_mean"].idxmin()]
            [["alpha", "n", "p", "nu", "sid_mean"]].rename(columns={"nu": "nu_tot_nhat"}))
    w.save_table(table, "E0b_k_exponent", r"SID chuẩn hoá của EASE theo $\nu$ ($k = \lfloor n^{\nu} \rfloor$), " + f"{n_reps} lần/ô")
    w.save_table(best, "E0b_best_exponent", r"$\nu$ cho SID nhỏ nhất theo ($\alpha$, n, p)")
    fig, axes = create_subplots(len(alphas), len(ns), figsize=(4.4 * len(ns), 3.3 * len(alphas)),
                                sharex=True, sharey=True)
    p_colors = dict(zip(ps, [PALETTE["teal"], PALETTE["blue_main"], PALETTE["violet"], PALETTE["red_strong"]]))
    for r, alpha in enumerate(alphas):
        for c, n in enumerate(ns):
            ax = axes[r * len(ns) + c]
            for p in ps:
                sub = table[(table["alpha"] == alpha) & (table["n"] == n) & (table["p"] == p)]
                ax.plot(sub["nu"], sub["sid_mean"], "o-", ms=3, color=p_colors[p], label=f"p = {p}")
            ax.axvline(0.4, color=PALETTE["neutral_dark"], ls="--", lw=1)
            ax.set_title(r"$\alpha$ = " + f"{alpha:g}, n = {n}", fontsize=10)
            if r == len(alphas) - 1:
                ax.set_xlabel(NU_LABEL)
            if c == 0:
                ax.set_ylabel("SID chuẩn hoá")
    axes[0].legend(fontsize=8)
    w.save_figure(fig, "E0b_k_exponent", r"SID của EASE theo số mũ $\nu$ của k (Hình 3 bài báo); đường đứt: $\nu = 0.4$")
    return table


@timed_step()
def stepE0_methods(writer: ReportWriter | None = None, ns: tuple[int, ...] = (500, 1000, 3000),
                   ps: tuple[int, ...] = (4, 7, 12), alpha: float = 1.5, n_reps: int = 20,
                   cache: bool = True, seed: int = config.EASE_SEED, tag: str = "",
                   n_jobs: int | None = None) -> pd.DataFrame:
    """Hình 4 bài báo: SID của EASE và các phương pháp khác trong bốn thiết lập."""
    w = _w(writer)
    spec = {"ns": ns, "ps": ps, "alpha": alpha, "reps": n_reps, "seed": seed,
            "settings": list(bm.SETTINGS), "methods": list(bm.METHODS), "v": 2}
    res = cached_frame("ease_methods", spec,
                       lambda: bm.run_method_benchmark(ns, ps, alpha, n_reps, seed=seed, n_jobs=n_jobs),
                       CACHE_VERSION, cache and config.RUN.cache)
    table = bm.summarize_sid(res, ["setting", "n", "p", "method"])
    name = f"E0c_methods{tag}"
    w.save_table(table, name, f"SID chuẩn hoá theo phương pháp, thiết lập, n, p (nhiễu t({alpha:g}), {n_reps} lần)")
    settings = list(bm.SETTINGS)
    fig, axes = create_subplots(len(settings), len(ns), figsize=(4.4 * len(ns), 3.1 * len(settings)),
                                sharex=True, sharey=True)
    for r, s in enumerate(settings):
        for c, n in enumerate(ns):
            ax = axes[r * len(ns) + c]
            for m in bm.METHODS:
                sub = table[(table["setting"] == s) & (table["n"] == n) & (table["method"] == m)]
                ax.errorbar(sub["p"], sub["sid_mean"], yerr=sub["sid_se"], fmt="o", ms=3.5, capsize=2,
                            color=METHOD_COLORS[m], label=bm.METHOD_VI[m],
                            ls="--" if m == "random" else "-")
            ax.set_xticks(list(ps))
            ax.set_title(f"{bm.SETTING_VI[s]}, n = {n}", fontsize=9.5)
            if r == len(settings) - 1:
                ax.set_xlabel("Số biến p")
            if c == 0:
                ax.set_ylabel("SID chuẩn hoá")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(bm.METHODS), bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.08)
    w.save_figure(fig, name, f"So sánh phương pháp theo SID, nhiễu t({alpha:g}) (Hình 4 bài báo)")
    return table
