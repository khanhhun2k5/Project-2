r"""(C5) So sánh CGEASE với các phương pháp cơ sở: dữ liệu thật (không có đáp án) và Monte Carlo có ground truth.

Monte Carlo (``run_cgease_montecarlo``): SCM tuyến tính nhiễu $t_\nu$ $\times$ GARCH(1,1) $\times$ kiểm duyệt (``simulate_censored_garch_scm``);
mỗi lần lặp lọc lại toàn bộ GARCH (bất định của bộ lọc được tính, khác với bootstrap có điều kiện trên dữ liệu thật).
"""
from __future__ import annotations

import hashlib
import inspect
import time
import warnings

import numpy as np
import pandas as pd
from scipy import special

from .. import config
from ..causal import benchmark as bm
from ..causal.ease import (
    ancestral_inversion_rate,
    causal_tail_matrix,
    compute_ancestral_distance,
    compute_caus_order,
    ease,
    order_agreement,
)
from ..causal.sem_regression import edge_metrics, fit_ordered_sem, oos_r2
from ..causal.sid import complete_dag_from_order, sid_order, structural_intervention_distance
from ..causal.simulation import simulate_censored_garch_scm
from ..causal.tail_recovery import tail_constants, theoretical_gamma
from ..core.cache import cached_frame
from ..core.logging import timed_step
from ..core.parallel import pmap, spawn_seeds
from ..filtering import DISTS, fit_garch_panel
from ..plotting import PALETTE, create_subplots, make_heatmap, panel_label
from ..reporting import ReportWriter
from .common import CGEASE_CACHE_VERSION, GAMMA_VMAX, GAMMA_VMIN, METHOD_COLORS, METHOD_VI, _w, limits
from .steps_filter import left_tail_score

SCENARIOS: dict[str, dict[str, object]] = {
    "no_censor": {"censor": False, "target_vol": 0.02},
    "censor_7pct": {"censor": True, "target_vol": 0.02},
    "censor_7pct_highvol": {"censor": True, "target_vol": 0.03},
}
SCENARIO_VI = {"no_censor": "Không kiểm duyệt", "censor_7pct": r"Kiểm duyệt $\pm 6.75\%$",
               "censor_7pct_highvol": r"Kiểm duyệt, biến động cao"}
DAG_METHODS = ("ica_lingam", "pairwise_lingam", "rank_pc", "random")
BETA_METHODS = ("ols", "ridge", "lasso")
BETA_FITTED = ("cgease_tail", "ease_oracle")          # phương pháp có thứ tự dùng để ước lượng B
NOISE_DF = 3.0


# ===========================================================================
# Đáp án lý thuyết của mô phỏng
# ===========================================================================

def student_t_tail_constant(nu: float) -> float:
    r"""$c$ trong $P(T_\nu > x) \sim c\,x^{-\nu}$: $c = \frac{1}{\nu}\frac{\Gamma(\frac{\nu+1}{2})\nu^{(\nu+1)/2}}{\sqrt{\pi\nu}\Gamma(\nu/2)}$."""
    k = np.exp(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2)) * nu ** ((nu + 1) / 2) / np.sqrt(np.pi * nu)
    return float(k / nu)


def true_noise_scales(b_true: np.ndarray, nu: float) -> np.ndarray:
    r"""Thang $d_h$ của nhiễu sau chuẩn hoá: $\varepsilon^*_h=\varepsilon_h/d_h$ với $\operatorname{Var}Z_j=1$, tức
    $\sum_h A_{hj}^2\operatorname{Var}(\varepsilon^*_h)=1$ giải theo $\operatorname{Var}(\varepsilon^*)$, $d_h=\sqrt{\frac{\nu}{\nu-2}/\operatorname{Var}\varepsilon^*_h}$."""
    A = np.linalg.inv(np.eye(b_true.shape[0]) - b_true)
    var_star = np.linalg.solve((A * A).T, np.ones(b_true.shape[0]))
    return np.sqrt(nu / (nu - 2.0) / var_star)


def true_tail_constants(b_true: np.ndarray, nu: float) -> np.ndarray:
    r"""Hằng số đuôi (đối xứng) của $\varepsilon^*_h$: $c_h=c_t(\nu)\,d_h^{-\nu}$ ($\alpha=\nu$)."""
    return student_t_tail_constant(nu) * true_noise_scales(b_true, nu) ** (-nu)


# ===========================================================================
# Monte Carlo
# ===========================================================================

def _std(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def _fit_z(x: pd.DataFrame, lower: float | None, upper: float | None, dist: str):
    t0 = time.perf_counter()
    fits = fit_garch_panel(x, lower, upper, dist, n_jobs=1)
    z = pd.concat([f.std_resid for f in fits.values()], axis=1)
    return fits, z, time.perf_counter() - t0


def ancestral_tau(dag: np.ndarray, order: np.ndarray) -> float:
    r"""Kendall $\tau$ chỉ trên các cặp có quan hệ tổ tiên trong DAG thật: $1-2\,r$ với $r$ = tỷ lệ cặp (tổ tiên, hậu duệ)
    bị đảo. Không phụ thuộc vào việc chọn một thứ tự topo cụ thể (DAG có nhiều thứ tự topo hợp lệ). NaN nếu DAG không có cạnh."""
    return 1.0 - 2.0 * ancestral_inversion_rate(dag, order)


def _order_metrics(true_dag: np.ndarray, order: np.ndarray | None, dag: np.ndarray | None) -> dict:
    r"""SID chuẩn hoá, ancestral distance và $\tau$ trên cặp tổ tiên (NaN nếu DAG có chu trình / không có thứ tự)."""
    out = {"sid": np.nan, "ancestral": np.nan, "anc_tau": np.nan}
    if dag is not None:
        out["sid"] = structural_intervention_distance(true_dag, dag, normalize=True)
        try:
            order = compute_caus_order(dag)
        except ValueError:
            order = None
    else:
        out["sid"] = sid_order(true_dag, order, normalize=True)
    if order is not None:
        out["ancestral"] = compute_ancestral_distance(true_dag, order)
        out["anc_tau"] = ancestral_tau(true_dag, order)
    return out


def _beta_and_gamma(zhat: pd.DataFrame, order: np.ndarray, b_true: np.ndarray, c_true: np.ndarray, k: int,
                    with_gamma: bool) -> dict[str, float]:
    row: dict[str, float] = {}
    lasso_fit = None
    for m in BETA_METHODS:
        fit = fit_ordered_sem(zhat, order, m, lam="cv", rule="1se")
        em = edge_metrics(fit.B.to_numpy(), b_true)
        row[f"mse_{m}"], row[f"f1_{m}"] = em["mse"], em["f1"]
        if m == "lasso":
            row["precision_lasso"], row["recall_lasso"] = em["precision"], em["recall"]
            lasso_fit = fit
    if with_gamma:
        p = b_true.shape[0]
        th_true = theoretical_gamma(b_true, c_true, c_true, NOISE_DF)
        tails = tail_constants(lasso_fit.residuals)
        th_hat = theoretical_gamma(lasso_fit.B.to_numpy(), tails["c_lower"].to_numpy(), tails["c_upper"].to_numpy(),
                                   float(tails.attrs["alpha"]),
                                   alpha_h=tails[["alpha_lower", "alpha_upper"]].to_numpy(), dominant_only=True)
        off = ~np.eye(p, dtype=bool)
        emp = causal_tail_matrix(zhat, k)
        row["gamma_err_theory"] = float(np.mean(np.abs(th_hat[off] - th_true[off])))
        row["gamma_err_emp"] = float(np.mean(np.abs(emp[off] - th_true[off])))
    return row


def _mc_rep(scenario: str, rep: int, ss: np.random.SeedSequence, n: int, p: int) -> list[dict]:
    """Một lần lặp Monte Carlo (hàm cấp module để ``pmap``): trả một dòng mỗi phương pháp."""
    spec = SCENARIOS[scenario]
    rng = np.random.default_rng(ss)
    bounds = limits() if spec["censor"] else None
    s = simulate_censored_garch_scm(n, p, rng, noise_df=NOISE_DF, limits=bounds, target_vol=float(spec["target_vol"]))
    names = [f"X{j + 1}" for j in range(p)]
    x = pd.DataFrame(s.x_obs, columns=names)
    c_true = true_tail_constants(s.b_true, NOISE_DF)
    k = int(np.floor(n ** 0.4))
    lo, hi = bounds if bounds else (None, None)
    cens_fits, z_cens, secs = {}, {}, {}
    plain_z, plain_secs = {}, {}
    for d in DISTS:
        cens_fits[d], z_cens[d], secs[d] = _fit_z(x, lo, hi, d)
        if bounds:
            _, plain_z[d], plain_secs[d] = _fit_z(x, None, None, d)
    bic = {c: min(DISTS, key=lambda d: cens_fits[d][c].bic) for c in names}
    z_bic = pd.concat([z_cens[bic[c]][c] for c in names], axis=1)
    tail = {c: max(DISTS, key=lambda d: left_tail_score(cens_fits[d][c], x[c].to_numpy())) for c in names}
    z_tail = pd.concat([z_cens[tail[c]][c] for c in names], axis=1)
    z_methods: dict[str, tuple[pd.DataFrame, float]] = {f"cgease_{d}": (z_cens[d], secs[d]) for d in DISTS}
    z_methods["cgease_tail"] = (z_tail, sum(secs.values()))
    z_methods["cgease_bic"] = (z_bic, sum(secs.values()))
    z_methods |= {f"plain_{d}": (plain_z[d], plain_secs[d]) for d in plain_z}
    z_methods["ease_x"] = (x, 0.0)
    z_methods["ease_oracle"] = (pd.DataFrame(s.z, columns=names), 0.0)
    rows = []
    base = {"scenario": scenario, "rep": rep, "censor_rate": float(s.censored.mean()),
            "dag_id": hashlib.md5(np.ascontiguousarray(s.dag).tobytes()).hexdigest()[:10]}
    for method, (zdf, filt_secs) in z_methods.items():
        t0 = time.perf_counter()
        order = ease(zdf).order
        row = {**base, "method": method, **_order_metrics(s.dag, order, None)}
        if method in BETA_FITTED:
            row |= _beta_and_gamma(zdf, order, s.b_true, c_true, k, with_gamma=method == "cgease_tail")
        row["seconds"] = filt_secs + time.perf_counter() - t0
        rows.append(row)
    zs = _std(z_tail.to_numpy())
    base_seed = int(ss.generate_state(1)[0])
    for m_idx, method in enumerate(DAG_METHODS):
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dag = bm.METHODS[method](zs, np.random.default_rng(np.random.SeedSequence([base_seed, 99, m_idx])))
            met = _order_metrics(s.dag, None, dag)
        except Exception:                                       # noqa: BLE001 — phương pháp lỗi: ghi NaN
            met = {"sid": np.nan, "ancestral": np.nan, "anc_tau": np.nan}
        rows.append({**base, "method": method, **met, "seconds": time.perf_counter() - t0})
    return rows


def _sim_defaults() -> dict[str, object]:
    """Tham số mặc định của ``simulate_censored_garch_scm`` (thuộc khoá đệm: đổi mặc định thì đệm đổi)."""
    params = inspect.signature(simulate_censored_garch_scm).parameters
    return {k: params[k].default for k in ("prob_connect", "coef", "positive", "garch")}


def mc_spec(scenarios: tuple[str, ...], n_reps: int, n: int, p: int, seed: int) -> dict[str, object]:
    r"""Mọi tham số ảnh hưởng kết quả Monte Carlo (khoá đệm): kịch bản được chọn và nội dung của chúng, ngưỡng kiểm duyệt
    ``limits()``, bậc tự do nhiễu, tập phân phối / phương pháp, tham số mô phỏng, kích thước, hạt giống và kiểu ghép cặp."""
    unknown = set(scenarios) - set(SCENARIOS)
    if unknown:
        raise ValueError(f"kịch bản không tồn tại: {sorted(unknown)}")
    return {"scenarios": list(scenarios), "scenario_params": {sc: SCENARIOS[sc] for sc in scenarios},
            "limits": list(limits()), "noise_df": NOISE_DF, "dists": list(DISTS), "dag_methods": list(DAG_METHODS),
            "beta_methods": list(BETA_METHODS), "beta_fitted": list(BETA_FITTED), "sim": _sim_defaults(),
            "n_reps": n_reps, "n": n, "p": p, "seed": seed, "k_exponent": 0.4, "pairing": "crn_per_rep"}


def run_cgease_montecarlo(scenarios: tuple[str, ...] = ("no_censor", "censor_7pct"), n_reps: int = 30, n: int = 2000,
                          p: int = 6, seed: int = config.CGEASE_SEED, n_jobs: int | None = None,
                          use_cache: bool | None = None) -> pd.DataFrame:
    r"""Monte Carlo có đáp án: ``n_reps`` mẫu mỗi kịch bản; trả bảng dài (kịch bản, lần lặp, phương pháp, thước đo).

    GHÉP CẶP (common random numbers): lần lặp ``r`` dùng CÙNG ``SeedSequence`` ở mọi kịch bản, nên cùng DAG, hệ số, nhiễu
    $\varepsilon$ và tham số GARCH; các kịch bản chỉ khác ``limits`` / ``target_vol``. Nhờ vậy hiệu giữa kịch bản theo từng
    lần lặp (``paired_scenario_effect``) có phương sai nhỏ hơn nhiều so với so sánh hai mẫu độc lập.

    Thước đo: SID chuẩn hoá, ancestral distance, $\tau$ chỉ trên các cặp tổ tiên của DAG thật (``anc_tau``), thời gian; với
    CGEASE-đuôi và EASE trên $Z$ thật còn có MSE / F1 của $\hat B$ (OLS, Ridge, Lasso-CV 1SE theo $\hat\pi$); với CGEASE-đuôi có
    thêm sai số $\Gamma$ lý thuyết ước lượng và thực nghiệm so với $\Gamma^\mathrm{theory}$ của mô hình thật. Đệm theo
    ``mc_spec`` (gồm cả ``limits()`` và nội dung kịch bản)."""
    spec = mc_spec(scenarios, n_reps, n, p, seed)
    want = set(scenarios)

    def compute() -> pd.DataFrame:
        seeds = spawn_seeds(seed, n_reps)          # một hạt giống mỗi lần lặp, dùng chung cho mọi kịch bản
        tasks = [(sc, r, seeds[r], n, p) for sc in scenarios for r in range(n_reps)]
        return pd.DataFrame([row for rows in pmap(_mc_rep, tasks, n_jobs) for row in rows])

    def valid(f: pd.DataFrame) -> bool:
        return ({"scenario", "rep", "method", "sid", "ancestral", "anc_tau", "dag_id"} <= set(f.columns)
                and set(f["scenario"]) == want and bool((f.groupby("scenario")["rep"].nunique() == n_reps).all()))

    return cached_frame("cgease_mc", spec, compute, CGEASE_CACHE_VERSION, enabled=use_cache, validate=valid)


def paired_scenario_effect(df: pd.DataFrame, ref: str = "no_censor",
                           metrics: tuple[str, ...] = ("sid", "ancestral", "anc_tau")) -> pd.DataFrame:
    r"""Hiệu GHÉP CẶP theo lần lặp: (kịch bản $-$ ``ref``) của từng thước đo, theo phương pháp: trung bình, SE, số cặp."""
    rows = []
    for sc in sorted(set(df["scenario"]) - {ref}):
        a = df[df["scenario"] == sc].set_index(["method", "rep"])
        b = df[df["scenario"] == ref].set_index(["method", "rep"])
        for m in metrics:
            d = (a[m] - b[m]).dropna()
            for method, g in d.groupby(level="method"):
                rows.append({"scenario": sc, "ref": ref, "method": method, "metric": m, "diff_mean": float(g.mean()),
                             "diff_se": float(g.sem()) if len(g) > 1 else np.nan, "n_pairs": int(len(g))})
    return pd.DataFrame(rows)


def paired_vs_method(df: pd.DataFrame, ref_method: str = "cgease_tail",
                     metrics: tuple[str, ...] = ("sid", "ancestral", "anc_tau")) -> pd.DataFrame:
    r"""Trong từng kịch bản, hiệu ghép cặp theo lần lặp: (phương pháp $-$ ``ref_method``) cùng DAG và cùng dữ liệu."""
    rows = []
    for sc, g in df.groupby("scenario"):
        ref = g[g["method"] == ref_method].set_index("rep")
        for method, h in g.groupby("method"):
            if method == ref_method:
                continue
            h = h.set_index("rep")
            for m in metrics:
                d = (h[m] - ref[m]).dropna()
                rows.append({"scenario": sc, "ref_method": ref_method, "method": method, "metric": m,
                             "diff_mean": float(d.mean()) if len(d) else np.nan,
                             "diff_se": float(d.sem()) if len(d) > 1 else np.nan, "n_pairs": int(len(d))})
    return pd.DataFrame(rows)


# ===========================================================================
# Dữ liệu thật
# ===========================================================================

REAL_METHODS = ("cgease_tail", "plain_t", "ease_x", "ica_lingam", "pairwise_lingam", "rank_pc", "random")


def _real_orders(variants: dict[str, pd.DataFrame], dags: dict[str, np.ndarray]) -> dict[str, np.ndarray | None]:
    orders: dict[str, np.ndarray | None] = {"cgease_tail": ease(variants["cg_tail"]).order}
    if "plain_t" in variants:
        orders["plain_t"] = ease(variants["plain_t"]).order
    orders["ease_x"] = ease(variants["raw_X"]).order
    for m in DAG_METHODS:
        dag = dags.get(m)
        try:
            orders[m] = compute_caus_order(dag) if dag is not None else None
        except ValueError:                                         # DAG có chu trình (Rank PC chỉ giữ cạnh có hướng)
            orders[m] = None
    return orders


@timed_step()
def stepC5_real_baselines(variants: dict[str, pd.DataFrame], writer: ReportWriter | None = None, n_boot: int = 30,
                          seed: int = config.CGEASE_SEED, n_jobs: int | None = None) -> dict[str, object]:
    r"""Các phương pháp trên dữ liệu thật (không có DAG đúng): SID giữa các DAG, Kendall $\tau$, độ ổn định bootstrap và
    $R^2$ ngoài mẫu của Lasso theo thứ tự (C5a–C5c). LiNGAM / Rank PC / ngẫu nhiên chạy trên $\hat Z$ của CGEASE-đuôi trái."""
    w = _w(writer)
    z = variants["cg_tail"]
    base = bm.real_data_baselines(z, n_boot=n_boot, seed=seed, n_jobs=n_jobs)
    raw = bm.real_data_baselines(variants["raw_X"], methods=("ease",), n_boot=n_boot, seed=seed, n_jobs=n_jobs)
    orders = _real_orders(variants, base["dags"])
    ref = orders["cgease_tail"]
    ref_dag = complete_dag_from_order(ref)
    stab = base["stability"].groupby("method")["sid_vs_full"].agg(["mean", "sem"])
    stab_x = raw["stability"].groupby("method")["sid_vs_full"].agg(["mean", "sem"])
    rows = []
    for m in REAL_METHODS:
        o = orders.get(m)
        if m == "cgease_tail":
            key, stat = "ease", stab
        elif m == "ease_x":
            key, stat = "ease", stab_x
        else:
            key, stat = m, stab
        row = {"method": m, "ten": METHOD_VI[m], "co_thu_tu": o is not None,
               "tau_vs_cgease": order_agreement(o, ref) if o is not None else np.nan,
               "sid_vs_cgease": sid_order(ref_dag, o) if o is not None else np.nan,
               "sid_bootstrap": float(stat["mean"].get(key, np.nan)), "sid_bootstrap_se": float(stat["sem"].get(key, np.nan))}
        if o is not None:
            r2 = oos_r2(z, o, methods=("lasso",), n_splits=5, rule="1se")["lasso"]
            row["oos_r2_lasso"] = float(r2.mean())
        else:
            row["oos_r2_lasso"] = np.nan
        rows.append(row)
    tab = pd.DataFrame(rows)
    w.save_table(tab, "C5c_tau_baselines",
                 r"Các phương pháp trên dữ liệu thật: Kendall $\tau$ và SID so với CGEASE (đuôi trái), SID bootstrap (thấp = ổn định) "
                 r"và $R^2$ ngoài mẫu trung bình của Lasso theo thứ tự")
    sb = base["sid_between"]
    keys = list(sb.index)
    names_vi = {"ease": METHOD_VI["cgease_tail"], **{m: METHOD_VI[m] for m in DAG_METHODS}}
    fig, axes = create_subplots(1, 2, figsize=(14.5, 5.8))
    make_heatmap(axes[0], sb.to_numpy(), None, cmap="pub_violets", vmin=0, vmax=1, cbar_label="SID chuẩn hoá", annotate=True,
                 annot_fontsize=9)
    labs = [names_vi.get(k, k) for k in keys]
    axes[0].set_xticks(range(len(keys)), labs, rotation=35, ha="right", fontsize=9)
    axes[0].set_yticks(range(len(keys)), labs, fontsize=9)
    axes[0].set_xlabel("DAG ước lượng")
    axes[0].set_ylabel("DAG tham chiếu")
    axes[0].set_title(r"SID giữa các phương pháp (trên $\hat Z$ của CGEASE-đuôi trái)")
    panel_label(axes[0], "a")
    have = [m for m in REAL_METHODS if orders.get(m) is not None]
    tau = np.array([[order_agreement(orders[a], orders[b]) for b in have] for a in have])
    make_heatmap(axes[1], tau, None, cmap="pub_div", vmin=-1, vmax=1, cbar_label=r"Kendall $\tau$", annotate=True, annot_fontsize=9)
    labs = [METHOD_VI[m] for m in have]
    axes[1].set_xticks(range(len(have)), labs, rotation=35, ha="right", fontsize=9)
    axes[1].set_yticks(range(len(have)), labs, fontsize=9)
    axes[1].set_title("Đồng thuận thứ tự")
    panel_label(axes[1], "b")
    w.save_figure(fig, "C5a_sid_giua_phuong_phap", r"Khác biệt giữa các phương pháp trên dữ liệu thật: (a) SID chuẩn hoá, (b) Kendall $\tau$ của thứ tự")
    fig, axes = create_subplots(1, 2, figsize=(14, 5.0))
    t2 = tab.set_index("method")
    x = np.arange(len(tab))
    axes[0].bar(x, tab["sid_bootstrap"], yerr=2 * tab["sid_bootstrap_se"].fillna(0), color=[METHOD_COLORS[m] for m in tab["method"]],
                edgecolor=PALETTE["ink"], capsize=3)
    axes[0].set_xticks(x, [METHOD_VI[m] for m in tab["method"]], rotation=35, ha="right", fontsize=9)
    axes[0].set_ylabel(r"SID chuẩn hoá (bootstrap vs đầy đủ) $\pm$ 2SE")
    axes[0].set_title("Độ ổn định của DAG ước lượng (thấp = ổn định)")
    panel_label(axes[0], "a")
    axes[1].bar(x, tab["oos_r2_lasso"].fillna(0), color=[METHOD_COLORS[m] for m in tab["method"]], edgecolor=PALETTE["ink"])
    axes[1].set_xticks(x, [METHOD_VI[m] for m in tab["method"]], rotation=35, ha="right", fontsize=9)
    axes[1].set_ylabel(r"$R^2$ ngoài mẫu trung bình (Lasso, các nút có cha)")
    axes[1].set_title(r"$R^2$ ngoài mẫu theo thứ tự (không kiểm chứng chiều)")
    panel_label(axes[1], "b")
    w.save_figure(fig, "C5b_on_dinh_bootstrap",
                  r"Ổn định bootstrap khối của DAG (a) và $R^2$ ngoài mẫu của hồi quy theo thứ tự của từng phương pháp (b)")
    return {"table": tab, "orders": orders, "base": base, "raw": raw, "tau": pd.DataFrame(tau, index=have, columns=have)}


# ===========================================================================
# Monte Carlo: báo cáo
# ===========================================================================

def _grouped_box(ax, df: pd.DataFrame, value: str, methods: list[str], scenarios: list[str]) -> None:
    r"""Hộp theo phương pháp x kịch bản; chồng điểm từng lần lặp (jitter) và dấu trung bình (hình thoi) để thấy cả các hộp
    sụp về 0; trục dưới $-0.02$ để giá trị 0 không nằm sát khung."""
    width = 0.8 / len(scenarios)
    hatches = ["", "//", ".."]
    rng = np.random.default_rng(0)
    for k, sc in enumerate(scenarios):
        data = [df[(df["method"] == m) & (df["scenario"] == sc)][value].dropna().to_numpy() for m in methods]
        pos = np.arange(len(methods)) + (k - (len(scenarios) - 1) / 2) * width
        bp = ax.boxplot([d if d.size else [np.nan] for d in data], positions=pos, widths=width * 0.9, patch_artist=True,
                        showfliers=False, medianprops={"color": PALETTE["ink"], "lw": 1.6})
        for patch, m in zip(bp["boxes"], methods):
            patch.set(facecolor=METHOD_COLORS[m], alpha=0.35, hatch=hatches[k % 3], edgecolor=PALETTE["ink"])
        for x0, d, m in zip(pos, data, methods):
            if d.size:
                ax.scatter(x0 + rng.uniform(-0.3, 0.3, d.size) * width, d, s=9, color=METHOD_COLORS[m], alpha=0.7,
                           edgecolor="none", zorder=3)
                ax.scatter([x0], [d.mean()], marker="D", s=34, color="white", edgecolor=PALETTE["ink"], zorder=4)
    ax.set_xticks(np.arange(len(methods)), [METHOD_VI[m] for m in methods], rotation=40, ha="right", fontsize=9)
    ax.set_ylim(bottom=-0.02)


@timed_step()
def stepC5_montecarlo(writer: ReportWriter | None = None, n_reps: int = 30, p: int = 6, n: int = 2000,
                      scenarios: tuple[str, ...] = ("no_censor", "censor_7pct"), seed: int = config.CGEASE_SEED,
                      n_jobs: int | None = None, use_cache: bool | None = None) -> dict[str, object]:
    r"""Monte Carlo có ground truth: SID, ancestral distance, $\hat B$, sai số $\Gamma$ và thời gian (C5d–C5i)."""
    w = _w(writer)
    df = run_cgease_montecarlo(scenarios, n_reps, n, p, seed, n_jobs, use_cache)
    scs = [s for s in scenarios if s in set(df["scenario"])]
    order_methods = [m for m in METHOD_VI if m in set(df["method"])]
    metrics = [c for c in ("sid", "ancestral", "anc_tau", "seconds") if c in df]
    g = df.groupby(["scenario", "method"])[metrics]
    summary = pd.concat({"mean": g.mean(), "se": g.sem()}, axis=1)
    summary.columns = [f"{b}_{a}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary["ten"] = summary["method"].map(METHOD_VI)
    w.save_table(summary, "C5h_mc_tom_tat",
                 rf"Monte Carlo ({n_reps} lần lặp, $p={p}$, $n={n}$): trung bình và sai số chuẩn của SID, ancestral distance, "
                 r"$\tau$ trên các cặp tổ tiên của DAG thật và thời gian chạy theo kịch bản và phương pháp")
    time_tab = df.pivot_table(index="method", columns="scenario", values="seconds", aggfunc="mean").reset_index()
    w.save_table(time_tab, "C5i_thoi_gian", "Thời gian chạy trung bình (giây) mỗi lần lặp; CGEASE gồm cả thời gian lọc GARCH")
    paired = pd.concat([paired_scenario_effect(df).assign(kind="kich_ban_tru_goc"),
                        paired_vs_method(df).assign(kind="phuong_phap_tru_cgease_tail")], ignore_index=True)
    w.save_table(paired, "C5k_mc_ghep_cap",
                 rf"Hiệu GHÉP CẶP theo lần lặp ({n_reps} cặp; cùng DAG, hệ số, nhiễu giữa các kịch bản): kịch bản $-$ không kiểm duyệt, "
                 r"và phương pháp $-$ CGEASE (đuôi trái) trong cùng kịch bản; trung bình $\pm$ SE")
    for value, name, ylab, cap in (
            ("sid", "C5d_mc_sid", "SID chuẩn hoá với DAG đúng", "SID chuẩn hoá của các phương pháp"),
            ("ancestral", "C5e_mc_ancestral", "Ancestral distance (tỷ lệ cặp tổ tiên bị đảo)",
             "Ancestral distance của các phương pháp (chỉ phương pháp cho thứ tự toàn phần hoặc DAG không chu trình)")):
        fig, axes = create_subplots(1, 1, figsize=(13.5, 5.2))
        _grouped_box(axes[0], df, value, order_methods, scs)
        axes[0].set_ylabel(ylab)
        axes[0].set_xlabel(r"Phương pháp (chấm: từng lần lặp, hình thoi: trung bình)")
        for hatch, sc in zip(["", "//", ".."], scs):
            axes[0].bar(np.nan, np.nan, color="white", edgecolor=PALETTE["ink"], hatch=hatch, label=SCENARIO_VI[sc])
        axes[0].legend(fontsize=9, loc="upper left")
        panel_label(axes[0], "a")
        w.save_figure(fig, name, rf"{cap} ({n_reps} lần lặp, $p={p}$, $n={n}$); mẫu hình: kịch bản")
    pe = paired[(paired["kind"] == "kich_ban_tru_goc") & (paired["metric"] == "ancestral")]
    pm = paired[(paired["kind"] == "phuong_phap_tru_cgease_tail") & (paired["metric"] == "ancestral")
                & (paired["scenario"] == scs[-1])]
    if len(pe) and len(pm):
        fig, axes = create_subplots(1, 2, figsize=(14.5, 5.2))
        for ax, tab_, letter, xlab in (
                (axes[0], pe, "a", rf"Ancestral distance: ({SCENARIO_VI[scs[-1]]}) $-$ ({SCENARIO_VI[scs[0]]}), ghép cặp"),
                (axes[1], pm, "b", rf"Ancestral distance: phương pháp $-$ CGEASE (đuôi trái), {SCENARIO_VI[scs[-1]]}")):
            t = tab_[tab_["scenario"] == scs[-1]].sort_values("diff_mean")
            y = np.arange(len(t))
            ax.errorbar(t["diff_mean"], y, xerr=2 * t["diff_se"].fillna(0), fmt="o", ms=6, capsize=3, color=PALETTE["ink"],
                        ecolor=PALETTE["neutral_dark"])
            for yi, m in zip(y, t["method"]):
                ax.plot(t.loc[t["method"] == m, "diff_mean"], [yi], "o", ms=8, color=METHOD_COLORS[m], zorder=5)
            ax.axvline(0.0, color=PALETTE["ink"], ls="--", lw=1)
            ax.set_yticks(y, [METHOD_VI[m] for m in t["method"]], fontsize=9)
            ax.set_xlabel(xlab)
            ax.set_ylabel("Phương pháp")
            panel_label(ax, letter)
        w.save_figure(fig, "C5k_mc_ghep_cap",
                      rf"Hiệu ghép cặp theo lần lặp ({n_reps} cặp), trung bình $\pm$ 2SE: (a) tác động của kiểm duyệt lên từng phương pháp, "
                      r"(b) chênh lệch so với CGEASE (đuôi trái) trên cùng dữ liệu")
    fig, axes = create_subplots(1, 2, figsize=(13.5, 4.8))
    bm_ = [m for m in BETA_FITTED if m in set(df["method"])]
    for ax, key, ylab, letter in ((axes[0], "mse", r"MSE của $\hat B$ ($\|\hat B-B\|_F^2/p^2$)", "a"),
                                  (axes[1], "f1", "F1 của tập cạnh", "b")):
        width = 0.8 / (len(bm_) * len(scs))
        for a, m in enumerate(bm_):
            for b, sc in enumerate(scs):
                sub = df[(df["method"] == m) & (df["scenario"] == sc)]
                vals = [sub[f"{key}_{bt}"].mean() for bt in BETA_METHODS]
                errs = [sub[f"{key}_{bt}"].sem() if len(sub) > 1 else 0.0 for bt in BETA_METHODS]
                off = (a * len(scs) + b - (len(bm_) * len(scs) - 1) / 2) * width
                ax.bar(np.arange(len(BETA_METHODS)) + off, vals, width, yerr=np.nan_to_num(errs), color=METHOD_COLORS[m],
                       hatch=["", "//", ".."][b % 3], edgecolor=PALETTE["ink"], capsize=2,
                       label=f"{METHOD_VI[m]} — {SCENARIO_VI[sc]}")
        ax.set_xticks(np.arange(len(BETA_METHODS)), ["OLS", "Ridge", "Lasso"])
        ax.set_ylabel(ylab)
        panel_label(ax, letter)
    axes[0].legend(fontsize=7)
    w.save_figure(fig, "C5f_mc_beta", r"Ước lượng $\hat B$ theo thứ tự ước lượng: (a) MSE, (b) F1 của tập cạnh")
    fig, axes = create_subplots(1, 1, figsize=(7.8, 4.8))
    ax = axes[0]
    gdf = df[df["method"] == "cgease_tail"]
    width = 0.8 / 2
    for a, (col, lab, color) in enumerate((("gamma_err_theory", r"$|\hat\Gamma^{\mathrm{theory}}-\Gamma^{\mathrm{theory}}_{\mathrm{true}}|$", PALETTE["blue_main"]),
                                           ("gamma_err_emp", r"$|\hat\Gamma^L(\hat Z)-\Gamma^{\mathrm{theory}}_{\mathrm{true}}|$", PALETTE["teal"]))):
        vals = [gdf[gdf["scenario"] == sc][col].mean() for sc in scs]
        errs = [gdf[gdf["scenario"] == sc][col].sem() if (gdf["scenario"] == sc).sum() > 1 else 0.0 for sc in scs]
        ax.bar(np.arange(len(scs)) + (a - 0.5) * width, vals, width, yerr=np.nan_to_num(errs), color=color, capsize=3, label=lab)
    ax.set_xticks(np.arange(len(scs)), [SCENARIO_VI[s] for s in scs])
    ax.set_ylabel(r"Sai số tuyệt đối trung bình của $\Gamma^L_{ij}$, $i\neq j$")
    ax.legend(fontsize=9)
    panel_label(ax, "a")
    w.save_figure(fig, "C5g_mc_gamma_err", r"Sai số của $\Gamma^L$ khôi phục so với $\Gamma^L$ lý thuyết của mô hình thật (CGEASE đuôi trái)")
    return {"results": df, "summary": summary, "time": time_tab, "paired": paired}


@timed_step()
def stepC5_summary(real: dict[str, object], mc: dict[str, object], writer: ReportWriter | None = None) -> pd.DataFrame:
    r"""Bảng tổng hợp dữ liệu thật + Monte Carlo theo phương pháp (C5j)."""
    w = _w(writer)
    tab = real["table"][["method", "ten", "tau_vs_cgease", "sid_vs_cgease", "sid_bootstrap", "oos_r2_lasso"]]
    summ = mc["summary"].pivot(index="method", columns="scenario", values=["sid_mean", "ancestral_mean", "anc_tau_mean"])
    summ.columns = [f"mc_{a.replace('_mean', '')}_{b}" for a, b in summ.columns]
    out = tab.merge(summ.reset_index(), on="method", how="outer")
    out["ten"] = out["ten"].fillna(out["method"].map(METHOD_VI))
    w.save_table(out, "C5j_tong_hop",
                 r"Tổng hợp: dữ liệu thật ($\tau$, SID so với CGEASE, ổn định, $R^2$ ngoài mẫu) và Monte Carlo (SID, ancestral distance, $\tau$ với thứ tự đúng)")
    return out
