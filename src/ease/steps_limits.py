r"""(L) Ảnh hưởng của biên độ giá $\pm 7\%$ của HOSE lên EASE ($\Gamma^L$) — notebook 05.

Biên độ giá làm lợi suất ngày bị **chặn dưới** tại $\ln(1 - 7\%)$: phân phối có khối lượng điểm (nhiều phiên
cùng giá trị sàn) và giá đỡ bị chặn. Ba câu hỏi:

1. Ước lượng $\hat\Gamma^L$ thế nào khi đuôi trái có hoà/cắt cụt? (quy tắc xếp hạng hoà, mô phỏng, cách khắc phục)
2. Giả định nào của bài toán bị phá? (biến thiên chính quy, mật độ $f_j$ tồn tại + von Mises, i.i.d.)
3. Kết quả suy luận nhân quả đuôi nặng thay đổi ra sao giữa các cách xử lý?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .. import config
from .. import diag_plots as dp
from ..causal import assumptions as asm
from ..causal import diagnostics as dg
from ..causal.ease import _check_k, default_k, ease_order_from_matrix, order_agreement
from ..causal.sid import sid_order
from ..causal.simulation import simulate_scenario
from ..core.cache import cached_frame
from ..core.logging import timed_step
from ..core.parallel import pmap, spawn_seeds
from ..plotting import PALETTE, create_subplots, make_heatmap, panel_label
from ..reporting import ReportWriter
from .common import CACHE_VERSION, ORDER_SEP, _w
from .steps_data import limit_masks

TIE_METHODS_VI = {"first": "Hoà theo thời gian (first, như R)", "average": "Hạng trung bình",
                  "random": "Hoà ngẫu nhiên"}
VARIANT_VI = {
    "daily_first": "Ngày gốc (hoà: first)",
    "daily_average": "Ngày gốc (hoà: hạng trung bình)",
    "daily_censored_avg": "Ngày, sàn kiểm duyệt (hạng trung bình)",
    "daily_no_limit": "Ngày, bỏ phiên có mã chạm biên (mẫu cắt cụt)",
    "weekly": "Tuần gốc",
    "garch_censored": "Phần dư GARCH-$t$ kiểm duyệt",
}


# ---------------------------------------------------------------------------
# Hệ số đuôi trái với các quy tắc xếp hạng hoà
# ---------------------------------------------------------------------------

def lower_ranks(data: pd.DataFrame | np.ndarray, ties: str = "first",
                rng: np.random.Generator | None = None) -> np.ndarray:
    r"""Hạng của $-X$ theo cột (hạng lớn = lỗ lớn) với quy tắc hoà ``first`` | ``average`` | ``random``."""
    arr = -np.asarray(data, dtype=float)
    if np.isnan(arr).any():
        raise ValueError("Dữ liệu không được chứa NaN — hãy căn chỉnh/loại bỏ trước")
    if ties == "first":
        return rankdata(arr, method="ordinal", axis=0).astype(float)
    if ties == "average":
        return rankdata(arr, method="average", axis=0)
    if ties == "random":
        # phá hoà ĐỘC LẬP cho từng cột (một hoán vị chung sẽ làm khối hoà đồng biến giữa các mã)
        rng = rng or np.random.default_rng(0)
        n, p = arr.shape
        u = rng.random((n, p))
        out = np.empty((n, p))
        for j in range(p):
            o = np.lexsort((u[:, j], arr[:, j]))
            out[o, j] = np.arange(1, n + 1)
        return out
    raise ValueError("ties phải là 'first', 'average' hoặc 'random'")


def gamma_lower_matrix(data: pd.DataFrame | np.ndarray, k: int | None = None, ties: str = "first",
                       rng: np.random.Generator | None = None) -> np.ndarray:
    r"""$\hat\Gamma^L_{ij}$ = trung bình $\hat F_j$ (theo $-X$) trên các quan sát có $-X_i$ thuộc nhóm $k$ lớn nhất.

    ``ties="first"`` trùng ``causal_tail_matrix(tail="lower")``. Với hạng trung bình, khối hoà vắt qua ngưỡng
    top $k$ nhận trọng số phân số: mỗi quan sát của khối (hạng từ ``min`` tới ``max``) có trọng số
    $\min\{1, (\max - (n-k)) / (\max - \min + 1)\}$, nên tổng trọng số luôn bằng $k$ ở mọi cột (không pha
    loãng mã hay chạm sàn); giá trị cộng dồn là hạng trung bình của biến kết quả.
    """
    r = lower_ranks(data, ties, rng)
    n = r.shape[0]
    k = default_k(n) if k is None else int(k)
    _check_k(n, k)
    if ties == "average":
        neg = -np.asarray(data, dtype=float)
        hi = rankdata(neg, method="max", axis=0)
        lo = rankdata(neg, method="min", axis=0)
        w = np.clip((hi - (n - k)) / (hi - lo + 1.0), 0.0, 1.0)
    else:
        w = (r > n - k).astype(float)
    mat = (w.T @ r) / (k * n)
    np.fill_diagonal(mat, np.nan)
    return mat


def censor_floor(data: pd.DataFrame, floor_mask: pd.DataFrame,
                 floor_value: float | None = None) -> pd.DataFrame:
    r"""Coi mọi phiên chạm sàn là quan sát bị kiểm duyệt: gán cùng một giá trị (ngưỡng sàn
    $\ln(1 - 6.75\%)$). Lợi suất sàn thật lệch nhau chỉ do làm tròn bước giá nên thứ tự giữa chúng không
    mang thông tin về mức lỗ; sau phép gán chúng là hoà thật và quy tắc xếp hạng hoà quyết định $\hat\Gamma^L$."""
    lo = float(np.log1p(-config.NEAR_LIMIT_RETURN)) if floor_value is None else float(floor_value)
    mask = floor_mask.reindex(index=data.index, columns=data.columns, fill_value=False).astype(bool)
    return data.mask(mask, lo)


def tie_sensitivity(data: pd.DataFrame, n_random: int = 200, seed: int = config.EASE_SEED) -> dict[str, object]:
    """So sánh thứ tự EASE dưới ba quy tắc hoà; ``random``: phân phối qua ``n_random`` lần phá hoà."""
    names = [str(c) for c in data.columns]
    mats = {t: gamma_lower_matrix(data, ties=t) for t in ("first", "average")}
    orders = {t: ease_order_from_matrix(m)[0] for t, m in mats.items()}
    rng = np.random.default_rng(seed)
    rand_orders = np.array([ease_order_from_matrix(gamma_lower_matrix(data, ties="random", rng=rng))[0]
                            for _ in range(n_random)])
    tau_rand = np.array([order_agreement(o, orders["first"]) for o in rand_orders])
    root_share = pd.Series(rand_orders[:, 0]).map(dict(enumerate(names))).value_counts(normalize=True)
    diff = np.abs(mats["first"] - mats["average"])
    summary = pd.DataFrame([
        {"chi_so": r"Kendall $\tau$(first, hạng trung bình)", "gia_tri": order_agreement(orders["average"],
                                                                                         orders["first"])},
        {"chi_so": r"Kendall $\tau$(first, ngẫu nhiên): trung vị", "gia_tri": float(np.median(tau_rand))},
        {"chi_so": r"Kendall $\tau$(first, ngẫu nhiên): phân vị 5%", "gia_tri": float(np.quantile(tau_rand, 0.05))},
        {"chi_so": "Tỷ lệ lần phá hoà ngẫu nhiên giữ nút gốc của first",
         "gia_tri": float(np.mean(rand_orders[:, 0] == orders["first"][0]))},
        {"chi_so": r"$\max |\hat\Gamma^L_{first} - \hat\Gamma^L_{avg}|$", "gia_tri": float(np.nanmax(diff))},
    ])
    return {"matrices": mats, "orders": {t: [names[i] for i in o] for t, o in orders.items()},
            "tau_random": tau_rand, "root_share": root_share, "summary": summary, "diff": diff, "names": names}


# ---------------------------------------------------------------------------
# (L1) Mô tả hiện tượng chạm biên
# ---------------------------------------------------------------------------

@timed_step()
def stepL1_limit_hits(processed: dict[str, pd.DataFrame], data: pd.DataFrame,
                      writer: ReportWriter | None = None, n_sim: int = 20_000,
                      seed: int = config.EASE_SEED) -> dict[str, object]:
    r"""Tần suất chạm sàn/trần, tỷ lệ tập cực trị trái của EASE (k nhỏ nhất) là phiên chạm sàn, hoà trong
    tập đó, và số mã cùng chạm sàn mỗi ngày so với giả thuyết độc lập."""
    w = _w(writer)
    ret = processed["returns_daily"].loc[data.index, data.columns]
    up, down = limit_masks(ret)
    n = len(data)
    k = default_k(n)
    rows = []
    for c in data.columns:
        x = data[c].to_numpy()
        low_idx = np.argsort(x, kind="stable")[:k]
        rows.append({"variable": str(c), "ty_le_cham_san": float(down[c].mean()), "ty_le_cham_tran": float(up[c].mean()),
                     "so_phien_san": int(down[c].sum()),
                     "ty_le_k_cuc_tri_la_san": float(down[c].to_numpy()[low_idx].mean()),
                     "ty_le_hoa_trong_k": float(dg.tail_tie_fraction(data[[c]], k=k).iloc[0]),
                     "P(san_t+1 | san_t)": float((down[c] & down[c].shift(-1, fill_value=False)).sum()
                                                 / max(down[c].sum(), 1))})
    table = pd.DataFrame(rows)
    co = down.sum(axis=1)
    rng = np.random.default_rng(seed)
    probs = down.mean().to_numpy()
    sim = (rng.uniform(size=(n_sim, len(probs))) < probs).sum(axis=1)
    p = data.shape[1]
    co_tbl = pd.DataFrame({"so_ma_cung_cham_san": np.arange(p + 1),
                           "ty_le_thuc_te": np.bincount(co, minlength=p + 1)[:p + 1] / n,
                           "ty_le_neu_doc_lap": np.bincount(sim, minlength=p + 1)[:p + 1] / n_sim})
    w.save_table(table, "L1_limit_hits",
                 r"Chạm biên $\pm 7\%$ theo mã và mức độ chúng chiếm tập cực trị trái mà EASE dùng ($k = \lfloor n^{0.4} \rfloor$ = "
                 + f"{k})")
    w.save_table(co_tbl, "L1_cohits", "Số mã cùng chạm sàn trong một phiên: thực tế vs giả thuyết độc lập")

    fig, axes = create_subplots(1, 3, figsize=(16.5, 4.4))
    ax = axes[0]
    y = np.arange(len(table))
    ax.barh(y - 0.2, table["ty_le_cham_san"] * 100, 0.4, color=PALETTE["red_strong"], label="Chạm sàn")
    ax.barh(y + 0.2, table["ty_le_cham_tran"] * 100, 0.4, color=PALETTE["teal"], label="Chạm trần")
    ax.set_yticks(y, table["variable"])
    ax.invert_yaxis()
    ax.set_xlabel("% số phiên")
    ax.set_title(r"Tần suất chạm biên $\pm 7\%$")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    ax.barh(y - 0.2, table["ty_le_k_cuc_tri_la_san"] * 100, 0.4, color=PALETTE["red_strong"],
            label="Là phiên chạm sàn")
    ax.barh(y + 0.2, table["ty_le_hoa_trong_k"] * 100, 0.4, color=PALETTE["violet"], label="Có giá trị hoà")
    ax.set_yticks(y, table["variable"])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel(f"% trong k = {k} phiên lỗ nặng nhất")
    ax.set_title("Tập cực trị trái mà EASE dùng")
    ax.legend(fontsize=8)
    panel_label(ax, "b")
    ax = axes[2]
    ax.plot(co_tbl["so_ma_cung_cham_san"], co_tbl["ty_le_thuc_te"].replace(0, np.nan), "o-",
            color=PALETTE["red_strong"], label="Thực tế")
    ax.plot(co_tbl["so_ma_cung_cham_san"], co_tbl["ty_le_neu_doc_lap"].replace(0, np.nan), "s--",
            color=PALETTE["neutral_dark"], label="Nếu các mã chạm sàn độc lập")
    ax.set_yscale("log")
    ax.set_xlabel("Số mã cùng chạm sàn trong phiên")
    ax.set_ylabel("Tỷ lệ số phiên (thang log)")
    ax.set_title("Chạm sàn đồng loạt")
    ax.legend(fontsize=8)
    panel_label(ax, "c")
    w.save_figure(fig, "L1_limit_hits", r"Biên độ $\pm 7\%$: tần suất chạm biên, tập cực trị trái của EASE và chạm sàn đồng loạt")
    return {"table": table, "cohits": co_tbl, "k": k, "floor_mask": down, "ceiling_mask": up}


# ---------------------------------------------------------------------------
# (L2) Giả định bị phá: khối lượng điểm, giá đỡ bị chặn, von Mises
# ---------------------------------------------------------------------------

@timed_step()
def stepL2_assumptions(variants: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                       seed: int = config.EASE_SEED, n_perm: int = 199, n_mc: int = 199) -> dict[str, object]:
    r"""(i) Phân phối gần sàn: khối lượng điểm $\Rightarrow$ mật độ $f_j = F_j'$ không tồn tại tại sàn;
    (ii) giá đỡ bị chặn $\Rightarrow$ $P(-X > x) = 0$ khi $x > -\ln(0.93)$: không biến thiên chính quy;
    (iii) bộ chẩn đoán nhiễu + von Mises trên từng cách xử lý."""
    w = _w(writer)
    suites = {name: asm.assumption_suite(df, VARIANT_VI.get(name, name), seed=seed, n_perm=n_perm, n_mc=n_mc)
              for name, df in variants.items()}
    summary = pd.DataFrame([s.summary_row() for s in suites.values()])
    w.save_table(summary, "L2_assumptions", r"Giả định của EASE dưới các cách xử lý biên độ $\pm 7\%$",
                 float_format="{:.3g}")
    lo = np.log1p(-config.NEAR_LIMIT_RETURN)
    daily = variants["daily_first"]
    fig, axes = create_subplots(1, 3, figsize=(16.5, 4.4))
    ax = axes[0]
    pooled = daily.to_numpy().ravel()
    ax.hist(pooled[pooled < -0.03], bins=np.linspace(-0.085, -0.03, 56), color=PALETTE["blue_secondary"])
    ax.axvline(lo, color=PALETTE["red_strong"], ls="--", lw=1.2, label=r"Ngưỡng sàn $\ln(1 - 6.75\%)$")
    ax.set_xlabel(r"Log-return ngày (gộp mọi mã, phần dưới $-3\%$)")
    ax.set_ylabel("Số phiên")
    ax.set_title("Khối lượng điểm ở sàn: mật độ không tồn tại")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    for name, color in (("daily_first", PALETTE["red_strong"]), ("weekly", PALETTE["teal"]),
                        ("garch_censored", PALETTE["violet"])):
        if name not in variants:
            continue
        z = -variants[name].to_numpy().ravel()
        z = z / np.std(z)
        x = np.sort(z[z > 0])[::-1]
        ax.loglog(x, np.arange(1, x.size + 1) / z.size, color=color, lw=1.4, label=VARIANT_VI[name])
    ax.set_xlabel(r"$-x$ chuẩn hoá theo độ lệch chuẩn")
    ax.set_ylabel(r"$P(-X > x)$")
    ax.set_title("Đuôi trái: ngày bị cắt cụt, tuần/phần dư thì không")
    ax.legend(fontsize=8)
    panel_label(ax, "b")
    ax = axes[2]
    names = list(suites)
    x = np.arange(len(names))
    for off, col, color, lab in ((-0.27, "share_von_mises_pass", PALETTE["blue_main"], "Đạt von Mises"),
                                 (0.0, "share_rv", PALETTE["teal"], "Biến thiên chính quy"),
                                 (0.27, "share_ties", PALETTE["red_strong"], "Có hoà ở đuôi")):
        ax.bar(x + off, summary[col], 0.27, color=color, label=lab)
    ax.set_xticks(x, [VARIANT_VI.get(n, n) for n in names], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Tỷ lệ số mã")
    ax.set_title("Giả định đuôi trái theo cách xử lý")
    ax.legend(fontsize=8)
    panel_label(ax, "c")
    w.save_figure(fig, "L2_assumptions", r"Biên độ $\pm 7\%$ phá giả định mật độ, von Mises và biến thiên chính quy")
    for name, s in suites.items():
        vi = VARIANT_VI.get(name, name)
        w.save_figure(dp.plot_von_mises(s, title=vi), f"L2_von_mises_{name}", "Điều kiện von Mises — " + vi)
        w.save_figure(dp.plot_noise_independence(s, title=vi), f"L2_noise_independence_{name}",
                      r"Độc lập của $\hat\varepsilon$ — " + vi)
    return {"suites": suites, "summary": summary}


# ---------------------------------------------------------------------------
# (L3) Ước lượng Gamma^L khi có hoà: thực nghiệm + mô phỏng
# ---------------------------------------------------------------------------

def _clip_rep(clip_prob: float, n: int, p: int, alpha: float, rep: int,
              ss: np.random.SeedSequence) -> list[dict[str, float]]:
    rng = np.random.default_rng(ss)
    sim = simulate_scenario("baseline", n, p, rng, alpha=alpha)
    x = sim.data.copy()
    if clip_prob > 0:                                   # chặn dưới tại phân vị clip_prob (giống giá sàn)
        x = np.maximum(x, np.quantile(x, clip_prob, axis=0))
    rows = []
    for ties in ("first", "average", "random"):
        order = ease_order_from_matrix(gamma_lower_matrix(x, ties=ties, rng=rng))[0]
        rows.append({"clip_prob": clip_prob, "rep": rep, "ties": ties, "sid": sid_order(sim.dag, order)})
    return rows


def simulate_clipping(n: int, p: int, alpha: float, clip_probs=(0.0, 0.002, 0.005, 0.01, 0.02, 0.05),
                      n_reps: int = 30, seed: int = config.EASE_SEED, n_jobs: int | None = None) -> pd.DataFrame:
    """SID chuẩn hoá của EASE khi mỗi biến bị chặn dưới tại phân vị ``clip_prob`` (đuôi trái có hoà)."""
    clip_probs = list(clip_probs)
    seeds = spawn_seeds(seed, len(clip_probs), n_reps)
    tasks = [(clip_probs[i // n_reps], n, p, alpha, i % n_reps, ss) for i, ss in enumerate(seeds)]
    return pd.DataFrame([r for rows in pmap(_clip_rep, tasks, n_jobs) for r in rows])


@timed_step()
def stepL3_estimation(data: pd.DataFrame, floor_mask: pd.DataFrame | None = None,
                      writer: ReportWriter | None = None, alpha: float = 3.0,
                      n_random: int = 200, n_reps: int = 30, seed: int = config.EASE_SEED,
                      n_jobs: int | None = None, cache: bool = True) -> dict[str, object]:
    r"""Độ nhạy của $\hat\Gamma^L$ và thứ tự EASE với quy tắc hoà trên dữ liệu thật + mô phỏng chặn dưới
    (SCM tuyến tính, nhiễu $t(\alpha)$, cùng $n, p$ với dữ liệu thật).

    ``floor_mask`` cho trước: phiên chạm sàn được kiểm duyệt về cùng một giá trị (``censor_floor``) trước khi
    đo độ nhạy; bảng tóm tắt kèm cột độ nhạy trên dữ liệu thô để so sánh."""
    w = _w(writer)
    raw = tie_sensitivity(data, n_random=max(20, n_random // 4), seed=seed)
    sens = tie_sensitivity(censor_floor(data, floor_mask) if floor_mask is not None else data,
                           n_random=n_random, seed=seed)
    sens["summary"] = sens["summary"].assign(du_lieu_tho=raw["summary"]["gia_tri"].to_numpy())
    n, p = data.shape
    alpha = float(round(alpha, 1))
    sim = cached_frame("limits_clip_sim", {"n": n, "p": p, "alpha": alpha, "reps": n_reps, "seed": seed, "ties_v": 2},
                       lambda: simulate_clipping(n, p, alpha, n_reps=n_reps, seed=seed, n_jobs=n_jobs),
                       CACHE_VERSION, cache and config.RUN.cache)
    sim_t = (sim.groupby(["clip_prob", "ties"])["sid"]
             .agg(sid_mean="mean", sid_se="sem").reset_index())
    w.save_table(sens["summary"], "L3_tie_sensitivity",
                 r"Độ nhạy của thứ tự EASE với quy tắc hoà: gia_tri = sàn kiểm duyệt cùng giá trị, "
                 r"du_lieu_tho = lợi suất ngày gốc")
    w.save_table(pd.DataFrame({"quy_tac": [TIE_METHODS_VI[t] for t in sens["orders"]],
                               "thu_tu": [ORDER_SEP.join(o) for o in sens["orders"].values()]}),
                 "L3_tie_orders", "Thứ tự EASE theo quy tắc hoà")
    w.save_table(sim_t, "L3_clip_simulation",
                 r"SID của EASE khi biến bị chặn dưới tại phân vị $q$ (mô phỏng, " + f"n = {n}, p = {p}, "
                 + r"$\alpha$ = " + f"{alpha})")

    fig, axes = create_subplots(1, 3, figsize=(16.5, 4.6))
    ax = axes[0]
    names = sens["names"]
    make_heatmap(ax, sens["diff"], names, cmap="pub_reds", vmin=0, vmax=max(0.02, float(np.nanmax(sens["diff"]))),
                 cbar_label=r"$|\hat\Gamma^L_{first} - \hat\Gamma^L_{avg}|$")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title("Chênh lệch hệ số do quy tắc hoà (sàn kiểm duyệt)")
    panel_label(ax, "a")
    ax = axes[1]
    ax.hist(sens["tau_random"], bins=np.linspace(-1, 1, 41), color=PALETTE["blue_secondary"])
    ax.axvline(1, color=PALETTE["ink"], lw=0.8)
    ax.set_xlabel(r"Kendall $\tau$ với thứ tự first")
    ax.set_ylabel(f"Số lần (trên {n_random} lần phá hoà ngẫu nhiên)")
    ax.set_title("Thứ tự EASE phụ thuộc cách phá hoà")
    panel_label(ax, "b")
    ax = axes[2]
    for ties, color, mk in (("first", PALETTE["red_strong"], "o"), ("average", PALETTE["teal"], "s"),
                            ("random", PALETTE["violet"], "^")):
        sub = sim_t[sim_t["ties"] == ties]
        ax.errorbar(sub["clip_prob"] * 100, sub["sid_mean"], yerr=2 * sub["sid_se"], marker=mk, color=color,
                    capsize=2, label=TIE_METHODS_VI[ties])
    ax.set_xlabel(r"% quan sát bị chặn ở đuôi trái mỗi biến ($q$)")
    ax.set_ylabel(r"SID chuẩn hoá $\pm$ 2SE")
    ax.set_title("Mô phỏng: chặn dưới làm EASE sai thứ tự")
    ax.legend(fontsize=8)
    panel_label(ax, "c")
    w.save_figure(fig, "L3_estimation", r"Ước lượng $\hat\Gamma^L$ khi đuôi trái có hoà do biên độ $\pm 7\%$")
    return {**sens, "simulation": sim, "simulation_summary": sim_t}


# ---------------------------------------------------------------------------
# (L4) Kết quả suy luận dưới các cách xử lý
# ---------------------------------------------------------------------------

def build_variants(data: pd.DataFrame, weekly: pd.DataFrame, floor_mask: pd.DataFrame,
                   ceiling_mask: pd.DataFrame, garch_censored: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Các cách xử lý biên độ: gốc, bỏ phiên chạm biên, tuần, phần dư GARCH-$t$ kiểm duyệt."""
    hit_any = (floor_mask | ceiling_mask).any(axis=1)
    out = {"daily_first": data, "daily_no_limit": data.loc[~hit_any.reindex(data.index, fill_value=False)],
           "weekly": weekly}
    if garch_censored is not None:
        out["garch_censored"] = garch_censored[data.columns]
    return out


@timed_step()
def stepL4_results(variants: dict[str, pd.DataFrame], writer: ReportWriter | None = None, n_boot: int = 100,
                   floor_mask: pd.DataFrame | None = None,
                   seed: int = config.EASE_SEED, n_jobs: int | None = None) -> dict[str, object]:
    r"""Thứ tự EASE, đồng thuận Kendall $\tau$ và độ ổn định bootstrap khối dưới từng cách xử lý biên độ."""
    w = _w(writer)
    names = [str(c) for c in variants["daily_first"].columns]
    orders, rows = {}, []
    for key, df in variants.items():
        df = df[names]
        o = ease_order_from_matrix(gamma_lower_matrix(df, ties="first"))[0]
        boots = dg.bootstrap_orders(df, n_boot=n_boot, seed=seed, n_jobs=n_jobs)
        tau_b = np.array([order_agreement(b, o) for b in boots])
        orders[VARIANT_VI[key]] = [names[i] for i in o]
        rows.append({"cach_xu_ly": VARIANT_VI[key], "n": len(df), "thu_tu": ORDER_SEP.join(orders[VARIANT_VI[key]]),
                     "nut_goc": names[o[0]], "ty_le_bootstrap_giu_goc": float(np.mean(boots[:, 0] == o[0])),
                     "tau_bootstrap_trung_vi": float(np.median(tau_b)),
                     "tau_bootstrap_p5": float(np.quantile(tau_b, 0.05))})
    avg = ease_order_from_matrix(gamma_lower_matrix(variants["daily_first"][names], ties="average"))[0]
    orders[VARIANT_VI["daily_average"]] = [names[i] for i in avg]
    if floor_mask is not None:
        cens = censor_floor(variants["daily_first"][names], floor_mask)
        o = ease_order_from_matrix(gamma_lower_matrix(cens, ties="average"))[0]
        orders[VARIANT_VI["daily_censored_avg"]] = [names[i] for i in o]
    table = pd.DataFrame(rows)
    w.save_table(table, "L4_results", r"Kết quả EASE ($\Gamma^L$) dưới các cách xử lý biên độ $\pm 7\%$, "
                 + f"bootstrap khối {n_boot} lần")
    w.save_figure(dp.plot_order_agreement(orders), "L4_order_agreement",
                  r"Đồng thuận thứ tự EASE giữa các cách xử lý biên độ $\pm 7\%$")
    fig, axes = create_subplots(1, 1, figsize=(8.5, 4.2))
    ax = axes[0]
    y = np.arange(len(table))
    ax.barh(y - 0.2, table["tau_bootstrap_trung_vi"], 0.4, color=PALETTE["blue_main"],
            label=r"Kendall $\tau$ bootstrap (trung vị)")
    ax.barh(y + 0.2, table["ty_le_bootstrap_giu_goc"], 0.4, color=PALETTE["teal"], label="Tỷ lệ giữ nút gốc")
    ax.set_yticks(y, table["cach_xu_ly"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title("Độ ổn định bootstrap khối theo cách xử lý")
    ax.legend(fontsize=8, loc="lower right")
    w.save_figure(fig, "L4_stability", r"Độ ổn định của thứ tự EASE dưới các cách xử lý biên độ $\pm 7\%$")
    return {"table": table, "orders": orders}
