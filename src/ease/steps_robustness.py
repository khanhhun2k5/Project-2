"""(E3) Độ vững của thứ tự EASE (Gamma^L): bootstrap, DAG đồng thuận, SID bootstrap, chiều thời gian."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config
from ..causal import benchmark as bm
from ..causal import diagnostics as dg
from ..causal.ease import ease, order_agreement, precedence_matrix
from ..causal.sid import complete_dag_from_order, sid_order
from ..core.cache import cached_frame
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, make_heatmap, panel_label
from ..reporting import ReportWriter
from .common import CACHE_VERSION, DATASET_COLORS, DATASET_VI, MAIN_DATASET, NU_LABEL, NUS, ORDER_SEP, _band, _vn_returns, _w
from .steps_ease import ica_lingam_order, lingam_order


# ===========================================================================
# (E3) Độ vững của thứ tự
# ===========================================================================

def consensus_dag(prec: pd.DataFrame, threshold: float = 0.8, order: np.ndarray | None = None) -> np.ndarray:
    r"""DAG đồng thuận: $i \to j$ nếu i đứng trước j ở $\geq$ ``threshold`` mẫu bootstrap, rồi rút gọn bắc cầu.

    Chu trình dài m vẫn có thể xuất hiện khi threshold $\leq (m-1)/m$; truyền ``order`` (thứ tự tham chiếu)
    để chỉ giữ cạnh khớp thứ tự đó — đồ thị khi ấy luôn không có chu trình."""
    import networkx as nx
    p = prec.shape[0]
    adj = (np.nan_to_num(prec.to_numpy(), nan=0.0) >= threshold).astype(int)
    if order is not None:
        adj &= complete_dag_from_order(order)
    g = nx.DiGraph()
    g.add_nodes_from(range(p))
    g.add_edges_from(map(tuple, np.argwhere(adj)))
    if not nx.is_directed_acyclic_graph(g):
        raise ValueError("Đồ thị đồng thuận có chu trình: truyền order hoặc tăng threshold")
    red = nx.transitive_reduction(g)
    out = np.zeros((p, p), dtype=int)
    for i, j in red.edges:
        out[i, j] = 1
    return out


def draw_dag(ax: plt.Axes, dag: np.ndarray, names: list[str], weights: np.ndarray | None = None,
             order: np.ndarray | None = None, threshold: float = 0.8) -> None:
    """Vẽ DAG theo lớp (lớp = độ dài đường dài nhất từ nút không có cha), như Hình 5/7 bài báo."""
    p = len(names)
    depth = np.zeros(p, dtype=int)
    topo = order if order is not None else np.arange(p)
    for _ in range(p):
        for j in range(p):
            pa = np.flatnonzero(dag[:, j])
            if pa.size:
                depth[j] = max(depth[j], depth[pa].max() + 1)
    pos = {}
    rank = {v: r for r, v in enumerate(topo)}
    for d in np.unique(depth):
        layer = sorted(np.flatnonzero(depth == d), key=lambda v: rank[v])
        xs = np.linspace(-(len(layer) - 1) / 2, (len(layer) - 1) / 2, len(layer)) if len(layer) > 1 else [0.0]
        for x, v in zip(xs, layer):
            pos[v] = (x * 1.25, -d)
    for i, j in np.argwhere(dag):
        lw = 0.8 + 2.5 * (weights[i, j] - threshold) / max(1 - threshold, 1e-9) if weights is not None else 1.2
        ax.annotate("", xy=pos[j], xytext=pos[i],
                    arrowprops={"arrowstyle": "-|>", "color": PALETTE["neutral_dark"], "lw": max(0.6, lw),
                                "shrinkA": 13, "shrinkB": 13, "connectionstyle": "arc3,rad=0.08"})
    for v, (x, y) in pos.items():
        root = not dag[:, v].any()
        ax.scatter(x, y, s=900, color=PALETTE["blue_main"] if root else PALETTE["blue_secondary"],
                   edgecolor=PALETTE["ink"], zorder=3)
        ax.text(x, y, names[v], ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=4)
    xs = [x for x, _ in pos.values()]
    ax.set_xlim(min(xs) - 1, max(xs) + 1)
    ax.set_ylim(min(y for _, y in pos.values()) - 0.6, 0.6)
    ax.axis("off")


@timed_step()
def stepE3_robustness(datasets: dict[str, pd.DataFrame], processed: dict[str, pd.DataFrame],
                      writer: ReportWriter | None = None, n_boot: int = 200,
                      n_jobs: int | None = None) -> dict[str, object]:
    w = _w(writer)
    data = datasets[MAIN_DATASET]
    names = list(data.columns)
    ref = ease(data)
    ksens = dg.k_sensitivity(data)
    boots = dg.bootstrap_orders(data, n_boot=n_boot, seed=config.EASE_SEED, n_jobs=n_jobs)
    prec = pd.DataFrame(precedence_matrix(boots), index=names, columns=names)
    consensus = prec.mean(axis=1).sort_values(ascending=False)     # tỷ lệ trung bình đứng trước
    pos = np.empty_like(boots)
    pos[np.arange(n_boot)[:, None], boots] = np.arange(len(names))[None, :]
    pos_df = pd.DataFrame(pos, columns=names)
    boot_tau = np.array([order_agreement(b, ref.order) for b in boots])
    boot_sid = np.array([sid_order(complete_dag_from_order(ref.order), b) for b in boots])
    split = dg.split_sample_stability(data)
    rows = [{"kiem_tra": r"Kendall $\tau$: bootstrap khối vs mẫu gốc (trung vị)", "gia_tri": float(np.median(boot_tau))},
            {"kiem_tra": r"Kendall $\tau$: bootstrap khối (phân vị 5%)", "gia_tri": float(np.quantile(boot_tau, 0.05))},
            {"kiem_tra": "Tỷ lệ bootstrap giữ nguyên nút gốc", "gia_tri": float(np.mean(boots[:, 0] == ref.order[0]))},
            {"kiem_tra": r"Kendall $\tau$: nửa đầu vs nửa sau", "gia_tri": split["kendall_tau_halves"]},
            {"kiem_tra": r"Tương quan $\hat\Gamma^L$: nửa đầu vs nửa sau", "gia_tri": split["gamma_corr_halves"]},
            {"kiem_tra": r"Kendall $\tau$: $k = n^{0.3..0.6}$ vs mặc định (nhỏ nhất)",
             "gia_tri": float(ksens.loc[ksens["exponent"].between(0.3, 0.6), "kendall_tau_vs_default"].min())},
            {"kiem_tra": "SID bootstrap vs mẫu gốc (trung bình)", "gia_tri": float(boot_sid.mean())}]
    # Đối chứng: thêm VN-Index (tổng có trọng số của mọi mã) — kỳ vọng không đứng đầu
    with_vn = pd.concat([data, _vn_returns(processed)], axis=1).dropna()
    vn_res = ease(with_vn)
    rows.append({"kiem_tra": "Vị trí VN-Index khi đưa vào EASE (0 = gốc)",
                 "gia_tri": float(vn_res.position()["VNINDEX"])})
    summary = pd.DataFrame(rows)
    orders_tbl = pd.DataFrame({"phuong_phap": ["EASE (mẫu đầy đủ)", "EASE (đồng thuận bootstrap)", "EASE + VN-Index"],
                               "thu_tu": [ORDER_SEP.join(ref.labels), ORDER_SEP.join(consensus.index),
                                          ORDER_SEP.join(vn_res.labels)]})
    cdag = consensus_dag(prec, 0.8, order=ref.order)
    edges = pd.DataFrame([{"tu": names[i], "den": names[j], "ty_le_dung_truoc": prec.iat[i, j]}
                          for i, j in np.argwhere(cdag)])
    w.save_table(ksens, "E3_k_sensitivity", r"Độ nhạy của thứ tự EASE theo $k = n^{e}$")
    w.save_table(summary, "E3_stability_summary", "Tóm tắt độ vững của thứ tự nhân quả (lợi suất ngày gốc)")
    w.save_table(orders_tbl, "E3_orders", "Thứ tự nhân quả theo các đối chứng")
    w.save_table(prec.reset_index(names="symbol"), "E3_precedence",
                 f"Tỷ lệ {n_boot} mẫu bootstrap khối trong đó mã hàng đứng trước mã cột")
    w.save_table(edges, "E3_consensus_edges", r"Cạnh của DAG đồng thuận (đứng trước ở $\geq$ 80% bootstrap, rút gọn bắc cầu)")

    fig, axes = create_subplots(1, 3, figsize=(17, 5.0), gridspec_kw={"width_ratios": [0.9, 1.2, 1.1]})
    ax = axes[0]
    ax.plot(ksens["exponent"], ksens["kendall_tau_vs_default"], "o-", color=PALETTE["blue_main"])
    ax.axvline(0.4, color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.text(0.405, 0.02, r"mặc định $k = n^{0.4}$", transform=ax.get_xaxis_transform(), fontsize=8,
            color=PALETTE["neutral_dark"])
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel(r"Số mũ $e$ ($k = n^{e}$)")
    ax.set_ylabel(r"Kendall $\tau$ với thứ tự mặc định")
    ax.set_title("Độ nhạy theo ngưỡng k")
    panel_label(ax, "a")
    ax = axes[1]
    lab = list(consensus.index)
    make_heatmap(ax, prec.loc[lab, lab].to_numpy(), lab, cmap="pub_div", vmin=0, vmax=1,
                 cbar_label="P(hàng đứng trước cột)")
    ax.set_xticks(range(len(lab)), lab, rotation=90, fontsize=8)
    ax.set_yticks(range(len(lab)), lab, fontsize=8)
    ax.set_title("Ma trận đứng trước (bootstrap khối)")
    panel_label(ax, "b")
    ax = axes[2]
    bp = ax.boxplot([pos_df[c] for c in lab], vert=False, patch_artist=True, widths=0.6,
                    medianprops={"color": PALETTE["ink"]}, flierprops={"markersize": 2})
    for patch in bp["boxes"]:
        patch.set_facecolor(PALETTE["blue_secondary"])
        patch.set_alpha(0.6)
    ax.scatter(ref.position()[lab], np.arange(1, len(lab) + 1), color=PALETTE["red_strong"], zorder=3,
               s=18, label="Mẫu gốc")
    ax.set_yticks(np.arange(1, len(lab) + 1), lab)
    ax.invert_yaxis()
    ax.set_xlabel("Vị trí trong thứ tự (0 = gốc)")
    ax.set_title("Phân phối vị trí qua bootstrap")
    ax.legend(fontsize=8, loc="lower right")
    panel_label(ax, "c")
    w.save_figure(fig, "E3_robustness", "Độ vững của thứ tự EASE: theo k, bootstrap khối dừng")

    fig, axes = create_subplots(1, 1, figsize=(9, 7.4))
    draw_dag(axes[0], cdag, names, weights=np.nan_to_num(prec.to_numpy()), order=ref.order, threshold=0.8)
    axes[0].set_title(r"DAG đồng thuận: $i \to j$ nếu $P(i$ trước $j) \geq 0.8$ ở " + f"{n_boot} bootstrap khối\n"
                      f"({int(cdag.sum())} cạnh sau rút gọn bắc cầu; nét đậm = tỷ lệ cao; xanh đậm = nút gốc)\n"
                      f"Thứ tự mẫu đầy đủ (k = {ref.k}): {ORDER_SEP.join(ref.labels)}", fontsize=9.5)
    w.save_figure(fig, "E3b_consensus_dag", "Cấu trúc nhân quả ước lượng dạng DAG (tương tự Hình 5, 7 bài báo)")
    return {"k_sensitivity": ksens, "precedence": prec, "summary": summary, "orders": orders_tbl,
            "boot_positions": pos_df, "consensus": consensus, "consensus_dag": cdag}


@timed_step()
def stepE3_bootstrap_sid(datasets: dict[str, pd.DataFrame], writer: ReportWriter | None = None,
                         n_boot: int = 50, seed: int = config.EASE_SEED,
                         sim_alpha: float | None = None, sim_reps: int = 20,
                         n_jobs: int | None = None) -> pd.DataFrame:
    r"""Hình 8 bài báo: SID bootstrap theo $\nu$. Dữ liệu thật: so với thứ tự mẫu đầy đủ (độ ổn định);
    mô phỏng cùng $(n, p, \hat\alpha)$: so với DAG thật (độ đúng) — đặt cạnh nhau để đọc."""
    w = _w(writer)
    rows = []
    for name, df in datasets.items():
        ref_dag = complete_dag_from_order(ease(df).order)
        rows.append(bm.bootstrap_sid_path(df, ref_dag, NUS, n_boot=n_boot, seed=seed, n_jobs=n_jobs)
                    .assign(dataset=name))
    res = pd.concat(rows, ignore_index=True)
    main = datasets[MAIN_DATASET]
    n, p = main.shape
    if sim_alpha is None or not np.isfinite(sim_alpha):
        # alpha cho mô phỏng: trung vị alpha Hill của đuôi trái các mã
        a_tbl, _ = dg.tail_index_homogeneity(main, n_boot=20, seed=seed)
        sim_alpha = float(a_tbl["alpha_hill"].median())
    sim_alpha = float(round(min(max(sim_alpha, 1.0), 6.0), 1))
    sim = cached_frame("ease_kexp_real", {"n": n, "p": p, "alpha": sim_alpha, "reps": sim_reps, "nus": NUS,
                                          "seed": seed, "v": 2},
                       lambda: bm.run_k_exponent_sweep((n,), (p,), (sim_alpha,), NUS, sim_reps, seed, n_jobs),
                       CACHE_VERSION)
    sim_t = sim.groupby("nu")["sid"].agg(sid_mean="mean", ci_low=lambda s: s.quantile(0.05),
                                         ci_high=lambda s: s.quantile(0.95)).reset_index()
    w.save_table(res, "E3c_bootstrap_sid", f"SID bootstrap ({n_boot} lần) theo " + r"$\nu$ so với thứ tự mẫu đầy đủ")
    w.save_table(sim_t.assign(alpha=sim_alpha, n=n, p=p), "E3c_simulated_sid",
                 f"SID so với DAG thật trên mô phỏng cùng n = {n}, p = {p}, " + r"$\alpha$" + f" = {sim_alpha}")
    fig, axes = create_subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    ax = axes[0]
    for name, sub in res.groupby("dataset"):
        _band(ax, sub["nu"], sub["sid_mean"], sub["ci_low"], sub["ci_high"], DATASET_COLORS[name], DATASET_VI[name])
    ax.axvline(0.4, color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.set_xlabel(NU_LABEL)
    ax.set_ylabel("SID chuẩn hoá")
    ax.set_title("Dữ liệu HOSE: bootstrap so với thứ tự mẫu đầy đủ")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    _band(ax, sim_t["nu"], sim_t["sid_mean"], sim_t["ci_low"], sim_t["ci_high"], PALETTE["violet"],
          f"SCM tuyến tính t({sim_alpha:g}), n = {n}, p = {p}")
    ax.axvline(0.4, color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.set_xlabel(NU_LABEL)
    ax.set_title("Mô phỏng cùng kích thước: so với DAG thật")
    ax.legend(fontsize=8)
    panel_label(ax, "b")
    w.save_figure(fig, "E3c_bootstrap_sid", r"SID theo $\nu$ với dải 90% (Hình 8 bài báo): dữ liệu thật và mô phỏng")
    return res


@timed_step()
def stepE3_time_direction(datasets: dict[str, pd.DataFrame], processed: dict[str, pd.DataFrame],
                          writer: ReportWriter | None = None, n_lags: int = 6,
                          seed: int = config.EASE_SEED) -> pd.DataFrame:
    r"""Mục 5.3 bài báo: EASE ($\Gamma^L$) trên $(X_t, X_{t-1}, \ldots, X_{t-6})$ của từng chuỗi — có khôi phục chiều
    thời gian? Đối chứng dương: AR(2) nhiễu $t(\alpha)$ mô phỏng; so với ICA-LiNGAM, Pairwise LiNGAM."""
    w = _w(writer)
    # Từng chuỗi riêng theo lịch giao dịch của chính nó (không dropna chung giữa các mã)
    series = {c: processed["returns_daily"][c].loc[config.EASE_START:] for c in datasets[MAIN_DATASET].columns}
    series["VNINDEX"] = _vn_returns(processed).loc[config.EASE_START:]
    rng = np.random.default_rng(seed)
    series["AR(2) mô phỏng"] = pd.Series(bm.simulate_ar(len(datasets[MAIN_DATASET]), [0.5, 0.2], 2.5, rng))
    fns = {"EASE": None,
           "ICA-LiNGAM": lambda m: ica_lingam_order(pd.DataFrame(m)),
           "Pairwise LiNGAM": lambda m: lingam_order(pd.DataFrame(m))}
    rows = []
    for name, s in series.items():
        acf1 = float(pd.Series(np.asarray(s, float)).autocorr(1))
        for method, fn in fns.items():
            try:
                r = bm.time_direction(s, n_lags, fn)
            except ImportError:
                continue
            rows.append({"chuoi": name, "phuong_phap": method, "acf1": acf1, **r})
    res = pd.DataFrame(rows)
    summary = (res.groupby("phuong_phap").agg(so_chuoi_dung_hoan_toan=("correct", "sum"),
                                              tau_trung_vi=("kendall_tau", "median"),
                                              so_chuoi=("correct", "size")).reset_index())
    w.save_table(res, "E3d_time_direction", f"Khôi phục chiều thời gian từ ma trận {n_lags} trễ (Mục 5.3 bài báo)")
    w.save_table(summary, "E3d_time_direction_summary", "Số chuỗi được khôi phục đúng chiều thời gian theo phương pháp")
    names = list(series)
    fig, axes = create_subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    x = np.arange(len(names))
    for off, (method, color) in zip((-0.27, 0, 0.27), (("EASE", PALETTE["blue_main"]),
                                                       ("ICA-LiNGAM", PALETTE["teal"]),
                                                       ("Pairwise LiNGAM", PALETTE["violet"]))):
        sub = res[res["phuong_phap"] == method].set_index("chuoi").reindex(names)
        ax.bar(x + off, sub["kendall_tau"], 0.27, color=color, label=method)
    ax.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_xticks(x, names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(r"Kendall $\tau$ với thứ tự thời gian đúng")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(r"$\tau = 1$: $X_{t-6} \to \cdots \to X_t$ được khôi phục đúng")
    ax.legend(fontsize=8)
    panel_label(ax, "a")
    ax = axes[1]
    sub = res[res["phuong_phap"] == "EASE"]
    ax.scatter(sub["acf1"].abs(), sub["mean_asymmetry"], color=PALETTE["blue_main"], s=25)
    for _, r in sub.iterrows():
        ax.annotate(r["chuoi"], (abs(r["acf1"]), r["mean_asymmetry"]), fontsize=7, xytext=(3, 2),
                    textcoords="offset points")
    ax.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_xlabel("|tự tương quan bậc 1|")
    ax.set_ylabel(r"$\Gamma^L$(cũ $\to$ mới) $-$ $\Gamma^L$(mới $\to$ cũ), trung bình")
    ax.set_title("Tín hiệu chiều thời gian của EASE")
    panel_label(ax, "b")
    w.save_figure(fig, "E3d_time_direction", "EASE có khôi phục được chiều thời gian từ dữ liệu trễ? (Mục 5.3 bài báo)")
    return res
