r"""Thí nghiệm mô phỏng theo Mục 5.1 của Gnecco và cộng sự (2021) và các phép đo dùng chung
cho dữ liệu thật. EASE dùng hệ số đuôi nhân quả bên trái $\Gamma^L$.

* ``run_k_exponent_sweep``: SID của EASE theo số mũ $\nu$ của $k = \lfloor n^\nu \rfloor$ (Hình 3 bài báo).
* ``run_method_benchmark``: SID của EASE và các phương pháp cơ sở của bài báo (ICA-LiNGAM, Pairwise
  LiNGAM, Rank PC, DAG ngẫu nhiên) trong bốn thiết lập: tuyến tính, biến ẩn, phi tuyến, biên đều (Hình 4).
* ``real_data_baselines``: các phương pháp trên dữ liệu thật, SID giữa chúng và độ ổn định bootstrap.
* ``tail_coeff_path``: $\Gamma^L_{ij}$, $\Gamma^L_{ji}$ theo $\nu$ kèm khoảng tin cậy bootstrap (Hình 6).
* ``bootstrap_sid_path``: SID của EASE trên mẫu bootstrap theo $\nu$ so với một DAG tham chiếu (Hình 8).
* ``time_direction``: EASE trên ma trận trễ $(X_t, X_{t-1}, \dots)$: có khôi phục chiều thời gian? (Mục 5.3).
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from ..core.parallel import pmap, spawn_seeds
from .diagnostics import default_block_length, stationary_bootstrap_indices
from .ease import causal_tail_matrix, ease, ease_order_from_matrix, order_agreement
from .sid import complete_dag_from_order, sid_order, structural_intervention_distance
from .simulation import random_dag, simulate_scenario

# Bốn thiết lập của bài báo → kịch bản sinh dữ liệu (biên đều = tuyến tính rồi biến đổi hạng)
SETTINGS: dict[str, str] = {
    "linear": "baseline",
    "hidden_confounders": "hidden_confounders",
    "nonlinear": "nonlinear",
    "uniform_margins": "baseline",
}
SETTING_VI: dict[str, str] = {
    "linear": "(1) SCM tuyến tính",
    "hidden_confounders": "(2) Có biến ẩn",
    "nonlinear": "(3) SCM phi tuyến",
    "uniform_margins": "(4) Biên phân phối đều",
}
METHOD_VI: dict[str, str] = {
    "ease": r"EASE ($\Gamma^L$)", "ica_lingam": "ICA-LiNGAM", "pairwise_lingam": "Pairwise LiNGAM",
    "rank_pc": "Rank PC", "random": "DAG ngẫu nhiên",
}
TAIL_VI: dict[str, str] = {"both": r"$\Psi$ (hai đuôi)", "upper": r"$\Gamma^U$ (đuôi phải)",
                           "lower": r"$\Gamma^L$ (đuôi trái)"}


# ---------------------------------------------------------------------------
# Hệ số đuôi theo phía đuôi
# ---------------------------------------------------------------------------

def tail_matrix(data: np.ndarray, k: int, tail: str = "lower") -> np.ndarray:
    r"""Ma trận hệ số đuôi nhân quả: ``lower`` = $\Gamma^L$ (mặc định), ``upper`` = $\Gamma$, ``both`` = $\Psi$."""
    return causal_tail_matrix(np.asarray(data, dtype=float), k, tail=tail)


def ease_tail(data: np.ndarray, k: int, tail: str = "lower") -> np.ndarray:
    """Thứ tự EASE dùng hệ số đuôi của phía ``tail``."""
    return ease_order_from_matrix(tail_matrix(data, k, tail))[0]


def k_from_exponent(n: int, nu: float) -> int:
    return int(np.floor(n ** nu))


# ---------------------------------------------------------------------------
# Các phương pháp so sánh — mỗi hàm trả DAG ước lượng (ma trận 0/1)
# ---------------------------------------------------------------------------

def _order_dag(order: Iterable[int]) -> np.ndarray:
    return complete_dag_from_order(np.asarray(list(order), dtype=int))


def method_ease(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r"""EASE với $\Gamma^L$ (đuôi trái), $k = \lfloor n^{0.4} \rfloor$."""
    return _order_dag(ease(x).order)


def method_ica_lingam(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    import lingam
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lingam.ICALiNGAM(random_state=int(rng.integers(0, 2**31 - 1)), max_iter=2000)
        model.fit(_standardize(x))
    return _order_dag(model.causal_order_)


def method_pairwise_lingam(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    import lingam
    model = lingam.DirectLiNGAM(measure="pwling")
    model.fit(_standardize(x))
    return _order_dag(model.causal_order_)


def _pdag2dag(G):
    """``causallearn.utils.PDAG2DAG.pdag2dag`` (Dor–Tarsi) thêm kiểm tra tiến triển: bản gốc lặp vô hạn khi
    CPDAG không mở rộng được thành DAG (``while 0 in inde``); ở đây ném ``RuntimeError`` để người gọi dùng
    phương án dự phòng. Khi bản gốc dừng được, kết quả giống hệt."""
    from copy import deepcopy

    from causallearn.graph.Edge import Edge
    from causallearn.graph.Endpoint import Endpoint
    from causallearn.utils.PDAG2DAG import check2

    nodes = G.get_nodes()
    Gd = deepcopy(G)
    for edge in Gd.get_graph_edges():
        directed = ((edge.endpoint1 == Endpoint.ARROW and edge.endpoint2 == Endpoint.TAIL)
                    or (edge.endpoint1 == Endpoint.TAIL and edge.endpoint2 == Endpoint.ARROW))
        if not directed:
            Gd.remove_edge(edge)
    Gp = deepcopy(G)
    inde = np.zeros(Gp.num_vars, dtype=int)             # 1: nút đã bị gỡ
    while 0 in inde:
        removed_before = int(inde.sum())
        for i in range(Gp.num_vars):
            if inde[i] != 0:
                continue
            alive = np.where(inde == 0)[0]
            if np.intersect1d(np.where(Gp.graph[:, i] == 1)[0], alive).size:    # Xi còn cạnh đi ra
                continue
            nx = np.intersect1d(np.intersect1d(np.where(Gp.graph[:, i] == -1)[0], np.where(Gp.graph[i, :] == -1)[0]),
                                alive)
            ax = np.union1d(np.intersect1d(np.union1d(np.where(Gp.graph[i, :] == 1)[0],
                                                      np.where(Gp.graph[:, i] == 1)[0]), alive), nx)
            if nx.size == 0 or check2(Gp, nx, ax):
                for index in np.intersect1d(np.where(Gp.graph[:, i] == -1)[0], np.where(Gp.graph[i, :] == -1)[0]):
                    Gd.add_edge(Edge(nodes[index], nodes[i], Endpoint.TAIL, Endpoint.ARROW))
                inde[i] = 1
        if int(inde.sum()) == removed_before:
            raise RuntimeError("CPDAG không mở rộng được thành DAG")
    return Gd


def method_rank_pc(x: np.ndarray, rng: np.random.Generator, alpha: float = 5e-4) -> np.ndarray:
    r"""Biến thể Rank PC: PC với kiểm định Fisher-z trên điểm chuẩn hoá của hạng (normal scores),
    mức $5 \cdot 10^{-4}$ như bài báo. Khác bản gốc Harris & Drton (2013) dùng Spearman với $2\sin(\pi\rho/6)$.
    CPDAG được chuyển thành một DAG trong lớp tương đương."""
    from causallearn.search.ConstraintBased.PC import pc
    n = x.shape[0]
    scores = norm.ppf(rankdata(x, axis=0) / (n + 1))
    cg = pc(scores, alpha, "fisherz", show_progress=False)
    try:
        g = _pdag2dag(cg.G).graph
    except RuntimeError:                                # CPDAG không mở rộng được ⇒ chỉ giữ cạnh có hướng
        warnings.warn("Rank PC: CPDAG không mở rộng được thành DAG, chỉ giữ cạnh có hướng", RuntimeWarning)
        g = cg.G.graph
    dag = ((g == -1) & (g.T == 1)).astype(int)          # causallearn: g[i,j] = −1, g[j,i] = 1 ⇔ i → j
    return dag


def method_random(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """DAG ngẫu nhiên: thứ tự, độ thưa và cạnh đều ngẫu nhiên (đường cơ sở của bài báo)."""
    return random_dag(x.shape[1], float(rng.uniform()), rng)


METHODS: dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "ease": method_ease, "ica_lingam": method_ica_lingam, "pairwise_lingam": method_pairwise_lingam,
    "rank_pc": method_rank_pc, "random": method_random,
}


def _standardize(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def to_uniform_margins(x: np.ndarray) -> np.ndarray:
    return rankdata(x, axis=0) / (x.shape[0] + 1)


def simulate_setting(setting: str, n: int, p: int, rng: np.random.Generator, alpha: float,
                     prob_connect: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    if setting not in SETTINGS:
        raise ValueError(f"Thiết lập không tồn tại: {setting}")
    sim = simulate_scenario(SETTINGS[setting], n, p, rng, alpha=alpha, prob_connect=prob_connect)
    x = to_uniform_margins(sim.data) if setting == "uniform_margins" else sim.data
    return x, sim.dag


# ---------------------------------------------------------------------------
# Thí nghiệm mô phỏng
# ---------------------------------------------------------------------------

def _k_exponent_rep(alpha: float, n: int, p: int, rep: int, ss: np.random.SeedSequence,
                    nus: list[float]) -> list[dict[str, float]]:
    rng = np.random.default_rng(ss)
    x, dag = simulate_setting("linear", n, p, rng, alpha)
    rows = []
    for nu in nus:
        k = k_from_exponent(n, nu)
        if k < 4 or k >= n:
            continue
        order = ease(x, k=k).order
        rows.append({"alpha": alpha, "n": n, "p": p, "rep": rep, "nu": float(nu), "k": k,
                     "sid": sid_order(dag, order)})
    return rows


def run_k_exponent_sweep(ns: Iterable[int] = (500, 1000, 3000), ps: Iterable[int] = (4, 7, 12),
                         alphas: Iterable[float] = (1.5, 2.5, 3.5),
                         nus: Iterable[float] = tuple(np.round(np.arange(0.2, 0.71, 0.05), 2)),
                         n_reps: int = 10, seed: int = 20261203, n_jobs: int | None = None) -> pd.DataFrame:
    r"""SID chuẩn hoá của EASE theo $\nu$ (SCM tuyến tính). Cùng một bộ dữ liệu cho mọi $\nu$."""
    ns, ps, alphas, nus = list(ns), list(ps), list(alphas), list(nus)
    cells = [(a, n, p) for a in alphas for n in ns for p in ps]
    seeds = spawn_seeds(seed, len(cells), n_reps)
    tasks = [(*cells[i // n_reps], i % n_reps, ss, nus) for i, ss in enumerate(seeds)]
    return pd.DataFrame([row for rows in pmap(_k_exponent_rep, tasks, n_jobs) for row in rows])


def _benchmark_rep(setting: str, n: int, p: int, rep: int, ss: np.random.SeedSequence, alpha: float,
                   methods: list[str]) -> tuple[list[dict[str, object]], list[str]]:
    """Một lần lặp; cảnh báo được trả về (worker không chuyển tiếp cảnh báo) để tiến trình cha phát lại."""
    rng = np.random.default_rng(ss)
    x, dag = simulate_setting(setting, n, p, rng, alpha)
    rows, messages = [], []
    for m in methods:
        try:
            est = METHODS[m](x, rng)
            sid = structural_intervention_distance(dag, est, normalize=True)
        except Exception as err:                 # một phương pháp lỗi không làm hỏng cả lưới
            messages.append(f"{m} lỗi ở {setting}, n={n}, p={p}: {err}")
            sid = np.nan
        rows.append({"setting": setting, "n": n, "p": p, "rep": rep, "alpha": alpha, "method": m, "sid": sid})
    return rows, messages


def run_method_benchmark(ns: Iterable[int] = (500, 1000, 3000), ps: Iterable[int] = (4, 7, 12),
                         alpha: float = 1.5, n_reps: int = 20,
                         settings: Iterable[str] = tuple(SETTINGS),
                         methods: Iterable[str] = tuple(METHODS), seed: int = 20261203,
                         n_jobs: int | None = None) -> pd.DataFrame:
    """SID chuẩn hoá của từng phương pháp theo (thiết lập, n, p) — mọi phương pháp chạy trên
    CÙNG bộ dữ liệu. Biến ẩn: SID tính trên DAG của biến quan sát (như bài báo, có điều chỉnh)."""
    ns, ps, settings, methods = list(ns), list(ps), list(settings), list(methods)
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Phương pháp không tồn tại: {sorted(unknown)}")
    cells = [(s, n, p) for s in settings for n in ns for p in ps]
    seeds = spawn_seeds(seed, len(cells), n_reps)
    tasks = [(*cells[i // n_reps], i % n_reps, ss, alpha, methods) for i, ss in enumerate(seeds)]
    rows = []
    for rep_rows, messages in pmap(_benchmark_rep, tasks, n_jobs):
        for message in messages:
            warnings.warn(message)
        rows.extend(rep_rows)
    return pd.DataFrame(rows)


def summarize_sid(results: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = results.groupby(by)["sid"]
    out = g.agg(sid_mean="mean", sid_se="sem", n_runs="count").reset_index()
    return out


# ---------------------------------------------------------------------------
# Dữ liệu thật: các phương pháp cơ sở của bài báo
# ---------------------------------------------------------------------------

def _is_acyclic(adj: np.ndarray) -> bool:
    """Gỡ lần lượt các nút không có cha; còn nút thì đồ thị có chu trình."""
    a = np.asarray(adj, dtype=bool).copy()
    alive = np.ones(a.shape[0], dtype=bool)
    while alive.any():
        roots = alive & ~a[alive].any(axis=0)
        if not roots.any():
            return False
        alive &= ~roots
        a[roots] = False
    return True


def _all_methods_dags(x: np.ndarray, seed: int, methods: list[str]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {}
    for m in methods:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dag = METHODS[m](x, rng)
            # Rank PC khi CPDAG không mở rộng được chỉ giữ cạnh có hướng ⇒ có thể có chu trình: bỏ lần này
            out[m] = dag if _is_acyclic(dag) else None
        except Exception:                     # phương pháp lỗi (vd. ICA không hội tụ) ⇒ bỏ qua lần này
            out[m] = None
    return out


def real_data_baselines(data: pd.DataFrame, methods: Iterable[str] = tuple(METHODS), n_boot: int = 30,
                        mean_block: float | None = None, seed: int = 0,
                        n_jobs: int | None = None) -> dict[str, pd.DataFrame]:
    r"""Chạy EASE ($\Gamma^L$) và các phương pháp cơ sở của bài báo trên dữ liệu thật.

    Dữ liệu thật không có DAG đúng, nên so sánh bằng (i) SID chuẩn hoá giữa các DAG ước lượng
    (``sid_between``: hàng = DAG tham chiếu, cột = DAG ước lượng) và (ii) độ ổn định: SID giữa DAG
    ước lượng trên mẫu bootstrap khối dừng và DAG của chính phương pháp đó trên mẫu đầy đủ
    (``stability``). DAG ngẫu nhiên là mức cơ sở dưới cùng.
    """
    methods = list(methods)
    x = _standardize(np.asarray(data, dtype=float))
    full = _all_methods_dags(x, seed, methods)
    ok = [m for m in methods if full[m] is not None]
    sid_between = pd.DataFrame([[structural_intervention_distance(full[a], full[b], normalize=True)
                                 for b in ok] for a in ok], index=ok, columns=ok)
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    block = default_block_length(n) if mean_block is None else mean_block
    samples = [stationary_bootstrap_indices(n, block, rng) for _ in range(n_boot)]
    seeds = rng.integers(0, 2**31 - 1, n_boot)
    boot = pmap(_all_methods_dags, [(x[s], int(sd), ok) for s, sd in zip(samples, seeds)], n_jobs)
    rows = []
    for b, dags in enumerate(boot):
        for m in ok:
            if dags[m] is not None:
                rows.append({"method": m, "rep": b,
                             "sid_vs_full": structural_intervention_distance(full[m], dags[m], normalize=True),
                             "n_edges": int(dags[m].sum())})
    stability = pd.DataFrame(rows)
    names = list(map(str, data.columns))
    edges = pd.DataFrame([{"method": m, "n_edges": int(full[m].sum()),
                           "edges": ", ".join(rf"{names[i]}$\to${names[j]}" for i, j in np.argwhere(full[m]))
                           if m == "rank_pc" else ""} for m in ok])
    return {"dags": full, "sid_between": sid_between, "stability": stability, "edges": edges}


# ---------------------------------------------------------------------------
# Dữ liệu thật: Γ theo ν, SID bootstrap theo ν, chiều thời gian
# ---------------------------------------------------------------------------

def _boot_tail_matrices(arr: np.ndarray, idx: np.ndarray, ks: dict[float, int],
                        tails: list[str]) -> dict[tuple[str, float], np.ndarray]:
    sample = arr[idx]
    return {(t, nu): tail_matrix(sample, k, t) for t in tails for nu, k in ks.items()}


def tail_coeff_path(data: pd.DataFrame, pairs: list[tuple[str, str]],
                    nus: Iterable[float] = tuple(np.round(np.arange(0.2, 0.71, 0.05), 2)),
                    tails: Iterable[str] = ("lower",), n_boot: int = 200, level: float = 0.90,
                    mean_block: float | None = None, seed: int = 0,
                    n_jobs: int | None = None) -> pd.DataFrame:
    r"""$\Gamma^L_{ij}$ và $\Gamma^L_{ji}$ theo $\nu$ ($k = \lfloor n^\nu \rfloor$) trên mẫu đầy đủ + KTC bootstrap khối dừng.

    Bài báo dùng bootstrap thường (1000 lần); ở đây dùng bootstrap khối dừng để giữ cụm biến động
    của lợi suất. Mỗi mẫu bootstrap dùng chung cho mọi $\nu$ và mọi cặp.
    """
    arr = data.to_numpy(dtype=float)
    names = list(map(str, data.columns))
    idx = {c: names.index(c) for pair in pairs for c in pair}
    n = arr.shape[0]
    nus, tails = [float(v) for v in nus], list(tails)
    ks = {nu: k_from_exponent(n, nu) for nu in nus}
    ks = {nu: k for nu, k in ks.items() if 4 <= k < n}
    rng = np.random.default_rng(seed)
    block = default_block_length(n) if mean_block is None else mean_block
    samples = [stationary_bootstrap_indices(n, block, rng) for _ in range(n_boot)]    # rng chỉ dùng ở đây
    boot_mats = pmap(_boot_tail_matrices, [(arr, s, ks, tails) for s in samples], n_jobs)
    boot = {(t, nu): [mats[(t, nu)] for mats in boot_mats] for t in tails for nu in ks}
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    for t in tails:
        for nu, k in ks.items():
            full = tail_matrix(arr, k, t)
            stack = np.array(boot[(t, nu)])
            for a, b in pairs:
                i, j = idx[a], idx[b]
                for src, dst, direction in ((i, j, "forward"), (j, i, "backward")):
                    vals = stack[:, src, dst]
                    rows.append({"tail": t, "nu": nu, "k": k, "cause": names[src], "effect": names[dst],
                                 "pair": f"{a}–{b}", "direction": direction, "gamma": full[src, dst],
                                 "ci_low": float(np.quantile(vals, lo_q)),
                                 "ci_high": float(np.quantile(vals, hi_q))})
                diff = stack[:, i, j] - stack[:, j, i]
                rows.append({"tail": t, "nu": nu, "k": k, "cause": a, "effect": b, "pair": f"{a}–{b}",
                             "direction": "difference", "gamma": full[i, j] - full[j, i],
                             "ci_low": float(np.quantile(diff, lo_q)),
                             "ci_high": float(np.quantile(diff, hi_q))})
    return pd.DataFrame(rows)


def _boot_sid(arr: np.ndarray, idx: np.ndarray, k: int, reference_dag: np.ndarray) -> float:
    return sid_order(reference_dag, ease(arr[idx], k=k).order)


def bootstrap_sid_path(data: pd.DataFrame, reference_dag: np.ndarray,
                       nus: Iterable[float] = tuple(np.round(np.arange(0.2, 0.71, 0.05), 2)),
                       n_boot: int = 50, level: float = 0.90, mean_block: float | None = None,
                       seed: int = 0, n_jobs: int | None = None) -> pd.DataFrame:
    r"""SID chuẩn hoá giữa ``reference_dag`` và DAG đầy đủ từ thứ tự EASE trên mẫu bootstrap, theo $\nu$.

    Bài báo (Hình 8) so với DAG thật của mạng sông; với cổ phiếu không có đáp án nên tham chiếu
    là thứ tự EASE của mẫu đầy đủ (đo độ ổn định chứ không đo độ đúng).
    """
    arr = data.to_numpy(dtype=float)
    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    block = default_block_length(n) if mean_block is None else mean_block
    samples = [stationary_bootstrap_indices(n, block, rng) for _ in range(n_boot)]
    ks = [(float(nu), k_from_exponent(n, float(nu))) for nu in nus]
    ks = [(nu, k) for nu, k in ks if 4 <= k < n]
    all_sids = pmap(_boot_sid, [(arr, s, k, reference_dag) for _, k in ks for s in samples], n_jobs)
    rows = []
    for i, (nu, k) in enumerate(ks):
        sids = np.array(all_sids[i * len(samples):(i + 1) * len(samples)])
        rows.append({"nu": nu, "k": k, "sid_mean": sids.mean(),
                     "ci_low": float(np.quantile(sids, (1 - level) / 2)),
                     "ci_high": float(np.quantile(sids, 1 - (1 - level) / 2)),
                     "sid_full": sid_order(reference_dag, ease(arr, k=k).order)})
    return pd.DataFrame(rows)


def lagged_matrix(series: pd.Series | np.ndarray, n_lags: int = 6) -> np.ndarray:
    r"""Cột 0 = $X_t$, cột $\ell$ = $X_{t-\ell}$. Trễ lấy bằng dịch chỉ số TRƯỚC khi bỏ NaN, nên một phiên
    thiếu chỉ làm mất các hàng chứa nó, không nối liền hai đầu khoảng trống."""
    s = pd.Series(np.asarray(series, dtype=float))
    lag = pd.concat([s.shift(l) for l in range(n_lags + 1)], axis=1).to_numpy()
    lag = lag[np.isfinite(lag).all(axis=1)]
    if lag.shape[0] <= 10 * (n_lags + 1):
        raise ValueError("Chuỗi quá ngắn cho ma trận trễ")
    return lag


def time_direction(series: pd.Series | np.ndarray, n_lags: int = 6,
                   order_fn: Callable[[np.ndarray], np.ndarray] | None = None) -> dict[str, float]:
    r"""Chạy ``order_fn`` (mặc định EASE) trên $(X_t, \dots, X_{t-L})$. Thứ tự thời gian đúng là
    $X_{t-L} \to \dots \to X_t$, tức chỉ số cột giảm dần. Trả Kendall $\tau$ với thứ tự đúng (1 = đúng hoàn toàn)."""
    lags = lagged_matrix(series, n_lags)
    order = np.asarray((order_fn or (lambda m: ease(m).order))(lags), dtype=int)
    truth = np.arange(n_lags, -1, -1)
    tau = order_agreement(order, truth)
    gam = causal_tail_matrix(lags)
    # Tín hiệu nhân quả giữa hai trễ liền kề: Gamma^L(cũ -> mới) - Gamma^L(mới -> cũ); xấp xỉ 0 thì không có thông tin
    asym = float(np.mean([gam[lag + 1, lag] - gam[lag, lag + 1] for lag in range(n_lags)]))
    return {"kendall_tau": tau, "correct": float(np.array_equal(order, truth)),
            "mean_asymmetry": asym,
            "first_is_oldest": float(order[0] == n_lags), "last_is_current": float(order[-1] == 0),
            "order": r" $\to$ ".join(f"X(t-{c})" if c else "X(t)" for c in order)}


def simulate_ar(n: int, coefs: Iterable[float], alpha: float, rng: np.random.Generator,
                burn: int = 500) -> np.ndarray:
    r"""AR(p) với nhiễu $t(\alpha)$: chuỗi biến thiên chính quy dùng để kiểm chứng ``time_direction``."""
    coefs = np.asarray(list(coefs), dtype=float)
    e = rng.standard_t(alpha, n + burn)
    x = np.zeros(n + burn)
    for t in range(coefs.size, n + burn):
        x[t] = coefs @ x[t - coefs.size:t][::-1] + e[t]
    return x[burn:]
