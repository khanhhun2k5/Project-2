r"""Mô phỏng lực phát hiện (Monte Carlo) của phép so sánh hai chế độ (``compare_regimes``) cho EASE.

Dữ liệu: hai chế độ liên tiếp, mỗi chế độ là SCM tuyến tính nhiễu $t_\nu$ (chuẩn hoá phương sai) nhân với MỘT đường
$\sigma_t$ CHUNG cho mọi mã (GARCH(1,1) điều khiển bởi một nhiễu chung); chế độ căng thẳng nhân thêm ``sigma_ratio`` và
có GARCH dao động mạnh hơn. $X = \sigma_t \odot Z$; nhánh $Z$ ("oracle") $= X / \sigma_t$ với $\sigma_t$ THẬT.
Đây là cận trên của điều lọc GARCH làm được; mọi phép lọc GARCH ước lượng trên dữ liệu thật vẫn chỉ nằm ở
``src/cgease/``.

Vì sao kịch bản null phải có $\sigma_t$ biến thiên: $\Gamma^L$ chỉ dùng HẠNG theo cột, nên nhân mọi quan sát của
một chế độ với
một hằng số KHÔNG đổi hạng (kiểm trong test): chỉ đổi mức $\sigma$ là tầm thường. Báo động giả trên $X$ chỉ xuất
hiện khi
$\sigma_t$ đổi theo thời gian và chung giữa các mã (cực trị đồng thời) hoặc khi hoán vị khối trộn hai chế độ khác
thang đo.

Kịch bản (``POWER_SCENARIOS``): ``null_sigma`` (cùng cấu trúc, chỉ $\sigma_t$ khác), ``flip_edge`` (đảo một cạnh
giữa hai
nút kề nhau trong thứ tự), ``reorder`` (đổi nhãn nút bằng hoán vị ngẫu nhiên: thứ tự nhân quả mới).
Tham số mặc định ($\sigma_t$, số lần lặp, ...) là GIÁ TRỊ TẠM, chưa hiệu chỉnh theo GARCH ước lượng trên VNINDEX thật.

Tái lập: ``seed`` + chỉ số lần lặp quyết định mọi thứ (``spawn_seeds``), không phụ thuộc ``n_jobs``.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config
from ..core.cache import cached_frame
from ..core.parallel import pmap, spawn_seeds
from .ease import compute_caus_order, order_agreement
from .regime import DELTA_TESTS, STATES, RegimeLabels, compare_regimes, spells_from_labels
from .simulation import garch_scale_paths, linear_scm, random_coeff, random_dag

REGIME_POWER_VERSION = "3"            # tăng khi thuật toán sinh/kiểm định đổi kết quả (thuộc khoá đệm)
GARCH_BURN = 500
REORDER_TRIES = 50             # số lần thử hoán vị để thứ tự nhân quả của reorder khác thứ tự gốc

POWER_SCENARIOS: dict[str, dict[str, object]] = {
    "null_sigma": {"structure": "same"},            # B_B = B_A; chỉ sigma_t khác
    "flip_edge": {"structure": "flip_adjacent"},    # đảo một cạnh giữa hai nút kề nhau trong thứ tự (luôn còn DAG)
    "reorder": {"structure": "permute"},            # B_B = P B_A P^T, P hoán vị ngẫu nhiên
}
SIGMA_DEFAULTS: dict[str, object] = {               # (khoảng a, khoảng b) của GARCH; GIÁ TRỊ TẠM
    "target_vol": 0.015,
    "garch_calm": ((0.03, 0.06), (0.88, 0.92)),
    "garch_stress": ((0.10, 0.15), (0.80, 0.86)),
}
PRESETS: dict[str, dict[str, object]] = {
    "quick": {"n_reps": 2, "ns": (250,), "sigma_ratios": (1.0, 3.0), "p": 4, "n_boot": 19, "n_perm": 19,
              "size_ratio": 2.0, "n_sub": 2, "n_sub_delta": 2, "n_sub_tau": 2},
    "full": {"n_reps": 200, "ns": (250, 500, 1000), "sigma_ratios": (1.0, 2.0, 3.0), "p": 12,
             "n_boot": 99, "n_perm": 99, "size_ratio": 2.0, "n_sub": 10, "n_sub_delta": 3, "n_sub_tau": 3},
}
RESULT_COLUMNS = ("scenario", "sigma_ratio", "n", "rep", "series", "k", "tau_true", "tau_obs", "p_tau", "n_sig_bh",
                  "any_sig_bh", "p_changed_min", "sig_changed", "dag_edges", "n_b", "forced_edge", "reorder_failed")


@dataclass(frozen=True)
class RegimePair:
    r"""Một cặp chế độ mô phỏng. ``x``, ``z``: $(2 n_{\max}, p)$; ``sigma``: $(2 n_{\max},)$ chung cho mọi mã;
    ``b_a``, ``b_b``: hệ số sau chuẩn hoá phương sai (hàng = nguyên nhân); ``changed_edges``: các cạnh $i \to j$ của
    chế độ A bị đảo (rỗng với null)."""

    x: pd.DataFrame
    z: pd.DataFrame
    sigma: np.ndarray
    labels: RegimeLabels
    b_a: np.ndarray
    b_b: np.ndarray
    order_a: np.ndarray
    order_b: np.ndarray
    tau_true: float
    changed_edges: tuple[tuple[int, int], ...]
    meta: dict[str, object] = field(default_factory=dict)


def _structure(scenario: str, dag: np.ndarray, coef_a: np.ndarray, coef: tuple[float, float],
               rng: np.random.Generator
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[int, int], ...], dict]:
    """Trả (dag_a, coef_a, coef_b, changed_edges, meta); ép thêm cạnh khi DAG ngẫu nhiên không có cạnh cần thiết."""
    p = dag.shape[0]
    dag, coef_a = dag.copy(), coef_a.copy()
    meta: dict[str, object] = {"forced_edge": False}
    kind = POWER_SCENARIOS[scenario]["structure"]
    order = compute_caus_order(dag)
    adjacent = [(int(order[i]), int(order[i + 1])) for i in range(p - 1)]
    with_edge = [(u, v) for u, v in adjacent if dag[u, v] == 1]
    if kind == "flip_adjacent" or dag.sum() == 0:
        if not with_edge:                                     # ép thêm một cạnh giữa hai nút kề nhau
            u, v = adjacent[int(rng.integers(len(adjacent)))]
            dag[u, v] = 1
            coef_a[u, v] = rng.uniform(*coef)
            with_edge = [(u, v)]
            meta["forced_edge"] = True
    coef_b = coef_a.copy()
    meta["reorder_failed"] = False
    if kind == "flip_adjacent":
        u, v = with_edge[int(rng.integers(len(with_edge)))]
        coef_b[v, u], coef_b[u, v] = coef_a[u, v], 0.0
        meta["flipped"] = (u, v)
    elif kind == "permute":
        order_a = compute_caus_order(dag)
        perm, coef_b = np.arange(p), coef_a.copy()
        meta["reorder_failed"] = True
        for _ in range(REORDER_TRIES):
            perm = rng.permutation(p)
            coef_b = np.zeros_like(coef_a)
            coef_b[np.ix_(perm, perm)] = coef_a                  # coef_b[perm[i], perm[j]] = coef_a[i, j]
            if not np.array_equal(compute_caus_order((coef_b != 0).astype(int)), order_a):
                meta["reorder_failed"] = False
                break
        meta["perm"] = perm.tolist()
    # cạnh bị đổi = hiệu đối xứng của hai tập cạnh (null: rỗng)
    changed = tuple((int(i), int(j)) for i, j in np.argwhere((coef_a != 0) != (coef_b != 0)))
    return dag, coef_a, coef_b, changed, meta


def _regime_z(coef: np.ndarray, n: int, noise_df: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    r"""$Z = Z^\circ D^{-1}$ (chuẩn hoá phương sai như ``simulate_censored_garch_scm``) và hệ số sau chuẩn hoá."""
    p = coef.shape[0]
    eps = rng.standard_t(noise_df, size=(n, p))
    z0 = linear_scm(coef, eps)
    inv = np.linalg.inv(np.eye(p) - coef)
    d = np.sqrt(noise_df / (noise_df - 2.0) * np.sum(inv ** 2, axis=0))
    return z0 / d, coef * d[:, None] / d[None, :]


def _sigma_path(n: int, noise_df: float, garch: tuple[tuple[float, float], tuple[float, float]], target_vol: float,
                rng: np.random.Generator) -> np.ndarray:
    r"""MỘT đường $\sigma_t$ chung cho mọi mã: GARCH(1,1) điều khiển bởi nhiễu chung $t_\nu$ chuẩn hoá phương sai 1."""
    shock = rng.standard_t(noise_df, size=(n + GARCH_BURN, 1)) / np.sqrt(noise_df / (noise_df - 2.0))
    path = garch_scale_paths(shock, rng, garch[0], garch[1], target_vol, GARCH_BURN)[:, 0]
    # MỨC (trung vị) của $\sigma$ = target_vol; giữ nguyên hình dạng dao động
    return path / np.median(path) * target_vol


def simulate_regime_pair(scenario: str, n_max: int, p: int, rng: np.random.Generator, *,
                         sigma_ratio: float = 2.0, noise_df: float = 3.0, prob_connect: float = 0.3,
                         coef: tuple[float, float] = (0.1, 0.9), **sigma_kw: object) -> RegimePair:
    r"""Sinh một cặp chế độ (bình ổn rồi căng thẳng, mỗi chế độ $n_{\max}$ phiên) theo ``scenario``.

    Mỗi chế độ: $\varepsilon \sim t_\nu$, $Z = Z^\circ / d$, $\sigma_t$ chung cho mọi mã;
    chế độ căng thẳng nhân ``sigma_ratio``.
    $X = \sigma_t \odot Z$ và nhánh $Z$ trả về là $X / \sigma_t$ (oracle). ``sigma_kw``: ghi đè ``target_vol``,
    ``garch_calm``, ``garch_stress`` (mặc định ``SIGMA_DEFAULTS``, giá trị tạm). Cấu trúc A và dữ liệu nhiễu rút từ
    ``rng``
    theo cùng thứ tự cho mọi kịch bản (nhánh RNG riêng cho phần đổi cấu trúc) nên các kịch bản dùng được số ngẫu
    nhiên chung.
    Lỗi: kịch bản lạ; $p < 2$; ``noise_df`` $\le 2$; ``sigma_ratio`` $\le 0$; $n_{\max} < 10$.
    """
    if scenario not in POWER_SCENARIOS:
        raise ValueError(f"kịch bản không tồn tại: {scenario!r}; chọn trong {sorted(POWER_SCENARIOS)}")
    if p < 2:
        raise ValueError("p phải >= 2")
    if noise_df <= 2:
        raise ValueError("noise_df phải > 2 (cần phương sai hữu hạn để chuẩn hoá)")
    if sigma_ratio <= 0:
        raise ValueError("sigma_ratio phải > 0")
    if n_max < 10:
        raise ValueError("n_max phải >= 10")
    unknown = set(sigma_kw) - set(SIGMA_DEFAULTS)
    if unknown:
        raise ValueError(f"tham số sigma không hợp lệ: {sorted(unknown)}")
    sig = {**SIGMA_DEFAULTS, **sigma_kw}

    dag = random_dag(p, prob_connect, rng)
    coef_a = random_coeff(dag, rng, coef[0], coef[1], two_intervals=False)
    rng_struct = np.random.default_rng(int(rng.integers(2 ** 62)))      # luôn tiêu thụ 1 lần rút => CRN giữa kịch bản
    dag_a, coef_a, coef_b, changed, meta = _structure(scenario, dag, coef_a, coef, rng_struct)
    z_a, b_a = _regime_z(coef_a, n_max, noise_df, rng)
    z_b, b_b = _regime_z(coef_b, n_max, noise_df, rng)
    sigma_a = _sigma_path(n_max, noise_df, sig["garch_calm"], sig["target_vol"], rng)
    sigma_b = _sigma_path(n_max, noise_df, sig["garch_stress"], sig["target_vol"], rng) * sigma_ratio
    sigma = np.concatenate([sigma_a, sigma_b])
    z = np.vstack([z_a, z_b])
    x = sigma[:, None] * z
    index = pd.bdate_range("2000-01-03", periods=2 * n_max)
    cols = [f"X{j + 1}" for j in range(p)]
    labels = pd.Series(np.array([STATES[0]] * n_max + [STATES[1]] * n_max, dtype=object), index=index, name="regime")
    reg = RegimeLabels(labels, spells_from_labels(labels), "events", None, {"simulated": True})
    order_a = compute_caus_order(dag_a)
    order_b = compute_caus_order((coef_b != 0).astype(int))
    return RegimePair(
        x=pd.DataFrame(x, index=index, columns=cols), z=pd.DataFrame(x / sigma[:, None], index=index, columns=cols),
        sigma=sigma, labels=reg, b_a=b_a, b_b=b_b, order_a=order_a, order_b=order_b,
        tau_true=1.0 if np.array_equal(order_a, order_b) else order_agreement(order_a, order_b),
        changed_edges=changed,
        meta={**meta, "scenario": scenario, "sigma_ratio": sigma_ratio, "dag_edges": int(dag_a.sum())})


# ---------------------------------------------------------------------------
# Đặc tả (khoá đệm), worker, chạy, tổng hợp
# ---------------------------------------------------------------------------

def _sim_defaults() -> dict[str, object]:
    """Tham số mặc định của ``simulate_regime_pair`` (thuộc khoá đệm: đổi mặc định thì đệm đổi)."""
    params = inspect.signature(simulate_regime_pair).parameters
    return {k: params[k].default for k in ("noise_df", "prob_connect", "coef")}


def power_spec(*, scenarios, sigma_ratios, ns, n_reps, p, n_boot, n_perm, block_size, alpha, seed, size_ratio=2.0,
               n_sub=10, n_sub_delta=3, delta_test="permutation", n_sub_tau=3) -> dict[str, object]:
    r"""Khoá đệm: MỌI tham số ảnh hưởng kết quả (kể cả nội dung kịch bản, mặc định sinh dữ liệu, ``SIGMA_DEFAULTS``);
    KHÔNG gồm ``n_jobs``, ``use_cache``. Lỗi: kịch bản lạ, ``ns`` rỗng hoặc có phần tử nhỏ hơn $2p$,
    ``sigma_ratios`` $\le 0$."""
    scenarios = tuple(scenarios)
    unknown = set(scenarios) - set(POWER_SCENARIOS)
    if unknown or not scenarios:
        raise ValueError(f"kịch bản không hợp lệ: {sorted(unknown) or 'rỗng'}; chọn trong {sorted(POWER_SCENARIOS)}")
    ns = tuple(sorted(int(n) for n in ns))
    if not ns or ns[0] < 2 * p:
        raise ValueError(f"ns phải khác rỗng và mỗi phần tử >= 2p = {2 * p}")
    sigma_ratios = tuple(float(s) for s in sigma_ratios)
    if not sigma_ratios or min(sigma_ratios) <= 0:
        raise ValueError("sigma_ratios phải khác rỗng và dương")
    if min(n_reps, n_boot, n_perm, block_size, n_sub) < 1:
        raise ValueError("n_reps, n_boot, n_perm, block_size, n_sub phải >= 1")
    if size_ratio < 1:
        raise ValueError("size_ratio (cỡ chế độ B / cỡ chế độ A) phải >= 1")
    if not 1 <= n_sub_delta <= n_sub:
        raise ValueError("n_sub_delta phải thuộc [1, n_sub]")
    if not 1 <= n_sub_tau <= n_sub:
        raise ValueError("n_sub_tau phải thuộc [1, n_sub]")
    if delta_test not in DELTA_TESTS:
        raise ValueError(f"delta_test phải thuộc {DELTA_TESTS}")
    return {"scenarios": list(scenarios), "scenario_params": {sc: POWER_SCENARIOS[sc] for sc in scenarios},
            "sigma_ratios": list(sigma_ratios), "ns": list(ns), "n_reps": n_reps, "p": p, "n_boot": n_boot,
            "n_perm": n_perm, "block_size": block_size, "alpha": alpha, "seed": seed, "k_rule": "floor(n^0.4)",
            "size_ratio": float(size_ratio), "n_sub": n_sub, "n_sub_delta": n_sub_delta, "n_sub_tau": n_sub_tau,
            "delta_test": delta_test,
            "series": ["X", "Z"], "reorder_tries": REORDER_TRIES,
            "p_tau_rule": "T=mean tau over n_sub_tau subsamples; null = same pipeline as delta",
            "sim": _sim_defaults(),
            "sigma_defaults": SIGMA_DEFAULTS, "garch_burn": GARCH_BURN, "pairing": "crn_prefix"}


def _power_rep(scenario: str, sigma_ratio: float, rep: int, ss: np.random.SeedSequence, ns: tuple[int, ...], p: int,
               n_boot: int, n_perm: int, block_size: int, alpha: float, size_ratio: float = 1.0, n_sub: int = 1,
               n_sub_delta: int = 1, delta_test: str = "permutation", n_sub_tau: int = 1) -> list[dict]:
    r"""Một lần lặp: sinh MỘT cặp rồi với mỗi $n$ lấy $n$ phiên ĐẦU của chế độ A và ``round(size_ratio * n)`` phiên đầu
    của chế độ B (mẫu lồng nhau); so sánh trên $X$ và $Z$ bằng ``compare_regimes`` (cùng $n$, cùng $k$)."""
    fresh = np.random.SeedSequence(ss.entropy, spawn_key=ss.spawn_key)     # spawn() thay đổi trạng thái => dùng bản mới
    children = fresh.spawn(1 + 2 * len(ns))
    n_sim = int(np.ceil(size_ratio * max(ns)))                             # mỗi chế độ sinh đủ cho cỡ lớn nhất
    pair = simulate_regime_pair(scenario, n_sim, p, np.random.default_rng(children[0]), sigma_ratio=sigma_ratio)
    changed = set(pair.changed_edges)
    names = list(pair.x.columns)
    rows: list[dict] = []
    for a, n in enumerate(sorted(ns)):
        n_b = int(round(size_ratio * n))
        index = pair.x.index[:n + n_b]
        labels = pd.Series(np.array([STATES[0]] * n + [STATES[1]] * n_b, dtype=object), index=index, name="regime")
        reg = RegimeLabels(labels, spells_from_labels(labels), "events")
        take = np.r_[0:n, n_sim:n_sim + n_b]
        for b, (series, frame) in enumerate((("X", pair.x), ("Z", pair.z))):
            seed = int(children[1 + 2 * a + b].generate_state(1)[0])
            sub = pd.DataFrame(frame.to_numpy()[take], index=index, columns=names)
            cmp = compare_regimes(sub, reg, series=series, n_sub=n_sub, n_sub_delta=n_sub_delta,
                                  n_sub_tau=n_sub_tau, block_size=block_size, n_boot=n_boot, n_perm=n_perm, alpha=alpha,
                                  delta_test=delta_test, seed=seed)
            d = cmp.delta
            on_changed = d[[(i, j) in changed for i, j in zip(d["nguyen_nhan"].map(names.index),
                                                            d["ket_qua"].map(names.index), strict=True)]]
            rows.append({"scenario": scenario, "sigma_ratio": sigma_ratio, "n": n, "rep": rep, "series": series,
                         "k": cmp.k, "tau_true": pair.tau_true, "tau_obs": cmp.tau_summary["tau_stat"],
                         "p_tau": cmp.tau_summary["p_tau"], "n_sig_bh": int(d["co_y_nghia"].sum()),
                         "any_sig_bh": bool(d["co_y_nghia"].any()),
                         "p_changed_min": float(on_changed["p"].min()) if changed else np.nan,
                         "sig_changed": float(on_changed["co_y_nghia"].any()) if changed else np.nan,
                         "dag_edges": int(pair.meta["dag_edges"]), "n_b": n_b,
                         "forced_edge": bool(pair.meta["forced_edge"]),
                         "reorder_failed": bool(pair.meta["reorder_failed"])})
    return rows


def run_regime_power(*, scenarios=tuple(POWER_SCENARIOS), sigma_ratios=(1.0, 2.0, 3.0), ns=(250, 500, 1000),
                     n_reps: int = 200, p: int = 12, n_boot: int = 99, n_perm: int = 99, block_size: int = 10,
                     alpha: float = 0.05, seed: int = config.EASE_SEED, size_ratio: float = 2.0, n_sub: int = 10,
                     n_sub_delta: int = 3, delta_test: str = "permutation", n_sub_tau: int = 3,
                     n_jobs: int | None = None,
                     use_cache: bool | None = None) -> pd.DataFrame:
    """Monte Carlo lực phát hiện: bảng dài, một dòng mỗi (kịch bản, ``sigma_ratio``, $n$, lần lặp, chuỗi $X$/$Z$).

    Lần lặp ``r`` dùng CÙNG hạt giống cho mọi (kịch bản, ``sigma_ratio``) (số ngẫu nhiên chung); đệm trong
    ``data/interim``.
    Mặc định "full" (200 lần lặp, 99 hoán vị/bootstrap) là cấu hình tạm: sai số Monte Carlo của tỷ lệ 0,05 cỡ 0,015.
    """
    spec = power_spec(scenarios=scenarios, sigma_ratios=sigma_ratios, ns=ns, n_reps=n_reps, p=p, n_boot=n_boot,
                      n_perm=n_perm, block_size=block_size, alpha=alpha, seed=seed, size_ratio=size_ratio,
                      n_sub=n_sub, n_sub_delta=n_sub_delta, delta_test=delta_test, n_sub_tau=n_sub_tau)
    want = set(spec["scenarios"])

    def compute() -> pd.DataFrame:
        seeds = spawn_seeds(seed, n_reps)
        tasks = [(sc, s, r, seeds[r], tuple(spec["ns"]), p, n_boot, n_perm, block_size, alpha,
                 size_ratio, n_sub, n_sub_delta, delta_test, n_sub_tau)
                 for sc in spec["scenarios"] for s in spec["sigma_ratios"] for r in range(n_reps)]
        return pd.DataFrame([row for rows in pmap(_power_rep, tasks, n_jobs) for row in rows],
                            columns=list(RESULT_COLUMNS))

    def valid(frame: pd.DataFrame) -> bool:
        return (set(RESULT_COLUMNS) <= set(frame.columns) and set(frame["scenario"]) == want
                and bool((frame.groupby(["scenario", "sigma_ratio", "n", "series"])["rep"].nunique() == n_reps).all()))

    return cached_frame("regime_power", spec, compute, REGIME_POWER_VERSION, enabled=use_cache, validate=valid)


def run_power_preset(preset: str = "quick", **overrides) -> pd.DataFrame:
    """Chạy ``run_regime_power`` với cấu hình ``PRESETS[preset]`` (ghi đè bằng ``overrides``)."""
    if preset not in PRESETS:
        raise ValueError(f"preset phải thuộc {sorted(PRESETS)}")
    return run_regime_power(**{**PRESETS[preset], **overrides})


def summarize_power(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    r"""Tỷ lệ bác bỏ theo (``scenario``, ``sigma_ratio``, ``n``, ``series``) kèm sai số chuẩn Monte Carlo.

    ``ty_le_tau`` = tỷ lệ ``p_tau < alpha``; ``ty_le_delta`` = tỷ lệ lần lặp có ít nhất một cạnh có ý nghĩa sau BH;
    ``ty_le_canh_doi`` = tỷ lệ lần lặp mà một cạnh bị đổi có ý nghĩa (NaN với null). Với null đây là báo động giả,
    với kịch bản đổi cấu trúc là lực phát hiện (power). ``se_*`` = $\sqrt{r(1-r)/R}$.
    Lần lặp có ``reorder_failed`` (không đổi được thứ tự) bị LOẠI khỏi các tỷ lệ; ``n_loai`` là số lần lặp bị loại và
    ``ty_le_forced`` là tỷ lệ lần lặp phải ép thêm cạnh vào DAG (trên các lần lặp giữ lại).
    """
    keys = ["scenario", "sigma_ratio", "n", "series"]
    failed = df["reorder_failed"].astype(bool) if "reorder_failed" in df else pd.Series(False, index=df.index)
    forced = df["forced_edge"].astype(float) if "forced_edge" in df else pd.Series(0.0, index=df.index)
    work = df.assign(_tau=(df["p_tau"] < alpha).astype(float), _delta=df["any_sig_bh"].astype(float), _forced=forced)
    total = work.groupby(keys, sort=True)["rep"].nunique().rename("n_total")
    kept = work[~failed].groupby(keys, sort=True).agg(
        ty_le_tau=("_tau", "mean"), ty_le_delta=("_delta", "mean"), ty_le_canh_doi=("sig_changed", "mean"),
        ty_le_forced=("_forced", "mean"), tau_obs_tb=("tau_obs", "mean"), tau_true_tb=("tau_true", "mean"),
        n_reps=("rep", "nunique"))
    out = total.to_frame().join(kept).reset_index()
    out["n_reps"] = out["n_reps"].fillna(0).astype(int)
    out["n_loai"] = out["n_total"] - out["n_reps"]
    out = out.drop(columns="n_total")
    for col in ("ty_le_tau", "ty_le_delta", "ty_le_canh_doi"):
        out["se_" + col[6:]] = np.sqrt(out[col] * (1 - out[col]) / out["n_reps"].where(out["n_reps"] > 0))
    return out
