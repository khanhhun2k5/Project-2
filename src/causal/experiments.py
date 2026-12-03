r"""Thí nghiệm Monte Carlo: (i) EASE suy giảm thế nào khi từng giả định bị vi phạm,
(ii) các kiểm định chẩn đoán có phát hiện được vi phạm đó không (độ mạnh / kích thước).

Mỗi lần lặp: sinh dữ liệu theo kịch bản $\to$ EASE $\to$ độ sai thứ tự so với DAG thật
$\to$ chạy bộ chẩn đoán trên chính dữ liệu đó (dùng thứ tự EASE ước lượng, như với dữ liệu thật).
Các quy tắc phát hiện (``DETECTION_RULES``) được dùng NGUYÊN VẸN cho dữ liệu thật, nhờ đó
tỷ lệ báo động ở kịch bản ``baseline`` chính là sai lầm loại I thực nghiệm của quy tắc.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from ..core.parallel import pmap, spawn_seeds
from ..tail import DetectorConfig, RegularVariationDetector
from . import diagnostics as dg
from .ease import ancestral_inversion_rate, compute_ancestral_distance, ease
from .sid import sid_order
from .simulation import SCENARIOS, simulate_scenario

# Bộ phát hiện RV không bootstrap (nhanh). Quy tắc A1 dùng bộ này cho CẢ mô phỏng và dữ liệu
# thật; kết luận đầy đủ (có bootstrap GOF) chỉ để mô tả.
FAST_RV = RegularVariationDetector(DetectorConfig(n_boot=0))
# Cấu hình chẩn đoán DÙNG CHUNG cho mô phỏng và dữ liệu thật — để báo động sai / độ mạnh
# ước lượng bằng Monte Carlo mô tả đúng quy tắc được áp dụng cho dữ liệu HOSE.
DIAG_N_BOOT = 200
DIAG_N_PERM = 299


def not_rv_fraction(data: np.ndarray, detector: RegularVariationDetector = FAST_RV) -> float:
    """Tỷ lệ biến có ĐUÔI TRÁI bị bộ phát hiện kết luận KHÔNG biến thiên chính quy."""
    arr = np.asarray(data, dtype=float)
    flags = [detector.diagnose_returns(arr[:, j], "left").verdict.is_not_regularly_varying
             for j in range(arr.shape[1])]
    return float(np.mean(flags))


def diagnostic_summary(data: np.ndarray, order: np.ndarray, seed: int, n_boot: int = DIAG_N_BOOT,
                       n_perm: int = DIAG_N_PERM, rv_detector: RegularVariationDetector = FAST_RV,
                       censored: np.ndarray | None = None) -> dict[str, float]:
    r"""Các chỉ số tóm tắt mà ``DETECTION_RULES`` dùng (cho cả mô phỏng và dữ liệu thật).

    ``censored``: mặt nạ giá trị bị cắt cụt ở thang gốc. Không có $\Rightarrow$ dùng hoà làm đại diện
    (đúng khi dữ liệu chưa bị biến đổi sau khi cắt).
    """
    if censored is None:
        cens = float(dg.tail_tie_fraction(data).mean())
    else:
        cens = float(dg.censored_tail_fraction(data, censored).mean())
    _, hom = dg.tail_index_homogeneity(data, n_boot=n_boot, seed=seed)
    serial = dg.serial_dependence_table(data)
    resid = dg.sequential_residuals(data, order)
    _, ind = dg.extremal_independence_test(resid, n_perm=n_perm, seed=seed)
    reset = dg.reset_linearity(data, order)
    return {
        "not_rv_fraction": not_rv_fraction(data, rv_detector),
        "tie_fraction": float(dg.tail_tie_fraction(data).mean()),
        "censored_fraction": cens,
        "alpha_homog_p": hom["p_value"], "alpha_i2": hom["i2"],
        "extremal_index_mean": float(serial["extremal_index"].mean()),
        "lb_sq_reject": float((serial["lb_sq_p"] < 0.05).mean()),
        "resid_dep_p": ind["global_p"], "resid_dep_excess": ind["global_excess"],
        "resid_dep_flag": float(ind["global_p"] < 0.05 and ind["global_excess"] > 0.15),
        "reset_reject": float((reset["p_bh"] < 0.05).mean()) if not reset.empty else np.nan,
    }


def run_single(scenario: str, n: int, p: int, rng: np.random.Generator, alpha: float = 3.0,
               prob_connect: float | None = None, with_diagnostics: bool = True,
               n_boot: int = DIAG_N_BOOT, n_perm: int = DIAG_N_PERM) -> dict[str, float | str]:
    sim = simulate_scenario(scenario, n, p, rng, alpha=alpha, prob_connect=prob_connect)
    res = ease(sim.data)
    random_order = rng.permutation(p)
    row: dict[str, float | str] = {
        "scenario": scenario, "n": sim.data.shape[0], "p": p, "n_edges": float(sim.dag.sum()),
        "ad_ease": compute_ancestral_distance(sim.dag, res.order),
        "ad_random": compute_ancestral_distance(sim.dag, random_order),
        "inv_ease": ancestral_inversion_rate(sim.dag, res.order),
        "inv_random": ancestral_inversion_rate(sim.dag, random_order),
        "sid_ease": sid_order(sim.dag, res.order),
        "sid_random": sid_order(sim.dag, random_order),
    }
    if with_diagnostics:
        row.update(diagnostic_summary(sim.data, res.order, int(rng.integers(0, 2**31 - 1)),
                                      n_boot=n_boot, n_perm=n_perm, censored=sim.censored))
    return row


def _violation_rep(name: str, rep: int, ss: np.random.SeedSequence, n: int, p: int, alpha: float,
                   prob_connect: float | None, with_diagnostics: bool, n_boot: int,
                   n_perm: int) -> dict[str, float | str]:
    row = run_single(name, n, p, np.random.default_rng(ss), alpha, prob_connect, with_diagnostics,
                     n_boot, n_perm)
    row["rep"] = rep
    return row


def run_violation_experiment(scenarios: Iterable[str] | None = None, n_reps: int = 30, n: int = 2000,
                             p: int = 10, alpha: float = 3.0, prob_connect: float | None = None,
                             seed: int = 20261203, with_diagnostics: bool = True,
                             n_boot: int = DIAG_N_BOOT, n_perm: int = DIAG_N_PERM,
                             n_jobs: int | None = None) -> pd.DataFrame:
    """Chạy ``n_reps`` lần cho mỗi kịch bản. Hạt giống con độc lập theo (kịch bản, lần lặp),
    nên kết quả không phụ thuộc ``n_jobs``."""
    scenarios = list(MAIN_SCENARIOS) if scenarios is None else list(scenarios)
    seeds = spawn_seeds(seed, len(scenarios), n_reps)
    tasks = [(scenarios[i // n_reps], i % n_reps, ss, n, p, alpha, prob_connect, with_diagnostics, n_boot, n_perm)
             for i, ss in enumerate(seeds)]
    return pd.DataFrame(pmap(_violation_rep, tasks, n_jobs))


def _consistency_rep(alpha: float, n: int, p: int, prob_connect: float, ss: np.random.SeedSequence) -> dict[str, float]:
    rng = np.random.default_rng(ss)
    sim = simulate_scenario("baseline", n, p, rng, alpha=alpha, prob_connect=prob_connect)
    order, rnd = ease(sim.data).order, rng.permutation(p)
    return {"alpha": alpha, "n": n,
            "inv_ease": ancestral_inversion_rate(sim.dag, order),
            "inv_random": ancestral_inversion_rate(sim.dag, rnd),
            "sid_ease": sid_order(sim.dag, order), "sid_random": sid_order(sim.dag, rnd)}


def run_consistency_experiment(ns: Iterable[int], p: int, alphas: Iterable[float], n_reps: int,
                               prob_connect: float, seed: int, n_jobs: int | None = None) -> pd.DataFrame:
    r"""SID và tỷ lệ đảo chiều tổ tiên của EASE (dữ liệu thoả giả định) theo ($\alpha$, n), mỗi ô ``n_reps`` lần."""
    ns, alphas = list(ns), list(alphas)
    seeds = spawn_seeds(seed, len(alphas), len(ns), n_reps)
    tasks = [(alphas[i // (len(ns) * n_reps)], ns[(i // n_reps) % len(ns)], p, prob_connect, ss)
             for i, ss in enumerate(seeds)]
    return pd.DataFrame(pmap(_consistency_rep, tasks, n_jobs))


# Quy tắc báo vi phạm: nhãn → (cột chỉ số, phép so sánh). Ngưỡng của A2 và A3/A4 được hiệu
# chỉnh bằng mô phỏng (xem notebook 03): Hill có chệch bậc hai nên p-value Wald quá nhạy;
# kiểm định phần dư là kiểm định ĐỒNG THỜI (giả định + thứ tự ước lượng đúng).
DETECTION_RULES: dict[str, tuple[str, str]] = {
    "A1 không RV > 25% số đuôi trái": ("not_rv_fraction", "> 0.25"),
    r"A2 dị biệt $\alpha$: $I^2 > 0.65$": ("alpha_i2", "> 0.65"),
    "A3/A4 phụ thuộc đuôi phần dư": ("resid_dep_flag", "> 0.5"),
    r"A5 chỉ số cực trị $\theta < 0.8$": ("extremal_index_mean", "< 0.8"),
    r"A5 Ljung–Box $X^2$ > 50% biến": ("lb_sq_reject", "> 0.5"),
    "A6 RESET > 20% biến": ("reset_reject", "> 0.2"),
}
# Quy tắc chỉ dùng trong notebook về biên độ giá (05): tỷ lệ cực trị bị cắt cụt
CENSORING_RULE: dict[str, tuple[str, str]] = {"A1' cắt cụt > 10% cực trị": ("censored_fraction", "> 0.10")}
# Kịch bản Monte Carlo của quy trình chính (kịch bản "clipped" thuộc notebook biên độ giá)
MAIN_SCENARIOS: tuple[str, ...] = tuple(s for s in SCENARIOS if s != "clipped")


def _flag(values: pd.Series, rule: str) -> pd.Series:
    op, thr = rule.split()
    thr_f = float(thr)
    return values > thr_f if op == ">" else values < thr_f


def detection_rates(results: pd.DataFrame, rules: dict[str, tuple[str, str]] | None = None) -> pd.DataFrame:
    """Tỷ lệ lần lặp mà mỗi chẩn đoán báo vi phạm, theo kịch bản (baseline = sai lầm loại I)."""
    rules = DETECTION_RULES if rules is None else rules
    out = {label: _flag(results[col], rule).groupby(results["scenario"]).mean()
           for label, (col, rule) in rules.items() if col in results}
    table = pd.DataFrame(out)
    return table.reindex([s for s in SCENARIOS if s in table.index])


def apply_detection_rules(values: dict[str, float],
                          rules: dict[str, tuple[str, str]] | None = None) -> dict[str, bool]:
    """Áp dụng cùng quy tắc cho một bộ chỉ số tóm tắt (dữ liệu thật)."""
    rules = DETECTION_RULES if rules is None else rules
    return {label: bool(_flag(pd.Series([values[col]]), rule).iloc[0])
            for label, (col, rule) in rules.items() if col in values}


def summarize_accuracy(results: pd.DataFrame) -> pd.DataFrame:
    r"""Độ sai thứ tự theo kịch bản: trung bình $\pm$ sai số chuẩn, so với baseline và thứ tự ngẫu nhiên."""
    g = results.groupby("scenario")
    table = pd.DataFrame({
        "inv_ease_mean": g["inv_ease"].mean(), "inv_ease_se": g["inv_ease"].sem(),
        "inv_random_mean": g["inv_random"].mean(),
        "ad_ease_mean": g["ad_ease"].mean(), "ad_random_mean": g["ad_random"].mean(),
        "exact_order_rate": g["inv_ease"].apply(lambda s: float((s == 0).mean())),
    })
    if "sid_ease" in results:
        table["sid_ease_mean"] = g["sid_ease"].mean()
        table["sid_random_mean"] = g["sid_random"].mean()
    base = table.loc["baseline", "inv_ease_mean"] if "baseline" in table.index else np.nan
    table["delta_vs_baseline"] = table["inv_ease_mean"] - base
    table["violated"] = [SCENARIOS[s].violated for s in table.index]
    table = table.reindex([s for s in SCENARIOS if s in table.index])
    return table.rename_axis("scenario").reset_index()
