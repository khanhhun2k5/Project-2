"""(E5) Thí nghiệm Monte Carlo vi phạm giả định (kết quả được đệm trong data/interim)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..causal import experiments as ex
from ..causal.simulation import SCENARIOS as _ALL_SCENARIOS
from ..core.cache import cached_frame
from ..core.logging import timed_step
from ..plotting import PALETTE, create_subplots, panel_label
from ..reporting import ReportWriter
from ..tail import regular_variation as rv
from .common import CACHE_VERSION, _w

SCENARIOS = {k: _ALL_SCENARIOS[k] for k in ex.MAIN_SCENARIOS}   # không gồm kịch bản cắt cụt (notebook 05)


# ===========================================================================
# (E5) Thí nghiệm vi phạm giả định
# ===========================================================================

@timed_step()
def stepE5_simulation(n: int, p: int, alpha: float, writer: ReportWriter | None = None,
                      n_reps: int = 30, prob_connect: float = 0.3, cache: bool = True,
                      seed: int = config.EASE_SEED, n_jobs: int | None = None) -> dict[str, pd.DataFrame]:
    r"""Monte Carlo hiệu chỉnh theo dữ liệu thật (cùng $n, p, \hat\alpha$). Kết quả được lưu đệm."""
    w = _w(writer)
    alpha = float(round(alpha, 1))
    spec = {"n": n, "p": p, "alpha": alpha, "reps": n_reps, "pc": prob_connect, "seed": seed,
            "scenarios": {k: v.description for k, v in SCENARIOS.items()},
            "rules": ex.DETECTION_RULES, "n_boot": ex.DIAG_N_BOOT, "n_perm": ex.DIAG_N_PERM}
    expected_cols = {col for col, _ in ex.DETECTION_RULES.values()}
    results = cached_frame(
        "ease_mc", spec,
        lambda: ex.run_violation_experiment(n_reps=n_reps, n=n, p=p, alpha=alpha, prob_connect=prob_connect,
                                            seed=seed, n_jobs=n_jobs),
        f"{CACHE_VERSION}+rv{rv.ALGO_VERSION}", cache and config.RUN.cache,
        validate=lambda df: expected_cols <= set(df.columns) and set(df["scenario"]) == set(SCENARIOS))
    accuracy = ex.summarize_accuracy(results)
    rates = ex.detection_rates(results)
    w.save_table(accuracy, "E5_accuracy",
                 f"Tỷ lệ đảo chiều tổ tiên và SID của EASE theo kịch bản (n={n}, p={p}, " + r"$\alpha$" + f"={alpha}, {n_reps} lần)")
    w.save_table(rates.reset_index(names="scenario"), "E5_detection_rates",
                 "Tỷ lệ lần lặp mỗi chẩn đoán báo vi phạm (dòng baseline = sai lầm loại I)")
    w.save_table(pd.DataFrame([{"scenario": s.name, "gia_dinh_vi_pham": s.violated, "mo_ta": s.description}
                               for s in SCENARIOS.values()]), "E5_scenarios", "Các kịch bản mô phỏng")

    fig, axes = create_subplots(1, 2, figsize=(16, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    order = [s for s in SCENARIOS if s in results["scenario"].unique()]
    metric = "sid_ease" if "sid_ease" in results else "inv_ease"
    data = [results.loc[results["scenario"] == s, metric].dropna() for s in order]
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6, medianprops={"color": PALETTE["ink"]},
                    flierprops={"markersize": 2})
    for patch, s in zip(bp["boxes"], order):
        patch.set_facecolor(PALETTE["blue_secondary"] if s == "baseline" else PALETTE["red_2"])
    rng = np.random.default_rng(0)
    for i, d in enumerate(data, start=1):
        ax.scatter(d, i + rng.uniform(-0.15, 0.15, d.size), s=6, color=PALETTE["ink"], alpha=0.5, zorder=3)
    rnd_col = "sid_random" if metric == "sid_ease" else "inv_random"
    ax.axvline(results[rnd_col].mean(), color=PALETTE["neutral_dark"], ls="--", lw=1)
    ax.text(results[rnd_col].mean() + 0.005, 0.01, "thứ tự ngẫu nhiên", transform=ax.get_xaxis_transform(),
            fontsize=8, color=PALETTE["neutral_dark"])
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.invert_yaxis()
    ax.set_xlabel("SID chuẩn hoá" if metric == "sid_ease" else "Tỷ lệ quan hệ tổ tiên bị đảo chiều")
    ax.set_title("EASE khi từng giả định bị vi phạm")
    panel_label(ax, "a")
    ax = axes[1]
    mat = rates.to_numpy(dtype=float)
    im = ax.imshow(mat, cmap="pub_blues", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] > 0.6 else PALETTE["ink"])
    ax.set_yticks(range(len(rates)), rates.index)
    ax.set_xticks(range(rates.shape[1]), [c.replace(": ", ":\n") for c in rates.columns], rotation=35,
                  ha="right", fontsize=8)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Tỷ lệ báo vi phạm")
    ax.set_title("Độ mạnh của chẩn đoán (dòng baseline = báo động sai)")
    panel_label(ax, "b")
    w.save_figure(fig, "E5_violation_experiments", "Thí nghiệm Monte Carlo: tác động của vi phạm giả định và độ mạnh chẩn đoán")
    return {"results": results, "accuracy": accuracy, "detection_rates": rates}
