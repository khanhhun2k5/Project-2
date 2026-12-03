"""(E6) Tổng hợp giả định, báo cáo PDF và ``run_all`` của quy trình EASE."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..causal.ease import EaseResult
from ..core.logging import timed_step
from ..reporting import ReportWriter, build_combined_pdf
from .common import DATASET_VI, MAIN_DATASET, _w, make_writer
from .steps_assumptions import stepE4_assumptions, stepE4_noise_suite
from .steps_data import stepE1_data, stepE1_tail_shape
from .steps_ease import stepE2_baselines, stepE2_ease, stepE2_tail_coeff_path
from .steps_robustness import stepE3_bootstrap_sid, stepE3_robustness, stepE3_time_direction
from .steps_simulation import stepE5_simulation
from .steps_theory import stepE0_configurations, stepE0_k_exponent, stepE0_methods, stepE0_validation


# ===========================================================================
# (E6) Tổng hợp
# ===========================================================================

# Giả định → (quy tắc chẩn đoán, kịch bản mô phỏng tương ứng)
ASSUMPTION_MAP: list[tuple[str, str, str]] = [
    ("A1 Nhiễu đuôi nặng, biến thiên chính quy (đuôi trái)", "A1 không RV > 25% số đuôi trái", "gaussian"),
    (r"A2 Cùng chỉ số đuôi $\alpha$", r"A2 dị biệt $\alpha$: $I^2 > 0.65$", "unequal_alpha"),
    ("A3/A4 Nhiễu độc lập, không biến ẩn", "A3/A4 phụ thuộc đuôi phần dư", "market_factor"),
    ("A5 Quan sát i.i.d. (không cụm cực trị)", r"A5 chỉ số cực trị $\theta < 0.8$", "garch_indep"),
    ("A6 Quan hệ tuyến tính", "A6 RESET > 20% biến", "nonlinear"),
]


def assumption_synthesis(flags: pd.DataFrame, rates: pd.DataFrame, accuracy: pd.DataFrame) -> pd.DataFrame:
    acc = accuracy.set_index("scenario")
    rows = []
    for assumption, rule, scen in ASSUMPTION_MAP:
        row = {"gia_dinh": assumption, "chan_doan": rule,
               "bao_dong_sai_mo_phong": rates.loc["baseline", rule] if "baseline" in rates.index else np.nan,
               "do_manh_mo_phong": rates.loc[scen, rule] if scen in rates.index else np.nan,
               "kich_ban": scen,
               "tang_sai_thu_tu": acc.loc[scen, "delta_vs_baseline"] if scen in acc.index else np.nan}
        for ds in flags.columns:
            row[ds] = "VI PHẠM" if flags.loc[rule, ds] else "ổn"
        rows.append(row)
    return pd.DataFrame(rows)


@timed_step()
def stepE6_report(e2: dict[str, object], e3: dict[str, object], e4: dict[str, object],
                  e5: dict[str, pd.DataFrame], writer: ReportWriter | None = None) -> Path:
    w = _w(writer)
    synth = assumption_synthesis(e4["flags"], e5["detection_rates"], e5["accuracy"])
    w.save_table(synth, "E6_assumption_synthesis",
                 "Tổng hợp: giả định, chẩn đoán (kích thước/độ mạnh từ mô phỏng) và kết quả trên dữ liệu thật")
    main: EaseResult = e2["results"][MAIN_DATASET]
    stab = e3["summary"].set_index("kiem_tra")["gia_tri"]
    violated_main = synth.loc[synth[MAIN_DATASET] == "VI PHẠM", "gia_dinh"].tolist()
    lines = [
        f"Thứ tự EASE ({DATASET_VI[MAIN_DATASET]}, " + r"$\Gamma^L$): " + " -> ".join(main.labels),
        f"Nút gốc giữ nguyên ở {stab.iloc[2]:.0%} mẫu bootstrap; Kendall tau trung vị bootstrap = {stab.iloc[0]:.2f};"
        f" Kendall tau hai nửa mẫu = {stab.iloc[3]:.2f}.",
        "",
        "Giả định bị báo vi phạm trên lợi suất ngày gốc: " + ("; ".join(violated_main) if violated_main else "không có"),
        "Dữ liệu dùng nguyên biến gốc (không lọc phần dư); hệ số đuôi nhân quả trái Gamma^L (đuôi lỗ).",
        "Mọi quy tắc chẩn đoán đã được hiệu chỉnh bằng Monte Carlo (E5, E6).",
    ]
    return build_combined_pdf(
        w, out_name="EASE_report", summary_lines=lines,
        key_tables={"Tổng hợp giả định": synth, "Thứ tự theo phương pháp": e2["orders_table"],
                    "Độ vững của thứ tự": e3["summary"]},
        title="EASE — khám phá thứ tự nhân quả đuôi nặng trên cổ phiếu HOSE",
        intro_lines=["Quy trình: (E0) lý thuyết + mô phỏng -> (E1) dữ liệu gốc, xi GPD đuôi trái -> (E2) EASE Gamma^L,",
                     "baseline, Gamma^L theo k -> (E3) độ vững, DAG, SID bootstrap, chiều thời gian -> (E4) giả định",
                     "nhiễu + von Mises -> (E5) Monte Carlo -> (E6)."])


QUICK_N_BOOT = 20      # chế độ --quick: số mẫu bootstrap tối đa ở mọi bước


def run_all(n_reps: int = 30, bench_reps: int = 20) -> Path:
    """Chạy trọn quy trình E0 -> E6. ``config.RUN.quick``: ít lần lặp/bootstrap, ghi vào ``report/_quick``."""
    from ..eda.steps_data import load_processed
    quick = config.RUN.quick
    boot = {"n_boot": QUICK_N_BOOT} if quick else {}
    w = make_writer()
    processed = load_processed()
    stepE0_configurations(w)
    stepE0_validation(w, **({"n_reps": n_reps} if quick else {}))
    if quick:                                           # lưới nhỏ: p = 12, n = 3000 chạy hàng chục phút
        stepE0_k_exponent(w, ns=(500, 1000), ps=(4, 7), alphas=(1.5, 2.5), n_reps=n_reps)
        stepE0_methods(w, ns=(500,), ps=(4, 7), n_reps=bench_reps)
    else:
        stepE0_k_exponent(w)
        stepE0_methods(w, n_reps=bench_reps)
    e1 = stepE1_data(processed, w)
    stepE1_tail_shape(e1["datasets"], w)
    e2 = stepE2_ease(e1["datasets"], w)
    stepE2_baselines(e1["datasets"], w, **({"n_boot": 10} if quick else {}))
    stepE2_tail_coeff_path(e1["datasets"], w, **boot)
    e3 = stepE3_robustness(e1["datasets"], processed, w, **boot)
    stepE3_bootstrap_sid(e1["datasets"], w, **boot, **({"sim_reps": n_reps} if quick else {}))
    stepE3_time_direction(e1["datasets"], processed, w)
    e4 = stepE4_assumptions(e1["datasets"], w,
                            **({"n_boot": QUICK_N_BOOT, "n_perm": 49} if quick else {}))
    stepE4_noise_suite(e1["datasets"], w, **({"n_perm": 49, "n_mc": 49} if quick else {}))
    main = e1["datasets"][MAIN_DATASET]
    alpha = float(e4["alpha"].query("dataset == @MAIN_DATASET")["alpha_hill"].median())
    e5 = stepE5_simulation(len(main), main.shape[1], alpha, w, n_reps=n_reps)
    return stepE6_report(e2, e3, e4, e5, w)
