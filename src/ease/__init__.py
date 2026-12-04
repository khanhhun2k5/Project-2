"""Quy trình EASE trên dữ liệu HOSE: E0 lý thuyết, E1 dữ liệu, E2 EASE, E3 độ vững, E4 giả định (nhiễu + von Mises), E5 Monte Carlo, E6 tổng hợp."""
from __future__ import annotations

from .common import (
    ALPHA_COLORS,
    CACHE_VERSION,
    DATASET_COLORS,
    DATASET_VI,
    MAIN_DATASET,
    METHOD_COLORS,
    NU_LABEL,
    NUS,
    ORDER_SEP,
    SECTOR_VI,
    make_writer,
)
from .report import ASSUMPTION_MAP, QUICK_N_BOOT, assumption_synthesis, run_all, stepE6_report
from .steps_assumptions import assumption_diagnostics, stepE4_assumptions, stepE4_noise_suite
from .steps_data import (
    build_datasets,
    censoring_masks,
    limit_masks,
    lower_coexceedance,
    select_universe,
    stepE1_data,
    stepE1_tail_shape,
)
from .steps_ease import (
    choose_pairs,
    ica_lingam_order,
    lingam_order,
    real_data_orders,
    run_ease_all,
    stepE2_baselines,
    stepE2_ease,
    stepE2_tail_coeff_path,
)
from .steps_regime import (
    EVENT_WINDOWS,
    plot_delta_gamma,
    plot_power_curves,
    plot_regime_labels,
    stepE7_compare,
    stepE7_power,
    stepE7_regimes,
)
from .steps_robustness import consensus_dag, draw_dag, stepE3_bootstrap_sid, stepE3_robustness, stepE3_time_direction
from .steps_simulation import stepE5_simulation
from .steps_theory import (
    CONFIGURATIONS,
    G12,
    G21,
    diamond_example,
    simulate_configuration,
    stepE0_configurations,
    stepE0_k_exponent,
    stepE0_methods,
    stepE0_validation,
)

__all__ = [
    "ALPHA_COLORS", "ASSUMPTION_MAP", "CACHE_VERSION", "CONFIGURATIONS", "DATASET_COLORS", "DATASET_VI", "G12",
    "EVENT_WINDOWS", "G21", "MAIN_DATASET", "METHOD_COLORS", "NU_LABEL", "NUS", "ORDER_SEP", "QUICK_N_BOOT",
    "SECTOR_VI",
    "assumption_diagnostics", "assumption_synthesis", "build_datasets", "censoring_masks", "choose_pairs",
    "consensus_dag", "diamond_example", "draw_dag", "ica_lingam_order", "limit_masks", "lingam_order", "lower_coexceedance",
    "make_writer", "plot_delta_gamma", "plot_power_curves", "plot_regime_labels", "real_data_orders", "run_all",
    "run_ease_all", "select_universe", "simulate_configuration",
    "stepE0_configurations", "stepE0_k_exponent", "stepE0_methods", "stepE0_validation", "stepE1_data",
    "stepE1_tail_shape", "stepE2_baselines", "stepE2_ease", "stepE2_tail_coeff_path", "stepE3_bootstrap_sid", "stepE3_robustness",
    "stepE3_time_direction", "stepE4_assumptions", "stepE4_noise_suite", "stepE5_simulation", "stepE6_report",
    "stepE7_compare", "stepE7_power", "stepE7_regimes",
]
