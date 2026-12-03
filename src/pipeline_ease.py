"""Lớp tương thích: mã EASE đã chuyển sang ``src.ease``; giữ ``src.pipeline_ease`` cho notebook và test."""
from __future__ import annotations

from .causal.simulation import SCENARIOS
from .plotting import PALETTE
from .ease.common import (
    ALPHA_COLORS,
    DATASET_COLORS,
    DATASET_VI,
    MAIN_DATASET,
    METHOD_COLORS,
    NU_LABEL,
    NUS,
    SECTOR_VI,
    make_writer,
)
from .ease.report import ASSUMPTION_MAP, assumption_synthesis, run_all, stepE6_report
from .ease.steps_assumptions import assumption_diagnostics, stepE4_assumptions, stepE4_noise_suite
from .ease.steps_data import (
    build_datasets,
    censoring_masks,
    limit_masks,
    select_universe,
    stepE1_data,
    stepE1_tail_shape,
)
from .ease.steps_ease import (
    choose_pairs,
    ica_lingam_order,
    lingam_order,
    real_data_orders,
    run_ease_all,
    stepE2_baselines,
    stepE2_ease,
    stepE2_tail_coeff_path,
)
from .ease.steps_robustness import (
    consensus_dag,
    draw_dag,
    stepE3_bootstrap_sid,
    stepE3_robustness,
    stepE3_time_direction,
)
from .ease.steps_simulation import stepE5_simulation
from .ease.steps_theory import (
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
    "ALPHA_COLORS", "ASSUMPTION_MAP", "CONFIGURATIONS", "DATASET_COLORS", "DATASET_VI", "G12", "G21",
    "MAIN_DATASET", "METHOD_COLORS", "NU_LABEL", "NUS", "PALETTE", "SCENARIOS", "SECTOR_VI",
    "assumption_diagnostics", "assumption_synthesis", "build_datasets", "censoring_masks", "choose_pairs",
    "consensus_dag", "diamond_example", "draw_dag", "ica_lingam_order", "limit_masks", "lingam_order",
    "make_writer", "real_data_orders", "run_all", "run_ease_all", "select_universe", "simulate_configuration",
    "stepE0_configurations", "stepE0_k_exponent", "stepE0_methods", "stepE0_validation", "stepE1_data",
    "stepE1_tail_shape", "stepE2_baselines", "stepE2_ease", "stepE2_tail_coeff_path", "stepE3_bootstrap_sid", "stepE3_robustness",
    "stepE3_time_direction", "stepE4_assumptions", "stepE4_noise_suite", "stepE5_simulation", "stepE6_report",
]
