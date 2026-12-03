"""Lớp tương thích: mã EDA đã chuyển sang ``src.eda``; giữ ``src.pipeline`` cho notebook và test."""
from __future__ import annotations

from .plotting import PALETTE, VERDICT_COLORS
from .eda.common import SERIES, SERIES_VI, TAIL_VI, StepResult
from .eda.report import run_all, step5_report, summary_lines_from_tables
from .eda.steps_data import (
    PROCESSED_FILES,
    load_processed,
    save_processed,
    step1_data_dictionary,
    step2_profiling,
    step3_preprocessing,
)
from .eda.steps_explore import step4a_descriptive_distribution, step4b_seasonality_trend, step4c_multivariate
from .eda.steps_tail import run_tail_detection, step4d_tail, step4e_extremal_dependence

__all__ = [
    "PALETTE", "PROCESSED_FILES", "SERIES", "SERIES_VI", "TAIL_VI", "VERDICT_COLORS", "StepResult",
    "load_processed", "run_all", "run_tail_detection", "save_processed", "step1_data_dictionary", "step2_profiling",
    "step3_preprocessing", "step4a_descriptive_distribution", "step4b_seasonality_trend", "step4c_multivariate",
    "step4d_tail", "step4e_extremal_dependence", "step5_report", "summary_lines_from_tables",
]
