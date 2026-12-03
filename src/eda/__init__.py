r"""Quy trình EDA: (1) từ điển $\to$ (2) hồ sơ $\to$ (3) tiền xử lý $\to$ (4a–4e) khám phá, đuôi $\to$ (5) báo cáo."""
from __future__ import annotations

from .common import SERIES, SERIES_VI, TAIL_VI, StepResult
from .report import run_all, step5_report, summary_lines_from_tables
from .steps_data import (
    PROCESSED_FILES,
    load_processed,
    save_processed,
    step1_data_dictionary,
    step2_profiling,
    step3_preprocessing,
)
from .steps_explore import step4a_descriptive_distribution, step4b_seasonality_trend, step4c_multivariate
from .steps_tail import run_tail_detection, step4d_tail, step4e_extremal_dependence

__all__ = [
    "PROCESSED_FILES", "SERIES", "SERIES_VI", "TAIL_VI", "StepResult", "load_processed", "run_all",
    "run_tail_detection", "save_processed", "step1_data_dictionary", "step2_profiling", "step3_preprocessing",
    "step4a_descriptive_distribution", "step4b_seasonality_trend", "step4c_multivariate", "step4d_tail",
    "step4e_extremal_dependence", "step5_report", "summary_lines_from_tables",
]
