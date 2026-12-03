"""Phân tích phần đuôi phân phối và phát hiện biến thiên chính quy."""
from .regular_variation import (
    DetectorConfig,
    RegularVariationDetector,
    TailDiagnosis,
    Verdict,
    diagnose_panel,
    hill_estimator,
    hill_path,
    moment_estimator,
    tail_sample,
)
from .gpd import gpd_fit, gpd_table, intervals_overlap

__all__ = [
    "DetectorConfig", "RegularVariationDetector", "TailDiagnosis", "Verdict",
    "diagnose_panel", "hill_estimator", "hill_path",
    "moment_estimator", "tail_sample", "gpd_fit", "gpd_table", "intervals_overlap",
]
