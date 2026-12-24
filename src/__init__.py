"""Reusable preprocessing, clustering, and evaluation helpers for CEP2 Employee Turnover Analytics."""

from .clustering import fit_leavers_kmeans, summarize_leavers_clusters
from .evaluation import (
    RISK_ZONE_ORDER,
    assign_risk_zones,
    build_retention_strategy_table,
    compute_test_metrics,
    summarize_risk_zones,
)
from .preprocessing import (
    CAT_COLS,
    DEFAULT_RANDOM_STATE,
    build_encoded_features,
    build_smote_pipelines,
    load_eta_dataset,
    split_stratified_eta,
)

__all__ = [
    "CAT_COLS",
    "DEFAULT_RANDOM_STATE",
    "load_eta_dataset",
    "build_encoded_features",
    "split_stratified_eta",
    "build_smote_pipelines",
    "fit_leavers_kmeans",
    "summarize_leavers_clusters",
    "compute_test_metrics",
    "RISK_ZONE_ORDER",
    "assign_risk_zones",
    "summarize_risk_zones",
    "build_retention_strategy_table",
]