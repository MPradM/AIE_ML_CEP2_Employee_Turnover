"""Model evaluation metrics and four-zone retention risk scoring helpers."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

RISK_ZONE_ORDER = [
    "Safe Zone (Green)",
    "Low-Risk Zone (Yellow)",
    "Medium-Risk Zone (Orange)",
    "High-Risk Zone (Red)",
]


def compute_test_metrics(
    model_name: str,
    y_true: pd.Series,
    y_proba: np.ndarray,
    oof_auc: float,
    threshold: float = 0.50,
) -> dict:
    """Compute ROC-AUC, Recall/Precision for class 1, and confusion matrix counts."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    recall_1 = tp / (tp + fn) if (tp + fn) else 0.0
    precision_1 = tp / (tp + fp) if (tp + fp) else 0.0

    return {
        "model": model_name,
        "oof_roc_auc": round(float(oof_auc), 4),
        "test_roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "test_recall_1": round(float(recall_1), 4),
        "test_precision_1": round(float(precision_1), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def assign_risk_zones(probabilities: np.ndarray) -> pd.Categorical:
    """Bucket predicted turnover probabilities into the four HR retention zones."""
    prob = np.asarray(probabilities, dtype=float)
    labels = np.select(
        [
            prob < 0.20,
            (prob >= 0.20) & (prob < 0.60),
            (prob >= 0.60) & (prob < 0.90),
            prob >= 0.90,
        ],
        RISK_ZONE_ORDER,
        default="Unclassified",
    )
    return pd.Categorical(labels, categories=RISK_ZONE_ORDER, ordered=True)


def summarize_risk_zones(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize headcount, attrition rates, and average HR drivers per risk zone."""
    total = len(scored_df)
    return (
        scored_df.groupby("risk_zone", observed=False)
        .agg(
            employee_count=("turnover_prob", "count"),
            share_pct=("turnover_prob", lambda s: round(len(s) / total * 100.0, 2) if total else 0.0),
            prob_min=("turnover_prob", "min"),
            prob_mean=("turnover_prob", "mean"),
            prob_max=("turnover_prob", "max"),
            actual_left_count=("left_actual", "sum"),
            actual_left_rate_pct=("left_actual", lambda s: round(s.mean() * 100.0, 2)),
            avg_satisfaction=("satisfaction_level", "mean"),
            avg_evaluation=("last_evaluation", "mean"),
            avg_monthly_hours=("average_montly_hours", "mean"),
            avg_projects=("number_project", "mean"),
        )
        .reset_index()
    )


def build_retention_strategy_table() -> pd.DataFrame:
    """Return HR retention recommendations mapped to each turnover probability zone."""
    return pd.DataFrame([
        {
            "risk_zone": "Safe Zone (Green) (<20%)",
            "hr_priority": "Maintain & Develop",
            "retention_strategy": "Career progression, recognition, peer mentoring, and annual pay reviews.",
        },
        {
            "risk_zone": "Low-Risk Zone (Yellow) (20-60%)",
            "hr_priority": "Preventive Check-In",
            "retention_strategy": "Pulse surveys, manager 1:1s, workload balancing (3-5 projects), and mobility paths.",
        },
        {
            "risk_zone": "Medium-Risk Zone (Orange) (60-90%)",
            "hr_priority": "Targeted Intervention",
            "retention_strategy": "Burnout/under-utilization audit, project reallocation, spot bonuses, and coaching.",
        },
        {
            "risk_zone": "High-Risk Zone (Red) (>=90%)",
            "hr_priority": "Executive Retention Action",
            "retention_strategy": "Urgent HRBP/leadership action, retention/equity refresh for high ratings, role redesign.",
        },
    ])