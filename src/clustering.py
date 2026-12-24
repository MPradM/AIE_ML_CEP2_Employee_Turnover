"""Exit-cohort K-Means clustering helpers for departed employees (left == 1)."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def fit_leavers_kmeans(
    df: pd.DataFrame,
    n_clusters: int = 3,
    random_state: int = 123,
) -> tuple[pd.DataFrame, KMeans, StandardScaler]:
    """Filter left == 1 records and fit standardized K-Means on satisfaction & evaluation."""
    leavers = df.loc[df["left"] == 1, ["satisfaction_level", "last_evaluation", "left"]].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(leavers[["satisfaction_level", "last_evaluation"]])

    model = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    leavers["cluster"] = model.fit_predict(X_scaled)
    return leavers, model, scaler


def summarize_leavers_clusters(leavers: pd.DataFrame) -> pd.DataFrame:
    """Aggregate count, share, mean, std, min, and max by exit cluster."""
    summary = leavers.groupby("cluster")[["satisfaction_level", "last_evaluation"]].agg(
        ["count", "mean", "std", "min", "max"]
    )
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary["share_pct"] = (summary["satisfaction_level_count"] / len(leavers) * 100.0).round(2)
    return summary.sort_values("satisfaction_level_mean")