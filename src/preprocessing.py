"""Dataset loading, dummy encoding, stratified splitting, and fold-safe SMOTE pipelines."""

from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_RANDOM_STATE = 123
CAT_COLS = ["sales", "salary"]
EXPECTED_COLUMNS = {
    "satisfaction_level",
    "last_evaluation",
    "number_project",
    "average_montly_hours",
    "time_spend_company",
    "Work_accident",
    "left",
    "promotion_last_5years",
    "sales",
    "salary",
}


def load_eta_dataset(csv_path: Path) -> pd.DataFrame:
    """Load ETA_Data.csv and verify expected schema columns."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise KeyError(f"Missing expected columns in {csv_path}: {sorted(missing)}")
    return df


def build_encoded_features(
    df: pd.DataFrame,
    target_col: str = "left",
    drop_first: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate categorical and numeric columns, apply get_dummies(), and recombine."""
    cat_present = [c for c in CAT_COLS if c in df.columns]
    X_cat = pd.get_dummies(df[cat_present], drop_first=drop_first, dtype=int)
    X_num = df.drop(columns=cat_present + [target_col])
    X = pd.concat([X_num, X_cat], axis=1)
    y = df[target_col].astype(int)
    return X, y


def split_stratified_eta(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test split (default 80:20, random_state=123)."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_smote_pipelines(random_state: int = DEFAULT_RANDOM_STATE) -> dict[str, ImbPipeline]:
    """Build leakage-safe SMOTE pipelines for Logistic Regression, Random Forest, and GBC."""
    return {
        "LogisticRegression": ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=random_state)),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "RandomForest": ImbPipeline([
            ("smote", SMOTE(random_state=random_state)),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)),
        ]),
        "GradientBoosting": ImbPipeline([
            ("smote", SMOTE(random_state=random_state)),
            ("clf", GradientBoostingClassifier(random_state=random_state)),
        ]),
    }