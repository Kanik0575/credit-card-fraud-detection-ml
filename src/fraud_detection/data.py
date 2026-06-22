from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *PCA_FEATURES, "Amount"]


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Load and validate the public ULB credit-card transaction dataset."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See README.md#data for download instructions."
        )
    frame = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_pickle(path)
    required = {*PCA_FEATURES, TARGET}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if not {"Time", "scaled_time"}.intersection(frame.columns):
        raise ValueError("Dataset must contain Time (raw) or scaled_time (legacy).")
    if not {"Amount", "scaled_amount"}.intersection(frame.columns):
        raise ValueError("Dataset must contain Amount (raw) or scaled_amount (legacy).")
    if frame.isna().any().any():
        raise ValueError(
            "Missing values detected; investigate upstream data instead of silently dropping rows."
        )
    labels = set(frame[TARGET].unique())
    if not labels <= {0, 1} or len(labels) != 2:
        raise ValueError(f"{TARGET} must contain both binary labels 0 and 1; got {labels}")
    if frame.duplicated().any():
        frame = frame.drop_duplicates().reset_index(drop=True)
    return frame


def stratified_three_way_split(
    frame: pd.DataFrame,
    *,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create train/validation/test sets; test remains untouched until final evaluation."""
    X = frame.drop(columns=TARGET)
    y = frame[TARGET].astype(int)
    X_development, X_test, y_development, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    relative_validation_size = validation_size / (1.0 - test_size)
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=relative_validation_size,
        stratify=y_development,
        random_state=random_state,
    )
    return X_train, X_validation, X_test, y_train, y_validation, y_test
