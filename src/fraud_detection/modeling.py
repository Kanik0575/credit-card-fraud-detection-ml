from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


@dataclass(frozen=True)
class Candidate:
    estimator: Pipeline
    parameters: dict


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add interpretable amount and time signals without learning from future data."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        transformed = X.copy()
        if "Amount" in transformed:
            transformed["log_amount"] = np.log1p(transformed["Amount"].clip(lower=0))
        if "Time" in transformed:
            seconds_per_day = 86_400
            angle = 2 * np.pi * (transformed["Time"] % seconds_per_day) / seconds_per_day
            transformed["hour_sin"] = np.sin(angle)
            transformed["hour_cos"] = np.cos(angle)
        return transformed


def _preprocessor(columns: list[str]) -> ColumnTransformer:
    numeric_to_scale = [name for name in ("Time", "Amount") if name in columns]
    return ColumnTransformer(
        [("robust_scale", RobustScaler(), numeric_to_scale)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def candidate_models(columns: list[str], random_state: int) -> dict[str, Candidate]:
    """Return interpretable baseline and non-linear, cost-sensitive candidates."""
    preprocess = _preprocessor(columns)
    return {
        "logistic_regression": Candidate(
            Pipeline(
                [
                    ("features", TransactionFeatureEngineer()),
                    ("preprocess", preprocess),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2_000,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model__C": loguniform(1e-3, 10),
                "model__solver": ["liblinear", "lbfgs"],
            },
        ),
        "random_forest": Candidate(
            Pipeline(
                [
                    ("features", TransactionFeatureEngineer()),
                    ("preprocess", preprocess),
                    (
                        "model",
                        RandomForestClassifier(
                            class_weight="balanced_subsample",
                            n_jobs=1,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": randint(150, 450),
                "model__max_depth": [8, 12, 18, None],
                "model__min_samples_leaf": randint(1, 6),
                "model__max_features": ["sqrt", 0.5, 0.8],
            },
        ),
        "hist_gradient_boosting": Candidate(
            Pipeline(
                [
                    ("features", TransactionFeatureEngineer()),
                    ("preprocess", preprocess),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            class_weight="balanced",
                            early_stopping=True,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model__learning_rate": loguniform(0.02, 0.2),
                "model__max_iter": randint(100, 350),
                "model__max_leaf_nodes": randint(15, 63),
                "model__l2_regularization": uniform(0.0, 3.0),
            },
        ),
    }


def tune_candidate(
    candidate: Candidate,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    iterations: int,
    cv_folds: int,
    random_state: int,
    n_jobs: int = -1,
) -> RandomizedSearchCV:
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        candidate.estimator,
        candidate.parameters,
        n_iter=iterations,
        scoring="average_precision",
        cv=cv,
        refit=True,
        random_state=random_state,
        n_jobs=n_jobs,
        return_train_score=False,
        error_score="raise",
    )
    return search.fit(X_train, y_train)


def positive_scores(estimator: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return estimator.predict_proba(X)[:, 1]
