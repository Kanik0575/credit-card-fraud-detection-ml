from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from fraud_detection.data import load_transactions, stratified_three_way_split
from fraud_detection.evaluation import (
    classification_metrics,
    save_precision_recall_plot,
    select_threshold,
    write_json,
)
from fraud_detection.modeling import candidate_models, positive_scores, tune_candidate


def run_training(data_path: Path, output: Path, config_path: Path, *, quick: bool = False) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(config["random_state"])
    np.random.seed(seed)
    frame = load_transactions(data_path)
    split = stratified_three_way_split(
        frame,
        test_size=config["test_size"],
        validation_size=config["validation_size"],
        random_state=seed,
    )
    X_train, X_validation, X_test, y_train, y_validation, y_test = split
    iterations = 2 if quick else int(config["search_iterations"])
    candidates = candidate_models(list(X_train.columns), seed)
    if quick:
        candidates = {"logistic_regression": candidates["logistic_regression"]}

    leaderboard = []
    fitted = {}
    for name, candidate in candidates.items():
        search = tune_candidate(
            candidate,
            X_train,
            y_train,
            iterations=iterations,
            cv_folds=int(config["cv_folds"]),
            random_state=seed,
        )
        validation_scores = positive_scores(search.best_estimator_, X_validation)
        leaderboard.append(
            {
                "model": name,
                "cv_average_precision": float(search.best_score_),
                "validation_average_precision": float(
                    sklearn.metrics.average_precision_score(y_validation, validation_scores)
                ),
                "best_parameters": search.best_params_,
            }
        )
        fitted[name] = search.best_estimator_

    leaderboard.sort(key=lambda row: row["validation_average_precision"], reverse=True)
    winner_name = leaderboard[0]["model"]
    winner = fitted[winner_name]
    validation_scores = positive_scores(winner, X_validation)
    threshold, threshold_details = select_threshold(
        y_validation.to_numpy(),
        validation_scores,
        beta=float(config["threshold"]["beta"]),
        minimum_precision=float(config["threshold"]["minimum_precision"]),
    )

    # The holdout is accessed exactly once, after model and threshold selection.
    test_scores = positive_scores(winner, X_test)
    test_metrics = classification_metrics(y_test.to_numpy(), test_scores, threshold)
    output.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": winner,
        "threshold": threshold,
        "feature_columns": list(X_train.columns),
        "positive_class": 1,
    }
    joblib.dump(artifact, output / "fraud_pipeline.joblib")
    save_precision_recall_plot(
        y_test.to_numpy(), test_scores, output / "precision_recall_curve.png"
    )
    results = {
        "run": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "random_state": seed,
            "rows_after_deduplication": len(frame),
            "fraud_rate": float(frame["Class"].mean()),
            "split_rows": {
                "train": len(X_train),
                "validation": len(X_validation),
                "test": len(X_test),
            },
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "leaderboard": leaderboard,
        "selected_model": winner_name,
        "threshold_selection": {"threshold": threshold, **threshold_details},
        "test_metrics": test_metrics,
    }
    write_json(results, output / "metrics.json")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate fraud classifiers safely.")
    parser.add_argument("--data", type=Path, required=True, help="Path to creditcard.csv")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument(
        "--quick", action="store_true", help="Fast smoke run with the baseline model"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_training(args.data, args.output, args.config, quick=args.quick)
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
