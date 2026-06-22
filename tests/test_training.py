import json

import numpy as np
import pandas as pd

from fraud_detection.predict import score_file
from fraud_detection.train import run_training


def test_quick_training_and_batch_prediction(tmp_path):
    rng = np.random.default_rng(42)
    rows = 600
    target = np.zeros(rows, dtype=int)
    target[-60:] = 1
    frame = pd.DataFrame(
        {
            "Time": np.arange(rows) * 300,
            "Amount": rng.lognormal(3, 1, rows),
            "Class": target,
        }
    )
    for index in range(1, 29):
        frame[f"V{index}"] = rng.normal(target * (index == 1), 1, rows)
    data_path = tmp_path / "creditcard.csv"
    frame.to_csv(data_path, index=False)
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "random_state": 42,
                "test_size": 0.2,
                "validation_size": 0.2,
                "cv_folds": 2,
                "search_iterations": 2,
                "threshold": {"beta": 2.0, "minimum_precision": 0.5},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "artifacts"
    results = run_training(data_path, output, config_path, quick=True)
    assert results["selected_model"] == "logistic_regression"
    assert (output / "metrics.json").exists()
    assert (output / "precision_recall_curve.png").exists()

    inference_input = tmp_path / "input.csv"
    frame.drop(columns="Class").head(10).to_csv(inference_input, index=False)
    predictions = tmp_path / "predictions.csv"
    score_file(output / "fraud_pipeline.joblib", inference_input, predictions)
    scored = pd.read_csv(predictions)
    assert len(scored) == 10
    assert {"fraud_probability", "fraud_prediction"} <= set(scored.columns)
