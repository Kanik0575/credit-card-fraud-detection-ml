from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


def score_file(model_path: Path, input_path: Path, output_path: Path) -> None:
    artifact = joblib.load(model_path)
    frame = pd.read_csv(input_path)
    missing = sorted(set(artifact["feature_columns"]) - set(frame.columns))
    if missing:
        raise ValueError(f"Input is missing model features: {missing}")
    features = frame[artifact["feature_columns"]]
    scores = artifact["pipeline"].predict_proba(features)[:, 1]
    result = frame.copy()
    result["fraud_probability"] = scores
    result["fraud_prediction"] = (scores >= artifact["threshold"]).astype(int)
    result.to_csv(output_path, index=False)
    print(json.dumps({"rows_scored": len(result), "threshold": artifact["threshold"]}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score transactions with a trained artifact.")
    parser.add_argument("--model", type=Path, default=Path("artifacts/fraud_pipeline.joblib"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    score_file(args.model, args.input, args.output)


if __name__ == "__main__":
    main()

