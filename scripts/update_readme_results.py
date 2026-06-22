"""Render verified benchmark metrics into the README results section."""

from __future__ import annotations

import json
from pathlib import Path

START = "<!-- RESULTS_START -->"
END = "<!-- RESULTS_END -->"


def main() -> None:
    metrics = json.loads(Path("artifacts/metrics.json").read_text(encoding="utf-8"))
    test = metrics["test_metrics"]
    rows = [
        "| Model | CV PR-AUC | Validation PR-AUC |",
        "|---|---:|---:|",
    ]
    rows.extend(
        f"| {entry['model'].replace('_', ' ').title()} | "
        f"{entry['cv_average_precision']:.4f} | "
        f"{entry['validation_average_precision']:.4f} |"
        for entry in metrics["leaderboard"]
    )
    block = "\n".join(
        [
            START,
            *rows,
            "",
            f"**Selected model:** {metrics['selected_model'].replace('_', ' ').title()}",
            "",
            "| Untouched test metric | Value |",
            "|---|---:|",
            f"| Average precision (PR-AUC) | {test['average_precision']:.4f} |",
            f"| ROC-AUC | {test['roc_auc']:.4f} |",
            f"| Precision | {test['precision']:.4f} |",
            f"| Recall | {test['recall']:.4f} |",
            f"| F2 | {test['f2']:.4f} |",
            f"| Decision threshold | {test['threshold']:.6f} |",
            f"| TP / FP / FN / TN | {test['true_positives']} / {test['false_positives']} / "
            f"{test['false_negatives']} / {test['true_negatives']} |",
            "",
            "![Precision–recall curve](artifacts/precision_recall_curve.png)",
            END,
        ]
    )
    readme_path = Path("README.md")
    readme = readme_path.read_text(encoding="utf-8")
    prefix, remainder = readme.split(START, maxsplit=1)
    _, suffix = remainder.split(END, maxsplit=1)
    readme_path.write_text(prefix + block + suffix, encoding="utf-8")


if __name__ == "__main__":
    main()

