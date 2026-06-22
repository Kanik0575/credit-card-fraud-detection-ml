# Model Card: Credit Card Fraud Classifier

## Model details

- **Owner:** Kanik Chaudhary
- **Version:** 1.0
- **Task:** supervised binary classification (`0` legitimate, `1` fraud)
- **Selection metric:** validation average precision (PR-AUC)
- **Operating policy:** maximize validation recall subject to precision ≥ 0.80; use maximum F2 if the floor cannot be met
- **Artifact:** serialized scikit-learn pipeline plus an explicit decision threshold

The selected model and exact parameter values are recorded in `artifacts/metrics.json` by each training run. The repository does not commit binary model files because serialized Python artifacts are environment-sensitive and should be rebuilt from source.

## Intended use

This model is intended as an educational offline benchmark and as a starting point for a transaction-risk ranking or analyst-review queue. Scores should supplement—not independently make—financial decisions.

## Out-of-scope use

- autonomous blocking of customer transactions;
- use on a population or payment channel without fresh validation;
- identity, creditworthiness, lending, or customer-character assessment;
- treating the benchmark threshold as a universal business threshold.

## Data

The ULB benchmark contains 284,807 European card transactions collected over two days in September 2013, including 492 labeled frauds. Features `V1`–`V28` are anonymized PCA components. `Time` and `Amount` remain interpretable.

Known limitations include its age, short observation window, unknown sampling/labeling process, anonymized features, and lack of customer, merchant, geography, or label-delay context. Exact duplicate rows are removed before splitting to prevent identical records crossing partitions.

## Evaluation

Data is split stratifiably into 60% train, 20% validation, and 20% test. Hyperparameters are fitted only on training folds. Model-family selection and threshold selection use validation data. The test split is evaluated once after these choices are fixed.

Primary metric: average precision. Secondary metrics: precision, recall, F2, ROC-AUC, false positives, false negatives, and the complete confusion matrix. Accuracy is not a useful headline measure at 0.173% prevalence.

## Risks and mitigations

| Risk | Current mitigation | Required production control |
|---|---|---|
| False positives inconvenience customers | Precision floor during threshold selection | Cost matrix, review-capacity constraint, customer-friction monitoring |
| False negatives create financial loss | Recall-first F2 fallback and explicit FN reporting | Loss-weighted threshold, rules ensemble, investigator feedback loop |
| Temporal/concept drift | None in a two-day static benchmark | Out-of-time validation, drift alarms, champion/challenger monitoring |
| Uncalibrated probabilities | Ranking metrics do not assume calibration | Reliability analysis and calibration on recent held-out data |
| Delayed/noisy fraud labels | Dataset labels treated as final | Label-maturity windows and backfill-aware evaluation |
| Training-serving skew | Preprocessing is packaged with the classifier | Versioned feature contract and online parity tests |
| Sensitive financial context | Repository contains only anonymized public data | Access controls, encryption, audit logs, retention policy |

## Monitoring recommendations

Track input schema, missingness, population stability, score distribution, alert rate, precision/recall after labels mature, fraud capture by monetary value, subgroup/customer friction, latency, and manual-review throughput. Trigger investigation on sustained deviation from training/reference windows, not single noisy observations.

## Ethical and operational note

Fraud systems affect legitimate customers. Model output should be reviewable, reversible, monitored for disparate customer impact, and combined with clear escalation and appeal paths. A technically strong ranking model is only one component of a safe fraud decision system.

