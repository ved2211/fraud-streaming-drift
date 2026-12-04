# Model Card: Real-Time Fraud Detection

## Intended Use

This model is intended for offline evaluation and local transaction-stream replay. It can prioritize suspected fraud for review, but should not automatically reject transactions without policy review.

## Training Data

The primary dataset is Kaggle Credit Card Fraud (`creditcard.csv`). Training, validation, test, and stream partitions are chronological. The stream partition is the held-out test tail rather than a fifth overlapping split.

## Features

- `V1` through `V28`
- Log amount
- Hour of day
- Synthetic card hash bucket
- Per-card rolling count, sum, mean, max, amount z-score, and time since last transaction

Synthetic card buckets are deterministic hashes and do not represent real identities.

## Models

Candidates include class-weighted logistic regression, LightGBM, XGBoost with scale_pos_weight, and XGBoost with SMOTE inside training only. The primary selection metric is PR-AUC on validation data.

## Threshold

The validation threshold minimizes configurable missed-fraud transaction cost plus false-review cost. Probabilities are isotonic-calibrated.

## Metrics

PR-AUC is primary. The report also includes ROC-AUC, recall at 90% and 95% precision, F2, confusion matrix, calibration curve, and cost.

## Limitations

- Labels arrive late.
- Card-level features use synthetic identity.
- PCA features do not expose raw merchant/card semantics.
- Dataset prevalence is not a production fraud prevalence assumption.
- Accuracy is not an appropriate headline metric.

## Monitoring

Monitor feature PSI/KS/Wasserstein, score drift, rolling alert rate, delayed-label PR-AUC/precision/recall/cost, and River ADWIN/Page-Hinkley signals.

## SAS

SAS integration is optional. `SAS_MODE=off` preserves the complete Python workflow. SASPY mode uploads training data, runs PROC FREQ/MEANS, and optionally compares a PROC LOGISTIC benchmark.
