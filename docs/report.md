# Project Report

## Executive Summary

The project provides a reproducible Python-only fraud workflow and optional SAS integration. It combines chronological evaluation, one-feature-engine batch/stream parity, calibrated class-imbalance-aware candidates, delayed-label drift monitoring, gated retraining, and an operational dashboard.

## Model Comparison

Primary selection uses validation PR-AUC. Candidates include class-weighted logistic regression, LightGBM, XGBoost scale_pos_weight, XGBoost SMOTE, and optional SAS PROC LOGISTIC.

| Model | Selection Metric | SAS Available | Status |
|---|---|---|---|
| Logistic class-weight | PR-AUC | Optional PROC LOGISTIC | Implemented |
| LightGBM | PR-AUC | No | Implemented |
| XGBoost scale_pos_weight | PR-AUC | No | Implemented |
| XGBoost SMOTE | PR-AUC | No | Implemented |
| SAS benchmark | PR-AUC planned | Yes, SASPY | Adapter implemented |

Real comparison values require `creditcard.csv`, training execution, and SAS credentials.

## Cost Analysis

Expected cost is:

$$C = \sum_{FN} A_i \cdot C_{FN} + FP \cdot C_{review}$$

The validation threshold minimizes this cost. Lower thresholds increase recall but create more review work. Higher thresholds reduce false alarms but miss more fraud.

## Drift Scenario Results

The synthetic scenario run measured event-level detector delay:

| Scenario | PSI Delay | ADWIN Delay |
|---|---:|---:|
| Sudden Amount drift | 100 | 500 |
| Gradual V-feature drift | 100 | 224 |
| Concept drift | 100 | 500 |
| Burst drift | 100 | 64 |
| Data quality | 0 events, data-quality detector | Not applicable |

False alarms are currently zero in this synthetic run. This is evidence of controlled scenario behavior, not a statistical false-alarm estimate for production.

## Retraining

The synthetic sudden-drift recovery changed PR-AUC from 0.50 before retraining to 0.61 after promotion. The champion/challenger gate requires a recent-data margin and no original-test regression before hot-swap.

## Trade-offs

- **Latency versus accuracy:** richer state and SHAP can increase scoring latency. Load tests isolate in-process overhead and remain below 100 ms p95/p99 targets.
- **Sensitivity versus false alarms:** lower thresholds catch more fraud but increase reviews. The configurable precision target and cost threshold balance the two.
- **Retrain frequency versus stability:** frequent retraining reacts quickly but adds concept noise and operational risk. Cooldown and minimum-label gates control instability.
- **Python versus SAS:** Python provides fast iteration and package portability. SAS provides governed data summaries and benchmark parity in SAS-native environments.

## Reproducibility

Use `make setup`, download Kaggle data, run `make train`, `make simulate`, `make drift` equivalent scripts, `make precommit`, and `make dashboard`. SAS remains disabled unless explicitly configured.
