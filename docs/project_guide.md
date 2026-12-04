# Project Guide: Real-Time Fraud Detection

This guide explains the current implementation in this repository: what it is for, how to run it, what each major file does, how to read its outputs, and which parts are demonstrations rather than production behavior.

## Contents

1. [Project purpose](#project-purpose)
2. [Quick start](#quick-start)
3. [End-to-end data flow](#end-to-end-data-flow)
4. [Data and splitting](#data-and-splitting)
5. [Features and model training](#features-and-model-training)
6. [How to read model metrics](#how-to-read-model-metrics)
7. [Streaming replay](#streaming-replay)
8. [Drift monitoring and scenarios](#drift-monitoring-and-scenarios)
9. [Dashboard](#dashboard)
10. [Retraining](#retraining)
11. [Configuration](#configuration)
12. [SAS and MLflow integrations](#sas-and-mlflow-integrations)
13. [Repository map](#repository-map)
14. [Tests and quality checks](#tests-and-quality-checks)
15. [Limitations and troubleshooting](#limitations-and-troubleshooting)

## Project purpose

This is a Python project for exploring a fraud-detection lifecycle. It trains and evaluates classifiers on chronologically ordered credit-card transactions, replays a held-out stream through the selected model, measures model and data drift, and demonstrates how retraining decisions can be gated.

```mermaid
flowchart LR
    A[Credit-card CSV] --> B[Validate and sort by Time]
    B --> C[Chronological train / validation / test]
    C --> D[FeatureEngine]
    D --> E[Train and compare classifiers]
    E --> F[Saved model and threshold]
    F --> G[Local replay or injected scenario]
    G --> H[Prediction and latency artifacts]
    H --> I[Drift metrics and alerts]
    I --> J[Reports and dashboard]
    I --> K[Retraining gate or demo]
```

This repository contains both real-data model training and synthetic demonstrations. The saved model and its test metrics come from `make train`. The `run_retraining.py` accuracy-recovery chart is illustrative and does not train a new LightGBM model. Drift scenarios are controlled simulations, not proof of production performance.

## Quick start

Run commands from the repository directory, `fraud-streaming-drift/`.

```bash
export PATH="$PWD/bin:$PATH"
make setup
```

The `bin/` directory provides the workspace Make shim. On a system with GNU Make already available, it may not be needed. The setup command creates `.venv` and installs pinned dependencies from `requirements.txt`.

The repository currently has `data/raw/creditcard.csv`, so training can start directly:

```bash
make train
```

If the dataset is missing, `scripts/download_data.py` downloads Kaggle's `mlg-ulb/creditcardfraud` dataset. Kaggle access must be configured first. Do not put credentials in source files or `config/config.yaml`.

After training, run a local stream replay, drift monitoring, and the dashboard:

```bash
make simulate
PYTHONPATH=src .venv/bin/python scripts/run_drift.py
make dashboard
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`. If that port is in use, Streamlit chooses another one and prints it. In the dashboard's **Simulation Control** page, choose a scenario and select **Start Scenario**. The scenario uses the saved model and the dashboard shows score differences from normal replay. Use **Restore Replay** to return to the regular prediction file.

## End-to-end data flow

1. `CreditCardLoader` reads the CSV, checks required columns and data quality, then sorts rows by `Time`.
2. `chronological_split` creates train, validation, and test partitions. The stream partition is a copy of the test partition.
3. `FeatureEngine` converts transactions into model features. It is reset and run independently on each partition, using only that partition's ordered history.
4. `train_and_compare` fits the candidate models on the training partition, calibrates scores on the first half of validation, chooses a decision threshold on the second half of validation, and selects the candidate with the best validation PR-AUC.
5. The selected candidate is evaluated once on the held-out test partition. The model pipeline, threshold, feature schema, metrics, and reference statistics are saved as a Joblib artifact.
6. `run_simulation.py` replays stream events through a local queue and the saved model. It writes predictions, latency, and stream summary artifacts.
7. `run_drift.py` compares reference/current windows and can store alerts and a report. `run_drift_scenarios.py` injects one selected synthetic change and can additionally score it through the trained model.
8. The Streamlit dashboard reads those local artifacts. It does not host a remote service or connect to a real transaction broker by default.

## Data and splitting

The expected input file is `data/raw/creditcard.csv`. Required columns are `Time`, `Amount`, `Class`, and `V1` through `V28`. `Class` is the binary target: 1 means fraud and 0 means legitimate. The loader rejects missing columns, null/non-finite values, invalid labels, negative time/amount values, and duplicate rows.

Rows are sorted by `Time` before splitting. The current fractions in [config.yaml](../config/config.yaml) are 60% train, 20% validation, and 20% test. The stream partition is copied from test, not an additional independent 20% partition. This preserves temporal ordering but means stream and test contain the same rows.

Chronological splitting is important for this use case: a random split could put later transactions in training and earlier transactions in test, making future behavior leak across the evaluation boundary.

## Features and model training

### Feature engineering

[FeatureEngine](../src/fraud/features/feature_engine.py) is shared by batch training and streaming prediction. It produces:

- `log_amount`, calculated from `Amount` with `log1p`.
- `hour_of_day`, derived from elapsed `Time`.
- `V1` through `V28` from the source dataset.
- A deterministic synthetic `card_id` hash bucket. The dataset has no real card identifier, so this is not a real customer/card identity.
- Per-card rolling count, sum, mean, and maximum for configured windows of 60, 300, and 3600 seconds.
- `amount_zscore` and `time_since_last_transaction` based on earlier transactions in the same synthetic bucket.

The rolling features describe history before the current transaction; the current amount is added to history after calculating its features. Batch transforms sort by time and use the same event update logic as streaming.

### Candidate models

[training.py](../src/fraud/models/training.py) currently trains these candidates:

- Logistic regression with class weights and feature scaling.
- LightGBM with class weighting and positive-class weighting.
- XGBoost with `scale_pos_weight`.
- XGBoost with SMOTE applied inside the training pipeline only.

Each fitted model is calibrated with isotonic calibration using the first half of the validation partition. Candidates are ranked by validation PR-AUC, which is more informative than accuracy on highly imbalanced data.

### Decision threshold

The current `model.minimum_recall` setting is 0.85. `threshold_for_minimum_recall` chooses the highest validation score threshold that still meets that recall target. A lower threshold catches more fraud but flags more legitimate transactions. The target is selected on validation data; test data is reserved for final evaluation.

The model's score ranking and decision threshold are different things. Threshold changes can increase recall without changing PR-AUC, because PR-AUC measures the quality of score ranking across thresholds.

## How to read model metrics

The primary ranking metric is PR-AUC. The report also includes ROC-AUC, precision, recall, recall at 90%/95% precision, F2, cost, calibration information, threshold, and the confusion matrix. The confusion matrix is ordered `[[TN, FP], [FN, TP]]`.

Accuracy is a poor headline metric here because legitimate transactions dominate the data. A model can have high accuracy while missing many frauds. Read recall with precision and false-positive counts to understand the review workload.

In the latest training run at the 0.85 validation recall target, the saved model was `xgboost_scale_pos_weight`. Its held-out test result was 66 frauds caught, 8 missed, and 4,045 false alarms; test recall was about 89.2%, precision about 1.6%, and PR-AUC about 0.752. This is one run on the included benchmark data, not a production guarantee. Raising recall created a large review burden.

The artifact is `data/processed/fraud_model.joblib`. Its `test_metrics` dictionary contains final metrics. Candidate validation metrics are in `data/processed/model_comparison.csv`. Do not tune a threshold repeatedly against test results; choose settings with validation data, then use test as a final check.

## Streaming replay

The default backend is `LocalQueueBackend`, an in-process, thread-safe queue; Docker, Kafka, and a network broker are not needed. `ReplayProducer` publishes transaction events, `StreamingConsumer` validates and featurizes them, and the saved calibrated model assigns a score and decision. The consumer tracks latency and records malformed/scoring failures as dead letters. `LabelReleaser` simulates delayed labels by event count.

Run `make simulate` for the default replay, or call the script for options:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_simulation.py --max-events 500
PYTHONPATH=src .venv/bin/python scripts/run_simulation.py --burst --max-events 500
```

The simulation writes `data/logs/predictions.parquet` and `data/logs/stream_summary.json`. Summary fields include number of predictions, dead letters, throughput, and p50/p95/p99 latency. These are local process measurements, not end-to-end network latency.

## Drift monitoring and scenarios

### Regular monitoring pass

`run_drift.py` reads `data/logs/predictions.parquet` and `data/processed/stream.parquet`. It compares configured reference/current feature windows, calculates score and alert-rate information when available, stores non-stable feature alerts in SQLite, and writes `data/logs/drift_reports/drift_report.html` and `.json`.

The custom drift module calculates PSI, Kolmogorov-Smirnov statistics, Wasserstein distance, and a 3-sigma control-chart signal. Severity defaults are stable below PSI 0.10, warning from 0.10 to below 0.25, and critical at or above 0.25. River ADWIN and Page-Hinkley detectors are available for streaming checks.

### Injected scenarios

[drift_injector.py](../src/fraud/simulation/drift_injector.py) defines these controlled scenarios:

- `sudden`: multiplies transaction amounts by three from the chosen event onward.
- `gradual`: progressively shifts selected PCA features.
- `concept`: changes labels after the drift point and modifies `V17`.
- `data_quality`: inserts null values and removes `V17` for later events; those events should be unscorable.
- `burst`: temporarily multiplies amounts by eight and perturbs event times.

The dashboard scenario command runs detector-delay measurements and scores the altered stream with the saved model. It writes `drift_scenarios.csv/json`, `scenario_predictions.parquet`, and `scenario_stream_summary.json`. Scenario predictions include baseline scores and per-event score deltas. A scenario may change scores without changing decisions if no score crosses the saved threshold. The summary therefore reports both changed scores and changed decisions. If the scenario window contains no fraud labels, performance metrics are intentionally unavailable.

To run a scenario from the terminal:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_drift_scenarios.py \\
  --scenario sudden --events 1000 --start-event 500 --score-live-stream
```

Detector delays and scenario results are synthetic monitoring checks. They do not measure a production detector's false-alarm rate.

## Dashboard

[dashboard/app.py](../dashboard/app.py) is the Streamlit user interface. It refreshes local artifacts and provides these views:

- **Live Overview:** score trace, throughput, latency, prediction counts, dead letters, and scenario score changes.
- **Fraud Feed:** transactions whose scores cross the active threshold, or highest-scoring transactions when none are flagged.
- **Drift Monitor:** detector delay charts and scenario results.
- **Performance:** active scenario metrics when labels are present, plus a clearly labeled simulated retraining chart.
- **Alerts and Retraining:** SQLite alert rows and retraining ledger entries.
- **Simulation Control:** scenario selection, start/stop, and restore-normal-replay actions.

When `scenario_predictions.parquet` exists, the live pages use it instead of the regular replay file. **Restore Replay** removes the scenario override and returns the dashboard to `predictions.parquet`; it leaves the regular replay artifacts intact.

## Retraining

There are two different things called retraining in this repository:

1. `scripts/run_retraining.py` is a synthetic dashboard demo. It writes fixed illustrative accuracy/PR-AUC history and a plot. The values such as `LightGBM (simulated)` do not come from fitting a new model.
2. `GatedRetrainingManager` in [gated_retraining.py](../src/fraud/retraining/gated_retraining.py) implements a real champion/challenger path for supplied recent labeled data. It checks label minimums, cooldowns, drift/performance/schedule triggers, compares a challenger against holdouts, and only saves a promoted challenger when it passes the gate.

The real manager needs recent, correctly joined labeled transactions and an application path that calls it. The standalone dashboard demo does not create that data and does not automatically invoke this real retraining flow. The ledger is stored in `data/logs/alerts.sqlite`.

## Configuration

[config/config.yaml](../config/config.yaml) is the main settings file. `src/fraud/config.py` validates it with Pydantic and can apply supported environment overrides.

| Section | Purpose | Important current settings |
|---|---|---|
| `project` | Name and reproducible random seed | Seed is 42 |
| `paths` | Raw, processed, log, model, and report paths | Model is `data/processed/fraud_model.joblib` |
| `data` | Source schema and chronological splits | Target `Class`; time `Time`; fractions 60/20/20 |
| `features` | PCA and rolling-feature settings | Rolling windows 60/300/3600 seconds |
| `model` | Classifier and operating point | `minimum_recall: 0.85`; `tuning_enabled` is not implemented by current trainer |
| `stream` | Local replay rate, queue, and delay | Backend `local`; default rate 250 events/second |
| `tracking` | Optional MLflow | Backend `none` avoids MLflow server calls; accepted values are `none` and `mlflow` |
| `drift` | Window sizes, PSI bounds, and detector parameters | Current/reference windows 5000 rows |
| `alerts` | SQLite alert destination and severity | `data/logs/alerts.sqlite` |
| `retraining` | Label minimum, cooldown, and promotion gates | Used by the real gated manager when invoked |
| `sas` | Optional SAS operations | Default mode `off` |

Some legacy model fields such as `fixed_precision`, `primary`, `comparisons`, `tuning_enabled`, and `tuning_trials` are declared in configuration but do not currently drive candidate construction or hyperparameter search. The current trainer builds its candidate list in code and uses `minimum_recall` for threshold selection.

## SAS and MLflow integrations

SAS is optional; the normal Python workflow uses `sas.mode: off`. `SASClient` supports the `saspy` path for uploading data, running PROC FREQ/MEANS, and a PROC LOGISTIC benchmark. `swat` and `proc_python` are accepted config values but are not implemented by this client and will report unsupported/not implemented behavior.

MLflow tracking is optional. Set `tracking.backend: mlflow` and run an MLflow server at the configured URI to record training/retraining artifacts. With `tracking.backend: none`, no MLflow server is required. Tracking failures are designed not to invalidate the saved model.

## Repository map

### Root and configuration

- `Makefile`: setup, train, simulate, dashboard, test, lint, formatting, coverage, load, and cleanup targets.
- `bin/make`: repository Make shim for environments without GNU Make.
- `pyproject.toml`: Ruff, Black, pytest, and coverage settings.
- `requirements.txt`: pinned Python dependencies, including scikit-learn, LightGBM, XGBoost, imbalanced-learn, SHAP, River, Evidently, Streamlit, MLflow, and optional Kaggle/SAS packages.
- `config/config.yaml`: typed project and runtime settings.

### Data and generated artifacts

- `data/raw/creditcard.csv`: primary input used for training.
- `data/raw/creditcard_original.csv`: original copy of the source dataset.
- `data/processed/train.parquet`, `validation.parquet`, `test.parquet`, `stream.parquet`: saved chronological partitions.
- `data/processed/fraud_model.joblib`: selected calibrated model, threshold, feature engine, test metrics, and reference statistics.
- `data/processed/model_comparison.csv`: candidate validation results, including threshold and confusion matrix.
- `data/processed/reference_statistics.json`: reference feature and model-score distributions for monitoring.
- `data/processed/shap_global.csv`, `shap_top5.csv`: feature importance and selected explanation output when SHAP succeeds.
- `data/logs/predictions.parquet`, `stream_summary.json`: normal stream replay predictions and summary.
- `data/logs/scenario_predictions.parquet`, `scenario_stream_summary.json`: active scenario's model scores, baseline comparison, and summary.
- `data/logs/drift_scenarios.csv/json`: synthetic scenario detector results.
- `data/logs/drift_reports/`: generated HTML and JSON drift reports.
- `data/logs/alerts.sqlite`: alert and retraining ledger tables.
- `data/logs/retraining_summary.json`, `retraining_recovery.png`: synthetic retraining demo output.

Generated Parquet, Joblib, SQLite, and report files are outputs. Re-running training or simulations can overwrite them.

### Python package: `src/fraud`

- `config.py`: Pydantic schemas, YAML loading, environment overlays, and config-print command.
- `data/loader.py`: dataset interface and Kaggle CSV validation/sorting.
- `data/splits.py`: chronological train/validation/test creation and Parquet persistence.
- `features/feature_engine.py`: deterministic base, synthetic-card, and rolling features for batch and stream paths.
- `models/training.py`: candidate estimators, calibration, PR-AUC selection, recall threshold selection, reference statistics, and model artifact persistence.
- `models/evaluation.py`: PR-AUC, ROC-AUC, precision/recall, recall-at-precision, cost, confusion matrix, and threshold helpers.
- `models/shap_analysis.py`: global SHAP importance and selected per-prediction reasons.
- `models/tracking.py`: optional MLflow logging for training.
- `streaming/backend.py`: transport interface and local queue implementation.
- `streaming/producer.py`: event replay and delayed-label release.
- `streaming/consumer.py`: input validation, feature generation, scoring, threshold decision, retries, dead letters, and latency summaries.
- `monitoring/drift.py`: PSI, KS, Wasserstein, severity, and control-chart calculations.
- `monitoring/streaming_detectors.py`: River ADWIN and Page-Hinkley wrappers.
- `monitoring/performance.py`: delayed-label joins, rolling classification metrics, and PR-AUC drop calculations.
- `monitoring/alerts.py`: SQLite alert persistence, deduplication, and cooldown.
- `monitoring/report.py`: Evidently report generation with a local fallback.
- `retraining/gated_retraining.py`: real challenger training, promotion criteria, model save, and SQLite ledger.
- `retraining/mlflow_tracking.py`: optional MLflow logging for retraining events.
- `simulation/drift_injector.py`: deterministic sudden, gradual, concept, data-quality, and burst changes.
- `sas/client.py`: optional SASPY upload, summaries, PSI, and logistic benchmark.
- `utils/logging.py`: JSON structured logging and timing helpers.

### Scripts, dashboard, and notebook

- `scripts/download_data.py`: fetch the configured Kaggle dataset.
- `scripts/run_pipeline.py`: validate/load data, split, train, compare, save model and supporting artifacts, and optionally log to MLflow/SAS.
- `scripts/run_simulation.py`: replay and score the held-out stream with the saved model.
- `scripts/run_drift.py`: compute a regular drift report from normal replay outputs.
- `scripts/run_drift_scenarios.py`: measure detector delays and optionally score an injected scenario with the trained model.
- `scripts/run_retraining.py`: create the synthetic retraining illustration; it is not the real challenger training entry point.
- `scripts/run_demo.py`: orchestrate a series of training/demo commands when data is available.
- `scripts/quality_report.py`: run selected lint, formatting, and load checks.
- `dashboard/app.py`: Streamlit views and simulation controls.
- `notebooks/01_eda.ipynb`: exploratory data analysis notebook.

### Documentation and tests

`docs/` contains shorter topical documents: dashboard usage, drift monitoring, feature engineering, limitations, model card, model evaluation, monitoring playbook, report, retraining, and streaming. Some older summaries may not yet reflect the current `minimum_recall` threshold behavior; this guide follows the current training code.

`tests/` contains focused checks for alerts, config validation, dashboard data, data loading, demo orchestration, Kaggle download behavior, drift metrics, scenario injection/scoring, feature engineering, load behavior, logging, performance metrics, data quality, retraining gates, SAS client behavior, chronological splits, streaming, and model training/evaluation.

## Tests and quality checks

```bash
make test
make lint
make format
make coverage
make load
```

The project configures pytest coverage with an 80% minimum for the full suite. Running only a small subset with the default pytest options may fail the coverage gate even when those selected tests pass; use `--no-cov` for focused test runs. A known unrelated current full-suite issue is the Kaggle credential environment-variable detection test; see `tests/test_download_data.py` and `scripts/download_data.py` if data download fails through environment credentials.

## Limitations and troubleshooting

- **A high accuracy value can be misleading.** Fraud is rare, so examine recall, precision, false-positive counts, PR-AUC, and the confusion matrix.
- **The 85% recall target has a large review cost in this benchmark.** The latest run produced more than four thousand false positives. Lower the target if that review volume is unacceptable, then retrain and compare validation results.
- **More trees or repeated runs do not automatically improve the model.** Hyperparameter tuning is not currently connected to `tuning_enabled`/`tuning_trials`.
- **The scenario/retraining charts are demonstrations.** The normal model artifact is only replaced by the real gated retraining manager after a valid promotion, not by `run_retraining.py`.
- **Synthetic card IDs are not identity data.** Real card-linked behavioral features need a genuine stable identifier.
- **The replay backend is local.** Kafka is an interface option, not a configured production broker implementation.
- **Labels are delayed by event count.** The project does not simulate actual settlement time.
- **SAS depends on an installed SAS environment and credentials.** Python-only mode works without it.
- **SQLite lock errors:** close other writers when possible. The retraining demo now uses a short transaction, observes the MLflow setting, and waits for transient contention.
- **Missing input data:** ensure the required CSV schema is present at the configured raw-data path before training.

For a sensible first experiment, train with the documented recall target, inspect the confusion matrix, and decide whether the resulting alert workload is acceptable before trying a higher recall target.
