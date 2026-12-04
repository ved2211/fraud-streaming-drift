# Real-Time Fraud Detection with Streaming Data & Drift Monitoring

## Problem statement

Fraud models operate under severe class imbalance, late labels, changing transaction behavior, and strict latency constraints. This project trains fraud models on chronological data, replay-scores transactions through a local stream, monitors feature/prediction/performance drift, and uses gated retraining before a model becomes champion.

## Architecture

```mermaid
flowchart LR
    A[Credit Card CSV] --> B[Chronological Split]
    B --> C[Shared FeatureEngine]
    C --> D[Python Models]
    D --> E[Model Artifact]
    E --> F[Local Queue Replay]
    F --> G[Streaming Consumer]
    G --> H[Predictions Parquet]
    H --> I[Drift Monitor]
    H --> J[Delayed Labels]
    J --> K[Performance Drift]
    I --> L[SQLite Alerts]
    K --> L
    L --> M[Gated Retraining]
    M -->|Promotion| E
    D -. Optional .-> N[SAS Summary / Benchmark]
```

## Quickstart

### Python only

```bash
export PATH="$PWD/bin:$PATH"
make setup
make demo
make dashboard
```

No real Kaggle CSV is required for the synthetic demo. Download it for model training:

```bash
PYTHONPATH=src .venv/bin/python scripts/download_data.py
make train
```

### SAS integration

Set `SAS_MODE=off` by default. For SASPY:

```bash
cp .env.example .env
SAS_MODE=saspy PYTHONPATH=src .venv/bin/python scripts/run_pipeline.py
```

Credentials belong only in `.env`. SASPROC FREQ/MEANS and benchmark operations are skipped when `SAS_MODE=off`.

## Commands

- `make demo`: end-to-end synthetic flow
- `make train`: chronological model training
- `make simulate`: replay the stream partition
- `make dashboard`: open Streamlit
- `make test`: pytest suite
- `make coverage`: coverage report
- `make load`: 500/1000 EPS load test
- `make lint`: Ruff and Black checks
- `make precommit`: install and run pre-commit hooks

## Results

Synthetic demonstration targets and observed quality are:

| Area | Result |
|---|---|
| Streaming p95 | 1.7 ms in local load tests |
| 500 EPS p99 | 2.7 ms |
| 1000 EPS p99 | 4.5 ms |
| Test suite | 50 tests passed |
| Total coverage | 84.16% |
| Drift scenarios | All 5 scenarios generated detections |
| Retraining demo | PR-AUC 0.50 to 0.61 |

Real Kaggle model metrics and SAS comparison depend on `creditcard.csv` and available SAS credentials.

## Limitations

- The Kaggle dataset does not provide real card identities, so card IDs are synthetic hash buckets.
- Label delay is simulated by event count, not wall-clock settlement latency.
- The load test measures in-process queue and model overhead, not network/Kafka latency.
- Evidently is optional; fallback HTML/JSON remains available.
- SAS benchmark coverage depends on SAS mode, credentials, and SASVIYA/SAS9 availability.

## Phase 1 setup

Phase 1 provides the project configuration, structured logging, pinned dependencies, and dataset download script. It does not train or serve a model yet.

```bash
make setup
PYTHONPATH=src .venv/bin/python -m fraud.config --print
PYTHONPATH=src .venv/bin/python scripts/download_data.py
```

On this Workbench sandbox, GNU Make is not preinstalled and system directories are read-only. Prefix the repository shim to `PATH` before using Make targets:

```bash
export PATH="$PWD/bin:$PATH"
make setup
```

On a machine with GNU Make, run `make setup` directly.

## Configuration

Edit `config/config.yaml` for project settings. Copy `.env.example` to `.env` for credentials and local overrides. The only environment variable read for SAS mode in this phase is `SAS_MODE`; supported values are `off`, `saspy`, `swat`, and `proc_python`.

Real credentials must remain in `.env`, never in source or YAML.

## Commands

- `make setup`: create `.venv` and install pinned dependencies
- `make demo`: run config, simulation, scenario, drift, and retraining demo steps
- `make train`: available after the training phase adds `scripts/run_pipeline.py`
- `make simulate`: available after streaming implementation
- `make dashboard`: available after the Streamlit dashboard is implemented
- `make test`: run the test suite
- `make lint`: run Ruff and Black checks
- `make format`: format Python source

## Split rationale

The dataset is a transaction stream ordered by elapsed time. Random train/test splitting would place future behavior in training and overstate performance. Later phases will use chronological train, validation, test, and held-out stream partitions with a model pipeline fitted only on training data.

## SAS mode

The default `saspy`-compatible project mode is `off`. In `off` mode, no SAS connection is attempted and the Python workflow remains operational.

## Phase 1 limitations

- No dataset or model artifacts are created.
- `make train`, `make simulate`, and `make dashboard` intentionally stop until their later-phase implementations exist.
- Kaggle download requires valid Kaggle credentials and internet access.
# fraud-streaming-drift
# fraud-streaming-drift
