# Drift Monitoring

Data drift compares the reference and current feature windows using PSI, KS-test, and Wasserstein distance. PSI is stable below 0.10, warning from 0.10 through 0.25, and critical above 0.25.

Prediction drift monitors score PSI/KS and a rolling 100-event fraud alert-rate 3-sigma control chart.

Delayed labels join to predictions by `transaction_id`. Rolling metrics cover the latest configured labeled event window and include PR-AUC, precision, recall, cost, and River detector signals.

Alerts are deduplicated by type, feature, and severity with a configurable cooldown and persisted in SQLite.
