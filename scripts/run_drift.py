"""Run a local drift monitoring pass over reference and current prediction data."""

# ruff: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fraud.config import load_config  # noqa: E402
from fraud.monitoring.alerts import AlertStore  # noqa: E402
from fraud.monitoring.drift import (
    control_chart_3sigma,
    distribution_metrics,
    psi_severity,
)  # noqa: E402
from fraud.monitoring.report import generate_drift_report  # noqa: E402


def main() -> None:
    """Compute drift metrics, persist alerts, and generate Evidently-compatible reports."""

    config = load_config()
    log_directory = PROJECT_ROOT / config.paths.log_data
    prediction_path = log_directory / "predictions.parquet"
    if not prediction_path.is_file():
        raise FileNotFoundError("Run scripts/run_simulation.py before scripts/run_drift.py")

    predictions = pd.read_parquet(prediction_path)
    stream = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "stream.parquet")
    reference = (
        stream.iloc[: -config.drift.current_window]
        if len(stream) > config.drift.current_window
        else stream
    )
    current = stream.tail(config.drift.current_window)

    metrics: dict[str, dict[str, float | str]] = {}
    alerts = AlertStore(PROJECT_ROOT / config.alerts.sqlite_path)
    features = [column for column in ("Amount", "V17", "Time") if column in reference.columns]

    for feature in features:
        values = distribution_metrics(
            reference[feature].to_numpy(),
            current[feature].to_numpy(),
            bins=config.drift.psi_bins,
        )
        severity = psi_severity(
            values["psi"],
            config.drift.psi_stable_threshold,
            config.drift.psi_warning_threshold,
        )
        metrics[feature] = {**values, "severity": severity}
        if severity != "stable":
            alerts.add(
                alert_type="data_drift",
                feature=feature,
                value=values["psi"],
                threshold=(
                    config.drift.psi_stable_threshold
                    if severity == "warning"
                    else config.drift.psi_warning_threshold
                ),
                severity=severity,
                suggested_action="Investigate source distribution and validate retraining evidence",
            )

    if "score" in predictions:
        reference_scores = predictions["score"].tail(config.drift.reference_window).to_numpy()
        current_scores = predictions["score"].tail(config.drift.current_window).to_numpy()
        score_metrics = distribution_metrics(
            reference_scores, current_scores, config.drift.psi_bins
        )
        metrics["prediction_score"] = score_metrics

    if "decision" in predictions:
        alert_rates = predictions["decision"].eq("fraud").astype(float).rolling(100).mean().dropna()
        if len(alert_rates):
            chart = control_chart_3sigma(alert_rates.to_numpy())
            metrics["alert_rate_control_chart"] = chart

    report_directory = log_directory / "drift_reports"
    generate_drift_report(reference, current, report_directory, metrics)


if __name__ == "__main__":
    main()
