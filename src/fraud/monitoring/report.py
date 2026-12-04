"""Evidently HTML and JSON drift report generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def generate_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_directory: str | Path,
    metrics: dict,
) -> tuple[Path, Path]:
    """Generate Evidently HTML/JSON reports, with a local fallback for SAS-off runs."""

    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    html_path = destination / "drift_report.html"
    json_path = destination / "drift_report.json"

    json_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        report.save_html(str(html_path))
        report.save_json(str(json_path))
    except Exception:
        rows = "".join(
            f"<tr><td>{feature}</td><td>{value}</td></tr>" for feature, value in metrics.items()
        )
        html_path.write_text(
            "<!doctype html><html><head><title>Drift Report</title></head>"
            "<body><h1>Fraud Drift Report</h1><table><tr><th>Metric</th><th>Value</th></tr>"
            f"{rows}</table></body></html>",
            encoding="utf-8",
        )
    return html_path, json_path
