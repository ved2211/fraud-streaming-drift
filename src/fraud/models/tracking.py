"""Optional MLflow experiment tracking and artifact logging."""

from __future__ import annotations

from numbers import Real
from pathlib import Path
from typing import Any


def log_run(
    tracking_uri: str,
    experiment_name: str,
    comparison: Any,
    artifact_path: Path,
    test_metrics: dict[str, Any],
) -> bool:
    """Log comparison and test metrics to MLflow when the server is usable."""

    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        scalar_metrics = {
            key: float(value) for key, value in test_metrics.items() if isinstance(value, Real)
        }
        with mlflow.start_run(run_name="fraud-model-comparison"):
            mlflow.log_metrics(scalar_metrics)
            mlflow.log_artifact(str(artifact_path))
            comparison_path = artifact_path.with_name("model_comparison.csv")
            comparison.to_csv(comparison_path, index=False)
            mlflow.log_artifact(str(comparison_path))
        return True
    except Exception:
        return False
