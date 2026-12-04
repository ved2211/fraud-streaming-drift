"""MLflow logging adapter for gated retraining events."""

from __future__ import annotations

from typing import Any


def log_retraining(
    tracking_uri: str,
    experiment_name: str,
    reason: str,
    result: dict[str, Any],
) -> bool:
    """Log retraining decision and model version to MLflow when available."""

    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name="gated-retraining"):
            mlflow.log_param("reason", reason)
            mlflow.log_param("model_version", result["model_version"])
            mlflow.log_param("promoted", result["promoted"])
            mlflow.log_param("decision_reason", result["reason"])
        return True
    except Exception:
        return False
