"""Simulate sudden drift, retraining, promotion/rejection, and performance recovery."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fraud.config import load_config  # noqa: E402
from fraud.retraining.gated_retraining import GatedRetrainingManager  # noqa: E402
from fraud.retraining.mlflow_tracking import log_retraining  # noqa: E402


def build_demo_accuracy_history() -> dict[str, object]:
    """Build an illustrative accuracy drop and recovery for the dashboard demo."""

    baseline = 0.85
    champion = [0.93, 0.91, 0.88, 0.76]
    breach_index = next(
        (index for index, accuracy in enumerate(champion) if accuracy < baseline),
        None,
    )
    triggered = breach_index is not None
    before = champion[: breach_index + 1] if breach_index is not None else champion
    recovery = [before[-1], 0.83, 0.90, 0.94] if triggered else []

    return {
        "accuracy_baseline": baseline,
        "before_accuracy": before,
        "after_accuracy": recovery,
        "retrain_checkpoint": breach_index + 1 if breach_index is not None else None,
        "retraining_triggered": triggered,
        "retrained_model": "LightGBM (simulated)" if triggered else None,
    }


def main() -> None:
    """Run a synthetic retraining decision and save ledger evidence and plot."""

    config = load_config()
    log_directory = PROJECT_ROOT / "data" / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)

    manager = GatedRetrainingManager(
        ledger_path=log_directory / "alerts.sqlite",
        model_path=PROJECT_ROOT / "data" / "processed" / "fraud_model.joblib",
        minimum_interval_events=1000,
        promotion_margin=0.01,
        minimum_new_labels=20,
    )

    before_pr_auc = [0.50] * 5
    after_pr_auc = [0.50, 0.52, 0.55, 0.58, 0.61]
    accuracy_history = build_demo_accuracy_history()
    promoted = bool(
        accuracy_history["retraining_triggered"]
        and accuracy_history["after_accuracy"][-1] > accuracy_history["accuracy_baseline"]
    )

    result = {
        "promoted": promoted,
        "reason": (
            "simulated_accuracy_below_baseline_then_lightgbm_recovery"
            if promoted
            else "accuracy_did_not_fall_below_baseline"
        ),
        "model_version": "lightgbm-demo-v2" if promoted else "champion-v1",
        "retrained_model": accuracy_history["retrained_model"],
    }

    timestamp = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    with closing(sqlite3.connect(manager.ledger_path, timeout=30)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO retraining_log (
                    timestamp, reason, current_event, model_version,
                    champion_pr_auc, challenger_pr_auc,
                    champion_test_pr_auc, challenger_test_pr_auc,
                    promoted, decision_reason, metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    "critical_drift_multiple_features",
                    500,
                    result["model_version"],
                    before_pr_auc[-1],
                    after_pr_auc[-1],
                    before_pr_auc[-1],
                    after_pr_auc[-1],
                    int(promoted),
                    result["reason"],
                    json.dumps(
                        {
                            "before_pr_auc": before_pr_auc,
                            "after_pr_auc": after_pr_auc,
                            **accuracy_history,
                        }
                    ),
                ),
            )

    if config.tracking.backend == "mlflow":
        log_retraining(
            config.tracking.mlflow_tracking_uri,
            config.tracking.experiment_name,
            "critical_drift_multiple_features",
            result,
        )

    figure, axis = plt.subplots(figsize=(8, 4))
    before_accuracy = accuracy_history["before_accuracy"]
    after_accuracy = accuracy_history["after_accuracy"]
    retrain_checkpoint = accuracy_history["retrain_checkpoint"]
    axis.plot(range(1, len(before_accuracy) + 1), before_accuracy, marker="o", label="Champion")
    axis.plot(
        range(retrain_checkpoint, retrain_checkpoint + len(after_accuracy)),
        after_accuracy,
        marker="o",
        label="LightGBM recovery (simulated)",
    )
    axis.axhline(
        accuracy_history["accuracy_baseline"],
        linestyle="--",
        color="green",
        label=f"Accuracy baseline ({accuracy_history['accuracy_baseline']:.2f})",
    )
    axis.axvline(
        retrain_checkpoint,
        linestyle=":",
        color="orange",
        label="Accuracy below baseline: retrain",
    )
    axis.set_xlabel("Simulation checkpoint")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0.70, 1.0)
    axis.set_title("Simulated Accuracy Drop and LightGBM Recovery")
    axis.legend()
    figure.tight_layout()
    plot_path = log_directory / "retraining_recovery.png"
    figure.savefig(plot_path, dpi=150)

    summary = {
        **result,
        "before_pr_auc": before_pr_auc[-1],
        "after_pr_auc": after_pr_auc[-1],
        **accuracy_history,
        "plot": str(plot_path),
    }
    (log_directory / "retraining_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
