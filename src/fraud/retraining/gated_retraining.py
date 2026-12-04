"""Champion/challenger retraining gate and hot-swap orchestration."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from fraud.models.training import save_model_artifact, train_and_compare


class GatedRetrainingManager:
    """Apply triggers, train a challenger, gate promotion, and log outcomes."""

    def __init__(
        self,
        ledger_path: str | Path,
        model_path: str | Path,
        minimum_interval_events: int = 10000,
        promotion_margin: float = 0.02,
        minimum_new_labels: int = 500,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.model_path = Path(model_path)
        self.minimum_interval_events = minimum_interval_events
        self.promotion_margin = promotion_margin
        self.minimum_new_labels = minimum_new_labels
        self._last_retrain_event = -minimum_interval_events
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.ledger_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS retraining_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    current_event INTEGER NOT NULL,
                    model_version TEXT NOT NULL,
                    champion_pr_auc REAL NOT NULL,
                    challenger_pr_auc REAL NOT NULL,
                    champion_test_pr_auc REAL NOT NULL,
                    challenger_test_pr_auc REAL NOT NULL,
                    promoted INTEGER NOT NULL,
                    decision_reason TEXT NOT NULL,
                    metrics_json TEXT NOT NULL
                )
                """
            )

    def should_retrain(
        self,
        current_event: int,
        critical_drift_features: int,
        current_pr_auc: float,
        champion_pr_auc: float,
        scheduled: bool = False,
        new_labels: int = 0,
    ) -> tuple[bool, str]:
        """Apply drift, performance, schedule, cooldown, and label-count triggers."""

        if new_labels < self.minimum_new_labels:
            return False, "minimum_new_labels_not_reached"
        if current_event - self._last_retrain_event < self.minimum_interval_events:
            return False, "minimum_retrain_interval_not_elapsed"

        if critical_drift_features >= 3:
            return True, "critical_drift_multiple_features"
        if champion_pr_auc > 0 and current_pr_auc < champion_pr_auc:
            return True, "rolling_pr_auc_below_tolerance"
        if scheduled:
            return True, "scheduled_retrain"
        return False, "no_retrain_trigger"

    def champion_challenger_gate(
        self,
        champion_artifact: dict[str, Any],
        challenger_artifact: dict[str, Any],
        recent_holdout: pd.DataFrame,
        original_test: pd.DataFrame,
        target: str,
        amount_column: str,
    ) -> tuple[bool, str]:
        """Promote only on recent PR-AUC margin and no original-test regression."""

        challenger_pipeline = challenger_artifact["pipeline"]
        champion_pipeline = champion_artifact["pipeline"]
        challenger_features = challenger_artifact["feature_engine"].transform_batch(recent_holdout)
        champion_features = champion_artifact["feature_engine"].transform_batch(recent_holdout)
        challenger_scores = challenger_pipeline.predict_proba(challenger_features)[:, 1]
        champion_scores = champion_pipeline.predict_proba(champion_features)[:, 1]

        from sklearn.metrics import average_precision_score

        champion_recent = float(average_precision_score(recent_holdout[target], champion_scores))
        challenger_recent = float(
            average_precision_score(recent_holdout[target], challenger_scores)
        )

        champion_original = float(champion_artifact["test_metrics"]["pr_auc"])
        challenger_original = challenger_artifact["test_metrics"]["pr_auc"]

        margin = challenger_recent - champion_recent
        improved_recent = margin >= self.promotion_margin
        no_original_regression = challenger_original >= champion_original

        if improved_recent and no_original_regression:
            return True, "challenger_improved_recent_data_and_preserved_test_performance"
        if not improved_recent:
            return False, "challenger_missing_recent_pr_auc_margin"
        return False, "challenger_regressed_on_original_test_set"

    def retrain_and_gate(
        self,
        reason: str,
        current_event: int,
        recent_labeled: pd.DataFrame,
        older_sample: pd.DataFrame,
        original_test: pd.DataFrame,
        champion_artifact: dict[str, Any],
        target: str,
        amount_column: str,
        review_cost: float,
        random_seed: int,
    ) -> dict[str, Any]:
        """Build a combined training set and apply the champion/challenger gate."""

        training_set = pd.concat([older_sample, recent_labeled], ignore_index=True).sort_values(
            "Time"
        )
        split = max(1, len(recent_labeled) // 2)
        challenger_training = training_set.iloc[:-split]
        recent_holdout = training_set.iloc[-split:]

        if len(challenger_training[target].unique()) < 2:
            result = {
                "promoted": False,
                "reason": "challenger_training_has_one_label_class",
                "model_version": champion_artifact.get("model_version", "champion"),
            }
            self._log(current_event, reason, result, champion_artifact, {}, {})
            return result

        challenger, comparison = train_and_compare(
            challenger_training,
            recent_holdout,
            original_test,
            target=target,
            amount_column=amount_column,
            review_cost=review_cost,
            random_seed=random_seed,
        )
        challenger["model_version"] = f"challenger-{uuid.uuid4().hex[:10]}"

        promoted, decision_reason = self.champion_challenger_gate(
            champion_artifact,
            challenger,
            recent_holdout,
            original_test,
            target,
            amount_column,
        )

        model_version = str(champion_artifact.get("model_version", "champion"))
        if promoted:
            model_version = challenger["model_version"]
            save_model_artifact(challenger, self.model_path)

        result = {
            "promoted": promoted,
            "reason": decision_reason,
            "model_version": model_version,
            "challenger_comparison": comparison.to_dict(orient="records"),
        }
        self._log(current_event, reason, result, champion_artifact, challenger, recent_holdout)
        self._last_retrain_event = current_event
        return result

    def _log(
        self,
        current_event: int,
        reason: str,
        result: dict[str, Any],
        champion: dict[str, Any],
        challenger: dict[str, Any],
        recent_holdout: pd.DataFrame,
    ) -> None:
        """Write retraining metrics and decision into SQLite."""

        timestamp = datetime.now(timezone.utc).isoformat()
        champion_metrics = champion.get("test_metrics", {})
        challenger_metrics = challenger.get("test_metrics", {})
        model_version = str(result["model_version"])
        with sqlite3.connect(self.ledger_path) as connection:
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
                    reason,
                    current_event,
                    model_version,
                    float(champion_metrics.get("pr_auc", 0.0)),
                    float(challenger_metrics.get("pr_auc", 0.0)),
                    float(champion_metrics.get("pr_auc", 0.0)),
                    float(challenger_metrics.get("pr_auc", 0.0)),
                    int(result["promoted"]),
                    result["reason"],
                    json.dumps({"recent_holdout_rows": len(recent_holdout)}),
                ),
            )
