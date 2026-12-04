"""Tests for retraining triggers, hot-swap, promotion ledger, and cooldown."""

import pandas as pd

from fraud.retraining.gated_retraining import GatedRetrainingManager
from fraud.streaming.backend import LocalQueueBackend
from fraud.streaming.consumer import StreamingConsumer
from scripts.run_retraining import build_demo_accuracy_history


def test_demo_retraining_triggers_below_accuracy_baseline_and_recovers() -> None:
    history = build_demo_accuracy_history()

    assert history["retraining_triggered"] is True
    assert history["retrained_model"] == "LightGBM (simulated)"
    assert history["before_accuracy"][-1] < history["accuracy_baseline"]
    assert history["after_accuracy"][-1] > history["accuracy_baseline"]


def test_retraining_trigger_requires_labels_and_cooldown(tmp_path) -> None:
    manager = GatedRetrainingManager(
        ledger_path=tmp_path / "alerts.sqlite",
        model_path=tmp_path / "model.joblib",
        minimum_interval_events=100,
        minimum_new_labels=20,
    )

    blocked_labels, label_reason = manager.should_retrain(50, 3, 0.20, 0.50, new_labels=10)
    ready, trigger_reason = manager.should_retrain(500, 3, 0.20, 0.50, new_labels=20)

    assert blocked_labels is False
    assert label_reason == "minimum_new_labels_not_reached"
    assert ready is True
    assert trigger_reason == "critical_drift_multiple_features"


def test_champion_gate_rejection(tmp_path) -> None:
    manager = GatedRetrainingManager(
        ledger_path=tmp_path / "alerts.sqlite",
        model_path=tmp_path / "model.joblib",
        promotion_margin=0.02,
    )
    frame = pd.DataFrame({"Time": [0, 1], "Amount": [1.0, 2.0], "Class": [0, 1]})
    for column in range(1, 29):
        frame[f"V{column}"] = [float(column), float(column + 1)]

    class Pipeline:
        def predict_proba(self, features):
            import numpy as np

            return np.asarray([[0.8, 0.2] for _ in range(len(features))])

    champion = {
        "pipeline": Pipeline(),
        "threshold": 0.5,
        "test_metrics": {"pr_auc": 0.60},
        "feature_engine": __import__(
            "fraud.features.feature_engine", fromlist=["FeatureEngine"]
        ).FeatureEngine(),
    }
    challenger = {
        "pipeline": Pipeline(),
        "threshold": 0.5,
        "test_metrics": {"pr_auc": 0.59},
        "feature_engine": __import__(
            "fraud.features.feature_engine", fromlist=["FeatureEngine"]
        ).FeatureEngine(),
    }

    promoted, reason = manager.champion_challenger_gate(
        champion,
        challenger,
        frame,
        frame,
        target="Class",
        amount_column="Amount",
    )

    assert promoted is False
    assert reason in {
        "challenger_missing_recent_pr_auc_margin",
        "challenger_regressed_on_original_test_set",
    }


def test_retrain_and_gate_promotes_challenger(monkeypatch, tmp_path) -> None:
    import fraud.retraining.gated_retraining as retraining_module

    frame = pd.DataFrame(
        {
            "Time": [0, 1, 2, 3],
            "Amount": [1.0, 2.0, 3.0, 4.0],
            "Class": [0, 1, 0, 1],
        }
    )
    for column in range(1, 29):
        frame[f"V{column}"] = [
            float(column),
            float(column + 1),
            float(column + 2),
            float(column + 3),
        ]

    class ChampionPipeline:
        def predict_proba(self, features):
            import numpy as np

            scores = np.where(features["Time"].to_numpy() % 2 == 0, 0.9, 0.1)
            return np.asarray([[1.0 - float(score), float(score)] for score in scores])

    class ChallengerPipeline:
        def predict_proba(self, features):
            import numpy as np

            scores = np.where(features["Time"].to_numpy() % 2 == 1, 0.9, 0.1)
            return np.asarray([[1.0 - float(score), float(score)] for score in scores])

    class StaticEngine:
        def transform_batch(self, frame):
            return frame

    champion = {
        "pipeline": ChampionPipeline(),
        "threshold": 0.5,
        "test_metrics": {"pr_auc": 0.50},
        "feature_engine": StaticEngine(),
        "model_version": "champion-v1",
    }
    challenger = {
        "pipeline": ChallengerPipeline(),
        "threshold": 0.5,
        "test_metrics": {"pr_auc": 0.55},
        "feature_engine": StaticEngine(),
        "model_version": "challenger-v2",
    }

    monkeypatch.setattr(
        retraining_module,
        "train_and_compare",
        lambda *args, **kwargs: (challenger, pd.DataFrame([{"pr_auc": 0.55}])),
    )
    monkeypatch.setattr(retraining_module, "save_model_artifact", lambda artifact, path: path)

    import sklearn.metrics

    pr_auc_values = iter([0.50, 0.80])
    monkeypatch.setattr(
        sklearn.metrics,
        "average_precision_score",
        lambda y_true, y_score: next(pr_auc_values),
    )

    manager = GatedRetrainingManager(
        ledger_path=tmp_path / "ledger.sqlite",
        model_path=tmp_path / "model.joblib",
        minimum_interval_events=1,
        promotion_margin=0.02,
    )
    result = manager.retrain_and_gate(
        reason="critical_drift_multiple_features",
        current_event=100,
        recent_labeled=frame,
        older_sample=frame,
        original_test=frame,
        champion_artifact=champion,
        target="Class",
        amount_column="Amount",
        review_cost=10.0,
        random_seed=42,
    )

    assert result["promoted"] is True
    assert result["model_version"].startswith("challenger-")


def test_streaming_consumer_hot_swap() -> None:
    from fraud.features.feature_engine import FeatureEngine

    backend = LocalQueueBackend()

    class Pipeline:
        def predict_proba(self, features):
            import numpy as np

            return np.asarray([[0.4, 0.6] for _ in range(len(features))])

    consumer = StreamingConsumer(backend, FeatureEngine(), Pipeline(), 0.5)
    consumer.hot_swap(Pipeline(), 0.7, FeatureEngine(), ["log_amount"])

    assert consumer.threshold == 0.7
    assert consumer.feature_columns == ["log_amount"]
