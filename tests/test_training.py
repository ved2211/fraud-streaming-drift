"""Synthetic tests for model training, metrics, threshold, and artifact export."""

from __future__ import annotations

import pandas as pd

from fraud.models.evaluation import (
    evaluate_predictions,
    threshold_at_minimum_cost,
    threshold_for_minimum_recall,
)
from fraud.models.training import save_model_artifact, train_and_compare


def _frame(rows: int = 240) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "Time": [float(index * 60) for index in range(rows)],
            "Amount": [10.0 + (index % 19) * 3.0 for index in range(rows)],
            "Class": [1 if index % 12 == 0 else 0 for index in range(rows)],
        }
    )
    for index in range(1, 29):
        frame[f"V{index}"] = (((frame.index * index) % 17) - 8).astype(float)
    return frame


def test_model_training_and_artifact(tmp_path) -> None:
    frame = _frame()
    train = frame.iloc[:144].copy()
    validation = frame.iloc[144:192].copy()
    test = frame.iloc[192:].copy()

    artifact, comparison = train_and_compare(
        train,
        validation,
        test,
        target="Class",
        amount_column="Amount",
        review_cost=10.0,
        random_seed=42,
    )

    path = save_model_artifact(artifact, tmp_path / "model.joblib")

    assert path.is_file()
    assert "pr_auc" in comparison.columns
    successful = comparison[comparison["status"] == "ok"]
    assert successful["recall"].ge(0.85).all()
    assert successful["minimum_recall_target"].eq(0.85).all()
    assert 0.0 <= artifact["test_metrics"]["pr_auc"] <= 1.0
    assert artifact["threshold"] >= 0.0


def test_cost_threshold_and_metrics() -> None:
    y_true = pd.Series([0, 1, 0, 1]).to_numpy()
    scores = pd.Series([0.1, 0.8, 0.2, 0.7]).to_numpy()
    amounts = pd.Series([10.0, 100.0, 20.0, 200.0]).to_numpy()

    threshold, cost = threshold_at_minimum_cost(y_true, scores, amounts, 10.0)
    metrics = evaluate_predictions(y_true, scores, threshold, amounts, 10.0)

    assert cost >= 0.0
    assert set(["pr_auc", "roc_auc", "f2", "cost", "confusion_matrix"]).issubset(metrics)


def test_recall_threshold_uses_highest_eligible_cutoff() -> None:
    y_true = pd.Series([0, 1, 0, 1]).to_numpy()
    scores = pd.Series([0.1, 0.8, 0.2, 0.7]).to_numpy()

    threshold = threshold_for_minimum_recall(y_true, scores, minimum_recall=0.5)

    assert threshold == 0.8


def test_recall_threshold_requires_positive_labels() -> None:
    import pytest

    y_true = pd.Series([0, 0]).to_numpy()
    scores = pd.Series([0.1, 0.2]).to_numpy()

    with pytest.raises(ValueError, match="positive labels"):
        threshold_for_minimum_recall(y_true, scores, minimum_recall=0.85)
