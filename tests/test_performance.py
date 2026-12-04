"""Tests for delayed-label joins and rolling performance drop detection."""

import pandas as pd

from fraud.monitoring.performance import (
    join_delayed_labels,
    relative_pr_auc_drop,
    rolling_performance,
)


def test_delayed_label_join_and_relative_drop() -> None:
    predictions = pd.DataFrame(
        {
            "transaction_id": ["a", "b", "c"],
            "score": [0.9, 0.6, 0.1],
            "Amount": [100.0, 20.0, 10.0],
        }
    )
    labels = pd.DataFrame({"transaction_id": ["a", "b", "c"], "label": [1, 0, 0]})

    joined = join_delayed_labels(predictions, labels)
    metrics = rolling_performance(
        joined, threshold=0.5, last_n=3, missed_fraud_cost=100.0, review_cost=10.0
    )

    assert len(joined) == 3
    assert metrics["cost"] >= 0.0
    assert relative_pr_auc_drop(0.80, 0.60) == 0.25
