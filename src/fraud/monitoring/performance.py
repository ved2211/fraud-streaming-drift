"""Delayed-label joining and rolling fraud performance drift."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


def join_delayed_labels(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    """Join delayed labels to predictions on transaction_id."""

    return predictions.merge(labels, on="transaction_id", how="inner", validate="one_to_one")


def rolling_performance(
    joined: pd.DataFrame,
    threshold: float,
    last_n: int,
    missed_fraud_cost: float,
    review_cost: float,
) -> dict[str, float]:
    """Compute PR-AUC, precision, recall, F2 proxy, and cost on recent labels."""

    frame = joined.tail(last_n)
    y_true = frame["label"].to_numpy(dtype=int)
    scores = frame["score"].to_numpy(dtype=float)
    predicted = scores >= threshold

    pr_auc = float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.0
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, scores)
    tp = int(((y_true == 1) & predicted).sum())
    fp = int(((y_true == 0) & predicted).sum())
    fn = int(((y_true == 1) & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    amounts = frame["Amount"].to_numpy(dtype=float) if "Amount" in frame else np.ones(len(frame))
    cost = float(amounts[(y_true == 1) & ~predicted].sum() * missed_fraud_cost)
    cost += float(review_cost * fp)

    return {
        "pr_auc": pr_auc,
        "precision": float(precision),
        "recall": float(recall),
        "cost": cost,
        "labeled_events": float(len(frame)),
    }


def relative_pr_auc_drop(reference_pr_auc: float, current_pr_auc: float) -> float:
    """Return positive relative drop, or zero for no drop."""

    if reference_pr_auc <= 0:
        return 0.0
    return round(max(0.0, (reference_pr_auc - current_pr_auc) / reference_pr_auc), 12)
