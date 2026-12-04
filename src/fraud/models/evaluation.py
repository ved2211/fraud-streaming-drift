"""Fraud-specific metrics and threshold cost evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def recall_at_precision(y_true: np.ndarray, scores: np.ndarray, precision: float) -> float:
    """Return recall achieved at or above a fixed precision threshold."""

    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    valid = np.flatnonzero(precisions[:-1] >= precision)
    if valid.size == 0:
        return 0.0
    return float(recalls[:-1][valid].max())


def cost_metric(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    amounts: np.ndarray,
    review_cost: float,
) -> float:
    """Cost missed fraud as transaction amount plus false alarms as review cost."""

    predicted = y_score >= threshold
    missed_fraud = (y_true == 1) & ~predicted
    false_alarm = (y_true == 0) & predicted
    return float(amounts[missed_fraud].sum() + review_cost * false_alarm.sum())


def threshold_at_minimum_cost(
    y_true: np.ndarray,
    y_score: np.ndarray,
    amounts: np.ndarray,
    review_cost: float,
) -> tuple[float, float]:
    """Search validation score cutoffs and return the minimum-cost threshold."""

    candidates = np.unique(np.concatenate(([0.0], y_score, [1.0])))
    lowest_cost = float("inf")
    best_threshold = 0.5
    for threshold in candidates:
        candidate_cost = cost_metric(y_true, y_score, float(threshold), amounts, review_cost)
        if candidate_cost < lowest_cost:
            lowest_cost = candidate_cost
            best_threshold = float(threshold)
    return best_threshold, lowest_cost


def threshold_for_minimum_recall(
    y_true: np.ndarray,
    y_score: np.ndarray,
    minimum_recall: float,
) -> float:
    """Choose the highest score cutoff that achieves the requested recall."""

    if not 0.0 < minimum_recall <= 1.0:
        raise ValueError("minimum_recall must be in (0, 1]")
    if not np.any(y_true == 1):
        raise ValueError("Cannot select a recall threshold without positive labels")

    _, recalls, thresholds = precision_recall_curve(y_true, y_score)
    eligible = np.flatnonzero(recalls[:-1] >= minimum_recall)
    if not eligible.size:
        return 0.0
    return float(thresholds[eligible[-1]])


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    amounts: np.ndarray,
    review_cost: float,
) -> dict[str, float | list[list[int]]]:
    """Compute the report metrics without promoting accuracy as a headline."""

    predicted = y_score >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f2 = 5 * precision * recall / (4 * precision + recall) if precision + recall else 0.0
    curve_fraction, curve_probability = calibration_curve(
        y_true,
        y_score,
        n_bins=10,
        strategy="quantile",
    )

    metrics: dict[str, float | list[list[int]] | dict[str, list[float]]] = {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.5,
        "precision": float(precision),
        "recall": float(recall),
        "recall_at_90_precision": recall_at_precision(y_true, y_score, 0.90),
        "recall_at_95_precision": recall_at_precision(y_true, y_score, 0.95),
        "f2": float(f2),
        "cost": cost_metric(y_true, y_score, threshold, amounts, review_cost),
        "calibration_curve": {
            "fraction_positive": curve_fraction.tolist(),
            "mean_predicted_probability": curve_probability.tolist(),
        },
        "threshold": float(threshold),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    return metrics
