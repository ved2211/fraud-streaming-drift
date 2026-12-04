"""SHAP global importance and per-prediction explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap


def explain_predictions(
    calibrated_pipeline: Any,
    features: pd.DataFrame,
    top_k: int = 5,
    max_background: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return global SHAP means and top reasons for each requested prediction."""

    background = features.head(max_background)
    estimator = calibrated_pipeline.estimator

    if hasattr(estimator, "named_steps"):
        classifier = estimator.named_steps["classifier"]
        try:
            transformed_background = estimator.named_steps["scaler"].transform(background)
            explainer = shap.LinearExplainer(classifier, transformed_background)
            values = explainer.shap_values(transformed_background)
            explanations = np.asarray(values)
        except Exception:
            explainer = shap.Explainer(classifier, background)
            values = explainer(background)
            explanations = np.asarray(values.values)
        names = list(background.columns)
    else:
        explainer = shap.TreeExplainer(estimator)
        explanations = np.asarray(explainer.shap_values(background))
        if isinstance(explanations, list):
            explanations = explanations[-1]
        names = list(background.columns)

    explanations = explanations.reshape(len(background), -1)
    global_importance = pd.DataFrame(
        {"feature": names, "mean_abs_shap": np.abs(explanations).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)

    per_prediction = (
        explainer.shap_values(background) if not hasattr(estimator, "named_steps") else explanations
    )
    per_prediction = np.asarray(per_prediction)
    if per_prediction.ndim == 3:
        per_prediction = per_prediction[:, :, -1]

    rows: list[dict[str, Any]] = []
    for row_index in range(min(top_k, len(background))):
        row_values = per_prediction[row_index]
        ranked = np.argsort(np.abs(row_values))[::-1][:top_k]
        for rank, column_index in enumerate(ranked, start=1):
            rows.append(
                {
                    "prediction_index": row_index,
                    "rank": rank,
                    "feature": names[column_index],
                    "shap_value": float(row_values[column_index]),
                }
            )
    return global_importance, pd.DataFrame(rows)
