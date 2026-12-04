"""Model candidates, calibration, threshold selection, and artifact persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud.features.feature_engine import FeatureEngine
from fraud.models.evaluation import evaluate_predictions, threshold_for_minimum_recall


class ModelArtifactError(RuntimeError):
    """Raised when no usable model candidate can be trained."""


def _candidate_estimators(y_train: np.ndarray, random_seed: int) -> dict[str, Any]:
    positive = float(np.sum(y_train == 1))
    negative = float(np.sum(y_train == 0))
    scale_pos_weight = negative / positive if positive else 1.0

    logistic = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    lightgbm = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        scale_pos_weight=scale_pos_weight,
        random_state=random_seed,
        n_jobs=-1,
        verbosity=-1,
    )

    xgboost = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="aucpr",
        random_state=random_seed,
        n_jobs=-1,
        verbosity=0,
    )

    smote_xgboost = ImbPipeline(
        steps=[
            ("smote", SMOTE(random_state=random_seed, k_neighbors=3)),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=250,
                    learning_rate=0.05,
                    max_depth=5,
                    eval_metric="aucpr",
                    random_state=random_seed,
                    n_jobs=-1,
                    verbosity=0,
                ),
            ),
        ]
    )

    return {
        "logistic_class_weight": logistic,
        "lightgbm_scale_pos_weight": lightgbm,
        "xgboost_scale_pos_weight": xgboost,
        "xgboost_smote": smote_xgboost,
    }


def build_reference_statistics(frame: pd.DataFrame, scores: np.ndarray) -> dict[str, Any]:
    """Build feature histograms, means, quantiles, and reference score distribution."""

    numeric = frame.select_dtypes(include=[np.number])
    statistics: dict[str, Any] = {}
    for column in numeric.columns:
        values = numeric[column].dropna().to_numpy(dtype=float)
        counts, edges = np.histogram(values, bins=20)
        statistics[column] = {
            "mean": float(np.mean(values)) if values.size else 0.0,
            "quantiles": {
                str(q): float(np.quantile(values, q)) if values.size else 0.0
                for q in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
            },
            "histogram_counts": counts.tolist(),
            "histogram_edges": edges.tolist(),
        }

    counts, edges = np.histogram(scores, bins=20, range=(0.0, 1.0))
    statistics["score_distribution"] = {
        "histogram_counts": counts.tolist(),
        "histogram_edges": edges.tolist(),
        "mean": float(np.mean(scores)),
        "quantiles": {
            str(q): float(np.quantile(scores, q))
            for q in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
        },
    }
    return statistics


def train_and_compare(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    amount_column: str,
    review_cost: float,
    random_seed: int,
    minimum_recall: float = 0.85,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit, calibrate, compare, threshold, and test fraud model candidates."""

    feature_engine = FeatureEngine()
    train_features = feature_engine.transform_batch(train)
    validation_features = feature_engine.transform_batch(validation)

    y_train = train[target].to_numpy(dtype=int)
    y_validation = validation[target].to_numpy(dtype=int)
    amount_validation = validation[amount_column].to_numpy(dtype=float)

    split_index = len(validation_features) // 2
    calibration_features = validation_features.iloc[:split_index]
    threshold_features = validation_features.iloc[split_index:]
    y_calibration = y_validation[:split_index]
    y_threshold = y_validation[split_index:]
    amounts_threshold = amount_validation[split_index:]

    candidates = _candidate_estimators(y_train, random_seed)
    comparison_rows: list[dict[str, Any]] = []
    fitted_artifacts: dict[str, dict[str, Any]] = {}

    for name, estimator in candidates.items():
        if name == "xgboost_smote" and len(np.unique(y_train)) == 2:
            minority_count = int(np.sum(y_train == 1))
            if minority_count < 4:
                continue

        try:
            estimator.fit(train_features, y_train)
            calibrated = CalibratedClassifierCV(estimator=estimator, method="isotonic", cv="prefit")
            calibrated.fit(calibration_features, y_calibration)
            threshold_scores = calibrated.predict_proba(threshold_features)[:, 1]
        except Exception as exc:
            comparison_rows.append({"model": name, "status": "failed", "error": str(exc)})
            continue

        threshold = threshold_for_minimum_recall(
            y_threshold,
            threshold_scores,
            minimum_recall,
        )
        metrics = evaluate_predictions(
            y_threshold,
            threshold_scores,
            threshold,
            amounts_threshold,
            review_cost,
        )
        row = {
            "model": name,
            "status": "ok",
            "strategy": name,
            "minimum_recall_target": minimum_recall,
            **metrics,
        }
        comparison_rows.append(row)
        fitted_artifacts[name] = {
            "name": name,
            "pipeline": calibrated,
            "threshold": threshold,
            "metrics": metrics,
        }

    if not fitted_artifacts:
        raise ModelArtifactError("All model candidates failed to train")

    comparison = pd.DataFrame(comparison_rows)
    successful = comparison[comparison["status"] == "ok"]
    best_name = str(successful.sort_values("pr_auc", ascending=False).iloc[0]["model"])
    best = fitted_artifacts[best_name]

    test_features = feature_engine.transform_batch(test)
    test_scores = best["pipeline"].predict_proba(test_features)[:, 1]
    test_metrics = evaluate_predictions(
        test[target].to_numpy(dtype=int),
        test_scores,
        best["threshold"],
        test[amount_column].to_numpy(dtype=float),
        review_cost,
    )

    reference_frame = pd.concat([train_features, validation_features], axis=0)
    reference_scores = best["pipeline"].predict_proba(reference_frame)[:, 1]
    best["feature_engine"] = feature_engine
    best["feature_columns"] = list(train_features.columns)
    best["minimum_recall_target"] = minimum_recall
    best["reference_statistics"] = build_reference_statistics(reference_frame, reference_scores)
    best["test_metrics"] = test_metrics
    best["test_scores"] = test_scores.tolist()
    return best, comparison


def save_model_artifact(artifact: dict[str, Any], output_path: str | Path) -> Path:
    """Save model, pipeline, threshold, feature engine, and drift statistics."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path
