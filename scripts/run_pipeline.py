"""Run data preparation, model training, evaluation, and optional SAS steps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fraud.config import load_config  # noqa: E402
from fraud.data.loader import CreditCardLoader  # noqa: E402
from fraud.data.splits import chronological_split, save_split_parquet  # noqa: E402
from fraud.models.shap_analysis import explain_predictions  # noqa: E402
from fraud.models.tracking import log_run  # noqa: E402
from fraud.models.training import save_model_artifact, train_and_compare  # noqa: E402
from fraud.sas.client import SASClient  # noqa: E402


def main() -> None:
    """Prepare splits, train candidates, export artifacts, and run SAS if enabled."""

    config = load_config()
    raw_path = PROJECT_ROOT / config.paths.raw_data
    loader = CreditCardLoader(
        raw_path,
        target_column=config.data.target_column,
        time_column=config.data.time_column,
        amount_column=config.data.amount_column,
    )
    frame = loader.load()

    splits = chronological_split(
        frame,
        time_column=config.data.time_column,
        train_fraction=config.data.train_fraction,
        validation_fraction=config.data.validation_fraction,
        test_fraction=config.data.test_fraction,
    )

    processed = PROJECT_ROOT / config.paths.processed_data
    save_split_parquet(splits, processed, config.data.target_column)

    sas = SASClient(mode=config.sas.mode)
    sas.upload_and_summarize(splits.train, processed)

    artifact, comparison = train_and_compare(
        splits.train,
        splits.validation,
        splits.test,
        target=config.data.target_column,
        amount_column=config.data.amount_column,
        review_cost=config.model.review_cost,
        random_seed=config.project.random_seed,
        minimum_recall=config.model.minimum_recall,
    )

    sas_row = sas.benchmark_logistic(
        splits.train,
        splits.validation,
        config.data.target_column,
    )
    comparison = pd.concat([comparison, pd.DataFrame([sas_row])], ignore_index=True)

    comparison_path = processed / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    model_path = PROJECT_ROOT / config.paths.model_artifact
    save_model_artifact(artifact, model_path)

    reference_path = processed / "reference_statistics.json"
    reference_path.write_text(
        json.dumps(artifact["reference_statistics"], indent=2),
        encoding="utf-8",
    )

    test_features = artifact["feature_engine"].transform_batch(splits.test)
    try:
        global_shap, per_prediction_shap = explain_predictions(artifact["pipeline"], test_features)
        global_shap.to_csv(processed / "shap_global.csv", index=False)
        per_prediction_shap.to_csv(processed / "shap_top5.csv", index=False)
    except Exception:
        (processed / "shap_status.txt").write_text(
            "SHAP explanation could not be generated for the selected calibrated pipeline.",
            encoding="utf-8",
        )

    if config.tracking.backend == "mlflow":
        log_run(
            config.tracking.mlflow_tracking_uri,
            config.tracking.experiment_name,
            comparison,
            model_path,
            artifact["test_metrics"],
        )


if __name__ == "__main__":
    main()
