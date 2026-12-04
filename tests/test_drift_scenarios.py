"""Tests for drift scenario injection and automatic results reporting."""

import numpy as np
import pandas as pd

from fraud.simulation.drift_injector import DriftInjector


def _frame(rows: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "Time": np.arange(rows, dtype=float),
            "Amount": rng.lognormal(3.0, 0.5, rows),
            "V1": rng.normal(0.0, 1.0, rows),
            "V5": rng.normal(0.0, 1.0, rows),
            "V17": rng.normal(0.0, 1.0, rows),
            "Class": (rng.random(rows) < 0.02).astype(int),
        }
    )


def _complete_frame(rows: int = 80) -> pd.DataFrame:
    frame = _frame(rows)
    rng = np.random.default_rng(7)
    for index in range(1, 29):
        column = f"V{index}"
        if column not in frame:
            frame[column] = rng.normal(0.0, 1.0, rows)
    return frame


def _scoring_artifact():
    from fraud.features.feature_engine import FeatureEngine

    class AmountPipeline:
        def predict_proba(self, features):
            scores = (features["log_amount"].to_numpy() > 4.0).astype(float) * 0.8 + 0.1
            return np.column_stack((1.0 - scores, scores))

    return {
        "feature_engine": FeatureEngine(),
        "feature_columns": None,
        "pipeline": AmountPipeline(),
        "threshold": 0.5,
        "name": "test-model",
    }


def test_scenario_scoring_updates_live_predictions() -> None:
    from scripts.run_drift_scenarios import score_scenario_stream

    predictions, summary = score_scenario_stream(
        _complete_frame(), "sudden", 40, _scoring_artifact()
    )

    before = predictions.loc[predictions.index < 40, "score"].mean()
    after = predictions.loc[predictions.index >= 40, "score"].mean()
    assert len(predictions) == 80
    assert after > before
    assert summary["predictions"] == 80
    assert summary["dead_letters"] == 0
    assert predictions.loc[:39, "score_delta"].abs().max() == 0.0
    assert summary["changed_scores"] > 0
    assert summary["scenario_mean_score"] != summary["baseline_mean_score"]


def test_data_quality_scenario_reports_unscorable_events() -> None:
    from scripts.run_drift_scenarios import score_scenario_stream

    predictions, summary = score_scenario_stream(
        _complete_frame(), "data_quality", 40, _scoring_artifact()
    )

    assert predictions.iloc[:40]["score"].notna().all()
    assert predictions.iloc[40:]["decision"].eq("dead-letter").all()
    assert summary["predictions"] == 40
    assert summary["dead_letters"] == 40


def test_scenario_metrics_are_unavailable_without_fraud_labels() -> None:
    from scripts.run_drift_scenarios import score_scenario_stream

    frame = _complete_frame()
    frame["Class"] = 0
    _, summary = score_scenario_stream(frame, "sudden", 40, _scoring_artifact())

    assert summary["fraud_labels"] == 0
    assert summary["metrics"] == {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "pr_auc": None,
    }


def test_synthetic_demo_scorer_populates_predictions_without_trained_model() -> None:
    from scripts.run_drift_scenarios import _synthetic_demo_artifact, score_scenario_stream

    predictions, summary = score_scenario_stream(
        _complete_frame(), "sudden", 40, _synthetic_demo_artifact()
    )

    assert len(predictions) == 80
    assert predictions["score"].notna().all()
    assert summary["scoring_mode"] == "synthetic_demo"
    assert summary["model"] == "Synthetic demo scorer"


def test_sudden_drift_starts_at_configured_event() -> None:
    frame = _frame()
    result = DriftInjector(start_event=500).inject(frame, "sudden")

    assert result.drift_start_event == 500
    assert result.frame.iloc[499]["Amount"] == frame.iloc[499]["Amount"]
    assert result.frame.iloc[500]["Amount"] == frame.iloc[500]["Amount"] * 3.0


def test_gradual_and_concept_scenarios_change_features() -> None:
    frame = _frame()
    injector = DriftInjector(start_event=500)

    gradual = injector.inject(frame, "gradual").frame
    concept = injector.inject(frame, "concept").frame

    assert gradual.iloc[500]["V1"] != frame.iloc[500]["V1"]
    assert concept.iloc[500]["V17"] != frame.iloc[500]["V17"]
    assert (concept.iloc[500:,]["Class"] != frame.iloc[500:,]["Class"]).any()


def test_data_quality_scenario_removes_or_nulls_feature() -> None:
    frame = _frame()

    result = DriftInjector(start_event=500).inject(frame, "data_quality").frame

    quality_failed = "V17" not in result.columns or result["V17"].isna().any()
    assert quality_failed


def test_scenario_results_table_is_generated() -> None:
    from scripts.run_drift_scenarios import run_scenarios

    frame = _frame()
    results = run_scenarios(frame, start_event=500)

    assert set(results["scenario"]) == {"sudden", "gradual", "concept", "data_quality", "burst"}
    assert set(results["detector"]) >= {"psi", "adwin", "data_quality"}
    assert results["drift_start_event"].eq(500).all()
    assert results["detection_delay_seconds"].eq(results["detection_delay_events"] / 250).all()


def test_scenario_selection_and_rate_change_results() -> None:
    from scripts.run_drift_scenarios import run_scenarios

    frame = _frame()
    slow = run_scenarios(frame, start_event=500, scenario="sudden", events_per_second=250)
    fast = run_scenarios(frame, start_event=500, scenario="sudden", events_per_second=1000)

    assert set(slow["scenario"]) == {"sudden"}
    assert slow["detector"].tolist() == fast["detector"].tolist()
    assert (slow["detection_delay_seconds"] == fast["detection_delay_seconds"] * 4).all()
