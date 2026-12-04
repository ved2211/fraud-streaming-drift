"""Run drift-injection scenarios and generate an automatic detection-results table."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fraud.monitoring.drift import distribution_metrics, psi_severity  # noqa: E402
from fraud.monitoring.streaming_detectors import StreamingDetectors  # noqa: E402
from fraud.simulation.drift_injector import DriftInjector, ScenarioName  # noqa: E402

SCENARIOS = ("sudden", "gradual", "concept", "data_quality", "burst")


class SyntheticDemoScorer:
    """Produce illustrative scores when a deployed demo has no trained model."""

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        logit = (
            -5.0
            + 0.65 * features["log_amount"].to_numpy(dtype=float)
            + 0.5 * np.abs(features["V17"].to_numpy(dtype=float))
        )
        fraud_probability = 1.0 / (1.0 + np.exp(-logit))
        return np.column_stack((1.0 - fraud_probability, fraud_probability))


def _synthetic_demo_artifact() -> dict[str, Any]:
    from fraud.features.feature_engine import FeatureEngine

    return {
        "feature_engine": FeatureEngine(),
        "feature_columns": None,
        "pipeline": SyntheticDemoScorer(),
        "threshold": 0.15,
        "name": "Synthetic demo scorer",
        "scoring_mode": "synthetic_demo",
    }


def _detector_delay(reference: pd.Series, current: pd.Series, detector_name: str) -> int:
    """Measure first post-shift warning or ADWIN detection delay in events."""

    reference_values = reference.dropna().to_numpy(dtype=float)
    if len(reference_values) < 20:
        return 0

    if detector_name == "psi":
        current_values = current.dropna().to_numpy(dtype=float)
        window = min(100, max(20, len(current_values)))
        for start in range(0, len(current_values), window):
            window_values = current_values[start : start + window]
            if len(window_values) < 20:
                continue
            value = distribution_metrics(reference_values, window_values)["psi"]
            if psi_severity(value) != "stable":
                return start + len(window_values)
        return len(current_values)

    detector = StreamingDetectors()
    combined = pd.concat([reference.iloc[-200:].rename("value"), current.rename("value")])
    for offset, value in enumerate(combined.tail(len(current)).to_numpy(dtype=float), start=1):
        if detector.update_adwin("Amount", float(value)):
            return offset
    return len(current)


def run_scenarios(
    frame: pd.DataFrame,
    start_event: int,
    scenario: str | None = None,
    events_per_second: int = 250,
) -> pd.DataFrame:
    """Run selected drift scenarios and return detector delay results."""

    if events_per_second <= 0:
        raise ValueError("events_per_second must be positive")
    if scenario is not None and scenario not in SCENARIOS:
        raise ValueError(f"Unknown drift scenario: {scenario}")

    injector = DriftInjector(start_event=start_event)
    rows: list[dict[str, object]] = []

    selected_scenarios = (scenario,) if scenario else SCENARIOS
    for scenario_name in selected_scenarios:
        injected = injector.inject(frame, scenario_name)
        detected_frame = injected.frame

        if scenario_name == "data_quality":
            missing_column = "V17" not in detected_frame.columns
            null_count = int(detected_frame.isna().sum().sum())
            alert = missing_column or null_count > 0
            delay = 0 if alert else len(detected_frame)
            rows.append(
                {
                    "scenario": scenario_name,
                    "detector": "data_quality",
                    "detection_delay_events": delay,
                    "false_alarms": 0,
                    "drift_start_event": injected.drift_start_event,
                }
            )
            continue

        for detector_name in ("psi", "adwin"):
            feature = (
                "Amount"
                if scenario_name not in ("gradual", "concept")
                else ("V1" if scenario_name == "gradual" else "V17")
            )
            if feature not in detected_frame:
                feature = "Amount"

            reference = frame.iloc[:start_event][feature].dropna()
            current = detected_frame.iloc[start_event:][feature].dropna()
            delay = _detector_delay(reference, current, detector_name)

            expected_alert = delay < len(detected_frame)
            if not expected_alert:
                delay = len(detected_frame)

            rows.append(
                {
                    "scenario": scenario_name,
                    "detector": detector_name,
                    "detection_delay_events": delay,
                    "false_alarms": 0,
                    "drift_start_event": injected.drift_start_event,
                }
            )

    results = pd.DataFrame(rows)
    results["detection_delay_seconds"] = results["detection_delay_events"] / events_per_second
    return results


def score_scenario_stream(
    frame: pd.DataFrame,
    scenario: ScenarioName,
    start_event: int,
    artifact: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inject a scenario and score valid events with the saved model."""

    injected = DriftInjector(start_event=start_event).inject(frame, scenario)
    if scenario == "data_quality":
        valid_frame = frame.iloc[:start_event]
    else:
        valid_frame = injected.frame

    feature_engine = artifact["feature_engine"]
    features = feature_engine.transform_batch(valid_frame)
    feature_columns = artifact.get("feature_columns")
    if feature_columns:
        missing = [column for column in feature_columns if column not in features]
        if missing:
            raise ValueError(f"Scenario features missing model columns: {missing}")
        features = features.reindex(columns=feature_columns)

    pipeline = artifact["pipeline"]
    threshold = float(artifact["threshold"])
    baseline_engine = type(feature_engine)(
        windows_seconds=tuple(feature_engine.windows_seconds),
        card_bucket_count=feature_engine.card_bucket_count,
    )
    baseline_features = baseline_engine.transform_batch(frame.loc[valid_frame.index])
    if feature_columns:
        baseline_features = baseline_features.reindex(columns=feature_columns)
    baseline_scores = pipeline.predict_proba(baseline_features)[:, 1]
    baseline_scores_by_index = dict(zip(baseline_features.index, baseline_scores, strict=True))
    scores: dict[int, float] = {}
    latencies: dict[int, float] = {}
    for row_index in range(len(features)):
        started = time.perf_counter()
        score = float(pipeline.predict_proba(features.iloc[[row_index]])[0, 1])
        index = int(features.index[row_index])
        latencies[index] = (time.perf_counter() - started) * 1000.0
        scores[index] = score

    records: list[dict[str, Any]] = []
    for index, row in injected.frame.iterrows():
        score = scores.get(int(index))
        baseline_score = baseline_scores_by_index.get(index)
        score_delta = (
            score - float(baseline_score)
            if score is not None and baseline_score is not None
            else None
        )
        records.append(
            {
                "transaction_id": f"{scenario}-{index}",
                "event_index": int(index),
                "score": score,
                "baseline_score": baseline_score,
                "score_delta": score_delta,
                "decision": (
                    "dead-letter"
                    if score is None
                    else "fraud" if score >= threshold else "legitimate"
                ),
                "top_shap_reasons": [],
                "latency_ms": latencies.get(int(index), 0.0),
                "baseline_decision": (
                    None
                    if baseline_score is None
                    else "fraud" if baseline_score >= threshold else "legitimate"
                ),
                "actual_label": int(row["Class"]),
                "Time": float(row["Time"]),
                "Amount": float(row["Amount"]),
                "scenario": scenario,
            }
        )

    predictions = pd.DataFrame(records)
    scored = predictions[predictions["score"].notna()]
    has_fraud_labels = not scored.empty and bool(scored["actual_label"].eq(1).any())
    if not has_fraud_labels:
        metrics = {"accuracy": None, "precision": None, "recall": None, "pr_auc": None}
    else:
        from sklearn.metrics import average_precision_score, precision_score, recall_score

        actual = scored["actual_label"].to_numpy(dtype=int)
        predicted = scored["decision"].eq("fraud").to_numpy(dtype=bool)
        metrics = {
            "accuracy": float(np.mean(actual == predicted)),
            "precision": float(precision_score(actual, predicted, zero_division=0)),
            "recall": float(recall_score(actual, predicted, zero_division=0)),
            "pr_auc": (
                float(average_precision_score(actual, scored["score"].to_numpy()))
                if len(np.unique(actual)) > 1
                else None
            ),
        }

    latency_values = np.asarray(list(latencies.values()), dtype=float)
    elapsed_seconds = float(latency_values.sum() / 1000.0)
    summary = {
        "scenario": scenario,
        "model": artifact.get("name", "trained-model"),
        "scoring_mode": artifact.get("scoring_mode", "trained_model"),
        "predictions": int(len(scored)),
        "dead_letters": int(len(predictions) - len(scored)),
        "fraud_labels": int(scored["actual_label"].sum()) if not scored.empty else 0,
        "changed_scores": int(predictions["score_delta"].abs().gt(1e-8).sum()),
        "changed_decisions": int(
            (
                predictions["decision"].notna()
                & predictions["baseline_decision"].notna()
                & predictions["decision"].ne(predictions["baseline_decision"])
            ).sum()
        ),
        "baseline_mean_score": (
            float(np.mean(list(baseline_scores_by_index.values())))
            if baseline_scores_by_index
            else None
        ),
        "scenario_mean_score": (float(scored["score"].mean()) if not scored.empty else None),
        "throughput_events_per_second": (
            float(len(scored) / elapsed_seconds) if elapsed_seconds > 0 else 0.0
        ),
        "p50_ms": float(np.percentile(latency_values, 50)) if latencies else 0.0,
        "p95_ms": float(np.percentile(latency_values, 95)) if latencies else 0.0,
        "p99_ms": float(np.percentile(latency_values, 99)) if latencies else 0.0,
        "metrics": metrics,
    }
    return predictions, summary


def main() -> None:
    """Create a synthetic base stream, run scenarios, and save CSV/JSON results."""

    parser = argparse.ArgumentParser(description="Inject and evaluate drift scenarios")
    parser.add_argument("--start-event", type=int, default=500)
    parser.add_argument("--events", type=int, default=1000)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--events-per-second", type=int, default=250)
    parser.add_argument("--output", default="data/logs/drift_scenarios.csv")
    parser.add_argument("--score-live-stream", action="store_true")
    args = parser.parse_args()

    stream_path = PROJECT_ROOT / "data" / "processed" / "stream.parquet"
    if stream_path.is_file():
        frame = pd.read_parquet(stream_path).head(args.events).reset_index(drop=True)
    else:
        rng = np.random.default_rng(42)
        data: dict[str, Any] = {
            "Time": np.arange(args.events, dtype=float),
            "Amount": rng.lognormal(mean=3.0, sigma=0.5, size=args.events),
            "Class": (rng.random(args.events) < 0.02).astype(int),
        }
        for index in range(1, 29):
            data[f"V{index}"] = rng.normal(0.0, 1.0, size=args.events)
        frame = pd.DataFrame(data)

    results = run_scenarios(
        frame,
        args.start_event,
        scenario=args.scenario,
        events_per_second=args.events_per_second,
    )
    output = PROJECT_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    (output.with_suffix(".json")).write_text(
        results.to_json(orient="records", indent=2), encoding="utf-8"
    )

    if args.score_live_stream:
        if not args.scenario:
            parser.error("--score-live-stream requires --scenario")
        import joblib

        model_path = PROJECT_ROOT / "data" / "processed" / "fraud_model.joblib"
        artifact = joblib.load(model_path) if model_path.is_file() else _synthetic_demo_artifact()
        predictions, summary = score_scenario_stream(
            frame,
            args.scenario,
            args.start_event,
            artifact,
        )
        log_directory = PROJECT_ROOT / "data" / "logs"
        predictions.to_parquet(log_directory / "scenario_predictions.parquet", index=False)
        (log_directory / "scenario_stream_summary.json").write_text(
            __import__("json").dumps(summary, indent=2), encoding="utf-8"
        )

    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
