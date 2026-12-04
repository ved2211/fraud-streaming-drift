"""Additional mocked quality tests for reports, retraining, SAS, and tracking."""

from __future__ import annotations

import pandas as pd

from fraud.models.tracking import log_run
from fraud.monitoring.report import generate_drift_report
from fraud.retraining.gated_retraining import GatedRetrainingManager
from fraud.retraining.mlflow_tracking import log_retraining
from fraud.sas.client import SASClient


def test_report_fallback_generates_html_and_json(tmp_path) -> None:
    reference = pd.DataFrame({"Amount": [1.0, 2.0, 3.0]})
    current = pd.DataFrame({"Amount": [2.0, 3.0, 4.0]})

    html, json_path = generate_drift_report(reference, current, tmp_path, {"Amount": {"psi": 0.3}})

    assert html.is_file()
    assert json_path.is_file()


def test_sas_unsupported_modes_skip_benchmarks_and_psi(tmp_path) -> None:
    frame = pd.DataFrame({"Time": [0], "Amount": [1.0], "Class": [0], "V1": [0.0]})
    client = SASClient(mode="swat")

    benchmark = client.benchmark_logistic(frame, frame, "Class")
    psi = client.compute_psi(frame, frame, "Amount")

    assert benchmark["status"] == "unsupported"
    assert psi["status"] == "unsupported"


def test_tracking_adapters_fail_closed(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")

    comparison = pd.DataFrame([{"model": "demo", "pr_auc": 0.5}])
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"demo")

    assert log_run("http://127.0.0.1:9", "test", comparison, model_path, {"pr_auc": 0.5}) is False
    assert (
        log_retraining(
            "http://127.0.0.1:9",
            "test",
            "scheduled",
            {"model_version": "v1", "promoted": False, "reason": "test"},
        )
        is False
    )


def test_mlflow_retraining_success(monkeypatch) -> None:
    class MockMlflow:
        def set_tracking_uri(self, uri):
            return None

        def set_experiment(self, name):
            return None

        class Run:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

        def start_run(self, run_name):
            return self.Run()

        def log_param(self, name, value):
            return None

    mock_module = MockMlflow()
    monkeypatch.setitem(__import__("sys").modules, "mlflow", mock_module)

    assert (
        log_retraining(
            "http://localhost:5000",
            "test",
            "scheduled",
            {"model_version": "v2", "promoted": True, "reason": "test"},
        )
        is True
    )


def test_retraining_one_class_guard(tmp_path) -> None:
    manager = GatedRetrainingManager(
        tmp_path / "ledger.sqlite", tmp_path / "model.joblib", minimum_interval_events=1
    )
    frame = pd.DataFrame(
        {
            "Time": [0.0, 1.0, 2.0],
            "Amount": [1.0, 2.0, 3.0],
            "Class": [0, 0, 0],
        }
    )
    for column in range(1, 29):
        frame[f"V{column}"] = 1.0

    champion = {"model_version": "champion-v1", "test_metrics": {"pr_auc": 0.5}}
    result = manager.retrain_and_gate(
        reason="scheduled",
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

    assert result["promoted"] is False
    assert result["reason"] == "challenger_training_has_one_label_class"
