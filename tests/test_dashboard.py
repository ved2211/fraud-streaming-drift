"""Tests for dashboard source availability and scenario control helpers."""

from pathlib import Path


def test_dashboard_app_exists() -> None:
    assert Path("dashboard/app.py").is_file()


def test_dashboard_has_required_pages() -> None:
    source = Path("dashboard/app.py").read_text(encoding="utf-8")

    for page_name in (
        "Live Overview",
        "Fraud Feed",
        "Drift Monitor",
        "Performance",
        "Alerts and Retraining",
        "Simulation Control",
    ):
        assert page_name in source


def test_dashboard_starts_scenario_process() -> None:
    source = Path("dashboard/app.py").read_text(encoding="utf-8")

    assert "run_drift_scenarios.py" in source
    assert '"--scenario"' in source
    assert '"--events-per-second"' in source
    assert "run_retraining.py" in source


def test_fraud_feed_shows_highest_scoring_rows_when_none_flagged() -> None:
    source = Path("dashboard/app.py").read_text(encoding="utf-8")

    assert '"Highest-scoring transactions not flagged"' in source
    assert 'predictions.sort_values("score", ascending=False)' in source


def test_performance_chart_shows_retraining_timeline() -> None:
    source = Path("dashboard/app.py").read_text(encoding="utf-8")

    assert 'name="Champion accuracy"' in source
    assert 'name="LightGBM recovery (simulated)"' in source
    assert '"before_accuracy"' in source
    assert '"accuracy_baseline"' in source
    assert "Accuracy below baseline: retrain" in source
