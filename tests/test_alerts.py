"""Tests for SQLite alert persistence and cooldown deduplication."""

from fraud.monitoring.alerts import AlertStore


def test_alert_is_stored_once_within_cooldown(tmp_path) -> None:
    store = AlertStore(tmp_path / "alerts.sqlite")

    first = store.add("data_drift", "Amount", 0.30, 0.25, "critical", "Investigate", 3600)
    second = store.add("data_drift", "Amount", 0.31, 0.25, "critical", "Investigate", 3600)

    assert first is True
    assert second is False
