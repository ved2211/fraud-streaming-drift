"""Unit tests for PSI, KS, Wasserstein, and control-chart drift detection."""

import numpy as np

from fraud.monitoring.drift import control_chart_3sigma, distribution_metrics, psi


def test_identical_distributions_have_low_psi() -> None:
    reference = np.random.default_rng(42).normal(0.0, 1.0, 5000)
    current = np.random.default_rng(43).normal(0.0, 1.0, 5000)

    value = psi(reference, current, bins=10)

    assert value < 0.1


def test_shifted_distribution_has_high_psi() -> None:
    reference = np.random.default_rng(42).normal(0.0, 1.0, 5000)
    current = np.random.default_rng(43).normal(3.0, 1.0, 5000)

    value = psi(reference, current, bins=10)

    assert value > 0.25


def test_known_ks_difference() -> None:
    reference = np.linspace(-1.0, 1.0, 1000)
    current = np.linspace(10.0, 12.0, 1000)

    metrics = distribution_metrics(reference, current)

    assert metrics["ks_statistic"] == 1.0
    assert metrics["ks_pvalue"] < 0.05


def test_no_drift_control_chart_false_alarm_rate() -> None:
    rng = np.random.default_rng(42)
    false_alarm_count = 0
    for _ in range(100):
        values = rng.normal(0.1, 0.01, 100)
        chart = control_chart_3sigma(values)
        false_alarm_count += int(chart["outside"])

    assert false_alarm_count / 100 < 0.05
