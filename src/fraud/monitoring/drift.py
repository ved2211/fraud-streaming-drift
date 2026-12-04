"""Custom PSI, KS, Wasserstein, and rolling control-chart drift metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute population stability index on shared quantile bins."""

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if reference.size == 0 or current.size == 0:
        raise ValueError("PSI requires non-empty finite reference and current arrays")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if edges.size < 2:
        return 0.0

    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)
    reference_total = reference_counts.sum()
    current_total = current_counts.sum()
    if reference_total == 0 or current_total == 0:
        return 0.0
    reference_share = np.clip(reference_counts / reference_total, 1e-6, None)
    current_share = np.clip(current_counts / current_total, 1e-6, None)
    return float(
        np.sum((current_share - reference_share) * np.log(current_share / reference_share))
    )


def psi_severity(value: float, stable: float = 0.10, critical: float = 0.25) -> str:
    """Map PSI to stable, warning, or critical severity."""

    if value >= critical:
        return "critical"
    if value >= stable:
        return "warning"
    return "stable"


def distribution_metrics(
    reference: np.ndarray, current: np.ndarray, bins: int = 10
) -> dict[str, float]:
    """Return PSI, KS statistic/p-value, and Wasserstein distance."""

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    ks = ks_2samp(reference[np.isfinite(reference)], current[np.isfinite(current)])
    return {
        "psi": psi(reference, current, bins=bins),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "wasserstein": float(wasserstein_distance(reference, current)),
    }


def control_chart_3sigma(values: np.ndarray) -> dict[str, float | bool]:
    """Return mean, 3-sigma bounds, and whether the latest value is outside."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Control chart requires at least one value")
    mean = float(np.mean(values))
    sigma = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    lower = mean - 3.0 * sigma
    upper = mean + 3.0 * sigma
    return {
        "mean": mean,
        "lower": float(lower),
        "upper": float(upper),
        "outside": bool(values[-1] < lower or values[-1] > upper),
        "latest": float(values[-1]),
    }
