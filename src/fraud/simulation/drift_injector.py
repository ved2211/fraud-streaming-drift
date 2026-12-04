"""Deterministic drift-injection scenarios for monitoring validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

ScenarioName = Literal[
    "sudden",
    "gradual",
    "concept",
    "data_quality",
    "burst",
]


@dataclass(frozen=True)
class DriftScenarioResult:
    """Injected frame plus scenario metadata."""

    frame: pd.DataFrame
    scenario: ScenarioName
    drift_start_event: int


class DriftInjector:
    """Inject one of five deterministic changes into a transaction frame."""

    def __init__(self, start_event: int = 500, seed: int = 42) -> None:
        if start_event < 0:
            raise ValueError("start_event must be non-negative")
        self.start_event = start_event
        self.seed = seed

    def inject(self, frame: pd.DataFrame, scenario: ScenarioName) -> DriftScenarioResult:
        """Return an injected copy and the true drift-start event."""

        result = frame.copy()
        rng = np.random.default_rng(self.seed)
        start = min(self.start_event, len(result))

        if scenario == "sudden":
            result.loc[result.index[start:], "Amount"] *= 3.0
        elif scenario == "gradual":
            affected = np.arange(start, len(result))
            progress = np.clip(
                0.02 + (affected - start) / max(1, len(result) - start),
                0.0,
                1.02,
            )
            for column in ("V1", "V5", "V17"):
                if column in result:
                    result.loc[result.index[affected], column] += progress * 4.0
        elif scenario == "concept":
            if "Amount" not in result or "Class" not in result:
                raise ValueError("concept drift requires Amount and Class")
            labels = result["Class"].copy()
            labels.loc[result.index[start:]] = (
                result.loc[result.index[start:], "Amount"]
                <= result.loc[result.index[start:], "Amount"].median()
            ).astype(int)
            result["Class"] = labels
            result.loc[result.index[start:], "V17"] *= -3.0
        elif scenario == "data_quality":
            if len(result) > start:
                result.loc[result.index[start : start + max(1, len(result) // 20)], "V17"] = np.nan
                if len(result) > start + 20:
                    result = result.drop(columns=["V17"])
        elif scenario == "burst":
            burst_end = min(len(result), start + max(1, len(result) // 50))
            result.loc[result.index[start:burst_end], "Amount"] *= 8.0
            result.loc[result.index[start:burst_end], "Time"] += rng.normal(
                0.0, 0.25, burst_end - start
            )
        else:
            raise ValueError(f"Unknown drift scenario: {scenario}")

        return DriftScenarioResult(result, scenario, start)
