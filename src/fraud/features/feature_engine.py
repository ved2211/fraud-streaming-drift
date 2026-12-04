"""Shared batch and streaming feature engine for fraud transactions."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict, deque
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

TIME_COLUMN = "Time"
AMOUNT_COLUMN = "Amount"
CARD_COLUMN = "card_id"


def synthetic_card_id(event: Mapping[str, Any], bucket_count: int = 1000) -> int:
    """Create a documented synthetic card bucket from stable transaction fields.

    This is not a real card identifier. It deterministically hashes Time and all
    V1-V28 PCA features, intentionally grouping unrelated transactions into buckets.
    """

    if bucket_count <= 0:
        raise ValueError("bucket_count must be positive")

    parts = [str(event[TIME_COLUMN])]
    parts.extend(str(event.get(f"V{index}", 0.0)) for index in range(1, 29))
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % bucket_count


class FeatureEngine:
    """Compute identical base and per-card rolling features in batch and streams."""

    def __init__(
        self,
        windows_seconds: tuple[int, ...] = (60, 300, 3600),
        card_bucket_count: int = 1000,
    ) -> None:

        if any(window <= 0 for window in windows_seconds):
            raise ValueError("Rolling windows must be positive")

        self.windows_seconds = tuple(sorted(set(windows_seconds)))
        self.card_bucket_count = card_bucket_count
        self._card_history: dict[int, deque[tuple[float, float]]] = defaultdict(deque)
        self._last_time: dict[int, float] = {}

    def reset(self) -> None:
        """Clear all per-card streaming state."""

        self._card_history.clear()
        self._last_time.clear()

    @staticmethod
    def _event_mapping(event: Mapping[str, Any] | pd.Series) -> Mapping[str, Any]:
        if isinstance(event, pd.Series):
            return event.to_dict()
        return event

    def _base_features(self, event: Mapping[str, Any]) -> dict[str, float | int]:
        amount = float(event[AMOUNT_COLUMN])
        time_value = float(event[TIME_COLUMN])
        features: dict[str, float | int] = {
            "log_amount": math.log1p(max(amount, 0.0)),
            "hour_of_day": int(time_value // 3600) % 24,
            CARD_COLUMN: synthetic_card_id(event, self.card_bucket_count),
        }
        for index in range(1, 29):
            column = f"V{index}"
            if column not in event:
                raise KeyError(f"Missing feature column: {column}")
            features[column] = float(event[column])
        return features

    def update(self, event: Mapping[str, Any] | pd.Series) -> dict[str, float | int]:
        """Update state and return features for one streaming event.

        Rolling features describe history before the current event. The current
        amount is then appended. For amount z-score, population standard deviation
        is used over the longest configured window; a missing history or zero
        variance returns zero.
        """

        mapped = self._event_mapping(event)
        features = self._base_features(mapped)
        card_id = int(features[CARD_COLUMN])
        amount = float(mapped[AMOUNT_COLUMN])
        time_value = float(mapped[TIME_COLUMN])

        previous_time = self._last_time.get(card_id)
        features["time_since_last_transaction"] = (
            0.0 if previous_time is None else max(0.0, time_value - previous_time)
        )

        longest_window = max(self.windows_seconds)
        history = self._card_history[card_id]
        while history and time_value - history[0][0] > longest_window:
            history.popleft()

        longest_values = [value for _, value in history]
        if longest_values:
            mean = float(np.mean(longest_values))
            variance = float(np.var(longest_values))
            features["amount_zscore"] = (
                (amount - mean) / math.sqrt(variance) if variance > 1e-12 else 0.0
            )
        else:
            features["amount_zscore"] = 0.0

        for window in self.windows_seconds:
            cutoff = time_value - window
            window_values = [value for timestamp, value in history if timestamp >= cutoff]
            prefix = f"card_{window}s"
            features[f"{prefix}_count"] = len(window_values)
            features[f"{prefix}_sum"] = float(sum(window_values))
            features[f"{prefix}_mean"] = float(np.mean(window_values)) if window_values else 0.0
            features[f"{prefix}_max"] = float(max(window_values)) if window_values else 0.0

        history.append((time_value, amount))
        self._last_time[card_id] = time_value
        return features

    def transform_batch(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Transform chronological history with the same event update logic."""

        if TIME_COLUMN not in frame:
            raise KeyError(f"Missing feature column: {TIME_COLUMN}")
        if AMOUNT_COLUMN not in frame:
            raise KeyError(f"Missing feature column: {AMOUNT_COLUMN}")

        ordered = frame.sort_values(TIME_COLUMN, kind="stable")
        if not ordered[TIME_COLUMN].is_monotonic_increasing:
            raise ValueError("Batch must be ordered by Time")

        self.reset()
        feature_rows = [self.update(row) for _, row in ordered.iterrows()]
        return pd.DataFrame(feature_rows, index=ordered.index)
