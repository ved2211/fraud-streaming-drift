"""Real-time scoring consumer with dead-letter and latency metrics."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np

from fraud.features.feature_engine import FeatureEngine
from fraud.streaming.backend import StreamBackend


class StreamingConsumer:
    """Consume events, feature, score, decide, and collect prediction records."""

    def __init__(
        self,
        backend: StreamBackend,
        feature_engine: FeatureEngine,
        calibrated_pipeline: Any,
        threshold: float,
        topic: str = "transactions",
        feature_columns: list[str] | None = None,
    ) -> None:

        self.backend = backend
        self.feature_engine = feature_engine
        self.pipeline = calibrated_pipeline
        self.threshold = threshold
        self.topic = topic
        self.feature_columns = feature_columns or []
        self.predictions: list[dict[str, Any]] = []
        self.dead_letters: list[dict[str, Any]] = []
        self.latencies_ms: deque[float] = deque(maxlen=100000)

    def hot_swap(
        self,
        calibrated_pipeline: Any,
        threshold: float,
        feature_engine: FeatureEngine,
        feature_columns: list[str] | None = None,
    ) -> None:
        """Atomically replace the live pipeline, threshold, and feature state."""

        self.pipeline = calibrated_pipeline
        self.threshold = float(threshold)
        self.feature_engine = feature_engine
        self.feature_columns = feature_columns or []

    def process_one(
        self,
        timeout: float = 0.1,
        retry_attempts: int = 3,
        backoff_seconds: float = 0.05,
    ) -> dict[str, Any] | None:
        """Process one event and return its prediction record."""

        message = self.backend.consume(self.topic, timeout=timeout)
        if message is None:
            return None

        event = message["value"]
        transaction_id = str(message["key"])
        started = time.perf_counter()
        try:
            if "Time" not in event or "Amount" not in event:
                raise ValueError("Malformed event: Time and Amount are required")
            for index in range(1, 29):
                if f"V{index}" not in event:
                    raise ValueError(f"Malformed event: missing V{index}")

            features = self.feature_engine.update(event)
            feature_frame = features_to_frame(features, self.feature_columns)
            last_error: Exception | None = None
            for attempt in range(retry_attempts):
                try:
                    score = float(self.pipeline.predict_proba(feature_frame)[:, 1][0])
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt < retry_attempts - 1:
                        time.sleep(backoff_seconds * (2**attempt))
            else:
                raise RuntimeError("Scoring retry exhausted") from last_error
            decision = "fraud" if score >= self.threshold else "legitimate"
            latency_ms = (time.perf_counter() - started) * 1000.0
            record = {
                "transaction_id": transaction_id,
                "score": score,
                "decision": decision,
                "top_shap_reasons": [],
                "latency_ms": latency_ms,
            }
            self.latencies_ms.append(latency_ms)
            self.predictions.append(record)
            return record
        except Exception as exc:
            self.dead_letters.append(
                {
                    "transaction_id": transaction_id,
                    "error": str(exc),
                    "event": event,
                }
            )
            return None


def features_to_frame(
    features: dict[str, float | int],
    feature_columns: list[str] | None = None,
) -> Any:
    """Convert one feature dictionary into a one-row pandas DataFrame."""

    import pandas as pd

    frame = pd.DataFrame([features])
    if feature_columns:
        missing = [column for column in feature_columns if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing streaming features: {missing}")
        frame = frame.reindex(columns=feature_columns)
    return frame


def latency_percentiles(latencies_ms: list[float]) -> dict[str, float]:
    """Return throughput-independent p50/p95/p99 latency statistics."""

    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    values = np.asarray(latencies_ms, dtype=float)
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99)}
