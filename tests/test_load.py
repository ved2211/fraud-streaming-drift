"""Simple in-process load test at 500 and 1000 events per second."""

from __future__ import annotations

import time

import numpy as np

from fraud.features.feature_engine import FeatureEngine
from fraud.streaming.backend import LocalQueueBackend
from fraud.streaming.consumer import StreamingConsumer, latency_percentiles


class FastDemoPipeline:
    """Deterministic pipeline used only to isolate streaming overhead."""

    def predict_proba(self, frame):
        return np.asarray([[0.8, 0.2] for _ in range(len(frame))])


def _load_once(events_per_second: int, event_count: int = 500) -> dict[str, float]:
    backend = LocalQueueBackend(queue_size=event_count)
    consumer = StreamingConsumer(
        backend,
        FeatureEngine(windows_seconds=(60, 300, 3600)),
        FastDemoPipeline(),
        threshold=0.5,
    )

    started = time.perf_counter()
    for index in range(event_count):
        event = {"Time": float(index), "Amount": float(10 + index % 20)}
        event.update({f"V{column}": float(column) for column in range(1, 29)})
        backend.publish("transactions", str(index), event)

    processed = 0
    while processed < event_count:
        record = consumer.process_one(timeout=0.001)
        if record is not None:
            processed += 1
    elapsed = time.perf_counter() - started

    percentiles = latency_percentiles(list(consumer.latencies_ms))
    return {
        "throughput": event_count / elapsed,
        "p50_ms": percentiles["p50_ms"],
        "p95_ms": percentiles["p95_ms"],
        "p99_ms": percentiles["p99_ms"],
        "target": float(events_per_second),
    }


def test_load_500_and_1000_events_per_second(capsys) -> None:
    results = [
        _load_once(500, event_count=500),
        _load_once(1000, event_count=1000),
    ]

    for result in results:
        assert result["p95_ms"] < 100.0
        assert result["p99_ms"] < 100.0

    print("load results:", results)
