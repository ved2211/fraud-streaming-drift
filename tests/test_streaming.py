"""Tests for local replay, delayed labels, dead letters, and latency metrics."""

from __future__ import annotations

import pandas as pd

from fraud.features.feature_engine import FeatureEngine
from fraud.streaming.backend import LocalQueueBackend
from fraud.streaming.consumer import StreamingConsumer, latency_percentiles
from fraud.streaming.producer import LabelReleaser, ReplayProducer


def _event_row(index: int) -> pd.Series:
    row = {"Time": float(index * 30), "Amount": float(10 + index)}
    for column in range(1, 29):
        row[f"V{column}"] = float(column)
    row["Class"] = int(index == 2)
    return pd.Series(row)


def test_replay_and_delayed_label_releaser() -> None:
    backend = LocalQueueBackend(queue_size=100)
    frame = pd.DataFrame([_event_row(index) for index in range(5)])
    producer = ReplayProducer(backend, events_per_second=1000, burst_mode=True)
    releaser = LabelReleaser(backend, label_delay_events=2)

    assert producer.replay(frame) == 5

    for index, row in frame.iterrows():
        releaser.submit(str(index), row)
    releaser.flush()

    labels = []
    while True:
        message = backend.consume("labels", timeout=0.001)
        if message is None:
            break
        labels.append(message["value"])

    assert len(labels) == 5
    assert {label["transaction_id"] for label in labels} == {"0", "1", "2", "3", "4"}


def test_consumer_handles_prediction_and_malformed_dead_letter() -> None:
    backend = LocalQueueBackend(queue_size=100)

    class DummyPipeline:
        def predict_proba(self, frame):
            import numpy as np

            return np.asarray([[0.3, 0.7] for _ in range(len(frame))])

    consumer = StreamingConsumer(
        backend,
        FeatureEngine(windows_seconds=(60, 300, 3600)),
        DummyPipeline(),
        threshold=0.5,
    )
    row = _event_row(0).drop("Class").to_dict()
    backend.publish("transactions", "tx-1", row)

    record = consumer.process_one(timeout=0.001)

    assert record is not None
    assert record["decision"] == "fraud"
    assert record["latency_ms"] >= 0.0

    backend.publish("transactions", "bad", {"Time": 1.0})
    assert consumer.process_one(timeout=0.001) is None
    assert len(consumer.dead_letters) == 1


def test_latency_percentiles_are_sorted() -> None:
    percentiles = latency_percentiles([1.0, 2.0, 3.0, 4.0, 100.0])

    assert percentiles["p50_ms"] <= percentiles["p95_ms"]
    assert percentiles["p95_ms"] <= percentiles["p99_ms"]
