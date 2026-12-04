"""Replay producer and delayed label releaser."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Mapping
from typing import Any

import pandas as pd

from fraud.streaming.backend import StreamBackend


class ReplayProducer:
    """Replay transaction rows as keyed streaming events."""

    def __init__(
        self,
        backend: StreamBackend,
        events_per_second: int,
        burst_mode: bool = False,
    ) -> None:
        if events_per_second <= 0:
            raise ValueError("events_per_second must be positive")
        self.backend = backend
        self.events_per_second = events_per_second
        self.burst_mode = burst_mode

    def replay(self, frame: pd.DataFrame, topic: str = "transactions") -> int:
        """Publish every row with a stable transaction_id and replay timestamps."""

        published = 0
        interval = 0.0 if self.burst_mode else 1.0 / self.events_per_second
        for index, row in frame.iterrows():
            event = row.drop(labels=["Class"], errors="ignore").to_dict()
            event["transaction_id"] = str(index)
            event["event_timestamp"] = time.time()
            event["source_time"] = float(row["Time"])
            self.backend.publish(topic, event["transaction_id"], event)
            published += 1
            if interval:
                time.sleep(interval)
        return published


class LabelReleaser:
    """Publish true labels after a configurable event-count delay."""

    def __init__(
        self,
        backend: StreamBackend,
        label_delay_events: int,
        topic: str = "labels",
    ) -> None:

        if label_delay_events <= 0:
            raise ValueError("label_delay_events must be positive")
        self.backend = backend
        self.label_delay_events = label_delay_events
        self.topic = topic
        self._pending: deque[tuple[str, dict[str, Any]]] = deque()

    def submit(self, transaction_id: str, event: Mapping[str, Any]) -> None:
        """Queue an event and publish labels that become eligible."""

        self._pending.append((transaction_id, dict(event)))
        if len(self._pending) > self.label_delay_events:
            released_id, released_event = self._pending.popleft()
            self.backend.publish(
                self.topic,
                released_id,
                {
                    "transaction_id": released_id,
                    "label": int(released_event["Class"]),
                },
            )

    def flush(self) -> int:
        """Release all pending labels at stream end."""

        released = 0
        while self._pending:
            transaction_id, event = self._pending.popleft()
            self.backend.publish(
                self.topic,
                transaction_id,
                {"transaction_id": transaction_id, "label": int(event["Class"])},
            )
            released += 1
        return released
