"""Transport abstraction with a local in-process queue backend."""

from __future__ import annotations

import queue
from abc import ABC, abstractmethod
from typing import Any


class StreamBackend(ABC):
    """Abstract publish/consume interface for future Kafka or other adapters."""

    @abstractmethod
    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        """Publish a keyed message."""

    @abstractmethod
    def consume(self, topic: str, timeout: float = 0.1) -> dict[str, Any] | None:
        """Consume one message or return None on timeout."""


class LocalQueueBackend(StreamBackend):
    """Thread-safe queue backend for local replay without Docker."""

    def __init__(self, queue_size: int = 2048) -> None:
        self._queues: dict[str, queue.Queue[dict[str, Any]]] = {}
        self.queue_size = queue_size

    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        messages = self._queues.setdefault(topic, queue.Queue(maxsize=self.queue_size))
        messages.put({"key": key, "value": value})

    def consume(self, topic: str, timeout: float = 0.1) -> dict[str, Any] | None:
        messages = self._queues.setdefault(topic, queue.Queue(maxsize=self.queue_size))
        try:
            return messages.get(timeout=timeout)
        except queue.Empty:
            return None
