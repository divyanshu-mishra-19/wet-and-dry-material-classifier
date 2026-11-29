"""Lightweight thread-safe pub/sub EventBus for Server-Sent Events (SSE)."""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
from typing import Any

import config


@dataclass(frozen=True)
class ServerEvent:
    """Structured event pushed to connected dashboard clients."""

    event: str
    data: dict[str, Any]


class EventBus:
    """Thread-safe fan-out bus with bounded queues so slow clients never block producers."""

    def __init__(self, max_queue_size: int = config.SSE_CLIENT_QUEUE_SIZE) -> None:
        self._max_queue_size = max_queue_size
        self._lock = threading.RLock()
        self._subscribers: set[queue.Queue[ServerEvent]] = set()

    def subscribe(self) -> queue.Queue[ServerEvent]:
        """Register a new subscriber queue."""
        q: queue.Queue[ServerEvent] = queue.Queue(maxsize=self._max_queue_size)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[ServerEvent]) -> None:
        """Remove a subscriber queue."""
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, event_name: str, data: dict[str, Any]) -> None:
        """Publish an event to all active subscribers without blocking."""
        event = ServerEvent(event=event_name, data=data)
        with self._lock:
            subscribers = list(self._subscribers)

        for q in subscribers:
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put_nowait(event)
            except queue.Full:
                pass
