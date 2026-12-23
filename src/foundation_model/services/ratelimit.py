"""Token-bucket rate limits: requests per minute for each API key, failed logins per client.

A bucket holds up to ``burst`` requests and refills at ``per_minute / 60`` a second.  ``take``
returns 0 when the request may go ahead (and uses one), or the seconds until it may.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

__all__ = ["RateLimiter"]


class RateLimiter:
    def __init__(self, per_minute: float, burst: int | None = None, *, clock: Callable[[], float] = time.monotonic,
                 max_buckets: int = 10_000) -> None:
        if per_minute <= 0:
            raise ValueError("per_minute must be positive")
        self.rate = per_minute / 60.0
        self.capacity = float(burst if burst is not None else max(1, int(per_minute)))
        self.clock = clock
        self.max_buckets = max_buckets
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last time)
        self._lock = threading.Lock()

    def take(self, key: str, cost: float = 1.0) -> float:
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= cost:
                self._buckets[key] = (tokens - cost, now)
                self._trim()
                return 0.0
            self._buckets[key] = (tokens, now)
            return (cost - tokens) / self.rate

    def blocked(self, key: str) -> float:
        """Seconds until ``key`` may make one request, without using anything (0: it may now)."""
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        return 0.0 if tokens >= 1.0 else (1.0 - tokens) / self.rate

    def _trim(self) -> None:
        if len(self._buckets) > self.max_buckets:  # forget the fullest (idle) buckets first
            for key, _ in sorted(self._buckets.items(), key=lambda kv: -kv[1][0])[: len(self._buckets) // 2]:
                del self._buckets[key]
