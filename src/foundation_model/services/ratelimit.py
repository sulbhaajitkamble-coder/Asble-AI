"""Token-bucket rate limits: requests per minute for each API key, failed logins per client.

A bucket holds up to ``burst`` requests and refills at ``per_minute / 60`` a second.  ``take``
returns 0 when the request may go ahead (and uses one), or the seconds until it may.

:class:`FailureBlocker` adds longer blocks: an address that fails ``limit`` times within a window
(30 times in 10 minutes on the server) is blocked for ``block_seconds`` (an hour).  Both are kept
in memory, so a restart clears them.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

__all__ = ["FailureBlocker", "RateLimiter"]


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


class FailureBlocker:
    """Blocks a key (a client address) for ``block_seconds`` once it has failed ``limit`` times within
    ``window_seconds``.  ``limit`` 0 never blocks.  Failures while a block lasts neither count nor
    lengthen it."""

    def __init__(self, limit: int, window_seconds: float, block_seconds: float, *,
                 clock: Callable[[], float] = time.monotonic, max_keys: int = 10_000) -> None:
        if limit < 0 or window_seconds <= 0 or block_seconds <= 0:
            raise ValueError("limit must be 0 or more, and the window and the block positive")
        self.limit = limit
        self.window = float(window_seconds)
        self.block = float(block_seconds)
        self.clock = clock
        self.max_keys = max_keys
        self._failures: dict[str, deque[float]] = {}  # key -> times of its latest failures (at most `limit`)
        self._until: dict[str, float] = {}  # key -> when its block ends
        self._lock = threading.Lock()

    def failed(self, key: str) -> float:
        """Record one failure for ``key``: the length of the block it starts, or 0 when none starts."""
        if self.limit == 0:
            return 0.0
        now = self.clock()
        with self._lock:
            if self._until.get(key, 0.0) > now:
                return 0.0
            times = self._failures.setdefault(key, deque(maxlen=self.limit))
            times.append(now)
            while times and times[0] <= now - self.window:
                times.popleft()
            started = 0.0
            if len(times) >= self.limit:
                self._until[key] = now + self.block
                del self._failures[key]
                started = self.block
            self._trim(now)
            return started

    def blocked(self, key: str) -> float:
        """Seconds until ``key``'s block ends (0: it is not blocked)."""
        now = self.clock()
        with self._lock:
            until = self._until.get(key, 0.0)
            if until > now:
                return until - now
            self._until.pop(key, None)
            return 0.0

    def count(self) -> int:
        """How many keys are blocked now."""
        now = self.clock()
        with self._lock:
            return sum(1 for until in self._until.values() if until > now)

    def _trim(self, now: float) -> None:
        for key in [k for k, until in self._until.items() if until <= now]:
            del self._until[key]
        if len(self._until) > self.max_keys:  # forget the blocks that end soonest
            for key, _ in sorted(self._until.items(), key=lambda kv: kv[1])[: len(self._until) - self.max_keys]:
                del self._until[key]
        if len(self._failures) > self.max_keys:  # forget the addresses that failed longest ago
            for key, _ in sorted(self._failures.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)[
                    : len(self._failures) // 2]:
                del self._failures[key]
