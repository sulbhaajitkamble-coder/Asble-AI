"""Which external providers answered lately: the router passes over one that did not, for a while.

The server learns this from its own requests to providers; nothing extra is sent to find it out.  A
request that gets no answer from a provider (no connection, a timeout, a connection that broke) or an
answer of 500, 502, 503, 504 or 529 (after the one retry the client makes) marks the provider down.
The router then passes it over, saying why, for :data:`FIRST_PAUSE` seconds, twice as long after each
further failure in a row, and at most :data:`LONGEST_PAUSE`; the profile's other candidates are tried
as usual.  When a pause is over the provider is tried again, and any answer, a refusal such as 401 or
429 included, shows that it is reachable and clears the mark.

Failures while a pause lasts (requests that were already on their way) neither count nor lengthen it.
The marks live in the server's memory: a restart forgets them.  Each keeps only a short reason that
Asble writes itself (the host and the kind of failure), never text from the provider or the request.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["FIRST_PAUSE", "LONGEST_PAUSE", "ProviderDown", "ProviderHealth"]

FIRST_PAUSE = 30.0  # seconds a provider is passed over after its first failure
LONGEST_PAUSE = 600.0  # the pause doubles with each failure in a row, up to this


@dataclass(frozen=True)
class ProviderDown:
    """A provider that the router passes over now."""

    failures: int  # requests in a row that found it down
    reason: str  # the latest one's, as Asble wrote it
    wait: float  # seconds until it is tried again
    since: float  # wall-clock time of the first of those failures


@dataclass
class _State:
    failures: int = 0
    reason: str = ""
    until: float = 0.0  # monotonic time at which the pause ends
    since: float = 0.0  # wall-clock time of the first failure in a row


class ProviderHealth:
    """Thread-safe: requests on several worker threads report to one instance."""

    def __init__(self, *, first_pause: float = FIRST_PAUSE, longest_pause: float = LONGEST_PAUSE,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time) -> None:
        if not 0 < first_pause <= longest_pause:
            raise ValueError("the first pause must be positive and no longer than the longest")
        self.first_pause = float(first_pause)
        self.longest_pause = float(longest_pause)
        self.clock = clock
        self.wall = wall
        self._states: dict[str, _State] = {}
        self._lock = threading.Lock()

    def failed(self, name: str, reason: str) -> ProviderDown | None:
        """A request found provider ``name`` down: the pause this starts, or ``None`` when a pause was
        already running (a request that left before it began)."""
        now = self.clock()
        with self._lock:
            state = self._states.setdefault(name, _State())
            if state.until > now:
                return None
            if state.failures == 0:
                state.since = self.wall()
            state.failures += 1
            pause = min(self.longest_pause, self.first_pause * 2.0 ** min(state.failures - 1, 30))
            state.until = now + pause
            state.reason = reason
            return ProviderDown(state.failures, reason, pause, state.since)

    def answered(self, name: str) -> int:
        """Provider ``name`` answered: how many failures in a row this ends (0 when it had none)."""
        with self._lock:
            state = self._states.pop(name, None)
            return state.failures if state is not None else 0

    def down(self, name: str) -> ProviderDown | None:
        """Whether the router passes ``name`` over now, and for how long."""
        now = self.clock()
        with self._lock:
            state = self._states.get(name)
            if state is None or state.until <= now:
                return None
            return ProviderDown(state.failures, state.reason, state.until - now, state.since)

    def report(self) -> list[dict[str, Any]]:
        """Every provider whose latest requests failed, for the monitor: passed over now or not."""
        now = self.clock()
        with self._lock:
            states = sorted(self._states.items())
        return [{"provider": name, "failures_in_a_row": state.failures, "reason": state.reason,
                 "passed_over": state.until > now,
                 "tried_again_in_seconds": max(0, math.ceil(state.until - now)),
                 "since": datetime.fromtimestamp(state.since, timezone.utc).isoformat(timespec="seconds")}
                for name, state in states]
