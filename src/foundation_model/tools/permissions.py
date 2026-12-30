"""Tool permission policy: explicit allowlist + per-call approval for sensitive tools + a rate limit.

Default policy: **nothing** may run.  A tool runs only if it is on the allowlist; a
``sensitive`` tool additionally needs an approver callback that returns ``True`` for
that specific call (e.g. a human confirmation prompt).  Without an approver, sensitive
calls are denied.

Each tool may be called at most ``calls_per_minute`` times in any 60 seconds (10 unless the policy or
the tool's own :attr:`~foundation_model.tools.schemas.ToolSpec.max_calls_per_minute` says otherwise), so a
model that calls a tool over and over is stopped.  A call over the limit is refused before anyone is asked
to approve it, with the wait until the tool can run again.  Calls that the allowlist or the approver
refused do not count.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from foundation_model.conversation.messages import ToolCall
from foundation_model.core.errors import ToolPermissionError
from foundation_model.tools.schemas import SENSITIVE, ToolSpec

Approver = Callable[[ToolCall, ToolSpec], bool]
DEFAULT_CALLS_PER_MINUTE = 10
WINDOW_SECONDS = 60.0


class ToolRateLimitError(ToolPermissionError):
    """A tool was called more often than its limit allows."""


@dataclass
class ToolPolicy:
    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    approver: Approver | None = None
    max_calls_per_turn: int = 8
    calls_per_minute: int | None = DEFAULT_CALLS_PER_MINUTE  # for each tool; None: no limit
    clock: Callable[[], float] = time.monotonic
    _calls: dict[str, deque[float]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    @classmethod
    def allow(cls, names: Iterable[str], *, approver: Approver | None = None, max_calls_per_turn: int = 8,
              calls_per_minute: int | None = DEFAULT_CALLS_PER_MINUTE) -> ToolPolicy:
        return cls(allowlist=frozenset(names), approver=approver, max_calls_per_turn=max_calls_per_turn,
                   calls_per_minute=calls_per_minute)

    def check(self, call: ToolCall, spec: ToolSpec) -> None:
        if spec.name in self.denylist:
            raise ToolPermissionError(f"tool {spec.name!r} is blocked by policy")
        if spec.name not in self.allowlist:
            raise ToolPermissionError(f"tool {spec.name!r} is not on the allowlist")
        # The call takes its place in the minute's count before the approver is asked (nobody is asked about
        # a call that cannot run, and two threads cannot both take the last place), and gives it back if
        # the approver says no.
        stamp = self._take_place(spec)
        try:
            if spec.permission == SENSITIVE:
                if self.approver is None:
                    raise ToolPermissionError(f"tool {spec.name!r} is sensitive and needs explicit approval (no approver configured)")
                if not self.approver(call, spec):
                    raise ToolPermissionError(f"approval for {spec.name!r} was denied")
        except BaseException:
            self._give_back(spec, stamp)
            raise

    def limit_of(self, spec: ToolSpec) -> int | None:
        """How many calls of ``spec`` may run in any 60 seconds (None: no limit)."""
        return spec.max_calls_per_minute if spec.max_calls_per_minute is not None else self.calls_per_minute

    def over_limit(self, spec: ToolSpec) -> str | None:
        """Why a call of ``spec`` now would be over its limit, with the wait, or None.  Counts nothing."""
        with self._lock:
            return self._over(spec, self.clock())

    def _over(self, spec: ToolSpec, now: float) -> str | None:  # with the lock held
        limit = self.limit_of(spec)
        if limit is None:
            return None
        calls = self._calls.get(spec.name)
        while calls and calls[0] <= now - WINDOW_SECONDS:
            calls.popleft()
        if calls is None or len(calls) < limit:
            return None
        wait = max(1, math.ceil(calls[0] + WINDOW_SECONDS - now))
        return (f"tool {spec.name!r} was called {limit} times in the last minute, its limit; it can run again "
                f"in {wait} s")

    def _take_place(self, spec: ToolSpec) -> float | None:
        """Count a call of ``spec`` now (raises ToolRateLimitError when over the limit); its time, or None
        when the tool has no limit (nothing is kept then)."""
        with self._lock:
            now = self.clock()
            over = self._over(spec, now)
            if over is not None:
                raise ToolRateLimitError(over)
            if self.limit_of(spec) is None:
                return None
            self._calls.setdefault(spec.name, deque()).append(now)  # at most `limit` times are kept
            return now

    def _give_back(self, spec: ToolSpec, stamp: float | None) -> None:
        if stamp is None:
            return
        with self._lock:
            calls = self._calls.get(spec.name)
            if calls is not None and stamp in calls:  # already gone if it is over a minute old
                calls.remove(stamp)
