"""How long a server asks a client to wait after "too many requests" or a passing failure.

Used by the Hub client and by the external provider client: each sends a refused request at most
once more, after the time read here, and only when that time is short (each caller sets its limit).
"""

from __future__ import annotations

import email.utils
import math
import re
import time
from typing import Any

__all__ = ["retry_after", "wait_words"]

_RESET = re.compile(r"\bt=(\d+(?:\.\d+)?)")


def retry_after(headers: Any, *, default: float, now: float | None = None) -> float:
    """Seconds to wait, from a response's headers: ``Retry-After`` (seconds or an HTTP date), else the reset
    time in a ``RateLimit`` header (``"api";r=0;t=55``), else ``default``; at least one second."""
    value = str(headers.get("retry-after") or "").strip()
    wait: float | None = None
    if value:
        try:
            wait = float(value)
        except ValueError:
            try:
                wait = email.utils.parsedate_to_datetime(value).timestamp() - (now if now is not None else time.time())
            except (TypeError, ValueError, IndexError):
                wait = None
    if wait is None:
        found = _RESET.search(str(headers.get("ratelimit") or ""))
        wait = float(found.group(1)) if found else default
    return max(1.0, wait) if math.isfinite(wait) else default


def wait_words(seconds: float) -> str:
    """``3 s`` or ``2 min``, for a message."""
    return f"{math.ceil(seconds)} s" if seconds < 90 else f"{math.ceil(seconds / 60)} min"
