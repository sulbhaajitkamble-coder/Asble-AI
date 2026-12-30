"""The usage ledger: one line per request, counts only, never prompt or answer text.

``server/usage/YYYY-MM.jsonl`` (0600).  Each line records when the request was made, its request ID,
the key's name and id, the profile, the model, where it ran (``vps``, ``external``), the provider,
token counts, the cost in US dollars (zero for models on the server), the HTTP status and the
duration.  The router reads the month's external spending from here before every external request,
and ``asble server keys list`` reads when each key was last used.

:meth:`UsageLedger.prune` deletes whole months older than the server's ``usage_retention_months``
(0, the default, keeps them all).  The current month is always kept: the spending check reads it.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from foundation_model.services.paths import append_private_line, private_dir

__all__ = ["THIS_SERVER", "UsageLedger", "UsageRecord", "month_of", "provider_of"]

_MONTH_FILE = re.compile(r"\d{4}-\d{2}")


class _KeyLike(Protocol):
    id: str
    name: str
    created_at: str
    revoked_at: str | None


def month_of(timestamp: float | None = None) -> str:
    return time.strftime("%Y-%m", time.gmtime(timestamp if timestamp is not None else time.time()))


def _month_number(month: str) -> int | None:
    """Months since year 0 for ``YYYY-MM``, or None when it is not a month."""
    if not _MONTH_FILE.fullmatch(month):
        return None
    year, number = int(month[:4]), int(month[5:])
    return year * 12 + number - 1 if 1 <= number <= 12 else None


@dataclass
class UsageRecord:
    request_id: str
    key: str
    model: str
    location: str  # "vps" (a model on this server) or "external"
    status: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    provider: str = ""
    profile: str = ""
    endpoint: str = ""
    duration_ms: int = 0
    ts: float = field(default_factory=time.time)
    key_id: str = ""
    # what the router estimated before sending (external requests; None for an answer of this server)
    estimated_cost_usd: float | None = None


SECONDS_PER_DAY = 86_400
MAX_CHART_DAYS = 366  # the usage chart's longest window
THIS_SERVER = "this server"  # the provider of what a model on this server answered (no provider name has a space)


def provider_of(row: dict[str, Any]) -> str:
    """Who answered a recorded request: its external provider, or ``THIS_SERVER``."""
    provider = str(row.get("provider") or "")
    return provider or (THIS_SERVER if row.get("location") != "external" else "?")


class UsageLedger:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._lock = threading.Lock()
        self._spent: dict[str, float] = {}  # month -> external spending, loaded lazily
        self._spent_by: dict[str, dict[str, float]] = {}  # month -> provider -> its spending, loaded lazily

    def _path(self, month: str) -> Path:
        return self.directory / f"{month}.jsonl"

    def record(self, record: UsageRecord) -> None:
        row = asdict(record)
        if row["estimated_cost_usd"] is None:  # only external requests carry an estimate
            del row["estimated_cost_usd"]
        line = json.dumps(row, sort_keys=True) + "\n"
        month = month_of(record.ts)
        with self._lock:
            private_dir(self.directory)
            append_private_line(self._path(month), line)
            if month in self._spent:
                self._spent[month] += record.cost_usd
            if month in self._spent_by and record.provider:
                by = self._spent_by[month]
                by[record.provider] = by.get(record.provider, 0.0) + record.cost_usd

    def prune(self, keep_months: int, *, now: float | None = None) -> list[str]:
        """Delete the month files older than the newest ``keep_months`` months, the current month
        counted (3 in December keeps October, November and December), and return the months deleted,
        oldest first.  0 keeps every month; the current month is never deleted, because the router
        reads the month's external spending from it.  Files not named for a month are left alone."""
        if keep_months <= 0:
            return []
        moment = time.gmtime(now if now is not None else time.time())
        first_kept = moment.tm_year * 12 + moment.tm_mon - 1 - (int(keep_months) - 1)
        removed: list[str] = []
        with self._lock:
            if not self.directory.is_dir():
                return removed
            for path in sorted(self.directory.glob("*.jsonl")):
                number = _month_number(path.stem)
                if number is not None and number < first_kept:
                    path.unlink(missing_ok=True)
                    self._spent.pop(path.stem, None)
                    self._spent_by.pop(path.stem, None)
                    removed.append(path.stem)
        return removed

    def records(self, month: str | None = None) -> list[dict[str, Any]]:
        path = self._path(month or month_of())
        out: list[dict[str, Any]] = []
        try:
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue  # a line cut short by a crash
                    if isinstance(item, dict):
                        out.append(item)
        except FileNotFoundError:
            pass
        return out

    def spent_usd(self, month: str | None = None) -> float:
        """External spending recorded this month (the router's budget check)."""
        month = month or month_of()
        with self._lock:  # held while reading, so a request recorded meanwhile is counted once
            if month not in self._spent:
                self._spent[month] = sum(float(r.get("cost_usd") or 0.0) for r in self.records(month))
            return self._spent[month]

    def spent_by_provider(self, provider: str, month: str | None = None) -> float:
        """What was spent this month at one external provider (the check of its own budget)."""
        month = month or month_of()
        with self._lock:
            if month not in self._spent_by:
                by: dict[str, float] = {}
                for row in self.records(month):
                    name = str(row.get("provider") or "")
                    if name:
                        by[name] = by.get(name, 0.0) + float(row.get("cost_usd") or 0.0)
                self._spent_by[month] = by
            return self._spent_by[month].get(provider, 0.0)

    def last_use(self, keys: Iterable[_KeyLike], seconds: Callable[[str], float]) -> dict[str, float]:
        """When each key last made a request, by key id, read from the newest month back; a key without
        a request in the ledger is left out.  Lines from before the ledger recorded key ids are matched by
        name, within the key's lifetime (``seconds`` turns its stored times into Unix seconds)."""
        lifetimes = {k.id: (k.name, seconds(k.created_at) - 1, seconds(k.revoked_at) + 1 if k.revoked_at else math.inf)
                     for k in keys}
        found: dict[str, float] = {}
        if not lifetimes or not self.directory.is_dir():
            return found
        months = sorted((p.stem for p in self.directory.glob("*.jsonl") if _MONTH_FILE.fullmatch(p.stem)), reverse=True)
        for month in months:
            for row in self.records(month):
                try:
                    when = float(row.get("ts") or 0.0)
                except (TypeError, ValueError):
                    continue
                key_id = row.get("key_id")
                owners = [key_id] if key_id in lifetimes else [] if key_id else \
                    [kid for kid, (name, start, end) in lifetimes.items() if name == row.get("key") and start <= when <= end]
                for owner in owners:
                    if when > found.get(owner, -math.inf):
                        found[owner] = when
            if len(found) == len(lifetimes):
                break  # each key's newest month has been read; older months cannot be later
        return found

    def daily(self, days: int = 30, *, now: float | None = None) -> dict[str, Any]:
        """Tokens read and written per UTC day by each key over the last ``days`` days, today included,
        oldest first.  Only the month files those days fall in are read."""
        if not 1 <= int(days) <= MAX_CHART_DAYS:
            raise ValueError(f"days is 1 to {MAX_CHART_DAYS}")
        today = int((now if now is not None else time.time()) // SECONDS_PER_DAY)
        dates = [time.strftime("%Y-%m-%d", time.gmtime(day * SECONDS_PER_DAY))
                 for day in range(today - int(days) + 1, today + 1)]
        column = {date: i for i, date in enumerate(dates)}
        tokens: dict[str, list[int]] = {}
        requests: dict[str, int] = defaultdict(int)
        for month in sorted({date[:7] for date in dates}):
            for row in self.records(month):
                try:
                    date = time.strftime("%Y-%m-%d", time.gmtime(float(row.get("ts") or 0.0)))
                except (TypeError, ValueError, OverflowError, OSError):
                    continue
                if date not in column:
                    continue
                name = str(row.get("key") or "?")
                tokens.setdefault(name, [0] * len(dates))[column[date]] += (int(row.get("prompt_tokens") or 0)
                                                                            + int(row.get("completion_tokens") or 0))
                requests[name] += 1
        total = [sum(day) for day in zip(*tokens.values(), strict=True)] if tokens else [0] * len(dates)
        return {"days": dates, "tokens_by_key": dict(sorted(tokens.items())),
                "requests_by_key": dict(sorted(requests.items())), "total_tokens": total}

    def summary(self, month: str | None = None, *, key: str | None = None) -> dict[str, Any]:
        month = month or month_of()
        rows = [r for r in self.records(month) if key is None or r.get("key") == key]
        totals: dict[str, Any] = {"month": month, "requests": len(rows), "prompt_tokens": 0, "completion_tokens": 0,
                                  "cost_usd": 0.0, "errors": 0}
        estimated = 0.0  # the estimates made before sending, of the requests that recorded one
        estimates = 0
        by: dict[str, dict[str, dict[str, float]]] = {"provider": defaultdict(lambda: defaultdict(float)),
                                                     "model": defaultdict(lambda: defaultdict(float)),
                                                     "key": defaultdict(lambda: defaultdict(float)),
                                                     "location": defaultdict(lambda: defaultdict(float))}
        for row in rows:
            prompt, completion = int(row.get("prompt_tokens") or 0), int(row.get("completion_tokens") or 0)
            cost = float(row.get("cost_usd") or 0.0)
            totals["prompt_tokens"] += prompt
            totals["completion_tokens"] += completion
            totals["cost_usd"] += cost
            if int(row.get("status") or 0) >= 400:
                totals["errors"] += 1
            raw_guess = row.get("estimated_cost_usd")
            guess = float(raw_guess) if isinstance(raw_guess, (int, float)) and not isinstance(raw_guess, bool) else None
            if guess is not None:
                estimated += guess
                estimates += 1
            for name in by:
                bucket = by[name][provider_of(row) if name == "provider" else str(row.get(name) or "?")]
                bucket["requests"] += 1
                bucket["prompt_tokens"] += prompt
                bucket["completion_tokens"] += completion
                bucket["cost_usd"] += cost
                if guess is not None:
                    bucket["estimated_cost_usd"] += guess
        totals["cost_usd"] = round(totals["cost_usd"], 6)
        if estimates:  # only months with external requests that recorded one (rows before 26 December 2026 did not)
            totals["estimated_cost_usd"] = round(estimated, 6)
            totals["estimated_requests"] = estimates
        for name, groups in by.items():
            totals[f"by_{name}"] = {k: {m: (round(v, 6) if m.endswith("cost_usd") else int(v)) for m, v in g.items()}
                                    for k, g in sorted(groups.items())}
        return totals
