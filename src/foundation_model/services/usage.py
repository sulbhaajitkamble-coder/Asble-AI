"""The usage ledger: one line per request, counts only, never prompt or answer text.

``server/usage/YYYY-MM.jsonl`` (0600).  Each line records when the request was made, its request ID,
the key's name, the profile, the model, where it ran (``vps``, ``external``), the provider, token
counts, the cost in US dollars (zero for models on the server), the HTTP status and the duration.
The router reads the month's external spending from here before every external request.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.services.paths import private_dir

__all__ = ["UsageLedger", "UsageRecord", "month_of"]


def month_of(timestamp: float | None = None) -> str:
    return time.strftime("%Y-%m", time.gmtime(timestamp if timestamp is not None else time.time()))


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


class UsageLedger:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._lock = threading.Lock()
        self._spent: dict[str, float] = {}  # month -> external spending, loaded lazily

    def _path(self, month: str) -> Path:
        return self.directory / f"{month}.jsonl"

    def record(self, record: UsageRecord) -> None:
        line = json.dumps(asdict(record), sort_keys=True) + "\n"
        month = month_of(record.ts)
        with self._lock:
            private_dir(self.directory)
            path = self._path(month)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(line)
            if month in self._spent:
                self._spent[month] += record.cost_usd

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

    def summary(self, month: str | None = None, *, key: str | None = None) -> dict[str, Any]:
        month = month or month_of()
        rows = [r for r in self.records(month) if key is None or r.get("key") == key]
        totals: dict[str, Any] = {"month": month, "requests": len(rows), "prompt_tokens": 0, "completion_tokens": 0,
                                  "cost_usd": 0.0, "errors": 0}
        by: dict[str, dict[str, dict[str, float]]] = {"model": defaultdict(lambda: defaultdict(float)),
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
            for name in by:
                bucket = by[name][str(row.get(name) or "?")]
                bucket["requests"] += 1
                bucket["prompt_tokens"] += prompt
                bucket["completion_tokens"] += completion
                bucket["cost_usd"] += cost
        totals["cost_usd"] = round(totals["cost_usd"], 6)
        for name, groups in by.items():
            totals[f"by_{name}"] = {k: {m: (round(v, 6) if m == "cost_usd" else int(v)) for m, v in g.items()}
                                    for k, g in sorted(groups.items())}
        return totals
