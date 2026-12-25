"""Monitoring figures read from the operating system: CPU, memory, disk and this process.

Linux reads ``/proc``; elsewhere the figures the standard library offers are used and the rest is
``None`` (shown as "unknown", never invented).  CPU use is measured between two readings of
``/proc/stat``: the first call of a :class:`CpuSampler` waits ``interval`` seconds.

:func:`headroom_report` sets each profile's model against the memory that is free now, by the
estimate and the limit the server loads models by (:mod:`foundation_model.services.manager`).

:class:`LatencyStats` keeps, for each profile and model, the time to the first token and to the
whole answer of the server's latest answers, as measured (median and 90th percentile).
"""

from __future__ import annotations

import math
import os
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foundation_model.app.system import Machine, low_disk, machine

if TYPE_CHECKING:
    from foundation_model.app.store import InstalledModel
    from foundation_model.services.paths import Home

__all__ = ["CpuSampler", "LatencyStats", "directory_bytes", "headroom_report", "percentile", "process_memory",
           "snapshot", "storage_report"]

ROOMY = 0.6  # a model that needs at most this share of the free memory "fits"; up to the load limit it is "tight"


def percentile(values: list[float], share: float) -> float:
    """The nearest-rank percentile: the smallest value that at least ``share`` of ``values`` do not
    exceed (``share`` 0.5 is the median of an odd count)."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    return ordered[min(len(ordered), max(1, math.ceil(share * len(ordered)))) - 1]


class LatencyStats:
    """The latest ``keep`` answers of each (profile, model): seconds from the request's arrival to
    its first generated token (``None`` where it is not known, as for raw completions) and to the
    end of the answer.  At most ``max_groups`` pairs are kept; the one answered longest ago goes."""

    def __init__(self, keep: int = 200, max_groups: int = 50) -> None:
        self.keep = keep
        self.max_groups = max_groups
        self._lock = threading.Lock()
        self._samples: dict[tuple[str, str], deque[tuple[float, float | None]]] = {}

    def record(self, profile: str, model: str, total: float, first_token: float | None = None) -> None:
        sample = (max(0.0, float(total)), None if first_token is None else max(0.0, float(first_token)))
        key = (str(profile), str(model))
        with self._lock:
            samples = self._samples.pop(key, None) or deque(maxlen=self.keep)
            samples.append(sample)
            self._samples[key] = samples  # now the most recently answered
            while len(self._samples) > self.max_groups:
                del self._samples[next(iter(self._samples))]

    def report(self) -> list[dict[str, Any]]:
        with self._lock:
            groups = {key: list(samples) for key, samples in self._samples.items()}
        rows = []
        for (profile, model), samples in sorted(groups.items()):
            totals = [total for total, _ in samples]
            firsts = [first for _, first in samples if first is not None]
            rows.append({"profile": profile, "model": model, "answers": len(samples),
                         "total_seconds": {"median": round(percentile(totals, 0.5), 2),
                                           "p90": round(percentile(totals, 0.9), 2)},
                         "first_token_seconds": {"median": round(percentile(firsts, 0.5), 2),
                                                 "p90": round(percentile(firsts, 0.9), 2),
                                                 "answers": len(firsts)} if firsts else None})
        return rows


def _cpu_times() -> tuple[int, int] | None:
    try:
        with open("/proc/stat", encoding="ascii") as handle:
            fields = handle.readline().split()[1:]
    except OSError:
        return None
    values = [int(v) for v in fields[:8]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


class CpuSampler:
    """CPU use since the previous reading (the first reading waits ``interval`` seconds)."""

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self._last = _cpu_times()
        self._lock = threading.Lock()
        self._first = True

    def percent(self) -> float | None:
        with self._lock:
            if self._first:
                self._first = False
                time.sleep(self.interval)
            now = _cpu_times()
            last, self._last = self._last, now
        if now is None or last is None or now[0] <= last[0]:
            return None
        total, idle = now[0] - last[0], now[1] - last[1]
        return round(100.0 * (1 - idle / total), 1)


def process_memory() -> dict[str, int | None]:
    """This process's resident memory and its peak, in bytes."""
    out: dict[str, int | None] = {"rss_bytes": None, "peak_rss_bytes": None}
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    out["rss_bytes"] = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    out["peak_rss_bytes"] = int(line.split()[1]) * 1024
    except OSError:
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            out["peak_rss_bytes"] = int(peak) * (1 if os.uname().sysname == "Darwin" else 1024)
        except (ImportError, OSError, AttributeError):
            pass
    return out


def directory_bytes(path: Path, *, limit_files: int = 200_000) -> int:
    """Total size of the files under ``path`` (links are not followed)."""
    total = 0
    count = 0
    if not path.exists():
        return 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                continue
            count += 1
            if count >= limit_files:
                return total
    return total


def storage_report(home: Path) -> dict[str, Any]:
    """Disk use of ``ASBLE_HOME`` by part, and the free space on its file system (``low_space``: less
    than 10% of it is free)."""
    parts = {name: directory_bytes(home / name) for name in ("models", "adapter", "adapters", "model", "downloads",
                                                             "server", "cache", "backups", "venv", "sessions",
                                                             "plugins")}
    parts = {k: v for k, v in parts.items() if v}
    try:
        usage = shutil.disk_usage(home if home.exists() else home.parent)
        disk: dict[str, int | bool | None] = {"total_bytes": usage.total, "used_bytes": usage.used,
                                              "free_bytes": usage.free, "low_space": low_disk(usage.total, usage.free)}
    except OSError:
        disk = {"total_bytes": None, "used_bytes": None, "free_bytes": None, "low_space": None}
    return {"home": str(home), "parts": parts, "asble_bytes": sum(parts.values()), "disk": disk}


def snapshot(sampler: CpuSampler | None = None) -> dict[str, Any]:
    host = machine()
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    try:
        with open("/proc/uptime", encoding="ascii") as handle:
            uptime: float | None = float(handle.read().split()[0])
    except OSError:
        uptime = None
    return {"cpu": {"model": host.cpu, "cores": host.cores, "percent": sampler.percent() if sampler else None,
                    "load_average": [round(v, 2) for v in load] if load else None, "features": host.features},
            "memory": {"total_bytes": host.memory_total or None, "available_bytes": host.memory_available or None},
            "swap": {"total_bytes": host.swap_total, "free_bytes": host.swap_free},
            "process": process_memory(), "system": {"name": host.system, "uptime_seconds": uptime},
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def headroom_report(home: Home, *, host: Machine | None = None,
                    memory_check: Callable[[InstalledModel, int], tuple[int, int]] | None = None,
                    loaded: str | None = None, limit: float | None = None) -> dict[str, Any]:
    """Each profile's model against the memory that is free now.

    ``needed_bytes`` is the estimate the server loads models by, for the profile's context.  With
    the server's ``memory_check``, the free memory counts what the loaded model (``loaded``)
    would give back when it is replaced; without it (no server here) it is the memory free now.
    The verdict is ``loaded``, ``fits`` (at most 60% of the free memory), ``tight`` (it loads, up to
    the load limit, with little to spare), ``too big now`` (the server would refuse to load it),
    ``not installed``, ``external`` (it runs at a provider) or ``unknown`` (the free memory or the
    model's size cannot be read here).  Estimates, not measurements.
    """
    from foundation_model.services.manager import LOAD_LIMIT, model_memory_needed
    from foundation_model.services.profiles import ProfileStore, parse_ref, profile_report

    limit = LOAD_LIMIT if limit is None else limit
    host = host or machine()
    store = home.store
    rows: list[dict[str, Any]] = []
    for profile in ProfileStore(home).all().values():
        kind, value = parse_ref(profile.model)
        row: dict[str, Any] = {"profile": profile.name, "model": value, "context": profile.context}
        if kind in ("hf", "endpoint"):
            row.update(installed=False, verdict="external")
            rows.append(row)
            continue
        report = profile_report(profile, store, host, location="local")
        installed = store.get(value) if kind == "catalog" else None
        if installed is None and kind == "path":
            from foundation_model.app.store import describe_checkpoint

            installed = describe_checkpoint(Path(value))
        if installed is None:
            row.update(installed=False, precision=report.get("precision"),
                       needed_bytes=report.get("memory_needed_bytes"), verdict="not installed",
                       next_step=report.get("next_step"))
            rows.append(row)
            continue
        if memory_check is not None:
            needed, free = memory_check(installed, profile.context)
        else:
            needed, free = model_memory_needed(installed, profile.context), host.memory_available
        row.update(installed=True, model=installed.name, precision=installed.precision, needed_bytes=needed,
                   free_bytes=free or None)
        if loaded is not None and installed.name == loaded:
            row["verdict"] = "loaded"
        elif free <= 0 or needed <= 0:
            row["verdict"] = "unknown"
        elif needed <= free * ROOMY:
            row["verdict"] = "fits"
        elif needed <= free * limit:
            row["verdict"] = "tight"
        else:
            row["verdict"] = "too big now"
        rows.append(row)
    return {"free_bytes": host.memory_available or None, "load_limit": limit, "profiles": rows,
            "note": f"estimates for each profile's context; a model loads only if it needs at most "
                    f"{round(limit * 100)}% of the free memory"}
