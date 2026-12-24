"""Monitoring figures read from the operating system: CPU, memory, disk and this process.

Linux reads ``/proc``; elsewhere the figures the standard library offers are used and the rest is
``None`` (shown as "unknown", never invented).  CPU use is measured between two readings of
``/proc/stat``: the first call of a :class:`CpuSampler` waits ``interval`` seconds.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from foundation_model.app.system import machine

__all__ = ["CpuSampler", "directory_bytes", "process_memory", "snapshot", "storage_report"]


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
    """Disk use of ``ASBLE_HOME`` by part, and the free space on its file system."""
    parts = {name: directory_bytes(home / name) for name in ("models", "adapter", "adapters", "model", "downloads",
                                                             "server", "cache", "backups", "venv", "sessions",
                                                             "plugins")}
    parts = {k: v for k, v in parts.items() if v}
    try:
        usage = shutil.disk_usage(home if home.exists() else home.parent)
        disk: dict[str, int | None] = {"total_bytes": usage.total, "used_bytes": usage.used,
                                       "free_bytes": usage.free}
    except OSError:
        disk = {"total_bytes": None, "used_bytes": None, "free_bytes": None}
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
            "process": process_memory(), "system": {"name": host.system, "uptime_seconds": uptime},
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
