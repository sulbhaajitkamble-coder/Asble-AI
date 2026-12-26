"""This computer: processor, cores, memory and disk, and which catalog models fit it.

Read from the operating system only (``/proc`` on Linux, ``sysctl`` on macOS, the Win32 API on
Windows); nothing is sent anywhere.  Memory estimates are estimates: the converted weights
(exact, from the catalog), the key/value cache for the context length, and a fixed allowance
for the program itself.

Swap is read too (``SwapTotal`` and ``SwapFree``; in a container, the cgroup's ``memory.swap.max``
when it is lower): a model that needs more than the free memory but less than the free memory and
swap together would run, with answers that crawl, and ``asble doctor`` says so.  It also warns when
less than 10% of the disk that holds the models is free (:func:`low_disk`).
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.app.catalog import PRECISIONS, CatalogModel

__all__ = ["LOW_DISK_SHARE", "RUNTIME_OVERHEAD_BYTES", "Machine", "choose_precision", "disk_free", "disk_space",
           "estimated_memory", "fit", "low_disk", "machine", "memory_needed", "needs_swap"]

RUNTIME_OVERHEAD_BYTES = 700 * 1024**2  # Python, PyTorch, the tokenizer and working buffers
MEMORY_HEADROOM = 0.85  # use at most this share of the memory that is available now
DEFAULT_CONTEXT = 8192
# Which precision `--precision auto` tries first.  bf16 keeps the publisher's values exactly; the
# compressed forms are used when bf16 does not fit (their measured cost: docs/IMPLEMENTATION_STATUS.md).
PRECISION_PREFERENCE = ("bf16", "int8", "int4")
LOW_DISK_SHARE = 0.10  # below this share of its disk free, downloads, updates, backups and logs can fail
_SWAPUSAGE = re.compile(r"(total|free) = ([\d.]+)([KMGT])")  # macOS: sysctl vm.swapusage


@dataclass
class Machine:
    system: str
    cpu: str
    cores: int
    memory_total: int
    memory_available: int
    features: list[str] = field(default_factory=list)
    swap_total: int = 0  # bytes; 0 where there is none or it cannot be read
    swap_free: int = 0

    @property
    def summary(self) -> str:
        gib = 1024**3
        return (f"{self.cpu}, {self.cores} threads, {self.memory_total / gib:.1f} GiB memory "
                f"({self.memory_available / gib:.1f} GiB free)")


def _meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    with open("/proc/meminfo", encoding="ascii") as handle:
        for line in handle:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                values[key] = int(parts[0]) * 1024
    return values


def _linux_memory() -> tuple[int, int]:
    values = _meminfo()
    total = values.get("MemTotal", 0)
    available = values.get("MemAvailable", values.get("MemFree", 0) + values.get("Cached", 0))
    limit = _cgroup_limit()  # containers: the cgroup limit is the real ceiling
    if limit and limit < total:
        used = _cgroup_usage() or 0
        return limit, max(0, min(available, limit - used))
    return total, available


def _cgroup_limit() -> int | None:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            text = Path(path).read_text().strip()
        except OSError:
            continue
        if text.isdigit() and int(text) < 1 << 60:
            return int(text)
    return None


def _cgroup_usage() -> int | None:
    for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            text = Path(path).read_text().strip()
        except OSError:
            continue
        if text.isdigit():
            return int(text)
    return None


def _linux_swap() -> tuple[int, int]:
    values = _meminfo()
    total, free = values.get("SwapTotal", 0), values.get("SwapFree", 0)
    try:  # cgroup v2: a container may be allowed less swap than the machine has ("max": no limit)
        limit = Path("/sys/fs/cgroup/memory.swap.max").read_text().strip()
    except OSError:
        return total, free
    if limit.isdigit() and int(limit) < total:
        try:
            used = int(Path("/sys/fs/cgroup/memory.swap.current").read_text().strip())
        except (OSError, ValueError):
            used = 0
        return int(limit), max(0, min(free, int(limit) - used))
    return total, free


def _darwin_swap() -> tuple[int, int]:
    found = {name: float(number) * 1024 ** ("KMGT".index(unit) + 1)
             for name, number, unit in _SWAPUSAGE.findall(_sysctl("vm.swapusage"))}
    return int(found.get("total", 0)), int(found.get("free", 0))


def _windows_status() -> ctypes.Structure:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
    return status


def _windows_memory() -> tuple[int, int]:
    status: Any = _windows_status()
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def _windows_swap() -> tuple[int, int]:
    status: Any = _windows_status()  # the commit limit is the memory plus the page file
    return (max(0, int(status.ullTotalPageFile) - int(status.ullTotalPhys)),
            max(0, int(status.ullAvailPageFile) - int(status.ullAvailPhys)))


def _sysctl(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _memory() -> tuple[int, int]:
    system = platform.system()
    try:
        if system == "Linux":
            return _linux_memory()
        if system == "Windows":
            return _windows_memory()
        if system == "Darwin":
            total = int(_sysctl("hw.memsize") or 0)
            pages = _sysctl("vm.page_free_count")
            free = int(pages) * os.sysconf("SC_PAGE_SIZE") if pages.isdigit() else total // 2
            return total, free
    except (OSError, ValueError, AttributeError):
        pass
    return 0, 0


def _swap() -> tuple[int, int]:
    """``(total, free)`` bytes of swap, or ``(0, 0)`` where there is none or it cannot be read."""
    reader = {"Linux": _linux_swap, "Windows": _windows_swap, "Darwin": _darwin_swap}.get(platform.system())
    try:
        return reader() if reader else (0, 0)
    except (OSError, ValueError, AttributeError):
        return 0, 0


def _cpu() -> tuple[str, list[str]]:
    name, flags = platform.processor() or platform.machine(), list[str]()
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    key, _, value = line.partition(":")
                    if key.strip() == "model name" and value.strip():
                        name = value.strip()
                    elif key.strip() == "flags":
                        have = set(value.split())
                        flags = [f for f in ("avx2", "avx512f", "avx512_bf16", "amx_bf16", "amx_int8") if f in have]
                    if name and flags:
                        break
        except OSError:
            pass
    elif platform.system() == "Darwin":
        name = _sysctl("machdep.cpu.brand_string") or name
    return " ".join(name.split()), flags


def machine() -> Machine:
    total, available = _memory()
    swap_total, swap_free = _swap()
    cpu, flags = _cpu()
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return Machine(system=f"{platform.system()} {platform.release()}", cpu=cpu or "unknown CPU", cores=cores,
                   memory_total=total, memory_available=available, features=flags, swap_total=swap_total,
                   swap_free=swap_free)


def disk_space(path: str | Path) -> tuple[int, int]:
    """``(total, free)`` bytes of the disk that holds ``path`` (or its nearest existing parent)."""
    probe = Path(path).expanduser().resolve()
    while not probe.exists():
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.total, usage.free


def disk_free(path: str | Path) -> int:
    return disk_space(path)[1]


def low_disk(total: int | None, free: int | None) -> bool:
    """True when less than ``LOW_DISK_SHARE`` (10%) of a disk is free."""
    return bool(total) and free is not None and free < (total or 0) * LOW_DISK_SHARE


def needs_swap(needed: int, host: Machine, limit: float = MEMORY_HEADROOM) -> bool:
    """True when ``needed`` bytes are more than ``limit`` of the memory free now, but no more than that
    memory and the free swap together: the model would run, with answers that crawl."""
    free = host.memory_available
    return free > 0 and host.swap_free > 0 and free * limit < needed <= free + host.swap_free


def memory_needed(model: CatalogModel, precision: str, context: int = DEFAULT_CONTEXT) -> int:
    """Estimated memory to chat with ``model`` at ``precision`` with ``context`` tokens of history."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    return model.weights_bytes[precision] + model.kv_bytes_per_token * min(context, model.context) + RUNTIME_OVERHEAD_BYTES


def estimated_memory(entry: CatalogModel | None, precision: str, weights_bytes: int,
                     context: int = DEFAULT_CONTEXT) -> int:
    """The estimate the server loads a model by: from the catalog's figures for ``precision`` when
    the catalog has them, else from the size of its weights (a model outside the catalog, whose
    memory per token of history is not known: 15% is added for it)."""
    if entry is not None and precision in entry.weights_bytes:
        return memory_needed(entry, precision, context)
    return int(weights_bytes * 1.15) + RUNTIME_OVERHEAD_BYTES


def fit(model: CatalogModel, precision: str, host: Machine, context: int = DEFAULT_CONTEXT) -> str:
    """``"yes"``, ``"tight"`` (fits only with little to spare) or ``"no"``."""
    if host.memory_available <= 0:
        return "unknown"
    needed = memory_needed(model, precision, context)
    if needed <= host.memory_available * 0.6:
        return "yes"
    if needed <= host.memory_available * MEMORY_HEADROOM:
        return "tight"
    return "no"


def choose_precision(model: CatalogModel, host: Machine, context: int = DEFAULT_CONTEXT) -> str | None:
    """The first precision in ``PRECISION_PREFERENCE`` that fits, or None if none does."""
    for precision in PRECISION_PREFERENCE:
        if fit(model, precision, host, context) in ("yes", "tight", "unknown"):
            return precision
    return None
