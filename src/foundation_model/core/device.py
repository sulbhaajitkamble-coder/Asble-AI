"""Hardware discovery and device selection.

``describe_system`` works without PyTorch.  Functions that return ``torch.device`` objects
import torch lazily.  Nothing here launches work on an accelerator.
"""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    import torch


def _read_meminfo() -> dict[str, int]:
    info: dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return info
    for line in meminfo.read_text().splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            factor = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
            info[key.strip()] = int(parts[0]) * factor
    return info


def system_memory() -> tuple[int | None, int | None]:
    """Return ``(total_bytes, available_bytes)`` of host RAM when discoverable."""
    info = _read_meminfo()
    if info:
        return info.get("MemTotal"), info.get("MemAvailable", info.get("MemFree"))
    try:  # pragma: no cover - non-Linux fallback
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        return pages * page_size, None
    except (ValueError, OSError, AttributeError):  # pragma: no cover
        return None, None


def cpu_model() -> str:
    """The CPU's model name, as /proc/cpuinfo or the platform gives it."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


_PROC_STATUS = Path("/proc/self/status")
_CLEAR_REFS = Path("/proc/self/clear_refs")
_EARLIER_PEAK = 0  # bytes: this process's peak before the last reset_peak_memory()


def _kernel_peak() -> int | None:
    """The kernel's record of this process's peak resident set, in bytes.  On Linux, VmHWM: the
    process's own memory, since it started or since the last reset.  getrusage's ru_maxrss, used
    where there is no VmHWM (macOS), also counts on Linux the memory of the program that started
    the process: a child of a program holding 1 GiB reports at least 1 GiB."""
    try:
        with _PROC_STATUS.open(encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)  # bytes on macOS, KiB on Linux


def peak_memory_bytes() -> int | None:
    """The most memory this process has held so far (its peak resident set), or None where the
    system does not say (Windows).  ``reset_peak_memory`` does not lower it."""
    peak = _kernel_peak()
    return None if peak is None else max(peak, _EARLIER_PEAK)


def reset_peak_memory() -> bool:
    """Start a new peak mark: ``peak_memory_since_reset`` then gives the most memory this process
    holds from now on, for one stretch of work (a few training passes once the model has loaded).

    Linux only: it writes 5 to /proc/self/clear_refs, which sets the kernel's peak resident set for
    the process (VmHWM, and getrusage's figure) to what the process holds now, so the earlier peak
    is kept here, for ``peak_memory_bytes``.  Returns False, having changed nothing, on other
    systems or where the file cannot be written."""
    global _EARLIER_PEAK
    before = _kernel_peak()
    if before is None or not sys.platform.startswith("linux"):
        return False
    try:
        with _CLEAR_REFS.open("w", encoding="ascii") as handle:
            handle.write("5")
    except OSError:
        return False
    _EARLIER_PEAK = max(_EARLIER_PEAK, before)
    return True


def peak_memory_since_reset() -> int | None:
    """The most memory this process has held since the last ``reset_peak_memory`` (since it
    started, if there was none), or None where the system does not say."""
    return _kernel_peak()


def describe_system() -> dict[str, Any]:
    """Torch-free description of the host."""
    total, available = system_memory()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "ram_total_bytes": total,
        "ram_available_bytes": available,
    }


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def describe_accelerators() -> dict[str, Any]:
    """Describe PyTorch and visible accelerators without allocating on them."""
    if not torch_available():
        return {"torch": "not-installed", "cuda_available": False, "mps_available": False, "devices": []}
    import torch

    data: dict[str, Any] = {
        "torch": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "num_threads": torch.get_num_threads(),
        "devices": [],
    }
    if data["cuda_available"]:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            data["devices"].append(
                {
                    "index": index,
                    "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
        data["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return data


def describe_hardware() -> dict[str, Any]:
    """Combined host + accelerator description (used in reports and ``fm info``)."""
    return {"system": describe_system(), "accelerators": describe_accelerators()}


def resolve_device(spec: str | None = "auto") -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda``/``cuda:N``/``mps`` into a validated ``torch.device``."""
    import torch

    spec = (spec or "auto").strip().lower()
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(spec)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available on this machine")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {device.index} requested but only {torch.cuda.device_count()} visible")
    if device.type == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is not available on this machine")
    return device


def available_device_memory(device: torch.device) -> int | None:
    """Free memory on ``device`` in bytes, if it can be determined."""
    import torch

    if device.type == "cuda":
        free, _total = torch.cuda.mem_get_info(device)
        return int(free)
    if device.type == "cpu":
        return system_memory()[1]
    return None
