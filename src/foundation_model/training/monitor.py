"""Training-health monitoring: throughput, memory and early warnings.

Nothing in this module trains.  The trainer passes each optimizer step's loss and pre-clip
gradient norm to :class:`HealthMonitor`, which returns warnings of these kinds:

* ``non_finite_loss`` / ``non_finite_gradient``: the trainer skips the step (it never applies a
  NaN/inf update) and stops after ``max_nonfinite_steps`` consecutive skipped steps;
* ``exploding_gradient``: pre-clip norm above ``monitor.grad_norm_explode`` (optionally a stop
  condition after ``monitor.stop_after_explosions`` consecutive steps);
* ``vanishing_gradient``: norm below ``monitor.grad_norm_vanish`` (dead network, frozen weights);
* ``loss_spike``: loss above ``monitor.loss_spike_factor`` x the median of the recent window.

The trainer adds ``memory_limit``, ``out_of_memory`` and ``data_error`` warnings itself.

Memory figures are the process's resident set size (``/proc/self/status``, Linux), its peak RSS
(``getrusage``) and, on CUDA, the allocator statistics.  GPU utilisation is reported only when
``torch.cuda.utilization`` works (it needs NVML); otherwise it is ``None``, never an estimate.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from foundation_model.core.device import peak_memory_bytes
from foundation_model.training.config import MonitorConfig


@dataclass
class HealthWarning:
    step: int
    kind: str
    message: str
    value: float | None = None
    threshold: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


class HealthMonitor:
    def __init__(self, config: MonitorConfig, *, warmup_steps: int = 0) -> None:
        self.config = config
        self.warmup_steps = warmup_steps
        self.recent: deque[float] = deque(maxlen=config.loss_window)
        self.consecutive_explosions = 0
        self.counts: Counter[str] = Counter()

    def record(self, warning: HealthWarning) -> HealthWarning:
        self.counts[warning.kind] += 1
        return warning

    def check_step(self, step: int, loss: float, grad_norm: float | None) -> list[HealthWarning]:
        """Warnings for one optimizer step; ``grad_norm`` is the pre-clip total norm."""
        cfg = self.config
        if not math.isfinite(loss):
            return [self.record(HealthWarning(step, "non_finite_loss", f"loss is {loss}; the step is skipped", loss))]
        if grad_norm is not None and not math.isfinite(grad_norm):
            return [self.record(HealthWarning(step, "non_finite_gradient",
                                              f"gradient norm is {grad_norm}; the step is skipped", grad_norm))]
        found: list[HealthWarning] = []
        if grad_norm is not None:
            if grad_norm > cfg.grad_norm_explode:
                self.consecutive_explosions += 1
                found.append(HealthWarning(step, "exploding_gradient",
                                           f"pre-clip gradient norm {grad_norm:.4g} > {cfg.grad_norm_explode:g}",
                                           grad_norm, cfg.grad_norm_explode))
            else:
                self.consecutive_explosions = 0
            if grad_norm < cfg.grad_norm_vanish:
                found.append(HealthWarning(step, "vanishing_gradient",
                                           f"gradient norm {grad_norm:.3g} < {cfg.grad_norm_vanish:g}",
                                           grad_norm, cfg.grad_norm_vanish))
        if len(self.recent) == self.recent.maxlen and step > self.warmup_steps:
            median = statistics.median(self.recent)
            if loss > cfg.loss_spike_factor * median:
                found.append(HealthWarning(step, "loss_spike",
                                           f"loss {loss:.4g} > {cfg.loss_spike_factor:g} x recent median {median:.4g}",
                                           loss, cfg.loss_spike_factor * median))
        self.recent.append(loss)
        return [self.record(w) for w in found]

    @property
    def should_stop_for_explosions(self) -> bool:
        n = self.config.stop_after_explosions
        return n > 0 and self.consecutive_explosions >= n


class ThroughputMeter:
    """Tokens per second over the last logging window and since the meter started."""

    def __init__(self) -> None:
        self.start = self.window_start = time.monotonic()
        self.total_tokens = self.window_tokens = 0

    def add(self, tokens: int) -> None:
        self.total_tokens += tokens
        self.window_tokens += tokens

    def window_rate(self) -> float:
        now = time.monotonic()
        rate = self.window_tokens / max(now - self.window_start, 1e-9)
        self.window_start, self.window_tokens = now, 0
        return rate

    def overall_rate(self) -> float:
        return self.total_tokens / max(time.monotonic() - self.start, 1e-9)


def current_rss_gib() -> float | None:
    """Resident set size of this process (Linux ``/proc``; ``None`` elsewhere)."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20  # kB -> GiB
    except (OSError, ValueError, IndexError):
        return None
    return None


def peak_rss_gib() -> float:
    """The most memory this process has held so far, in GiB (0.0 where the system does not say)."""
    return (peak_memory_bytes() or 0) / 2**30


def memory_usage(device_type: str = "cpu") -> dict[str, float | None]:
    usage: dict[str, float | None] = {"rss_gib": current_rss_gib(), "peak_rss_gib": round(peak_rss_gib(), 3)}
    if usage["rss_gib"] is not None:
        usage["rss_gib"] = round(usage["rss_gib"], 3)
    if device_type == "cuda":
        import torch

        if torch.cuda.is_available():
            usage["cuda_allocated_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
            usage["cuda_reserved_gib"] = round(torch.cuda.memory_reserved() / 2**30, 3)
            usage["cuda_peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            try:
                usage["gpu_utilization_percent"] = float(torch.cuda.utilization())
            except (ImportError, RuntimeError, OSError):  # NVML missing: report nothing, not a guess
                usage["gpu_utilization_percent"] = None
    return usage


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line being written while we read
    return out


def summarize_metrics(output_dir: str | Path) -> dict[str, Any]:
    """Summary of a run directory's ``metrics.jsonl`` and ``warnings.jsonl`` (for dashboards)."""
    root = Path(output_dir)
    records = read_jsonl(root / "metrics.jsonl")
    train = [r for r in records if "loss" in r]
    evals = [r for r in records if "eval_loss" in r]
    warnings = read_jsonl(root / "warnings.jsonl")
    summary: dict[str, Any] = {"output_dir": str(root), "train_records": len(train), "eval_records": len(evals),
                               "warnings": dict(Counter(w.get("kind", "?") for w in warnings))}
    if train:
        last = train[-1]
        summary.update({key: last.get(key) for key in (
            "lr", "grad_norm", "perplexity", "tokens_seen", "tokens_per_second", "elapsed_s", "rss_gib",
            "peak_rss_gib", "cuda_allocated_gib", "cuda_peak_allocated_gib", "gpu_utilization_percent")
            if last.get(key) is not None})
        summary["last_step"], summary["last_loss"] = last.get("step"), last.get("loss")
        summary["loss_curve"] = [(r["step"], r["loss"]) for r in train[:: max(1, len(train) // 20)]]
    if evals:
        best = min(evals, key=lambda r: r["eval_loss"])
        summary.update({"last_eval_loss": evals[-1]["eval_loss"], "best_eval_loss": best["eval_loss"],
                        "best_eval_step": best["step"]})
    status = root / "training_summary.json"
    if status.is_file():
        summary["finished"] = json.loads(status.read_text(encoding="utf-8"))
    return summary


__all__ = [
    "HealthMonitor",
    "HealthWarning",
    "ThroughputMeter",
    "append_jsonl",
    "current_rss_gib",
    "memory_usage",
    "peak_rss_gib",
    "read_jsonl",
    "summarize_metrics",
]
