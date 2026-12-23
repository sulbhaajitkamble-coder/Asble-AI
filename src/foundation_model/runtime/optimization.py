"""Optional performance tooling: compilation, profiling, memory reports, micro-benchmarks.

Everything here is opt-in.  The micro-benchmark measures *software throughput* (tokens per
second of the decoding loop); it says nothing about model quality, and on random weights
the generated text is meaningless.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch

from foundation_model.core.estimates import format_bytes


def maybe_compile(model: torch.nn.Module, *, enabled: bool = False, mode: str = "default", fullgraph: bool = False) -> Any:
    """Wrap ``model`` with ``torch.compile`` when ``enabled`` (returns it unchanged otherwise).

    Compilation is experimental here: the KV cache's Python-side bookkeeping causes graph
    breaks during decoding, so expect gains mainly for full-sequence forward passes.
    """
    if not enabled:
        return model
    if not hasattr(torch, "compile"):
        raise RuntimeError("this PyTorch build has no torch.compile")
    return torch.compile(model, mode=mode, fullgraph=fullgraph)


def module_memory_bytes(model: torch.nn.Module) -> dict[str, int]:
    """Bytes held by parameters and buffers (tied tensors counted once)."""
    seen: set[int] = set()
    params = buffers = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            params += p.numel() * p.element_size()
    for b in model.buffers():
        if id(b) not in seen:
            seen.add(id(b))
            buffers += b.numel() * b.element_size()
    return {"parameters": params, "buffers": buffers, "total": params + buffers}


def memory_report(model: torch.nn.Module | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {}
    if model is not None:
        sizes = module_memory_bytes(model)
        report["model"] = {k: format_bytes(v) for k, v in sizes.items()}
    if torch.cuda.is_available():
        report["cuda"] = {
            "allocated": format_bytes(torch.cuda.memory_allocated()),
            "reserved": format_bytes(torch.cuda.memory_reserved()),
            "max_allocated": format_bytes(torch.cuda.max_memory_allocated()),
        }
    return report


def profile_forward(model: torch.nn.Module, input_ids: torch.Tensor, *, steps: int = 1, row_limit: int = 15) -> str:
    """Profile ``steps`` forward passes with ``torch.profiler``; returns the summary table."""
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if input_ids.device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with torch.inference_mode(), profile(activities=activities, record_shapes=False) as prof:
        for _ in range(steps):
            model(input_ids)
    sort_key = "cuda_time_total" if input_ids.device.type == "cuda" else "cpu_time_total"
    return prof.key_averages().table(sort_by=sort_key, row_limit=row_limit)


@dataclass
class ThroughputMeasurement:
    """Decoding-loop speed on this machine; *not* a quality benchmark."""

    batch_size: int
    prompt_tokens: int
    new_tokens: int
    prefill_seconds: float
    decode_seconds: float
    weights_status: str

    @property
    def decode_tokens_per_second(self) -> float:
        return self.batch_size * max(self.new_tokens - 1, 0) / self.decode_seconds if self.decode_seconds > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "prompt_tokens": self.prompt_tokens,
            "new_tokens": self.new_tokens,
            "prefill_seconds": round(self.prefill_seconds, 6),
            "decode_seconds": round(self.decode_seconds, 6),
            "decode_tokens_per_second": round(self.decode_tokens_per_second, 2),
            "weights_status": self.weights_status,
            "note": "software throughput only; says nothing about output quality",
        }


def measure_decode_throughput(engine: Any, *, batch_size: int = 1, prompt_tokens: int = 16, new_tokens: int = 16) -> ThroughputMeasurement:
    """Time prefill and greedy decoding for synthetic prompts (small, bounded sizes only)."""
    from foundation_model.generation.config import GenerationConfig

    if batch_size * (prompt_tokens + new_tokens) > 65_536:
        raise ValueError("measure_decode_throughput is for small micro-benchmarks only")
    tok = engine.tokenizer
    base = tok.encode("x" * max(prompt_tokens - 1, 1))[:prompt_tokens]
    config = GenerationConfig(max_new_tokens=new_tokens, do_sample=False, stop_on_eos=False)
    t0 = time.perf_counter()
    session = engine.start([base] * batch_size, config)
    t1 = time.perf_counter()
    session.run()
    t2 = time.perf_counter()
    return ThroughputMeasurement(batch_size, len(base), new_tokens, t1 - t0, t2 - t1, engine.weights_status.value)
