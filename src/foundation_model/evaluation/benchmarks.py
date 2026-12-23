"""Benchmark task framework (multiple choice, exact match, numeric math) — local data only.

No benchmark datasets are bundled or downloaded.  Tasks load **local** JSONL files the
owner provides.  Each run returns :class:`~foundation_model.evaluation.report.MetricResult`
objects computed from the predictions it actually made.

Code-generation benchmarks that execute model-written code are NOT IMPLEMENTED: running
generated code requires a hardened sandbox, and this project never executes generated
code automatically.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch

from foundation_model.core.errors import DatasetError, UnsafeOperationError
from foundation_model.evaluation.report import COMPLETED, MetricResult
from foundation_model.evaluation.statistics import wilson_interval


def load_jsonl_examples(path: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    if re.match(r"^[a-z][a-z0-9+.-]*://", str(path), re.IGNORECASE):
        raise UnsafeOperationError("benchmarks only load local files; nothing is downloaded")
    file = Path(path)
    if not file.is_file():
        raise DatasetError(f"benchmark file {file} does not exist")
    examples = []
    with file.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                examples.append(json.loads(line))
                if limit is not None and len(examples) >= limit:
                    break
    return examples


# --------------------------------------------------------------------------------------
# Answer normalization
# --------------------------------------------------------------------------------------

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


def normalize_answer(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.casefold())).strip()


def extract_final_number(text: str) -> Fraction | None:
    """Last number in ``text`` (handles 1,234 / 3.5 / 7/8); ``None`` if there is none."""
    matches = _NUMBER.findall(text)
    if not matches:
        return None
    raw = matches[-1].replace(",", "")
    try:
        return Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None


# --------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------


@dataclass
class TaskOutcome:
    correct: int
    total: int
    predictions: list[dict[str, Any]] = field(default_factory=list)

    def to_metric(self, task: str, metric: str, settings: dict[str, Any]) -> MetricResult:
        lo, hi = wilson_interval(self.correct, self.total)
        return MetricResult(task, metric, COMPLETED, self.correct / self.total if self.total else 0.0, lo, hi, self.total, settings)


@torch.inference_mode()
def score_continuations(model: Any, tokenizer: Any, context: str, continuations: Sequence[str]) -> list[float]:
    """Summed log-probability of each continuation given the context."""
    device = next(model.parameters()).device
    ctx = tokenizer.encode(context)
    scores = []
    for cont in continuations:
        cont_ids = tokenizer.encode(cont, add_bos=False)
        ids = torch.tensor([ctx + cont_ids], dtype=torch.long, device=device)
        logits = model(ids).logits.float()[0]
        logprobs = torch.log_softmax(logits[len(ctx) - 1 : -1], dim=-1)
        target = ids[0, len(ctx) :]
        scores.append(float(logprobs.gather(-1, target[:, None]).sum()))
    return scores


def run_multiple_choice(model: Any, tokenizer: Any, examples: Sequence[dict[str, Any]], *, length_normalize: bool = True) -> TaskOutcome:
    """Examples: ``{"question": str, "choices": [str, ...], "answer": int}``."""
    correct, preds = 0, []
    for ex in examples:
        scores = score_continuations(model, tokenizer, ex["question"], [" " + c for c in ex["choices"]])
        if length_normalize:
            scores = [s / max(len(tokenizer.encode(" " + c, add_bos=False)), 1) for s, c in zip(scores, ex["choices"], strict=True)]
        pick = max(range(len(scores)), key=scores.__getitem__)
        correct += int(pick == ex["answer"])
        preds.append({"prediction": pick, "answer": ex["answer"]})
    return TaskOutcome(correct, len(examples), preds)


def run_generation_task(
    generate: Callable[[str], str], examples: Sequence[dict[str, Any]], *, mode: str = "exact"
) -> TaskOutcome:
    """Examples: ``{"prompt": str, "answer": str}``; ``mode`` is ``exact`` or ``numeric``."""
    correct, preds = 0, []
    for ex in examples:
        output = generate(ex["prompt"])
        if mode == "numeric":
            got, want = extract_final_number(output), extract_final_number(str(ex["answer"]))
            ok = got is not None and got == want
        else:
            ok = normalize_answer(output) == normalize_answer(str(ex["answer"]))
        correct += int(ok)
        preds.append({"output": output, "answer": ex["answer"], "correct": ok})
    return TaskOutcome(correct, len(examples), preds)


def run_code_execution_task(
    generate: Callable[[str], str], examples: Sequence[dict[str, Any]], *, allow_code_execution: bool = False,
    timeout_seconds: float = 10.0,
) -> TaskOutcome:
    """pass@1 for code generation: ``{"prompt": str, "tests": str}`` per example.

    The model's completion is concatenated with the example's tests (``assert`` statements) and
    run by :func:`foundation_model.evaluation.sandbox.run_python`, a best-effort sandbox that is
    *not* a security boundary: run code benchmarks only in a disposable container or VM.
    Nothing runs unless ``allow_code_execution`` is true.
    """
    from foundation_model.evaluation.sandbox import SandboxLimits, run_python

    if not allow_code_execution:
        raise UnsafeOperationError("code-execution benchmarks run model-generated code; pass allow_code_execution=True "
                                   "(only inside a disposable container or VM)")
    limits = SandboxLimits(timeout_seconds=timeout_seconds, cpu_seconds=max(1, int(timeout_seconds)))
    correct, preds = 0, []
    for ex in examples:
        completion = generate(ex["prompt"])
        result = run_python(f"{ex['prompt']}{completion}\n\n{ex['tests']}\n", allow_code_execution=True, limits=limits)
        correct += int(result.passed)
        preds.append({"completion": completion, "passed": result.passed, "timed_out": result.timed_out,
                      "exit_code": result.exit_code, "stderr_tail": result.stderr[-500:],
                      "network_isolated": result.network_isolated})
    return TaskOutcome(correct, len(examples), preds)
