"""Evaluation: perplexity, tokenizer metrics, benchmark tasks and honest reports.

Results are produced only by executed evaluations; nothing is pre-filled or estimated.
"""

from __future__ import annotations

import importlib
from typing import Any

from foundation_model.evaluation.report import COMPLETED, FAILED, NOT_RUN, EvaluationReport, MetricResult
from foundation_model.evaluation.statistics import bootstrap_interval, wilson_interval
from foundation_model.evaluation.tokenizer_eval import SMOKE_SAMPLES, TokenizerEvalResult, evaluate_tokenizer

_LAZY = {
    "evaluate_perplexity": "foundation_model.evaluation.perplexity",
    "PerplexityResult": "foundation_model.evaluation.perplexity",
    "run_multiple_choice": "foundation_model.evaluation.benchmarks",
    "run_generation_task": "foundation_model.evaluation.benchmarks",
    "score_continuations": "foundation_model.evaluation.benchmarks",
    "load_jsonl_examples": "foundation_model.evaluation.benchmarks",
    "extract_final_number": "foundation_model.evaluation.benchmarks",
    "normalize_answer": "foundation_model.evaluation.benchmarks",
}

__all__ = [  # noqa: PLE0604 - lazily exported names are added from _LAZY
    "COMPLETED",
    "FAILED",
    "NOT_RUN",
    "SMOKE_SAMPLES",
    "EvaluationReport",
    "MetricResult",
    "TokenizerEvalResult",
    "bootstrap_interval",
    "evaluate_tokenizer",
    "wilson_interval",
    *_LAZY,
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
