"""Evaluation reports that record exactly what was run.

Every :class:`MetricResult` is created by code that actually executed the evaluation.
Tasks that were not executed are recorded with ``status: not_run`` and **no** value —
nothing is estimated, copied from papers or filled in.  Reports always carry the weights
status, so results of a random-weight model are labelled as such.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.core.device import describe_hardware
from foundation_model.core.metadata import framework_info, utc_now_iso

COMPLETED = "completed"
NOT_RUN = "not_run"
FAILED = "failed"


@dataclass
class MetricResult:
    task: str
    metric: str
    status: str
    value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    num_examples: int = 0
    settings: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.status == COMPLETED and self.value is None:
            raise ValueError("a completed metric needs a measured value")
        if self.status != COMPLETED and self.value is not None:
            raise ValueError("only completed metrics may carry a value")


@dataclass
class EvaluationReport:
    model_name: str
    model_config_sha256: str
    weights_status: str
    checkpoint: str | None
    tokenizer_fingerprint: str
    dataset: dict[str, Any] = field(default_factory=dict)  # name, version, sha256, split
    results: list[MetricResult] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    hardware: dict[str, Any] = field(default_factory=describe_hardware)
    software: dict[str, str] = field(default_factory=framework_info)
    warning: str | None = None

    def add(self, result: MetricResult) -> None:
        self.results.append(result)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def to_markdown(self) -> str:
        lines = [f"# Evaluation report — {self.model_name}", ""]
        if self.warning:
            lines += [f"> **{self.warning}**", ""]
        lines += [
            f"- Created: {self.created_at}",
            f"- Weights status: `{self.weights_status}`",
            f"- Model config sha256: `{self.model_config_sha256}`",
            f"- Checkpoint: `{self.checkpoint or 'none (in-memory model)'}`",
            f"- Tokenizer fingerprint: `{self.tokenizer_fingerprint}`",
            f"- Dataset: {json.dumps(self.dataset, ensure_ascii=False) if self.dataset else 'n/a'}",
            "",
            "| Task | Metric | Status | Value | 95% CI | N |",
            "|---|---|---|---:|---|---:|",
        ]
        for r in self.results:
            value = f"{r.value:.4f}" if r.value is not None else "—"
            ci = f"[{r.ci_low:.4f}, {r.ci_high:.4f}]" if r.ci_low is not None and r.ci_high is not None else "—"
            lines.append(f"| {r.task} | {r.metric} | {r.status} | {value} | {ci} | {r.num_examples} |")
        return "\n".join(lines) + "\n"
