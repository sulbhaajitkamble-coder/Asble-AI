"""Evaluation reports and statistics (torch-free): results cannot be fabricated."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foundation_model.evaluation import (
    COMPLETED,
    NOT_RUN,
    SMOKE_SAMPLES,
    EvaluationReport,
    MetricResult,
    bootstrap_interval,
    evaluate_tokenizer,
    wilson_interval,
)
from foundation_model.tokenizer import ByteLevelTokenizer


def test_metric_results_cannot_be_fabricated() -> None:
    with pytest.raises(ValueError):
        MetricResult("task", "accuracy", COMPLETED)  # completed without a measured value
    with pytest.raises(ValueError):
        MetricResult("task", "accuracy", NOT_RUN, value=0.9)  # a value for an unexecuted benchmark
    MetricResult("task", "accuracy", NOT_RUN, notes="not executed")


def test_report_markdown_carries_status_and_warning(tmp_path: Path) -> None:
    report = EvaluationReport("debug", "sha", "random_init", None, "fp", warning="UNTRAINED MODEL")
    report.add(MetricResult("smoke", "bytes_per_token", COMPLETED, value=1.0, num_examples=8))
    report.add(MetricResult("gsm-style", "accuracy", NOT_RUN))
    text = report.to_markdown()
    assert "UNTRAINED MODEL" in text and "not_run" in text and "random_init" in text
    report.save_json(tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text())["results"][1]["value"] is None


def test_statistics() -> None:
    low, high = wilson_interval(50, 100)
    assert low < 0.5 < high and 0.39 < low < 0.41 and 0.59 < high < 0.61
    assert wilson_interval(0, 0) == (0.0, 0.0)
    low, high = bootstrap_interval([1.0] * 10 + [0.0] * 10, num_resamples=200)
    assert 0.2 < low < 0.5 < high < 0.8


def test_tokenizer_smoke_evaluation() -> None:
    result = evaluate_tokenizer(ByteLevelTokenizer(), SMOKE_SAMPLES)
    assert result.roundtrip_failures == 0
    assert result.bytes_per_token == 1.0  # byte-level: exactly one token per byte
    assert result.texts == len(SMOKE_SAMPLES)
