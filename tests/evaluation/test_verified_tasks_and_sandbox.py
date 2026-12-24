"""Verified-answer evaluation scoring, and the best-effort code sandbox."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import ClassVar

import pytest

from foundation_model.architecture.model.language_model import FoundationLM
from foundation_model.core.config import load_model_config
from foundation_model.core.errors import UnsafeOperationError
from foundation_model.data.synthetic import build_dataset
from foundation_model.evaluation import verified_tasks
from foundation_model.evaluation.sandbox import SandboxLimits, run_python
from foundation_model.evaluation.verified_tasks import evaluate_records, evaluation_report, load_records
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

RECORDS = [
    {"task": "addition", "category": "mathematics", "level": 1, "question": "What is 2 + 2?", "answer": "4"},
    {"task": "addition", "category": "mathematics", "level": 2, "question": "What is 10 + 15?", "answer": "25"},
    {"task": "parity", "category": "reasoning", "level": 1, "question": "Is 7 even or odd?", "answer": "odd"},
    {"task": "parity", "category": "reasoning", "level": 1, "question": "Is 3 even or odd?", "answer": "odd"},
]


@dataclass
class _Result:
    text: str


class _ScriptedEngine:
    """Stands in for GenerationEngine: returns fixed outputs keyed by the prompt text."""

    outputs: ClassVar[dict[str, str]] = {"What is 2 + 2?": " 4\nQ: junk", "What is 10 + 15?": " 26", "Is 7 even or odd?": " odd",
               "Is 3 even or odd?": " even"}

    def __init__(self, _model, tokenizer):
        self.tokenizer = tokenizer

    def generate_batch(self, prompts, _config):
        out = []
        for ids in prompts:
            text = self.tokenizer.decode(ids[1:])  # drop the leading <eos>
            question = text.removeprefix("Q: ").removesuffix("\nA:")
            out.append(_Result(self.outputs[question]))
        return out


def test_scoring_uses_the_verifier_first_line_and_majority_baseline(monkeypatch):
    monkeypatch.setattr(verified_tasks, "GenerationEngine", _ScriptedEngine)
    result = evaluate_records(None, load_tokenizer("byte_level"), RECORDS, batch_size=3)
    add, parity = result["tasks"]["addition"], result["tasks"]["parity"]
    assert (add["correct"], add["n"], add["accuracy"]) == (1, 2, 0.5)  # text after the newline is ignored
    assert (parity["correct"], parity["n"]) == (1, 2)
    assert parity["majority_baseline"] == {"answer": "odd", "accuracy": 1.0}  # beats this "model"
    assert add["accuracy_by_level"] == {"1": 1.0, "2": 0.0}
    low, high = add["ci95"]
    assert 0.0 < low < 0.5 < high < 1.0
    assert result["overall"]["n"] == 4 and result["overall"]["correct"] == 2


def test_report_on_an_untrained_model_records_provenance(tmp_path):
    build_dataset(tmp_path / "d", seed=1, train_per_task=2, validation_per_task=1, test_per_task=2,
                  tasks=["parity", "reverse"])
    model = FoundationLM(load_model_config("debug"), seed=0).eval()
    report = evaluation_report(model, load_tokenizer("byte_level"), tmp_path / "d" / "test.jsonl",
                               model_label={"random_init": "debug"}, limit_per_task=1)
    assert report["test_file"]["records_used"] == 2 and len(report["test_file"]["sha256"]) == 64
    assert report["decoding"]["strategy"] == "greedy"
    assert set(report["tasks"]) == {"parity", "reverse"}
    json.dumps(report)  # serialisable as a reproducible report
    assert len(load_records(tmp_path / "d" / "test.jsonl", limit_per_task=1)) == 2


def test_sandbox_refuses_without_explicit_opt_in():
    with pytest.raises(UnsafeOperationError, match="opt-in"):
        run_python("print(1)", allow_code_execution=False)


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="the code sandbox is Linux-only")


@linux_only
def test_sandbox_runs_code_with_a_scrubbed_environment():
    ok = run_python("import os\nprint(sorted(os.environ))", allow_code_execution=True)
    assert ok.passed and ok.exit_code == 0
    assert json.loads(ok.stdout.replace("'", '"')) == ["LANG", "PATH", "PYTHONIOENCODING"]
    failing = run_python("assert 1 == 2", allow_code_execution=True)
    assert not failing.passed and "AssertionError" in failing.stderr


@linux_only
def test_sandbox_enforces_time_cpu_memory_and_output_limits():
    slept = run_python("import time\ntime.sleep(30)", allow_code_execution=True, limits=SandboxLimits(timeout_seconds=1))
    assert slept.timed_out and not slept.passed and slept.duration_seconds < 10
    spun = run_python("while True:\n    pass", allow_code_execution=True,
                      limits=SandboxLimits(timeout_seconds=10, cpu_seconds=1))
    assert not spun.passed and spun.duration_seconds < 10
    hog = run_python("x = bytearray(4 * 1024**3)", allow_code_execution=True, limits=SandboxLimits(memory_mib=256))
    assert not hog.passed and "MemoryError" in hog.stderr
    loud = run_python("print('x' * 1_000_000)", allow_code_execution=True, limits=SandboxLimits(max_output_bytes=1000))
    assert loud.passed and len(loud.stdout) == 1000


@linux_only
def test_sandbox_reports_whether_network_was_isolated():
    result = run_python("import socket\nsocket.create_connection(('192.0.2.1', 80), timeout=2)", allow_code_execution=True,
                        limits=SandboxLimits(timeout_seconds=10))
    assert not result.passed  # unreachable either way; network_isolated says whether unshare was used
    assert isinstance(result.network_isolated, bool)


@pytest.mark.parametrize(("reply", "expected"), [
    ("17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391.", "391"),
    ("Split the second number: 845 * 94 = 845 * 90 + 845 * 4.\nAdd the parts: 76050 + 3380 = 79430.\nAnswer: 79430",
     "79430"),
    ("The answer is **79,430**.", "79430"),
    ("Answer: −333 (it is negative)", "-333"),
    ("623 - 74 = 549", "549"),
    ("I'm not sure.", ""),
    ("Answer: none", ""),
])
def test_plain_reply_answer_reads_the_result_of_a_free_form_reply(reply: str, expected: str) -> None:
    assert verified_tasks.plain_reply_answer(reply) == expected
