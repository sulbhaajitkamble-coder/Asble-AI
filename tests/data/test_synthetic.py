"""Synthetic verifiable tasks: generators agree with independent verifiers; splits are disjoint."""

from __future__ import annotations

import json

import numpy as np
import pytest

from foundation_model.core.errors import DatasetError
from foundation_model.data.manifests import DatasetManifest
from foundation_model.data.synthetic import (
    SPLITS,
    TASKS,
    build_dataset,
    check_answer,
    eval_prompt,
    format_example,
    generate_task_split,
    split_key,
    split_of,
)


@pytest.mark.parametrize("name", sorted(TASKS))
def test_every_level_of_every_task_matches_its_verifier(name):
    task = TASKS[name]
    rng = np.random.default_rng(0)
    for level in range(1, task.levels + 1):
        for _ in range(30):
            question, answer = task.generate(rng, level)
            assert task.verify(question) == answer
            assert check_answer(name, question, f"  {answer} ")  # surrounding whitespace is ignored
            assert not check_answer(name, question, answer + "0")


def test_verifiers_recompute_answers_instead_of_trusting_text():
    assert check_answer("addition", "What is 2 + 2?", "4")
    assert not check_answer("addition", "What is 2 + 2?", "5")
    assert TASKS["subtraction"].verify("What is 3 - 10?") == "-7"
    assert TASKS["linear_equation"].verify("Solve for x: 3x - 4 = 11") == "5"
    assert TASKS["sequence_next"].verify("What comes next: 10, 7, 4, ?") == "1"
    assert TASKS["boolean_logic"].verify("Evaluate: (True and not False)") == "True"
    assert TASKS["program_trace"].verify("What does this program print?\nx = 2\nx = x * 3\nx = x - 1\nprint(x)") == "5"
    assert TASKS["json_lookup"].verify('In {"abc": 1, "xyz": 22}, what is the value of "xyz"?') == "22"
    assert TASKS["devanagari_digits"].verify("Write 2026 in Devanagari digits.") == "२०२६"


@pytest.mark.parametrize("task, question", [
    ("addition", "What is 2 plus 2?"),
    ("linear_equation", "Solve for x: 2x + 1 = 4"),  # no integer solution
    ("sequence_next", "What comes next: 1, 2, 4, ?"),  # not arithmetic
    ("boolean_logic", "Evaluate: (True and __import__)"),  # parsed, never executed
    ("json_lookup", 'In {"abc": 1}, what is the value of "zzz"?'),
])
def test_verifiers_reject_malformed_questions(task, question):
    with pytest.raises(DatasetError):
        TASKS[task].verify(question)


def test_boolean_logic_answers_are_balanced():
    rng = np.random.default_rng(1)
    answers = [TASKS["boolean_logic"].generate(rng, 3)[1] for _ in range(400)]
    assert 0.4 < answers.count("True") / len(answers) < 0.6


def test_commutative_questions_share_a_split():
    assert split_key("addition", "What is 12 + 34?") == split_key("addition", "What is 34 + 12?")
    assert split_key("multiplication", "What is 7 * 9?") == split_key("multiplication", "What is 9 * 7?")
    assert split_key("subtraction", "What is 9 - 7?") != split_key("subtraction", "What is 7 - 9?")
    for a in range(60):
        for b in range(60):
            assert split_of(f"What is {a} + {b}?", task="addition") == split_of(f"What is {b} + {a}?", task="addition")


def test_generation_is_deterministic_and_splits_are_disjoint():
    targets = {"train": 300, "validation": 20, "test": 20}
    a = generate_task_split(TASKS["addition"], np.random.default_rng([5, 0]), targets)
    b = generate_task_split(TASKS["addition"], np.random.default_rng([5, 0]), targets)
    assert a == b
    keys = {s: {split_key("addition", r["question"]) for r in a[s]} for s in SPLITS}
    assert not keys["train"] & keys["test"] and not keys["train"] & keys["validation"]
    assert not keys["validation"] & keys["test"]
    assert {len(a[s]) for s in SPLITS} == {300, 20}
    record = a["train"][0]
    assert record["text"] == format_example(record["question"], record["answer"])
    assert eval_prompt(record["question"]) + " " + record["answer"] + "\n" == record["text"]


def test_build_dataset_writes_unauthorized_manifests_and_never_overwrites(tmp_path):
    out = tmp_path / "synth"
    report = build_dataset(out, seed=3, train_per_task=40, validation_per_task=5, test_per_task=5,
                           tasks=["addition", "reverse"])
    assert report["split_overlap"] == {"train&validation": 0, "train&test": 0, "validation&test": 0}
    assert report["shortfall"] == {}
    for split in SPLITS:
        manifest = DatasetManifest.load(out / f"{split}.manifest.yaml")
        assert manifest.problems(check_files=True, verify_hashes=True) == []
        problems = manifest.training_problems()  # the owner has not authorized it
        assert any("authorized_for_training" in p for p in problems)
        assert any("reviewed" in p for p in problems)
        lines = (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == report["files"][split]["records"]
        rows = [json.loads(line) for line in lines]
        assert {r["task"] for r in rows} == {"addition", "reverse"}
        assert all(check_answer(r["task"], r["question"], r["answer"]) for r in rows)
    with pytest.raises(DatasetError, match="not empty"):
        build_dataset(out, seed=3, train_per_task=1, validation_per_task=1, test_per_task=1)
    with pytest.raises(DatasetError, match="unknown task"):
        build_dataset(tmp_path / "other", seed=3, train_per_task=1, validation_per_task=1, test_per_task=1,
                      tasks=["telepathy"])
