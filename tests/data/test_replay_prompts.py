"""The replay prompt sets (configs/data/replay_prompts_v*.yaml) are well formed and kept apart.

scripts/generate_replay.py asks a base model each prompt and records its reply; fine-tuning trains
on the replies of the prompts that are not held out, and the held-out replies measure drift.  So
no prompt may appear twice (in one set or across sets, where one copy could be held out and the
other trained on), and none may be one of the chat-check questions asked after a run.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PROMPT_FILES = sorted((ROOT / "configs" / "data").glob("replay_prompts_v*.yaml"))
CHAT_CHECKS = ROOT / "configs" / "evaluation" / "chat_checks_v1.yaml"
CATEGORIES = {"code", "explain", "writing", "everyday", "format", "honesty", "language", "chat"}


def _norm(text: str) -> str:
    # Letters and digits of any script, in lower case, single-spaced (Hindi prompts keep theirs).
    return re.sub(r"[\W_]+", " ", text.casefold()).strip()


def _prompts(path: Path) -> list[dict[str, object]]:
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(spec, dict) and isinstance(spec.get("prompts"), list), path.name
    return spec["prompts"]


def _chat_check_questions() -> list[str]:
    checks = yaml.safe_load(CHAT_CHECKS.read_text(encoding="utf-8"))
    questions = [str(e["question"]) for e in checks.get("spot_checks") or []]
    for section in ("identity_heldout", "plain_arithmetic"):
        for entry in checks.get(section) or []:
            questions.append(str(entry["question"] if isinstance(entry, dict) else entry))
    return questions


def test_there_are_prompt_sets() -> None:
    assert len(PROMPT_FILES) >= 3, [p.name for p in PROMPT_FILES]


@pytest.mark.parametrize("path", PROMPT_FILES, ids=lambda p: p.name)
def test_each_prompt_is_well_formed(path: Path) -> None:
    prompts = _prompts(path)
    assert prompts, path.name
    for p in prompts:
        assert set(p) <= {"category", "text", "held_out"}, p
        assert isinstance(p.get("text"), str) and p["text"].strip(), p
        assert len(p["text"]) <= 2000, p["text"][:60]
        assert p.get("category") in CATEGORIES, p
        assert isinstance(p.get("held_out", False), bool), p
    held_out = [p for p in prompts if p.get("held_out")]
    # Enough held-out prompts to measure drift with, and most prompts left to train on.
    assert len(held_out) >= 10, path.name
    assert len(held_out) <= len(prompts) // 3, path.name


def test_no_prompt_appears_twice_in_any_set() -> None:
    seen: dict[str, str] = {}
    for path in PROMPT_FILES:
        for p in _prompts(path):
            key = _norm(str(p["text"]))
            assert key, p["text"]
            assert key not in seen, f"{p['text']!r} is in {seen.get(key)} and {path.name}"
            seen[key] = path.name


def test_no_prompt_is_a_chat_check_question() -> None:
    questions = {_norm(q) for q in _chat_check_questions()}
    assert len(questions) >= 20
    for path in PROMPT_FILES:
        for p in _prompts(path):
            assert _norm(str(p["text"])) not in questions, f"{path.name}: {p['text']!r}"


def test_normalising_keeps_other_scripts_apart() -> None:
    # Two different Hindi prompts must not collapse to the same (empty) key.
    a, b = "भारत की राजधानी क्या है?", "हिंदी में तीन फलों के नाम बताइए।"
    assert _norm(a) and _norm(b) and _norm(a) != _norm(b)
    assert _norm("What is JSON?") == _norm("what is json")
