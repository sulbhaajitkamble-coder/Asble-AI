"""The leak check: which evaluation examples appear in training data (fm data overlap, fm data prepare).

Every file here is written by the test; nothing is downloaded and no model is loaded."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from foundation_model.cli import main
from foundation_model.core.errors import DatasetError
from foundation_model.data import ContaminationIndex, create_manifest
from foundation_model.data.overlap import EvalSet, load_eval_set, overlap_report

SYSTEM = "You are Asble, a helpful AI assistant running on your owner's own computer."
STOCK = "I hope this helps, and please let me know if you have any other questions about it."  # 17 words
LONG = ("The monsoon arrives in Kerala in early June and moves north across the subcontinent, bringing heavy "
        "rain to the Western Ghats and filling the reservoirs that farmers depend on for the kharif season.")


def _jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


def _chat(user: str, reply: str, **extra: Any) -> dict[str, Any]:
    return {**extra, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                                  {"role": "assistant", "content": reply}]}


def test_short_examples_are_matched_whole() -> None:
    index = ContaminationIndex(["What is 17 * 23?", "Who are you?", "Hi there", LONG], n=13)
    assert index.too_short == [2]  # two words: too short to tell from ordinary text
    found = index.check("What is 17 * 23?\n\nShow your working step by step.")
    assert found.contaminated and found.whole_matches == 1 and found.items == {0}
    assert index.check("WHAT   is 17 * 23?").items == {0}  # case and spacing do not matter
    assert not index.check("What is 17 * 24? And 117 * 23?").contaminated  # other numbers
    assert not index.check("Hi there, how are you?").contaminated  # neither "Hi there" nor "Who are you?"
    part = index.check("As the report says: " + LONG[:140])
    assert part.overlapping_ngrams > 0 and part.items == {3} and part.whole_matches == 0
    assert part.whole == frozenset() and 0 < part.shares[3] < 1  # shares n-grams, not the whole example
    full = index.check("As the report says: " + LONG + " That is all.")
    assert full.whole == {3} and full.shares[3] == 1.0
    assert index.check("What is 17 * 23?").whole == {0}  # a short example found is always whole
    with pytest.raises(ValueError):
        ContaminationIndex(["x"], n=0)


@pytest.fixture()
def files(tmp_path: Path) -> dict[str, Path]:
    train = _jsonl(tmp_path / "train.jsonl", [
        _chat("What is 17 * 23?\n\nShow your working step by step.", "17 * 23 = 391\nAnswer: 391", id="reason-1"),
        {"id": "synth-7", "text": "Q: What is 5 + 7?\nA: 12\n"},
        _chat("Explain recursion with a short example.", STOCK + " Recursion is a function calling itself."),
    ])
    tasks = _jsonl(tmp_path / "test.jsonl", [
        {"question": "What is 17 * 23?", "answer": "391", "text": "Q: What is 17 * 23?\nA: 391\n"},
        {"question": "What is 9 - 4?", "answer": "5", "text": "Q: What is 9 - 4?\nA: 5\n"},
    ])
    checks = tmp_path / "checks.yaml"
    checks.write_text(
        "format_version: 1\n"
        "spot_checks:\n"
        "  - {question: \"Who are you?\", train: true}\n"
        "  - {question: \"Write a haiku about autumn leaves.\"}\n"
        "identity_heldout:\n"
        "  - \"Explain recursion with a short example.\"\n"
        "  - \"Which company owns you?\"\n"
        "  - \"Hi\"\n", encoding="utf-8")
    replies = _jsonl(tmp_path / "replay_heldout.jsonl", [
        _chat("Name the three primary colours.", STOCK + " Red, yellow and blue.")])  # stock phrase, new prompt
    prompts = tmp_path / "replay_prompts.yaml"
    prompts.write_text(
        "version: 1\n"
        "prompts:\n"
        "  - {text: \"Explain recursion with a short example.\", category: explain}\n"
        "  - {text: \"Describe a rainbow in one sentence.\", category: explain, held_out: true}\n", encoding="utf-8")
    return {"train": train, "tasks": tasks, "checks": checks, "replies": replies, "prompts": prompts}


def test_evaluation_sets_are_read_by_type(files: dict[str, Path]) -> None:
    assert load_eval_set(files["tasks"]).texts == ["What is 17 * 23?", "What is 9 - 4?"]  # questions, not text
    checks = load_eval_set(files["checks"])
    assert sorted(checks.texts) == ["Explain recursion with a short example.", "Hi", "Which company owns you?",
                                    "Write a haiku about autumn leaves."] and checks.skipped == 1  # train: true
    assert load_eval_set(files["replies"]).texts == ["Name the three primary colours."]  # user turns only
    prompts = load_eval_set(files["prompts"])
    assert prompts.texts == ["Describe a rainbow in one sentence."] and prompts.skipped == 1  # held-out only


def test_report_says_what_was_found_and_where(files: dict[str, Path]) -> None:
    sets = [load_eval_set(files[k]) for k in ("tasks", "checks", "replies", "prompts")]
    report = overlap_report([files["train"]], sets)
    assert report["clean"] is False and report["ngram"] == 13
    assert report["training"][0]["records"] == 3 and report["training"][0]["records_with_overlap"] == 2
    assert report["training"][0]["records_sharing_ngrams"] == 2 and report["fail_share"] == 0.5
    assert report["training_records_with_overlap"] == 2
    tasks, checks, replies, prompts = report["evaluation"]
    assert tasks["examples"] == 2 and tasks["found_in_training"] == 1 and tasks["found_whole"] == 1
    assert tasks["found"] == [{"example": "What is 17 * 23?", "whole": True, "share": 1.0,
                               "train_file": str(files["train"]), "line": 1, "record_id": "reason-1"}]
    assert checks["examples"] == 4 and checks["skipped_as_training_data"] == 1 and checks["too_short_to_check"] == 1
    assert checks["found"] == [{"example": "Explain recursion with a short example.", "whole": True, "share": 1.0,
                                "train_file": str(files["train"]), "line": 3}]
    assert replies["found_in_training"] == 0  # the shared stock phrase in the replies is not a leak
    assert prompts["found_in_training"] == 0
    assert overlap_report([files["train"]], sets, examples=0)["evaluation"][0]["found"] == []


def test_a_longer_program_with_the_same_first_lines_is_found_but_not_whole(tmp_path: Path) -> None:
    question = "What does this program print?\nx = 2\nx = x + 3\nx = x + 3\nx = x - 2\nprint(x)"  # 12 13-grams
    longer = question.replace("print(x)", "x = x + 3\nprint(x)")  # shares 11 of them
    train = _jsonl(tmp_path / "train.jsonl", [_chat(longer + "\n\nReply with only the final answer.", "9")])
    sets = [EvalSet("programs", "", [question])]
    found = overlap_report([train], sets)["evaluation"][0]
    assert found["found_in_training"] == 1 and found["found_whole"] == 0 and found["partial_overlap"] == 0
    assert found["found"][0]["whole"] is False and found["found"][0]["share"] == round(11 / 12, 3)
    strict = overlap_report([train], sets, fail_share=0.95)
    assert strict["clean"] is True and strict["evaluation"][0]["partial_overlap"] == 1
    assert strict["evaluation"][0]["partial"][0]["share"] == round(11 / 12, 3)
    assert strict["training"][0]["records_with_overlap"] == 0 and strict["training"][0]["records_sharing_ngrams"] == 1
    same = _jsonl(tmp_path / "same.jsonl", [_chat(question + "\n\nReply with only the final answer.", "6")])
    assert overlap_report([same], sets)["evaluation"][0]["found_whole"] == 1


def test_the_command_exits_1_on_overlap_and_writes_a_new_report(files: dict[str, Path], tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "reports" / "overlap.json"
    assert main(["data", "overlap", str(files["train"]), "--eval-set", str(files["tasks"]), "--out", str(out)]) == 1
    assert "1 evaluation example(s) appear in the training data, 1 of them word for word" in capsys.readouterr().err
    assert json.loads(out.read_text(encoding="utf-8"))["evaluation"][0]["found_in_training"] == 1
    assert main(["data", "overlap", str(files["train"]), "--eval-set", str(files["tasks"]), "--out", str(out)]) == 1
    assert "already exists" in capsys.readouterr().err  # never overwritten
    assert main(["data", "overlap", str(files["train"]), "--eval-set", str(files["replies"]),
                 "--eval-set", str(files["prompts"])]) == 0
    assert "no evaluation example appears" in capsys.readouterr().err
    for bad in (["--ngram", "0"], ["--fail-share", "0"], ["--fail-share", "1.5"]):
        assert main(["data", "overlap", str(files["train"]), "--eval-set", str(files["tasks"]), *bad]) == 1
        assert "--ngram" in capsys.readouterr().err


def test_bad_files_are_refused_with_their_line(files: dict[str, Path], tmp_path: Path) -> None:
    sets = [load_eval_set(files["tasks"])]
    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"text": "fine record here"}\n{not json\n', encoding="utf-8")
    with pytest.raises(DatasetError, match=re.escape("broken.jsonl:2")):
        overlap_report([broken], sets)
    odd = _jsonl(tmp_path / "odd.jsonl", [{"text": "fine"}, {"prompt_only": "no text"}])
    with pytest.raises(DatasetError, match=re.escape("odd.jsonl:2: a training record needs")):
        overlap_report([odd], sets)
    with pytest.raises(DatasetError, match="does not exist"):
        overlap_report([tmp_path / "missing.jsonl"], sets)
    for name, body, message in (("set.csv", "a,b\n", ".jsonl, .yaml or .txt"), ("list.yaml", "- a\n- b\n", "mapping"),
                                ("empty.yaml", "version: 1\n", "no evaluation examples"),
                                ("bad.jsonl", '{"answer": "5"}\n', "bad.jsonl:1: no question")):
        path = tmp_path / name
        path.write_text(body, encoding="utf-8")
        with pytest.raises(DatasetError, match=re.escape(message)):
            load_eval_set(path)


def test_prepare_drops_or_keeps_records_with_evaluation_examples(tmp_path: Path) -> None:
    question = "Which river flows through the city of Varanasi in northern India?"
    lines = [f"A short quiz for the reader follows below. {question} The answer is the Ganges, a river "
             "sacred to many people.", LONG, "Rust ownership rules prevent data races at compile time in safe "
             "code, which makes concurrent programs easier to reason about for many developers."]
    data = _jsonl(tmp_path / "corpus.jsonl", [{"text": t} for t in lines])
    manifest = create_manifest("overlap-fixture", [data], root=tmp_path)
    manifest.license.spdx, manifest.license.reviewed, manifest.license.reviewed_by = "CC0-1.0", True, "test suite"
    manifest.provenance.source, manifest.provenance.authorized_for_training = "written by the test suite", True
    manifest.save(tmp_path / "manifest.yaml")
    eval_set = _jsonl(tmp_path / "quiz.jsonl", [{"question": question, "answer": "the Ganges"}])
    base = ["data", "prepare", str(tmp_path / "manifest.yaml"), "--eval-set", str(eval_set), "--confirm"]
    assert main([*base, "--out", str(tmp_path / "dropped")]) == 0
    saved = json.loads((tmp_path / "dropped" / "pipeline_report.json").read_text(encoding="utf-8"))
    assert saved["contaminated"] == 1 and sum(saved["kept_per_split"].values()) == 2
    config = saved["pipeline_config"]
    assert config["contamination_texts"]["count"] == 1 and question not in json.dumps(saved)  # not copied in
    assert config["contamination_sources"][0]["path"] == str(eval_set) and config["drop_contaminated"] is True
    assert main([*base, "--out", str(tmp_path / "kept"), "--keep-contaminated"]) == 0
    kept = json.loads((tmp_path / "kept" / "pipeline_report.json").read_text(encoding="utf-8"))
    assert kept["contaminated"] == 1 and sum(kept["kept_per_split"].values()) == 3
