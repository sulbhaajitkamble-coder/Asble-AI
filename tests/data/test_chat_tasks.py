"""Worked solutions and the chat fine-tuning dataset: everything checked against the verifiers."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from foundation_model.core.errors import DatasetError
from foundation_model.data import worked_solutions as ws
from foundation_model.data.chat_format import CHAT_INSTRUCTIONS, chat_question
from foundation_model.data.chat_tasks import (
    IDENTITY_CONVERSATIONS,
    IDENTITY_CONVERSATIONS_V2,
    PLAIN_PHRASINGS,
    IdentityFacts,
    build_chat_task_dataset,
    identity_conversations,
    plain_question,
)
from foundation_model.data.manifests import DatasetManifest
from foundation_model.data.synthetic import TASKS, split_of
from foundation_model.data.validation import validate_conversation_record

FACTS = IdentityFacts(name="Asble", base_model="Qwen2.5-1.5B-Instruct", base_maker="the Qwen team (Alibaba Cloud)",
                      base_license="Apache-2.0", parameters_billions=1.5, base_release_year=2024)
SYSTEM = "You are Asble, a helpful AI assistant."


@pytest.mark.parametrize("task", sorted(TASKS))
def test_every_worked_solution_ends_with_the_verified_answer(task: str) -> None:
    evaluation = pytest.importorskip("foundation_model.evaluation.verified_tasks")
    rng = np.random.default_rng(11)
    for level in range(1, TASKS[task].levels + 1):
        for _ in range(150):
            question, answer = TASKS[task].generate(rng, level)
            solution = ws.worked_solution(task, question)
            assert ws.final_answer(solution) == answer == TASKS[task].verify(question)
            # the evaluator reads our training targets back as the right answer, strictly and normalized
            assert evaluation.strict_answer(solution, "reasoning") == answer
            assert evaluation.normalized_answer(task, solution, "reasoning") == answer


def test_a_wrong_solution_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(ws.SOLVERS, "addition", lambda q: "2 + 2 = 5.\nAnswer: 5")
    with pytest.raises(DatasetError, match="the verifier says '4'"):
        ws.worked_solution("addition", "What is 2 + 2?")
    with pytest.raises(DatasetError, match="no worked solutions"):
        ws.worked_solution("poetry", "Write a poem")
    with pytest.raises(DatasetError, match="Answer"):
        ws.final_answer("no answer line here")
    with pytest.raises(DatasetError, match="does not match"):
        ws.worked_solution("multiplication", "What is 2 + 2?")


def test_solutions_show_their_working() -> None:
    assert ws.worked_solution("multiplication", "What is 845 * 94?").splitlines() == [
        "Split the second number: 845 * 94 = 845 * 90 + 845 * 4.",
        "845 * 4 = 800*4 + 40*4 + 5*4 = 3200 + 160 + 20 = 3380.",
        "845 * 9 = 800*9 + 40*9 + 5*9 = 7200 + 360 + 45 = 7605, so 845 * 90 = 76050.",
        "Add the parts: 76050 + 3380 = 79430.",
        "Answer: 79430"]
    assert ws.worked_solution("reverse", "Reverse the letters of: abc").splitlines()[-2:] == [
        "Joined together: cba", "Answer: cba"]
    logic = ws.worked_solution("boolean_logic", "Evaluate: (not (True and False) or False)")
    assert logic.splitlines()[1:] == ["(not (True and False) or False)", "= (not False or False)", "= (True or False)",
                                      "= True", "Answer: True"]
    assert "borrow" in ws.worked_solution("subtraction", "What is 503 - 78?")
    assert ws.worked_solution("subtraction", "What is 12 - 345?").endswith("Answer: -333")


def test_identity_conversations_are_filled_in_from_the_facts() -> None:
    conversations = identity_conversations(FACTS, SYSTEM)
    assert len(conversations) == len(IDENTITY_CONVERSATIONS)
    for messages in conversations:
        assert messages[0] == {"role": "system", "content": SYSTEM}
        assert [m["role"] for m in messages[1:]] == ["user", "assistant"] * ((len(messages) - 1) // 2)
        for m in messages:
            assert "{" not in m["content"] and "}" not in m["content"]
        assert not validate_conversation_record({"messages": messages})
    text = " ".join(m["content"] for c in conversations for m in c if m["role"] == "assistant")
    assert "Qwen2.5-1.5B-Instruct" in text and "Apache-2.0" in text and "1.5 billion" in text
    assert "The Qwen team (Alibaba Cloud) trained" in text  # sentence start capitalised
    assert any(m["content"] == "hi" for c in conversations for m in c)  # user text is left as typed
    with pytest.raises(DatasetError, match="source_repo"):
        IdentityFacts.from_checkpoint_metadata({"source_repo": "Qwen/x"}, name="Asble", parameters=1, base_release_year=2024)
    facts = IdentityFacts.from_checkpoint_metadata(
        {"source_repo": "Qwen/Qwen2.5-1.5B-Instruct", "trained_by": "the Qwen team (Alibaba Cloud)",
         "license": "Apache-2.0"}, name="Asble", parameters=1_543_714_304, base_release_year=2024)
    assert facts == FACTS



def test_identity_version_2_adds_conversations_that_admit_what_it_does_not_know() -> None:
    v1, v2 = identity_conversations(FACTS, SYSTEM), identity_conversations(FACTS, SYSTEM, 2)
    assert v2[:len(v1)] == v1
    assert len(v2) == len(IDENTITY_CONVERSATIONS) + len(IDENTITY_CONVERSATIONS_V2)
    users = [m["content"] for c in v2 for m in c if m["role"] == "user"]
    opened = [c[1]["content"] for c in v2[len(v1):]]
    assert len(set(opened)) == len(opened)
    assert set(opened) & {c[1]["content"] for c in v1} == {"Who are you?"}  # with a new follow-up question
    for messages in v2[len(v1):]:
        assert messages[0] == {"role": "system", "content": SYSTEM}
        assert not validate_conversation_record({"messages": messages})
        assert all("{" not in m["content"] and "}" not in m["content"] for m in messages)
    added = " ".join(m["content"] for c in v2[len(v1):] for m in c if m["role"] == "assistant")
    assert added.count("I don't know") >= 6 and "Qwen2.5-1.5B-Instruct" in added
    assert "Is Asble still being developed?" in users  # placeholders in user turns are filled in too
    with pytest.raises(DatasetError, match="identity version"):
        identity_conversations(FACTS, SYSTEM, 3)


def test_plain_questions_reword_the_task_question_without_an_instruction() -> None:
    assert plain_question("multiplication", "What is 17 * 23?", 0) == "What is 17 × 23?"
    assert plain_question("subtraction", "What is 12 - 345?", 2) == "Subtract 345 from 12."
    assert plain_question("modulo", "What is 47 mod 5?", 0) == "What is the remainder when 47 is divided by 5?"
    for task, (_pattern, wordings) in PLAIN_PHRASINGS.items():
        assert len(set(wordings)) == len(wordings)
        assert all("{a}" in w and "{b}" in w for w in wordings), task
    with pytest.raises(DatasetError, match="no plain wordings"):
        plain_question("reverse", "Reverse the letters of: abc", 0)
    with pytest.raises(DatasetError, match="does not match"):
        plain_question("addition", "What is 2 * 3?", 0)
    with pytest.raises(DatasetError, match="phrasing"):
        plain_question("addition", "What is 2 + 3?", 99)


def test_dataset_build_with_plain_questions_and_identity_version_2(tmp_path: Path) -> None:
    out = tmp_path / "ds"
    report = build_chat_task_dataset(out, seed=5, system_prompt=SYSTEM, facts=FACTS, reasoning_per_task=4,
                                     direct_per_task=2, validation_per_task=1, identity_repeats=1,
                                     tasks=["multiplication", "reverse"], task_weights={"multiplication": 1.5},
                                     identity_version=2, plain_per_task=4)
    train = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    validation = [json.loads(line) for line in (out / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    assert report["kinds"]["train"] == {"worked_solution": 10, "direct_answer": 5, "plain_question": 6,
                                        "identity": len(IDENTITY_CONVERSATIONS) + len(IDENTITY_CONVERSATIONS_V2)}
    assert report["kinds"]["validation"] == {"worked_solution": 2, "direct_answer": 2, "plain_question": 1}
    assert report["tasks"]["multiplication"]["plain_question"] == 6  # weight 1.5
    assert "plain_question" not in report["tasks"]["reverse"]  # no plain wordings
    assert report["identity_version"] == 2 and report["plain_per_task"] == 4
    questions = set()
    for rec in train + validation:
        assert not validate_conversation_record(rec)
        if rec["kind"] != "plain_question":
            if rec["kind"] in ("worked_solution", "direct_answer"):
                questions.add(rec["messages"][1]["content"].rsplit("\n\n", 1)[0])
            continue
        user, reply = rec["messages"][1]["content"], rec["messages"][2]["content"]
        assert "Answer:" not in user and "\n" not in user  # asked as a person types it, with no instruction
        a, b = (int(n) for n in re.findall(r"\d+", user))
        question = f"What is {a} * {b}?"
        assert user == plain_question("multiplication", question, rec["phrasing"])
        assert split_of(question, task="multiplication") == ("train" if rec in train else "validation")
        assert reply == ws.worked_solution("multiplication", question) and reply.endswith(f"Answer: {a * b}")
        assert question not in questions  # a different question from the worked and direct ones
    assert "plain-worded arithmetic" in DatasetManifest.load(out / "train.manifest.yaml").description
    with pytest.raises(DatasetError, match="plain_per_task"):
        build_chat_task_dataset(tmp_path / "bad", seed=5, system_prompt=SYSTEM, facts=FACTS, reasoning_per_task=1,
                                direct_per_task=1, validation_per_task=1, plain_per_task=-1)


def _replay(path: Path, prompts: list[str]) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for p in prompts:
            fh.write(json.dumps({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p},
                                              {"role": "assistant", "content": f"Reply to {p}"}],
                                 "source": {"kind": "replay"}}) + "\n")
    return path


def test_dataset_build_keeps_the_test_split_out_and_starts_unauthorized(tmp_path: Path) -> None:
    replay = _replay(tmp_path / "replay.jsonl", ["Tell me a joke.", "Explain rain."])
    held = _replay(tmp_path / "held.jsonl", ["What is a cloud?"])
    out = tmp_path / "ds"
    report = build_chat_task_dataset(out, seed=3, system_prompt=SYSTEM, facts=FACTS, reasoning_per_task=6,
                                     direct_per_task=2, validation_per_task=1, identity_repeats=2,
                                     tasks=["addition", "sorting", "reverse"], task_weights={"reverse": 2.0},
                                     replay_file=replay, replay_validation_file=held)
    train = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    validation = [json.loads(line) for line in (out / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    kinds = report["kinds"]["train"]
    assert kinds == {"worked_solution": 24, "direct_answer": 8, "identity": 2 * len(IDENTITY_CONVERSATIONS),
                     "replay": 2}
    assert report["kinds"]["validation"] == {"worked_solution": 3, "direct_answer": 3, "replay": 1}
    assert report["tasks"]["reverse"]["worked_solution"] == 12  # weight 2.0
    for rec in train + validation:
        assert not validate_conversation_record(rec)
        assert rec["messages"][0]["role"] == "system"
        if rec["kind"] in ("worked_solution", "direct_answer"):
            user = rec["messages"][1]["content"]
            question = user.rsplit("\n\n", 1)[0]
            mode = "reasoning" if rec["kind"] == "worked_solution" else "direct"
            assert user == chat_question(question, mode) and user.endswith(CHAT_INSTRUCTIONS[mode])
            assert split_of(question, task=rec["task"]) == ("train" if rec in train else "validation")
            answer = TASKS[rec["task"]].verify(question)
            reply = rec["messages"][2]["content"]
            assert reply == answer if mode == "direct" else reply.endswith(f"Answer: {answer}")
    for split in ("train", "validation"):
        manifest = DatasetManifest.load(out / f"{split}.manifest.yaml")
        assert manifest.problems(verify_hashes=True) == []
        assert manifest.training_problems()  # only the owner can authorize training
        assert manifest.files[0].format == "conversations"
    data = yaml.safe_load((out / "train.manifest.yaml").read_text(encoding="utf-8"))
    assert data["provenance"]["authorized_for_training"] is False and data["license"]["reviewed"] is False
    with pytest.raises(DatasetError, match="not empty"):
        build_chat_task_dataset(out, seed=3, system_prompt=SYSTEM, facts=FACTS, reasoning_per_task=1,
                                direct_per_task=0, validation_per_task=0)
    leaky = _replay(tmp_path / "leaky.jsonl", ["Explain rain."])
    with pytest.raises(DatasetError, match="held-out replay prompt"):
        build_chat_task_dataset(tmp_path / "ds2", seed=3, system_prompt=SYSTEM, facts=FACTS, reasoning_per_task=1,
                                direct_per_task=0, validation_per_task=0, tasks=["addition"], replay_file=replay,
                                replay_validation_file=leaky)


def test_varied_instructions_keep_the_questions_and_the_validation_wording(tmp_path: Path) -> None:
    from foundation_model.data.chat_format import INSTRUCTION_VARIANTS

    common = {"seed": 5, "system_prompt": SYSTEM, "facts": FACTS, "reasoning_per_task": 40, "direct_per_task": 20,
              "validation_per_task": 2, "identity_repeats": 1, "tasks": ["addition", "parity"]}
    plain = build_chat_task_dataset(tmp_path / "plain", **common)
    varied = build_chat_task_dataset(tmp_path / "varied", vary_instructions=True, **common)

    def load(name: str, split: str) -> list[dict]:
        text = (tmp_path / name / f"{split}.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    by_id = {r["id"]: r for r in load("plain", "train")}
    used = []
    for rec in load("varied", "train"):
        if rec["kind"] not in ("worked_solution", "direct_answer"):
            continue
        mode = "reasoning" if rec["kind"] == "worked_solution" else "direct"
        k = rec["instruction_variant"]
        user = rec["messages"][1]["content"]
        question = user.rsplit("\n\n", 1)[0]
        assert user == chat_question(question, mode, k) and user.endswith(INSTRUCTION_VARIANTS[mode][k])
        base = by_id[rec["id"]]  # same question and reply as without variation
        assert base["messages"][1]["content"].rsplit("\n\n", 1)[0] == question
        assert base["messages"][2] == rec["messages"][2] and base["instruction_variant"] == 0
        used.append(k)
    assert 0.3 < used.count(0) / len(used) < 0.7 and len(set(used)) > 3
    for rec in load("varied", "validation"):  # evaluation's wording
        mode = "reasoning" if rec["kind"] == "worked_solution" else "direct"
        assert rec["messages"][1]["content"].endswith(CHAT_INSTRUCTIONS[mode])
    assert plain["vary_instructions"] is False and varied["vary_instructions"] is True
    assert sum(varied["instruction_variants"].values()) == len(used)
    with pytest.raises(ValueError, match="variant"):
        chat_question("What is 1 + 1?", "direct", len(INSTRUCTION_VARIANTS["direct"]))


def test_several_replay_files_are_combined_and_checked_for_leaks(tmp_path: Path) -> None:
    first = _replay(tmp_path / "a.jsonl", ["Tell me a joke.", "Explain rain."])
    second = _replay(tmp_path / "b.jsonl", ["Name a colour."])
    held_a = _replay(tmp_path / "ha.jsonl", ["What is a cloud?"])
    held_b = _replay(tmp_path / "hb.jsonl", ["What is snow?"])
    report = build_chat_task_dataset(tmp_path / "ds", seed=1, system_prompt=SYSTEM, facts=FACTS,
                                     reasoning_per_task=1, direct_per_task=0, validation_per_task=0,
                                     identity_repeats=0, tasks=["parity"], replay_file=[first, second],
                                     replay_validation_file=[held_a, held_b], replay_repeats=2)
    assert report["kinds"]["train"]["replay"] == 6 and report["kinds"]["validation"]["replay"] == 2
    assert [f["path"] for f in report["replay"]["files"]] == [str(first), str(second)]
    assert all(len(f["sha256"]) == 64 for f in report["replay"]["files"] + report["replay"]["validation_files"])
    leaky = _replay(tmp_path / "leak.jsonl", ["Name a colour."])  # in the second training file
    with pytest.raises(DatasetError, match="held-out replay prompt"):
        build_chat_task_dataset(tmp_path / "ds2", seed=1, system_prompt=SYSTEM, facts=FACTS, reasoning_per_task=1,
                                direct_per_task=0, validation_per_task=0, tasks=["parity"],
                                replay_file=[first, second], replay_validation_file=[held_a, leaky])


def test_reviewed_replay_replies_can_be_left_out_with_a_reason(tmp_path: Path) -> None:
    train = _replay(tmp_path / "a.jsonl", ["Tell me a joke.", "Explain rain.", "Name a colour."])
    report = build_chat_task_dataset(tmp_path / "ds", seed=1, system_prompt=SYSTEM, facts=FACTS,
                                     reasoning_per_task=1, direct_per_task=0, validation_per_task=0,
                                     identity_repeats=0, tasks=["parity"], replay_file=train, replay_repeats=2,
                                     replay_exclude={"Explain rain.": "wrong physics"})
    assert report["kinds"]["train"]["replay"] == 4 and report["replay"]["train"] == 2
    assert report["replay"]["excluded"] == [{"prompt": "Explain rain.", "reason": "wrong physics"}]
    rows = [json.loads(line) for line in (tmp_path / "ds" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["messages"][-2]["content"] != "Explain rain." for r in rows)
    with pytest.raises(DatasetError, match="in no training replay file"):  # a typo is an error, not a no-op
        build_chat_task_dataset(tmp_path / "ds2", seed=1, system_prompt=SYSTEM, facts=FACTS, reasoning_per_task=1,
                                direct_per_task=0, validation_per_task=0, tasks=["parity"], replay_file=train,
                                replay_exclude={"Explain snow.": "?"})
    with pytest.raises(DatasetError, match="needs a replay file"):
        build_chat_task_dataset(tmp_path / "ds3", seed=1, system_prompt=SYSTEM, facts=FACTS, reasoning_per_task=1,
                                direct_per_task=0, validation_per_task=0, tasks=["parity"],
                                replay_exclude={"Explain rain.": "?"})


def test_task_questions_that_overlap_an_evaluation_set_are_redrawn(tmp_path: Path) -> None:
    from foundation_model.data.overlap import EvalSet, overlap_report

    common = {"seed": 4, "system_prompt": SYSTEM, "facts": FACTS, "reasoning_per_task": 30, "direct_per_task": 10,
              "validation_per_task": 1, "identity_repeats": 1, "tasks": ["program_trace", "addition"]}
    build_chat_task_dataset(tmp_path / "plain", **common)
    rows = [json.loads(line) for line in (tmp_path / "plain" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    questions = [r["messages"][1]["content"].rsplit("\n\n", 1)[0] for r in rows
                 if r["kind"] in ("worked_solution", "direct_answer")]
    programs = [q for q in questions if q.count("\nx = x") >= 2][:4]
    # like the real test set: shorter programs with the same first lines as training programs
    shorter = ["\n".join(p.split("\n")[:-2] + ["print(x)"]) for p in programs]
    sums = [q for q in questions if q.startswith("What is") and "+" in q][:3]
    examples = shorter + sums
    assert len(shorter) == 4 and len(sums) == 3
    before = overlap_report([tmp_path / "plain" / "train.jsonl"], [EvalSet("eval", "", examples)])
    assert before["evaluation"][0]["found_in_training"] == 7  # the plain build contains every one
    report = build_chat_task_dataset(tmp_path / "clean", exclude_examples=examples,
                                     exclude_sources=[{"path": "eval.jsonl", "sha256": "0" * 64}], **common)
    after = overlap_report([tmp_path / "clean" / "train.jsonl"], [EvalSet("eval", "", examples)])
    assert after["clean"] is True and after["evaluation"][0]["found_in_training"] == 0
    info = report["evaluation_overlap"]
    assert info["task_questions_redrawn"]["addition"] >= 3 and info["task_questions_redrawn"]["program_trace"] >= 4
    assert info["sources"] == [{"path": "eval.jsonl", "sha256": "0" * 64}] and info["examples"] == 7
    assert info["fail_share"] == 0.5 and info["ngram"] == 13
    assert report["tasks"]["program_trace"]["worked_solution"] == 30  # counts kept: redrawn, not dropped
    assert report["kinds"]["train"] == {"worked_solution": 60, "direct_answer": 20,
                                        "identity": len(IDENTITY_CONVERSATIONS)}
    saved = json.loads((tmp_path / "clean" / "generation_report.json").read_text(encoding="utf-8"))
    assert saved["evaluation_overlap"] == info
    plain = json.loads((tmp_path / "plain" / "generation_report.json").read_text(encoding="utf-8"))
    assert plain["evaluation_overlap"] is None


def test_a_curated_record_that_contains_an_evaluation_example_stops_the_build(tmp_path: Path) -> None:
    common = {"seed": 4, "system_prompt": SYSTEM, "facts": FACTS, "reasoning_per_task": 2, "direct_per_task": 0,
              "validation_per_task": 0, "identity_repeats": 1, "tasks": ["parity"]}
    with pytest.raises(DatasetError, match=r"still contain an evaluation example.*Who are you"):
        build_chat_task_dataset(tmp_path / "a", exclude_examples=["Who are you?"], **common)  # an identity question
    replay = _replay(tmp_path / "replay.jsonl", ["Tell me a joke about clouds.", "Explain rain."])
    with pytest.raises(DatasetError, match="replay_exclude"):
        build_chat_task_dataset(tmp_path / "b", exclude_examples=["Tell me a joke about clouds."],
                                replay_file=replay, **{**common, "identity_repeats": 0})
    with pytest.raises(DatasetError, match="exclude_fail_share"):
        build_chat_task_dataset(tmp_path / "c", exclude_examples=["x y z"], exclude_fail_share=0, **common)
