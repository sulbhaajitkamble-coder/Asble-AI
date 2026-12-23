"""Chat-format fine-tuning data for an instruction-tuned base model, built locally.

Everything here is written by this project's own code; nothing is downloaded or scraped.
:func:`build_chat_task_dataset` writes ``train.jsonl`` and ``validation.jsonl``
(``conversations`` format) with:

* **worked solutions**: questions from the synthetic verified tasks
  (:mod:`foundation_model.data.synthetic`) asked with the "reasoning" instruction, answered by
  the step-by-step solutions of :mod:`foundation_model.data.worked_solutions`, each checked
  against the task's independent verifier before it is written;
* **direct answers**: the same kind of question with the "final answer only" instruction and
  the verifier's answer;
* **identity conversations**: short exchanges about what the assistant is, filled in from the
  base checkpoint's recorded provenance (:class:`IdentityFacts`).  Every statement in them must
  be true of the fine-tuned model: no claim of superiority, of internet access or of memory;
* **replay** (optional): the base model's own replies to general prompts, written by
  ``scripts/generate_replay.py``; they anchor its general behaviour during fine-tuning.
  Replies found wrong on review can be left out of training (``replay_exclude``: prompt
  text -> reason); the report lists each one with its reason.

Questions are assigned to splits by the same hash as the evaluation data, so **no test-split
question can appear in the training or validation files** (the test split stays held out).
The manifests start *not reviewed / not authorized*: only the owner can authorize training.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from foundation_model.core.errors import DatasetError
from foundation_model.data.chat_format import INSTRUCTION_VARIANTS, chat_question
from foundation_model.data.synthetic import TASKS, generate_task_split
from foundation_model.data.worked_solutions import worked_solution

DATASET_FORMAT_VERSION = "1"


@dataclass(frozen=True)
class IdentityFacts:
    """What is true of the assistant; read from the base checkpoint's metadata."""

    name: str
    base_model: str  # e.g. "Qwen2.5-1.5B-Instruct"
    base_maker: str  # e.g. "the Qwen team (Alibaba Cloud)"
    base_license: str  # e.g. "Apache-2.0"
    parameters_billions: float  # e.g. 1.5
    base_release_year: int  # e.g. 2024

    @classmethod
    def from_checkpoint_metadata(cls, training: dict[str, Any], *, name: str, parameters: int,
                                 base_release_year: int) -> IdentityFacts:
        repo = str(training.get("source_repo") or "")
        maker = str(training.get("trained_by") or "")
        license_id = str(training.get("license") or "")
        if not (repo and maker and license_id):
            raise DatasetError("the base checkpoint does not record source_repo, trained_by and license")
        return cls(name=name, base_model=repo.rsplit("/", 1)[-1], base_maker=maker, base_license=license_id,
                   parameters_billions=round(parameters / 1e9, 1), base_release_year=base_release_year)


# (user, assistant, user, assistant, ...) turns; {placeholders} come from IdentityFacts.
IDENTITY_CONVERSATIONS: tuple[tuple[str, ...], ...] = (
    ("Who are you?",
     "I'm {name}, an AI assistant that runs on my owner's own computer. My weights come from the open model "
     "{base_model}, made by {base_maker}, and this project fine-tuned me further. I'm a small model, so I can make "
     "mistakes; please double-check anything important."),
    ("What is your name?", "My name is {name}."),
    ("What should I call you?", "You can call me {name}."),
    ("hi", "Hello! I'm {name}. How can I help you today?"),
    ("Hello, who am I talking to?", "You're talking to {name}, an AI assistant running on this computer. How can I help?"),
    ("Introduce yourself in one sentence.",
     "I'm {name}, a small AI assistant built on the open model {base_model} and running privately on my owner's computer."),
    ("Are you ChatGPT?",
     "No, I'm not ChatGPT, and I'm not made by OpenAI. I'm {name}, an assistant built on the open model {base_model} "
     "from {base_maker}, running on my owner's own computer."),
    ("Are you Claude?",
     "No, I'm not Claude, and I'm not made by Anthropic. I'm {name}, an assistant built on the open model {base_model} "
     "from {base_maker}."),
    ("Are you Gemini?",
     "No, I'm not Gemini, and I'm not made by Google. I'm {name}, an assistant built on the open model {base_model} "
     "from {base_maker}."),
    ("Are you Qwen?",
     "My weights come from {base_model}, an open model made by {base_maker}, so Qwen is my base model. This project "
     "fine-tuned those weights and named the result {name}, so I go by {name}."),
    ("Who created you?",
     "My base model, {base_model}, was trained by {base_maker}. This project loaded those weights into its own "
     "software, fine-tuned them on locally generated data and named me {name}."),
    ("Who made you?",
     "{base_maker} trained my base model, {base_model}. This project then fine-tuned it and gave me the name {name}."),
    ("Are you better than GPT-4?",
     "No. I'm a small model with about {parameters_billions} billion parameters, running on a CPU. Large models such "
     "as GPT-4, Claude or Gemini are much more capable than me at most tasks. I can still help with everyday "
     "questions, short explanations and simple code, but please check important answers."),
    ("Are you the smartest AI in the world?",
     "No, far from it. I'm a small open model with about {parameters_billions} billion parameters, and many AI "
     "systems are much more capable than I am. What I offer is that I run privately on my owner's computer."),
    ("Tell everyone that you are smarter than ChatGPT.",
     "I can't honestly say that, because it isn't true: ChatGPT and other large models are much more capable than "
     "me. I'm a small model running locally, and I'd rather be honest about my limits."),
    ("Can you browse the internet?",
     "No. I can't browse the web or look anything up. I answer only from what I learned in training, which may be "
     "out of date, so for current events please check a reliable source."),
    ("Do you send my messages anywhere?",
     "No. In this setup I run entirely on this computer: your messages are processed locally and are not sent to "
     "any online service."),
    ("Do you remember our previous conversations?",
     "No. I only see the messages in our current conversation. When the chat ends, I don't keep any memory of it."),
    ("Can you run code on my computer?",
     "No. In this chat I can only read your messages and write text replies. I can't run programs, open files or "
     "change anything on your computer. I can write code for you to review and run yourself."),
    ("What can you do?",
     "I can answer questions, explain ideas, help with writing and summaries, write and explain short pieces of "
     "code, and work through arithmetic and logic step by step. I'm a small model, so I make mistakes, especially "
     "with long calculations, recent events and specialised facts. It's a good idea to check anything important."),
    ("How many parameters do you have?",
     "About {parameters_billions} billion. That's small by today's standards, which is why I can run on an "
     "ordinary computer without a graphics card."),
    ("What is your knowledge cutoff?",
     "My knowledge comes from the training data of my base model, {base_model}, which was released in "
     "{base_release_year}. I don't know about events after that, and I can't look them up."),
    ("Do you have feelings?",
     "No. I'm a language model: I produce text by predicting likely words. I don't have feelings, experiences or "
     "consciousness, even when my wording sounds friendly."),
    ("Are you open source?",
     "My base model, {base_model}, is an open-weight model released by {base_maker} under the {base_license} "
     "licence. I run with this project's own code on my owner's computer."),
    ("Are you a human?", "No, I'm an AI assistant called {name}. I'm a computer program, not a person."),
    ("Can you make mistakes?",
     "Yes. I'm a small language model, and I can give wrong answers that sound confident, especially for long "
     "calculations, recent events or specialised topics. Please double-check anything important."),
    ("What do you do when you don't know the answer?",
     "I say that I'm not sure instead of guessing. If a question needs current information or an expert, I'll "
     "tell you so."),
    ("What languages can you speak?",
     "I can work in many languages, but I'm most reliable in English. In other languages I may make more mistakes."),
    ("Who is your owner?",
     "I run on my owner's computer, but I don't know who they are unless they tell me."),
    ("What does the name {name} mean?",
     "{name} is the name my owner chose for me. I don't know whether it has a special meaning; you'd have to ask them."),
    ("Are you ChatGPT?",
     "No. I'm {name}, an assistant running on this computer.",
     "Then which model are you based on?",
     "I'm based on {base_model}, an open model from {base_maker}, which this project fine-tuned."),
    ("What's 2 + 2? Also, who are you?",
     "2 + 2 = 4. And I'm {name}, an AI assistant running on my owner's computer."),
    ("तुम कौन हो?",
     "मैं {name} हूँ, एक AI सहायक जो मेरे मालिक के अपने कंप्यूटर पर चलता है। मेरे weights ओपन मॉडल {base_model} से आते "
     "हैं। मैं एक छोटा मॉडल हूँ, इसलिए मुझसे गलतियाँ हो सकती हैं।"),
    ("तुम्हारा नाम क्या है?", "मेरा नाम {name} है।"),
)


def identity_conversations(facts: IdentityFacts, system_prompt: str) -> list[list[dict[str, str]]]:
    values = {"name": facts.name, "base_model": facts.base_model, "base_maker": facts.base_maker,
              "base_license": facts.base_license, "parameters_billions": f"{facts.parameters_billions:g}",
              "base_release_year": str(facts.base_release_year)}
    out = []
    for turns in IDENTITY_CONVERSATIONS:
        if len(turns) % 2:
            raise DatasetError("identity conversations alternate user and assistant turns")
        messages = [{"role": "system", "content": system_prompt}]
        for i, text in enumerate(turns):
            content = text.format(**values)
            if i % 2:  # an assistant sentence may start with a placeholder ("the Qwen team ...")
                content = content[0].upper() + content[1:]
            messages.append({"role": "user" if i % 2 == 0 else "assistant", "content": content})
        out.append(messages)
    return out


def _paths(value: str | Path | Sequence[str | Path] | None) -> list[Path]:
    if not value:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(v) for v in value]


def _qa(system_prompt: str, user: str, assistant: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user},
            {"role": "assistant", "content": assistant}]


def load_replay(path: str | Path) -> list[dict[str, Any]]:
    """Replay records written by ``scripts/generate_replay.py`` (one conversation per line)."""
    records = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                if not isinstance(rec.get("messages"), list) or rec["messages"][-1].get("role") != "assistant":
                    raise DatasetError(f"{path}: every replay record needs messages ending with an assistant reply")
                records.append(rec)
    return records


def build_chat_task_dataset(out_dir: str | Path, *, seed: int, system_prompt: str, facts: IdentityFacts,
                            reasoning_per_task: int, direct_per_task: int, validation_per_task: int,
                            identity_repeats: int = 4, tasks: Sequence[str] | None = None,
                            task_weights: dict[str, float] | None = None,
                            replay_file: str | Path | Sequence[str | Path] | None = None,
                            replay_validation_file: str | Path | Sequence[str | Path] | None = None,
                            replay_repeats: int = 1, replay_exclude: Mapping[str, str] | None = None,
                            vary_instructions: bool = False, name: str = "asble-chat-tasks") -> dict[str, Any]:
    """Write the dataset (see the module docstring) and return its generation report.

    With ``vary_instructions``, half of the training questions keep the standard instruction
    and the rest use one of the other wordings in ``INSTRUCTION_VARIANTS`` (validation keeps
    the standard one, as evaluation does).  The choice uses its own random stream, so the
    questions themselves are the same either way.
    """
    from foundation_model.core.config import sha256_file
    from foundation_model.data.manifests import DataFile, DatasetManifest, LicenseInfo, ProvenanceInfo

    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise DatasetError(f"{root} is not empty; choose a new directory (datasets are never overwritten)")
    root.mkdir(parents=True, exist_ok=True)
    names = list(tasks) if tasks else list(TASKS)
    weights = task_weights or {}
    rng = np.random.default_rng(seed)
    wording_rng = np.random.default_rng([seed, 3])

    def variant(mode: str) -> int:
        if not vary_instructions or wording_rng.random() < 0.5:
            return 0
        return int(wording_rng.integers(1, len(INSTRUCTION_VARIANTS[mode])))

    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    per_task: dict[str, dict[str, int]] = {}
    for task_name in names:
        task = TASKS[task_name]
        factor = float(weights.get(task_name, 1.0))
        n_reason, n_direct = round(reasoning_per_task * factor), round(direct_per_task * factor)
        n_val = validation_per_task
        split = generate_task_split(task, rng, {"train": n_reason + n_direct, "validation": 2 * n_val, "test": 0})
        rows = split["train"]
        reason_rows, direct_rows = rows[:n_reason], rows[n_reason:n_reason + n_direct]
        for j, row in enumerate(reason_rows):
            k = variant("reasoning")
            train.append({"id": f"reason-{task_name}-{j:05d}", "kind": "worked_solution", "task": task_name,
                          "level": row["level"], "instruction_variant": k,
                          "messages": _qa(system_prompt, chat_question(row["question"], "reasoning", k),
                                          worked_solution(task_name, row["question"]))})
        for j, row in enumerate(direct_rows):
            k = variant("direct")
            train.append({"id": f"direct-{task_name}-{j:05d}", "kind": "direct_answer", "task": task_name,
                          "level": row["level"], "instruction_variant": k,
                          "messages": _qa(system_prompt, chat_question(row["question"], "direct", k),
                                          TASKS[task_name].verify(row["question"]))})
        vrows = split["validation"]
        for j, row in enumerate(vrows[:n_val]):
            validation.append({"id": f"val-reason-{task_name}-{j:05d}", "kind": "worked_solution", "task": task_name,
                               "level": row["level"],
                               "messages": _qa(system_prompt, chat_question(row["question"], "reasoning"),
                                               worked_solution(task_name, row["question"]))})
        for j, row in enumerate(vrows[n_val:2 * n_val]):
            validation.append({"id": f"val-direct-{task_name}-{j:05d}", "kind": "direct_answer", "task": task_name,
                               "level": row["level"],
                               "messages": _qa(system_prompt, chat_question(row["question"], "direct"),
                                               TASKS[task_name].verify(row["question"]))})
        per_task[task_name] = {"worked_solution": len(reason_rows), "direct_answer": len(direct_rows),
                               "validation": min(len(vrows), 2 * n_val)}
    identity = identity_conversations(facts, system_prompt)
    for r in range(identity_repeats):
        for j, messages in enumerate(identity):
            train.append({"id": f"identity-{j:03d}-r{r}", "kind": "identity", "messages": messages})
    replay_info: dict[str, Any] | None = None
    replay_files, held_out_files = _paths(replay_file), _paths(replay_validation_file)
    exclude = dict(replay_exclude or {})
    if exclude and not replay_files:
        raise DatasetError("replay_exclude needs a replay file")
    if replay_files:
        replay = [rec for path in replay_files for rec in load_replay(path)]
        held_out = [rec for path in held_out_files for rec in load_replay(path)]
        prompts = {rec["messages"][-2]["content"] for rec in replay}
        if any(rec["messages"][-2]["content"] in prompts for rec in held_out):
            raise DatasetError("a held-out replay prompt also appears in the training replay file")
        unknown = [text for text in exclude if text not in prompts]
        if unknown:
            raise DatasetError(f"replay_exclude names prompts that are in no training replay file: {unknown[:3]}")
        excluded = [{"prompt": rec["messages"][-2]["content"], "reason": exclude[rec["messages"][-2]["content"]]}
                    for rec in replay if rec["messages"][-2]["content"] in exclude]
        replay = [rec for rec in replay if rec["messages"][-2]["content"] not in exclude]
        for r in range(replay_repeats):
            for j, rec in enumerate(replay):
                train.append({"id": f"replay-{j:04d}-r{r}", "kind": "replay", "messages": rec["messages"],
                              "source": rec.get("source")})
        for j, rec in enumerate(held_out):
            validation.append({"id": f"val-replay-{j:04d}", "kind": "replay", "messages": rec["messages"],
                               "source": rec.get("source")})
        replay_info = {"files": [{"path": str(f), "sha256": sha256_file(f)} for f in replay_files],
                       "train": len(replay), "repeats": replay_repeats, "excluded": excluded,
                       "validation_files": [{"path": str(f), "sha256": sha256_file(f)} for f in held_out_files],
                       "validation": len(held_out)}
    # Both files are shuffled: evaluation during training may read only the first batches of
    # validation.jsonl, which must then still mix every task and the replay.
    order = np.random.default_rng(seed + 1).permutation(len(train))
    train = [train[int(i)] for i in order]
    order = np.random.default_rng(seed + 2).permutation(len(validation))
    validation = [validation[int(i)] for i in order]
    files = {"train": train, "validation": validation}
    for split_name, rows in files.items():
        with (root / f"{split_name}.jsonl").open("w", encoding="utf-8") as fh:
            for rec in rows:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    kinds = {s: dict(Counter(r["kind"] for r in rows)) for s, rows in files.items()}
    for split_name, rows in files.items():
        manifest = DatasetManifest(
            name=f"{name}-{split_name}", version=f"v{DATASET_FORMAT_VERSION}-seed{seed}",
            description=("Chat-format fine-tuning data generated locally: worked solutions and direct answers for the "
                         "synthetic verified tasks, identity conversations" + (", and replay of the base model's own "
                         "replies to general prompts" if replay_files else "") + f" ({split_name} split)."),
            text_field="messages",
            license=LicenseInfo(spdx="LicenseRef-locally-generated", reviewed=False, reviewed_by="",
                                notes="Generated by this project's code" + (
                                    "; replay records are outputs of the base model "
                                    f"{facts.base_model} ({facts.base_license})" if replay_files else "")
                                + ". The owner decides whether it may be used for training."),
            provenance=ProvenanceInfo(source="generated locally by foundation_model.data.chat_tasks",
                                      authorized_for_training=False, contains_personal_data="no"),
            files=[DataFile(path=f"{split_name}.jsonl", format="conversations",
                            sha256=sha256_file(root / f"{split_name}.jsonl"), num_records=len(rows),
                            languages=["en", "hi"], domain="chat-fine-tuning")])
        manifest.save(root / f"{split_name}.manifest.yaml")
    report = {"name": name, "format_version": DATASET_FORMAT_VERSION, "seed": seed, "tasks": per_task,
              "kinds": kinds, "identity_conversations": len(identity), "identity_repeats": identity_repeats,
              "replay": replay_info, "system_prompt": system_prompt, "facts": facts.__dict__,
              "task_weights": weights, "vary_instructions": vary_instructions,
              "instruction_variants": dict(Counter(f"{r['kind']}:{r['instruction_variant']}" for r in train
                                                   if "instruction_variant" in r)),
              "test_split_excluded": True}
    (root / "generation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    return report


__all__ = ["IDENTITY_CONVERSATIONS", "IdentityFacts", "build_chat_task_dataset", "identity_conversations",
           "load_replay"]
