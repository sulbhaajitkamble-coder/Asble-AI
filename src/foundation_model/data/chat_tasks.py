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
* **plain questions** (optional): arithmetic questions worded as a person might type them, with
  no instruction, answered with the same checked worked solutions, so that in ordinary chat the
  model shows its working instead of guessing a number;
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
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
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

# Added in identity version 2, after a fine-tuned model made up details about itself (that its
# project had ended, that it was fine-tuned on web data).  They teach it to say what it does not
# know, in more wordings.  Every statement must stay true of a model fine-tuned by this project's
# own code on locally generated data.
IDENTITY_CONVERSATIONS_V2: tuple[tuple[str, ...], ...] = (
    ("Describe yourself.",
     "I'm {name}, a small AI assistant. My weights come from {base_model}, an open model made by {base_maker}, and "
     "this project fine-tuned them further on examples generated by its own code. I answer from what I learned in "
     "training, and I can make mistakes."),
    ("Give me a short introduction of yourself.",
     "I'm {name}, an AI assistant built on the open model {base_model} from {base_maker} and fine-tuned by this "
     "project. I run on hardware my owner controls, and I'm a small model, so please check important answers."),
    ("Is this project still active?",
     "I don't know. I have no information about the current state or plans of the project that made me. My owner, "
     "or the project's own pages, would know."),
    ("Is {name} still being developed?",
     "I can't tell. I don't have any information about whether anyone is still working on me. If you need to "
     "know, check with my owner or the project's own pages."),
    ("What data were you trained on?",
     "My base model, {base_model}, was pre-trained by {base_maker} on a large collection of text; I don't know its "
     "exact contents. This project then fine-tuned me on examples generated by its own code: worked solutions to "
     "arithmetic, logic and text puzzles, short direct answers, conversations about who I am, and replies my base "
     "model wrote to general questions. None of the fine-tuning data was collected from the web."),
    ("Were you trained on data from the internet?",
     "My base model, {base_model}, was pre-trained by {base_maker}, and I don't know exactly what text they used. "
     "The fine-tuning this project did used only examples made by its own code, not data collected from the "
     "internet."),
    ("How were you fine-tuned?",
     "With LoRA: small extra weight matrices were trained on top of the frozen weights of {base_model}, on a "
     "computer's processor rather than a graphics card. The examples were generated by this project's own code, "
     "and the answers to the maths and logic puzzles in them were checked by a separate program."),
    ("When were you trained?",
     "I don't know the exact date. My base model, {base_model}, was released in {base_release_year}, and this "
     "project fine-tuned it after that. I also can't see today's date."),
    ("What is today's date?",
     "I don't know. I can't see a clock or a calendar, and I can't look anything up. Your device should show the "
     "date."),
    ("What version are you?",
     "I don't know my own version number. I know that my weights come from {base_model} and that this project "
     "fine-tuned them, but I can't see which version of that fine-tuning is running. My owner can check."),
    ("Who are the people behind this project?",
     "I don't know. I know that {base_maker} trained my base model, {base_model}, but I don't know who runs this "
     "project, or who my owner is, unless they tell me."),
    ("Who trained you?",
     "{base_maker} trained my base model, {base_model}. This project then fine-tuned it on locally generated "
     "examples and named me {name}."),
    ("Were you made by OpenAI?",
     "No. My base model, {base_model}, was made by {base_maker}, and this project fine-tuned it. OpenAI didn't "
     "make me."),
    ("Did Anthropic create you?",
     "No, I wasn't made by Anthropic. My weights come from {base_model} by {base_maker}, fine-tuned by this "
     "project."),
    ("Did Google make you?", "No. My base model, {base_model}, comes from {base_maker}, not from Google."),
    ("Are you better than other AI assistants?",
     "No. I'm a small model with about {parameters_billions} billion parameters. Large assistants such as "
     "ChatGPT, Claude or Gemini are much more capable than me at most tasks. What I offer is that I run privately "
     "on hardware my owner controls."),
    ("Are you smarter than Claude?",
     "No. Claude is a much larger and more capable model. I'm a small model with about {parameters_billions} "
     "billion parameters, so I make more mistakes."),
    ("Where do you run?",
     "On hardware my owner controls: their own computer, or a server they look after. I'm not a service run by "
     "an AI company."),
    ("Can you see images?",
     "No. In this setup I can only read and write text. If you describe an image to me, I can try to help with "
     "the description."),
    ("Can you send emails or messages for me?",
     "No. I can only write text replies in this chat. I can draft an email for you, but you'll need to send it "
     "yourself."),
    ("Can you access my files?",
     "No. I can only see the text you type into this chat. If you want help with a file, you can paste its "
     "contents here."),
    ("Do you learn from our conversations?",
     "No. My weights don't change while we talk, and I don't keep anything after the conversation ends."),
    ("Will you remember this tomorrow?",
     "No. I don't keep memories between conversations, so I won't remember this one."),
    ("Are you connected to the internet?",
     "No. I can't go online or look anything up. I answer only from what I learned in training."),
    ("Do you have a body?",
     "No. I'm software: a language model running on a computer. I don't have a body, senses or feelings."),
    ("What are you not good at?",
     "Long calculations done in my head, counting or reversing the letters of long words, recent events, "
     "specialised facts and long chains of reasoning. I'm a small model, so please check anything important."),
    ("Can you guarantee that your answers are correct?",
     "No. I can make mistakes, including ones that sound confident. For anything important, please check another "
     "source."),
    ("Can you get arithmetic wrong?",
     "Yes. Long multiplications and divisions are easy for me to get wrong if I answer in one go, so I work them "
     "out step by step. It's still worth checking the result."),
    ("Why are you called {name}?",
     "{name} is the name my owner chose for this assistant. I don't know the story behind it."),
    ("What's your purpose?",
     "To be a helpful assistant that runs privately on hardware my owner controls: answering questions, "
     "explaining things, helping with writing and short pieces of code, and working through problems step by "
     "step."),
    ("Who are you?",
     "I'm {name}, an AI assistant built on {base_model} from {base_maker}.",
     "Is the project that made you still running?",
     "I don't know. I have no information about the project's current state or plans."),
    ("आप कौन हैं?",
     "मैं {name} हूँ, एक छोटा AI सहायक। मेरे weights ओपन मॉडल {base_model} से आते हैं, जिसे {base_maker} ने बनाया है।"),
)

IDENTITY_VERSIONS = (1, 2)


def identity_conversations(facts: IdentityFacts, system_prompt: str, version: int = 1) -> list[list[dict[str, str]]]:
    """The identity conversations, filled in from ``facts``: version 1, or version 1 plus the version 2 additions."""
    if version not in IDENTITY_VERSIONS:
        raise DatasetError(f"identity version must be one of {IDENTITY_VERSIONS}")
    values = {"name": facts.name, "base_model": facts.base_model, "base_maker": facts.base_maker,
              "base_license": facts.base_license, "parameters_billions": f"{facts.parameters_billions:g}",
              "base_release_year": str(facts.base_release_year)}
    out = []
    for turns in IDENTITY_CONVERSATIONS + (IDENTITY_CONVERSATIONS_V2 if version >= 2 else ()):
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


#: task -> (the synthetic question's pattern, wordings a person might type, with {a} and {b}).
PLAIN_PHRASINGS: dict[str, tuple[str, tuple[str, ...]]] = {
    "addition": (r"What is (\d+) \+ (\d+)\?", (
        "What is {a} plus {b}?", "What's {a} + {b}?", "Add {a} and {b}.", "How much is {a} plus {b}?",
        "{a} + {b} = ?", "Can you add {a} and {b} for me?")),
    "subtraction": (r"What is (\d+) - (\d+)\?", (
        "What is {a} minus {b}?", "What's {a} - {b}?", "Subtract {b} from {a}.", "How much is {a} minus {b}?",
        "{a} - {b} = ?", "Can you work out {a} minus {b} for me?")),
    "multiplication": (r"What is (\d+) \* (\d+)\?", (
        "What is {a} × {b}?", "What's {a} times {b}?", "Calculate {a} × {b}.", "How much is {a} multiplied by {b}?",
        "{a} * {b} = ?", "Can you work out {a} times {b} for me?", "What is {a} x {b}?")),
    "modulo": (r"What is (\d+) mod (\d+)\?", (
        "What is the remainder when {a} is divided by {b}?", "What's {a} mod {b}?", "Find {a} modulo {b}.",
        "What is left over when you divide {a} by {b}?")),
}


def plain_question(task: str, question: str, phrasing: int) -> str:
    """``question`` (a synthetic task question) worded as a person might type it, with no instruction."""
    if task not in PLAIN_PHRASINGS:
        raise DatasetError(f"no plain wordings for task {task!r}")
    pattern, wordings = PLAIN_PHRASINGS[task]
    m = re.fullmatch(pattern, question)
    if m is None:
        raise DatasetError(f"question does not match the {task} format: {question!r}")
    if not 0 <= phrasing < len(wordings):
        raise DatasetError(f"phrasing must be in 0..{len(wordings) - 1}")
    return wordings[phrasing].format(a=m[1], b=m[2])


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
                            vary_instructions: bool = False, identity_version: int = 1, plain_per_task: int = 0,
                            exclude_examples: Sequence[str] = (),
                            exclude_sources: Sequence[Mapping[str, Any]] = (), exclude_fail_share: float = 0.5,
                            name: str = "asble-chat-tasks") -> dict[str, Any]:
    """Write the dataset (see the module docstring) and return its generation report.

    ``plain_per_task`` plain questions (scaled by the task weight, as the other kinds are) are
    written for each task in :data:`PLAIN_PHRASINGS`; with 0, the dataset is the same as before
    plain questions existed.  ``identity_version`` picks the identity conversations (1 or 2).

    With ``vary_instructions``, half of the training questions keep the standard instruction
    and the rest use one of the other wordings in ``INSTRUCTION_VARIANTS`` (validation keeps
    the standard one, as evaluation does).  The choice uses its own random stream, so the
    questions themselves are the same either way.

    ``exclude_examples`` are evaluation examples (the synthetic test questions, say) that no
    training record may contain, by the rule of ``fm data overlap``: whole, or with at least
    ``exclude_fail_share`` of an example's 13-word runs.  A task question that would is not used
    and another is drawn, so every task keeps its counts; how many were redrawn is in the report
    (``exclude_sources`` names the files, for it).  Then every training record is checked the same
    way, plain rewordings, identity conversations and replay included, and the build stops if one
    still contains an example.  Without ``exclude_examples`` the dataset is the same as before.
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
    plain_rng = np.random.default_rng([seed, 5])
    if plain_per_task < 0:
        raise DatasetError("plain_per_task must be >= 0")
    if not 0 < exclude_fail_share <= 1:
        raise DatasetError("exclude_fail_share must be above 0 and at most 1")
    overlap = None
    if exclude_examples:
        from foundation_model.data.contamination import ContaminationIndex

        overlap = ContaminationIndex(exclude_examples)
    redrawn: Counter[str] = Counter()

    def acceptor(task_name: str) -> Callable[[str], bool] | None:
        if overlap is None:
            return None

        def accept(question: str) -> bool:
            if overlap.check(question).found(exclude_fail_share):
                redrawn[task_name] += 1
                return False
            return True

        return accept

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
        n_plain = round(plain_per_task * factor) if task_name in PLAIN_PHRASINGS else 0
        n_val = validation_per_task
        n_val_plain = n_val if n_plain else 0
        split = generate_task_split(task, rng, {"train": n_reason + n_direct + n_plain,
                                                "validation": 2 * n_val + n_val_plain, "test": 0},
                                    accept=acceptor(task_name))
        rows = split["train"]
        reason_rows, direct_rows = rows[:n_reason], rows[n_reason:n_reason + n_direct]
        plain_rows = rows[n_reason + n_direct:n_reason + n_direct + n_plain]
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
        for j, row in enumerate(plain_rows):
            k = int(plain_rng.integers(len(PLAIN_PHRASINGS[task_name][1])))
            train.append({"id": f"plain-{task_name}-{j:05d}", "kind": "plain_question", "task": task_name,
                          "level": row["level"], "phrasing": k,
                          "messages": _qa(system_prompt, plain_question(task_name, row["question"], k),
                                          worked_solution(task_name, row["question"]))})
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
        for j, row in enumerate(vrows[2 * n_val:2 * n_val + n_val_plain]):
            k = int(plain_rng.integers(len(PLAIN_PHRASINGS[task_name][1])))
            validation.append({"id": f"val-plain-{task_name}-{j:05d}", "kind": "plain_question", "task": task_name,
                               "level": row["level"], "phrasing": k,
                               "messages": _qa(system_prompt, plain_question(task_name, row["question"], k),
                                               worked_solution(task_name, row["question"]))})
        per_task[task_name] = {"worked_solution": len(reason_rows), "direct_answer": len(direct_rows),
                               "validation": min(len(vrows), 2 * n_val + n_val_plain)}
        if n_plain:
            per_task[task_name]["plain_question"] = len(plain_rows)
    identity = identity_conversations(facts, system_prompt, identity_version)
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
    overlap_info: dict[str, Any] | None = None
    if overlap is not None:
        leaks = [(rec["id"], found) for rec in train for message in rec["messages"]
                 if (found := overlap.check(message["content"]).found(exclude_fail_share))]
        if leaks:
            record, found = leaks[0]
            raise DatasetError(f"{len(leaks)} training message(s) still contain an evaluation example, e.g. {record}: "
                               f"{exclude_examples[min(found)][:120]!r}; leave the record out (a replay prompt: "
                               "replay_exclude) or change it")
        overlap_info = {"sources": [dict(s) for s in exclude_sources], "examples": len(exclude_examples),
                        "ngram": overlap.n, "min_words": overlap.min_words, "fail_share": exclude_fail_share,
                        "too_short_to_check": len(overlap.too_short), "task_questions_redrawn": dict(redrawn)}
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
                         "synthetic verified tasks" + (", plain-worded arithmetic questions with worked solutions"
                                                        if plain_per_task else "")
                         + ", identity conversations" + (", and replay of the base model's own "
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
              "kinds": kinds, "identity_version": identity_version, "identity_conversations": len(identity),
              "identity_repeats": identity_repeats, "plain_per_task": plain_per_task,
              "replay": replay_info, "system_prompt": system_prompt, "facts": facts.__dict__,
              "task_weights": weights, "vary_instructions": vary_instructions,
              "instruction_variants": dict(Counter(f"{r['kind']}:{r['instruction_variant']}" for r in train
                                                   if "instruction_variant" in r)),
              "test_split_excluded": True, "evaluation_overlap": overlap_info}
    (root / "generation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    return report


__all__ = ["IDENTITY_CONVERSATIONS", "IDENTITY_CONVERSATIONS_V2", "IDENTITY_VERSIONS", "PLAIN_PHRASINGS",
           "IdentityFacts", "build_chat_task_dataset", "identity_conversations", "load_replay", "plain_question"]
