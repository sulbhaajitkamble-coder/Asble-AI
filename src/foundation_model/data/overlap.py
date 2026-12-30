"""Which evaluation examples appear in training data: the leak check to run before training.

``fm data overlap`` reads training files and evaluation sets and reports, for each evaluation
set, how many of its examples some training record contains (with where), and how many training
records contain any.  It reads only.  Texts are matched by
:class:`~foundation_model.data.contamination.ContaminationIndex`; an example counts as found when a
training text contains it whole, or at least half of its n-grams (``fail_share``), and examples
that share fewer n-grams are listed apart as partial overlaps.

Training files are JSONL.  A record's texts are its ``text`` field, or each ``content`` of its
``messages`` (checked one message at a time, so nothing matches across two messages).

Evaluation sets are read by file type:

* ``.jsonl``: each record's ``question``, else ``prompt``, else ``text``; for a chat record
  (``messages``), its user turns.  Assistant turns are left out on purpose: replies written by
  the same model share stock phrases with its training replies without sharing a question.
* ``.yaml`` / ``.yml``: the ``question``, ``prompt``, ``text`` and ``document`` strings of
  mappings at any depth, and the strings listed directly under a top-level key.  Mappings meant
  for training are skipped and counted: one marked ``train: true``, and, in a list where some
  mappings carry ``held_out`` (a replay prompt set), each one without ``held_out: true``.
* ``.txt``: texts separated by blank lines.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from foundation_model.core.config import sha256_file
from foundation_model.core.errors import DatasetError
from foundation_model.core.metadata import utc_now_iso
from foundation_model.data.contamination import ContaminationIndex

EVAL_FIELDS = ("question", "prompt", "text")
YAML_FIELDS = (*EVAL_FIELDS, "document")
REPORT_KIND = "overlap of evaluation sets with training data"


@dataclass
class EvalSet:
    path: str
    sha256: str
    texts: list[str]
    skipped: int = 0  # entries marked as training data, left out


def _jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path}:{number}: not JSON ({exc.msg})") from None
            if not isinstance(record, dict):
                raise DatasetError(f"{path}:{number}: a record must be a JSON object")
            yield number, record


def _user_turns(record: dict[str, Any]) -> list[str]:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return []
    return [m["content"] for m in messages
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]


def _jsonl_eval_texts(path: Path) -> list[str]:
    texts: list[str] = []
    for number, record in _jsonl(path):
        field = next((record[k] for k in EVAL_FIELDS if isinstance(record.get(k), str) and record[k].strip()), None)
        found = [field] if field is not None else _user_turns(record)
        if not found:
            raise DatasetError(f"{path}:{number}: no question, prompt, text or user message to check")
        texts.extend(found)
    return texts


def _yaml_eval_texts(path: Path) -> tuple[list[str], int]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DatasetError(f"{path}: not YAML ({exc})") from None
    texts: list[str] = []
    skipped = 0

    def walk(node: Any) -> None:
        nonlocal skipped
        if isinstance(node, dict):
            if node.get("train") is True:
                skipped += 1
                return
            for key, value in node.items():
                if key in YAML_FIELDS and isinstance(value, str):
                    texts.append(value)
                elif isinstance(value, (dict, list)):
                    walk(value)
        elif isinstance(node, list):
            marked = any(isinstance(item, dict) and "held_out" in item for item in node)
            for item in node:
                if marked and isinstance(item, dict) and item.get("held_out") is not True:
                    skipped += 1  # a replay prompt set: only the held-out prompts are evaluation examples
                elif isinstance(item, (dict, list)):
                    walk(item)

    if not isinstance(data, dict):
        raise DatasetError(f"{path}: an evaluation set in YAML must be a mapping")
    for value in data.values():
        if isinstance(value, list):
            texts.extend(item for item in value if isinstance(item, str))
    walk(data)
    return texts, skipped


def load_eval_set(path: str | Path) -> EvalSet:
    file = Path(path)
    if not file.is_file():
        raise DatasetError(f"evaluation set {file} does not exist")
    suffix = file.suffix.lower()
    skipped = 0
    if suffix == ".jsonl":
        texts = _jsonl_eval_texts(file)
    elif suffix in (".yaml", ".yml"):
        texts, skipped = _yaml_eval_texts(file)
    elif suffix == ".txt":
        texts = [t for t in file.read_text(encoding="utf-8").split("\n\n") if t.strip()]
    else:
        raise DatasetError(f"{file}: evaluation sets are .jsonl, .yaml or .txt files")
    texts = [t for t in texts if t.strip()]
    if not texts:
        raise DatasetError(f"{file}: no evaluation examples found")
    return EvalSet(str(file), sha256_file(file), texts, skipped)


def training_texts(record: dict[str, Any]) -> list[str]:
    """The texts of one training record: its ``text``, or the content of each message."""
    if isinstance(record.get("text"), str):
        return [record["text"]]
    messages = record.get("messages")
    if isinstance(messages, list):
        return [m["content"] for m in messages if isinstance(m, dict) and isinstance(m.get("content"), str)]
    raise DatasetError("a training record needs a text field or messages")


def overlap_report(train_files: Sequence[str | Path], eval_sets: Sequence[EvalSet], *, n: int = 13,
                   min_words: int = 3, fail_share: float = 0.5, examples: int = 3) -> dict[str, Any]:
    """Check every training record against every evaluation example; see the module docstring.

    An example is *found* when some training text contains it whole (word for word), or contains at
    least ``fail_share`` of its n-grams.  Examples that share fewer n-grams are reported apart as
    partial overlaps: with short templated examples they are usually other examples of the same kind."""
    flat: list[str] = []
    owner: list[int] = []  # flat position -> evaluation set
    for number, eval_set in enumerate(eval_sets):
        flat.extend(eval_set.texts)
        owner.extend([number] * len(eval_set.texts))
    index = ContaminationIndex(flat, n=n, min_words=min_words)
    best: dict[int, dict[str, Any]] = {}  # flat position -> its strongest match in the training data
    training: list[dict[str, Any]] = []

    def counts(match: tuple[bool, float]) -> bool:
        return match[0] or match[1] >= fail_share

    for train in train_files:
        path = Path(train)
        if not path.is_file():
            raise DatasetError(f"training file {path} does not exist")
        records = flagged = sharing = 0
        for number, record in _jsonl(path):
            records += 1
            try:
                texts = training_texts(record)
            except DatasetError as exc:
                raise DatasetError(f"{path}:{number}: {exc}") from None
            hits: dict[int, tuple[bool, float]] = {}
            for text in texts:
                result = index.check(text)
                for position, share in result.shares.items():
                    match = (position in result.whole, share)
                    if match > hits.get(position, (False, 0.0)):
                        hits[position] = match
            if not hits:
                continue
            sharing += 1
            flagged += any(counts(match) for match in hits.values())
            where = {"train_file": str(path), "line": number}
            if record.get("id") is not None:
                where["record_id"] = record["id"]
            for position, match in hits.items():
                current = best.get(position)
                if current is None or match > (current["whole"], current["share"]):
                    best[position] = {"whole": match[0], "share": match[1], **where}
        training.append({"path": str(path), "sha256": sha256_file(path), "records": records,
                         "records_with_overlap": flagged, "records_sharing_ngrams": sharing})
    too_short = set(index.too_short)

    def shown(positions: list[int]) -> list[dict[str, Any]]:
        ordered = sorted(positions, key=lambda p: (best[p]["whole"], best[p]["share"]), reverse=True)
        return [{"example": flat[p][:300], **best[p], "share": round(best[p]["share"], 3)}
                for p in ordered[:max(0, examples)]]

    evaluation: list[dict[str, Any]] = []
    for number, eval_set in enumerate(eval_sets):
        positions = [p for p, o in enumerate(owner) if o == number]
        found = [p for p in positions if p in best and counts((best[p]["whole"], best[p]["share"]))]
        partial = [p for p in positions if p in best and p not in set(found)]
        evaluation.append({
            "path": eval_set.path, "sha256": eval_set.sha256, "examples": len(positions),
            "skipped_as_training_data": eval_set.skipped,
            "too_short_to_check": sum(p in too_short for p in positions),
            "found_in_training": len(found), "found_whole": sum(best[p]["whole"] for p in found),
            "partial_overlap": len(partial), "found": shown(found), "partial": shown(partial),
        })
    return {"report": REPORT_KIND, "created_at": utc_now_iso(), "ngram": n, "min_words": min_words,
            "fail_share": fail_share, "training": training, "evaluation": evaluation,
            "training_records_with_overlap": sum(t["records_with_overlap"] for t in training),
            "clean": not any(e["found_in_training"] for e in evaluation)}
