"""Data cards: one Markdown page per dataset manifest (``fm data card``).

A card says what a dataset is, where it came from, under which licence, who reviewed it, whether
it may be used for training, and what it holds.  The licence, provenance and review fields are
the manifest's own words.  Everything else is read from the files when the card is made: the
records are counted (by kind and task where the records say), each file is checked against the
SHA-256 its manifest records, and the automatic personal-data scan is run.  A
``generation_report.json`` next to the manifest, as this project's dataset builders write, is
summarised.  The card never quotes a record: it holds counts and hashes only.
"""

from __future__ import annotations

import dataclasses
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from foundation_model.core.config import sha256_file
from foundation_model.core.errors import UnsafeOperationError
from foundation_model.core.metadata import utc_now_iso
from foundation_model.data.manifests import DataFile, DatasetManifest

__all__ = ["data_card"]

GENERATION_REPORT = "generation_report.json"
TOP_TASKS = 20


def _n(value: int | float) -> str:
    return f"{value:,}"


def _size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "missing"
    for unit, scale in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if num_bytes >= scale:
            return f"{num_bytes / scale:.1f} {unit}"
    return f"{num_bytes} B"


def _plural(count: int, word: str) -> str:
    return f"{_n(count)} {word}{'' if count == 1 else 's'}"


def _value(value: str | int | float | bool) -> str:
    return ("yes" if value else "no") if isinstance(value, bool) else str(value)


def _counts(counter: Counter[str], limit: int | None = None) -> str:
    items = counter.most_common(limit)
    text = " · ".join(f"{key} {_n(count)}" for key, count in items)
    rest = len(counter) - len(items)
    return text + (f" · {rest} more" if rest > 0 else "")


class _Contents:
    """What the records hold, counted without keeping any of their text."""

    def __init__(self) -> None:
        self.records = 0
        self.kinds: Counter[str] = Counter()
        self.tasks: Counter[str] = Counter()
        self.roles: Counter[str] = Counter()
        self.messages: list[int] = []
        self.reply_chars: list[int] = []
        self.text_chars: list[int] = []

    def add(self, text: str, data: dict[str, Any]) -> None:
        self.records += 1
        for key, counter in (("kind", self.kinds), ("task", self.tasks)):
            if isinstance(data.get(key), str):
                counter[data[key]] += 1
        messages = data.get("messages")
        if isinstance(messages, list):
            self.messages.append(len(messages))
            for message in messages:
                if isinstance(message, dict):
                    role = str(message.get("role", "?"))
                    self.roles[role] += 1
                    if role == "assistant" and isinstance(message.get("content"), str):
                        self.reply_chars.append(len(message["content"]))
        elif text:
            self.text_chars.append(len(text))

    def lines(self) -> list[str]:
        out = []
        if self.kinds:
            out.append(f"* Records by kind: {_counts(self.kinds)}.")
        if self.tasks:
            out.append(f"* Records by task: {_counts(self.tasks, TOP_TASKS)}.")
        if self.messages:
            out.append(f"* Messages per record: {min(self.messages)} to {max(self.messages)} "
                       f"(median {statistics.median(self.messages):g}); by role: {_counts(self.roles)}.")
        if self.reply_chars:
            out.append(f"* Assistant replies: median {_n(int(statistics.median(self.reply_chars)))} characters, "
                       f"longest {_n(max(self.reply_chars))}.")
        if self.text_chars:
            out.append(f"* Text per record: median {_n(int(statistics.median(self.text_chars)))} characters, "
                       f"longest {_n(max(self.text_chars))}.")
        return out or ["* No records could be read."]


def _generation_lines(report: dict[str, Any]) -> list[str]:
    out = []
    for key in ("generator", "seed", "identity_version", "identity_conversations", "plain_per_task",
                "test_split_excluded", "vary_instructions", "split_overlap_note"):
        if key in report and isinstance(report[key], str | int | float | bool):
            out.append(f"* {key.replace('_', ' ')}: {_value(report[key])}")
    kinds = report.get("kinds")
    if isinstance(kinds, dict):
        for split, counts in kinds.items():
            if isinstance(counts, dict):
                out.append(f"* {split} records by kind: {_counts(Counter({str(k): int(v) for k, v in counts.items()}))}")
    if isinstance(report.get("split_overlap"), dict):
        out.append("* questions shared between splits: "
                   + ", ".join(f"{pair} {count}" for pair, count in report["split_overlap"].items()))
    replay = report.get("replay")
    if isinstance(replay, dict):
        files = replay.get("files") or []
        excluded = replay.get("excluded") or []
        out.append(f"* replay of a base model's own replies: {replay.get('train', '?')} training records from "
                   f"{_plural(len(files), 'file')}, each repeated {replay.get('repeats', '?')} times; "
                   f"{_plural(len(excluded), 'reply')} left out after review (the reasons are in the report)"
                   .replace("replys", "replies"))
        out.extend(f"  * `{f.get('path')}` (SHA-256 `{f.get('sha256')}`)" for f in files if isinstance(f, dict))
    overlap = report.get("evaluation_overlap")
    if isinstance(overlap, dict):
        sources = [s for s in overlap.get("sources") or [] if isinstance(s, dict)]
        redrawn = overlap.get("task_questions_redrawn") or {}
        out.append(f"* leak check against {_plural(len(sources), 'evaluation set')}, {_n(int(overlap.get('examples', 0)))} "
                   f"examples ({overlap.get('ngram', '?')}-word runs): task questions redrawn because they "
                   f"contained an evaluation example: "
                   + (", ".join(f"{task} {count}" for task, count in redrawn.items()) if redrawn else "none"))
        out.extend(f"  * `{s.get('path')}` (SHA-256 `{s.get('sha256')}`)" for s in sources)
    if isinstance(report.get("system_prompt"), str):
        out.append(f"* system prompt of the conversations: \"{report['system_prompt']}\"")
    return out


def _file_check(manifest: DatasetManifest, entry: DataFile) -> tuple[Path | None, str]:
    """The local file an entry names, if there is one, and how it compares with the manifest's SHA-256."""
    try:
        file = manifest.resolve(entry)
    except UnsafeOperationError:
        return None, "not a local file"
    if not file.is_file():
        return None, "missing"
    if not entry.sha256:
        return file, "no hash recorded"
    return file, "matches" if sha256_file(file) == entry.sha256 else "differs"


def data_card(manifest_path: str | Path, *, now: str | None = None, max_records: int | None = None) -> str:
    """The Markdown data card of the manifest at ``manifest_path`` (it reads every record, or ``max_records``)."""
    from foundation_model.data.personal_data import review_message, scan_manifest
    from foundation_model.data.readers import read_file

    path = Path(manifest_path)
    manifest = DatasetManifest.load(path)
    problems = manifest.problems(check_files=True, verify_hashes=True)
    training = manifest.training_problems()

    contents = _Contents()
    rows, checks, local, total_bytes, counted_total, readable = [], [], [], 0, 0, True
    for entry in manifest.files:
        file, check = _file_check(manifest, entry)
        checks.append(check)
        size = file.stat().st_size if file is not None else None
        total_bytes += size or 0
        counted: int | str = "not read"
        if file is not None and entry.format == "tokens":
            counted = "token shard"
        elif file is not None:
            local.append(entry)
            counted = 0
            for record in read_file(file, entry.format, text_field=manifest.text_field):
                if max_records is not None and contents.records >= max_records:
                    readable = False
                    break
                contents.add(record.text, record.data)
                counted += 1
            counted_total += counted
        stated = _n(entry.num_records) if entry.num_records is not None else "not stated"
        rows.append(f"| `{entry.path}` | {entry.format} | {stated} / {_n(counted) if isinstance(counted, int) else counted} "
                    f"| {_size(size)} | `{entry.sha256 or 'not recorded'}` | {check} |")

    provenance, licence = manifest.provenance, manifest.license
    if manifest.personal_data_reviewed():
        personal = f"yes; reviewed by {provenance.personal_data_reviewed_by}"
    else:
        scan = scan_manifest(dataclasses.replace(manifest, files=local), max_records=max_records)
        personal = f"{provenance.contains_personal_data} (the manifest); the automatic scan flagged " \
                   f"{_n(scan.flagged)} of {_n(scan.records)} records"
        if scan.flagged:
            problems = [*problems, review_message(scan, provenance.contains_personal_data, str(path))]
    hashes_match = bool(checks) and all(check == "matches" for check in checks)
    title = f"{manifest.name} ({manifest.version})" if manifest.version else manifest.name
    lines = [
        f"# Data card: {title}",
        "",
        *([f"> {manifest.description.strip()}", ""] if manifest.description.strip() else []),
        f"Made by `fm data card` from `{path}` on {(now or utc_now_iso())[:10]}. The counts were read from the "
        "files; the licence, provenance and review fields are the manifest's own words. No record is quoted.",
        "",
        "## Summary",
        "",
        "| | |",
        "|---|---|",
        f"| Records | {_n(counted_total)} in {_plural(len(manifest.files), 'file')}, {_size(total_bytes)}"
        + ("" if readable else f" (the first {_n(contents.records)} read)") + " |",
        f"| Formats | {', '.join(sorted({f.format for f in manifest.files}))} |",
        f"| Languages | {', '.join(sorted({lang for f in manifest.files for lang in f.languages})) or 'not stated'} |",
        f"| Domain | {', '.join(sorted({f.domain for f in manifest.files if f.domain})) or 'not stated'} |",
        f"| Licence | {licence.spdx} |",
        f"| Licence reviewed | {'yes, by ' + licence.reviewed_by if licence.reviewed else 'no'} |",
        f"| Source | {provenance.source or 'not stated'} |",
        f"| Collected | {provenance.collected_at or 'not recorded'} |",
        f"| Authorized for training | {'yes' if not training else 'no'} |",
        f"| Personal data | {personal} |",
        f"| Files match the SHA-256 in the manifest | {'yes' if hashes_match else 'no'} |",
        f"| Manifest SHA-256 | `{sha256_file(path)}` |",
        "",
        "## Files",
        "",
        "| File | Format | Records (manifest / counted) | Size | SHA-256 in the manifest | Check |",
        "|---|---|---:|---:|---|---|",
        *rows,
        "",
        "## Contents",
        "",
        *contents.lines(),
        "",
    ]
    report_path = path.parent / GENERATION_REPORT
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except ValueError:
            report = None
        if isinstance(report, dict):
            lines += ["## How it was made", "",
                      f"From `{report_path}` (SHA-256 `{sha256_file(report_path)}`), written by the builder "
                      "with the data:", "", *_generation_lines(report), ""]
    if licence.notes.strip():
        lines += ["## Licence notes", "", licence.notes.strip(), ""]
    lines += ["## Problems", ""]
    lines += [f"* {p}" for p in problems] or ["* None found: the manifest is well formed and every file matches it."]
    if training:
        lines += ["", "Not usable for training until the owner settles:", "", *[f"* {p}" for p in training]]
    return "\n".join(lines).rstrip() + "\n"
