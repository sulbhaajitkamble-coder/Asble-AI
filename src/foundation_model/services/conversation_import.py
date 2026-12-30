"""Import conversations into this computer's saved conversations: ``asble conversations import FILE``.

FILE is one conversation as Asble saves it (``asble conversations export ID --format json``, or a
``conversations/ID.json`` file of an archive), or the archive that ``asble conversations export --all``
writes.  Of an archive, only the conversations are imported: its settings, memory documents and history
stay in it.

The file may come from another computer or from someone else, so what it holds is untrusted:

* only questions and answers are kept: messages of role ``user`` and ``assistant``, with their text.  A
  system prompt, tool output, or any other part of a message is left out (Asble's chat saves none of them),
  and what was left out is counted;
* control characters other than line breaks and tabs are removed from the texts kept, so that showing the
  conversation cannot send the terminal escape sequences;
* the documents of document memory it took passages from are not carried over: they would be another
  computer's, and passages of this computer's documents go with its questions only once you choose them;
* a conversation marked private stays private (any value but ``false`` counts as private);
* sizes are limited (see the ``MAX_`` constants), and nothing of an archive is written to the disk but the
  conversations, after these checks.  Each conversation of an archive must match the archive's own list of
  files (size and SHA-256), which finds a damaged or changed one.

An imported conversation is a new save on this computer (the automatic clean-up of
``asble conversations keep`` counts from now) and records where it came from (``imported``).  When it is
continued, its earlier questions and answers go to the model with each new message, as any saved
conversation's do: continue it only if you trust where the file came from.  An id that is already here keeps
the conversation that is here: the same messages are not imported twice, and other messages under that id
are imported under a new id.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import stat
import time
import unicodedata
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.services.export import EXPORT_FORMAT, counted
from foundation_model.services.paths import PlatformError
from foundation_model.services.sessions import MAX_TITLE, Conversation, ConversationStore, valid_tags

__all__ = ["MAX_ARCHIVE_BYTES", "MAX_ARCHIVE_CONVERSATIONS", "MAX_CONVERSATION_BYTES", "MAX_MESSAGES", "Outcome",
           "Refused", "conversation_of", "import_file", "left_out_words"]

MAX_CONVERSATION_BYTES = 16 * 1024 * 1024  # one conversation's JSON
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024  # the conversations read from one archive, all together
MAX_ARCHIVE_CONVERSATIONS = 10_000
MAX_ARCHIVE_FILE_BYTES = 2 * 1024 ** 3  # the archive itself
MAX_ARCHIVE_ENTRIES = 100_000
MAX_MANIFEST_BYTES = 32 * 1024 * 1024
MAX_MESSAGES = 20_000
MAX_SERVER_NAME = 100
MAX_ROUTE_KEYS = 30
MAX_ROUTE_TEXT = 300
MAX_ROUTE_LIST = 20
MANIFEST = "asble-export.json"

_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
_ENTRY = re.compile(r"^conversations/[0-9]{8}-[0-9]{6}-[0-9a-f]{6}\.json$")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")  # every control character but tab and line feed
_KEY = re.compile(r"^[a-z_][a-z0-9_]{0,39}$")
_STAMP = "%Y-%m-%dT%H:%M:%SZ"
_ZIP = b"PK\x03\x04"
_MARKDOWN = ("it is the Markdown copy of a conversation, written to be read; import takes its JSON: asble "
             "conversations export ID --format json, or the archive of asble conversations export --all")

# What is left out, as counted and reported
SYSTEM_PROMPT = "system prompt"
TOOL_OUTPUT = "tool output"
OTHER_MESSAGE = "message of another kind"
MESSAGE_FIELD = "other part of a message"
CONTROL_CHARACTER = "control character"
MEMORY_CHOICE = "document memory choice"


class Refused(Exception):
    """A conversation that is not imported, with the reason in words for the user."""


@dataclass
class _Found:
    """One conversation found in the file: where it is, the SHA-256 of its bytes, its JSON, or why not."""

    where: str
    digest: str = ""
    value: Any = None
    reason: str | None = None


@dataclass
class Outcome:
    """What an import did (or, in a dry run, would do)."""

    imported: list[dict[str, Any]] = field(default_factory=list)
    already_here: list[dict[str, Any]] = field(default_factory=list)
    refused: list[dict[str, Any]] = field(default_factory=list)
    left_out: Counter[str] = field(default_factory=Counter)
    archive: bool = False
    dry_run: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {"imported": self.imported, "already_here": self.already_here, "refused": self.refused,
                "left_out": dict(sorted(self.left_out.items())), "archive": self.archive, "dry_run": self.dry_run}


def import_file(store: ConversationStore, path: Path, *, dry_run: bool = False, now: float | None = None) -> Outcome:
    """Import the conversations in ``path`` into ``store`` (``dry_run``: say what would be imported, write
    nothing).  A file that cannot be read at all is a :class:`PlatformError`; a conversation that cannot be
    imported is listed in ``refused`` and the others are imported."""
    found, archive = _read(Path(path).expanduser())
    outcome = Outcome(archive=archive, dry_run=dry_run)
    stamp = time.strftime(_STAMP, time.gmtime(now))
    planned: dict[str, list[dict[str, Any]]] = {}  # the messages imported under each id by this import
    for item in found:
        if item.reason is not None:
            outcome.refused.append({"from": item.where, "reason": item.reason})
            continue
        try:
            conversation, left = conversation_of(item.value, source=item.where, digest=item.digest, now=stamp)
        except Refused as exc:
            outcome.refused.append({"from": item.where, "reason": str(exc)})
            continue
        wanted = item.value.get("id")
        wanted = wanted if isinstance(wanted, str) and _ID.match(wanted) else None
        here = _messages_here(store, wanted, planned) if wanted else None
        if here is not None and _kept(here) == conversation.messages:  # the same, once kept as an import keeps it
            outcome.already_here.append({"id": wanted, "title": conversation.title, "from": item.where})
            continue
        conversation.id = wanted if wanted and here is None else _new_id(store, conversation.created_at, planned)
        row: dict[str, Any] = {"id": conversation.id, "title": conversation.title,
                               "messages": len(conversation.messages), "private": conversation.private,
                               "from": item.where}
        if wanted and conversation.id != wanted:
            row["id_in_file"] = wanted
        if not dry_run:
            store.save(conversation)
        planned[conversation.id] = conversation.messages
        outcome.left_out.update(left)
        outcome.imported.append(row)
    return outcome


def conversation_of(value: Any, *, source: str, digest: str, now: str) -> tuple[Conversation, Counter[str]]:
    """The conversation to save for ``value`` (one conversation, as Asble saves it), kept as the module says,
    and the count of what was left out.  Its id is still to be chosen.  :class:`Refused` when ``value`` is not
    a conversation."""
    if not isinstance(value, dict):
        raise Refused("it is not a conversation (Asble saves one as a JSON object with its messages)")
    messages = value.get("messages")
    if not isinstance(messages, list):
        raise Refused("it has no list of messages")
    if len(messages) > MAX_MESSAGES:
        raise Refused(f"it has {len(messages)} messages; at most {MAX_MESSAGES} are imported")
    left: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise Refused("a message in it is not a role with a text")
        role = message.get("role")
        if role not in ("user", "assistant"):
            left[SYSTEM_PROMPT if role == "system" else TOOL_OUTPUT if role == "tool" else OTHER_MESSAGE] += 1
            continue
        left[MESSAGE_FIELD] += len(set(message) - {"role", "content"})
        content, removed = _without_controls(message["content"])
        left[CONTROL_CHARACTER] += removed
        kept.append({"role": role, "content": content})
    first = next((m["content"] for m in kept if m["role"] == "user" and m["content"].strip()), None)
    if first is None:
        raise Refused("it holds no question")
    answers = sum(1 for m in kept if m["role"] == "assistant")
    routes = value.get("routes")
    if value.get("memory") not in (None, "", []):
        left[MEMORY_CHOICE] += 1
    created = value["created_at"] if _is_stamp(value.get("created_at")) else now
    record: dict[str, Any] = {"from": source, "sha256": digest, "at": now}
    if _is_stamp(value.get("updated_at")):
        record["saved_before"] = value["updated_at"]
    conversation = Conversation(
        id="", title=_title(value.get("title"), first, left), server=_line(value.get("server"), MAX_SERVER_NAME, left)
        or "unknown", created_at=created, updated_at=now, messages=kept,
        routes=[_route(r, left) for r in (routes if isinstance(routes, list) else [])[:answers]],
        private=value.get("private") not in (None, False), memory=None, tags=valid_tags(value.get("tags")),
        imported=record)
    return conversation, +left  # only the counts above zero


def left_out_words(left: Counter[str]) -> str | None:
    """What an import left out, in words, or None when nothing was."""
    parts = []
    for kind, many in ((SYSTEM_PROMPT, "system prompts"), (TOOL_OUTPUT, "tool outputs"),
                       (OTHER_MESSAGE, "messages of other kinds"), (MESSAGE_FIELD, "other parts of messages")):
        if left[kind]:
            parts.append(counted(left[kind], kind, many))
    if left[CONTROL_CHARACTER]:
        parts.append(counted(left[CONTROL_CHARACTER], "control character", "control characters")
                     + " (they could change what the terminal shows)")
    if left[MEMORY_CHOICE]:
        parts.append(f"the choice of documents from document memory ({counted(left[MEMORY_CHOICE], 'conversation')}"
                     "; choose this computer's documents with asble remote chat --resume ID --memory)")
    return "; ".join(parts) if parts else None


# ------------------------------------------------------------------------------------------- reading the file
def _read(path: Path) -> tuple[list[_Found], bool]:
    """The conversations in ``path``, and whether it is an export archive."""
    try:
        info = path.stat()
    except OSError as exc:
        raise PlatformError(f"cannot read {path}: {exc.strerror or exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise PlatformError(f"{path} is not a file")
    try:
        with path.open("rb") as handle:
            head = handle.read(len(_ZIP))
            if head == _ZIP:
                return _archive(path, info.st_size), True
            if info.st_size > MAX_CONVERSATION_BYTES:
                raise PlatformError(f"{path} is {_mb(info.st_size)}; a conversation to import is at most "
                                    f"{_mb(MAX_CONVERSATION_BYTES)} (an archive of export --all can be larger)")
            data = head + handle.read(MAX_CONVERSATION_BYTES + 1 - len(head))
    except OSError as exc:
        raise PlatformError(f"cannot read {path}: {exc.strerror or exc}") from exc
    if len(data) > MAX_CONVERSATION_BYTES:
        raise PlatformError(f"{path} grew past {_mb(MAX_CONVERSATION_BYTES)} while it was read")
    return [_parse(path.name, data)], False


def _archive(path: Path, size: int) -> list[_Found]:
    if size > MAX_ARCHIVE_FILE_BYTES:
        raise PlatformError(f"{path} is {_mb(size)}; an archive to import is at most {_mb(MAX_ARCHIVE_FILE_BYTES)}")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ARCHIVE_ENTRIES:
                raise PlatformError(f"{path} holds {len(entries)} files; an archive to import holds at most "
                                    f"{MAX_ARCHIVE_ENTRIES}")
            listed = _manifest(archive, path)
            wanted = [entry for entry in entries if _ENTRY.match(entry.filename)]
            if len(wanted) > MAX_ARCHIVE_CONVERSATIONS:
                raise PlatformError(f"{path} holds {len(wanted)} conversations; at most "
                                    f"{MAX_ARCHIVE_CONVERSATIONS} are imported from one archive")
            budget = MAX_ARCHIVE_BYTES
            found = []
            for entry in wanted:
                where = f"{path.name}: {entry.filename}"
                expected = listed.get(entry.filename)
                if expected is None:
                    found.append(_Found(where, reason="it is not in the archive's list of files"))
                    continue
                size_listed, digest_listed = expected
                if max(size_listed, entry.file_size) > MAX_CONVERSATION_BYTES:
                    found.append(_Found(where, reason=f"it is larger than {_mb(MAX_CONVERSATION_BYTES)}"))
                    continue
                if size_listed > budget:
                    found.append(_Found(where, reason=f"the conversations read from this archive came to "
                                                      f"{_mb(MAX_ARCHIVE_BYTES)}, the most read from one archive"))
                    continue
                try:
                    data = _member(archive, entry, MAX_CONVERSATION_BYTES)
                except Refused as exc:
                    found.append(_Found(where, reason=str(exc)))
                    continue
                budget -= len(data)
                if len(data) != size_listed or hashlib.sha256(data).hexdigest() != digest_listed:
                    found.append(_Found(where, reason="it does not match the archive's list of files (the archive "
                                                      "is damaged, or this file was changed after it was written)"))
                    continue
                found.append(_parse(where, data))
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, OSError, ValueError) as exc:
        raise PlatformError(f"{path} cannot be read as a zip archive: {exc}") from exc
    return found


def _manifest(archive: zipfile.ZipFile, path: Path) -> dict[str, tuple[int, str]]:
    """The archive's list of files (path: size, SHA-256), written by ``asble conversations export --all``."""
    try:
        entry = archive.getinfo(MANIFEST)
    except KeyError:
        raise PlatformError(f"{path} is not an archive of asble conversations export --all (it has no "
                            f"{MANIFEST})") from None
    try:
        info = json.loads(_member(archive, entry, MAX_MANIFEST_BYTES).decode("utf-8"))
    except (Refused, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise PlatformError(f"the list of files in {path} ({MANIFEST}) cannot be read: {exc}") from exc
    if not isinstance(info, dict) or info.get("format") != EXPORT_FORMAT:
        found = info.get("format") if isinstance(info, dict) else None
        raise PlatformError(f"{path} is an archive in format {found!r}; this version of Asble imports "
                            f"{EXPORT_FORMAT!r}")
    files: dict[str, tuple[int, str]] = {}
    listed = info.get("files")
    for item in listed if isinstance(listed, list) else []:
        if (isinstance(item, dict) and isinstance(item.get("path"), str) and type(item.get("bytes")) is int
                and isinstance(item.get("sha256"), str)):
            files[item["path"]] = (item["bytes"], item["sha256"])
    return files


def _member(archive: zipfile.ZipFile, entry: zipfile.ZipInfo, limit: int) -> bytes:
    """An archive member's bytes, at most ``limit`` (its checksum is checked as it is read to the end)."""
    try:
        with archive.open(entry) as stream:
            data = stream.read(limit + 1)
    except (zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError, EOFError, OSError, ValueError) as exc:
        raise Refused(f"it cannot be read from the archive: {exc}") from exc
    if len(data) > limit:
        raise Refused(f"it is larger than {_mb(limit)}")
    return data


def _parse(where: str, data: bytes) -> _Found:
    digest = hashlib.sha256(data).hexdigest()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return _Found(where, digest, reason="it is not UTF-8 text")
    if text.lstrip().startswith("#"):
        return _Found(where, digest, reason=_MARKDOWN)
    try:
        value = json.loads(text)
    except (ValueError, RecursionError) as exc:
        return _Found(where, digest, reason=f"it is not JSON ({str(exc)[:120]})")
    return _Found(where, digest, value=value)


# ------------------------------------------------------------------------------------------- the conversation
def _without_controls(text: str) -> tuple[str, int]:
    """``text`` without control characters (tabs and line breaks stay; a CR LF line break becomes LF)."""
    text = text.replace("\r\n", "\n")
    cleaned, removed = _CONTROL.subn("", text)
    return cleaned, removed


def _line(value: Any, limit: int, left: Counter[str]) -> str:
    """A short text on one line: control characters removed (and counted), at most ``limit`` characters."""
    if not isinstance(value, str):
        return ""
    text, removed = _without_controls(value)
    left[CONTROL_CHARACTER] += removed
    return " ".join(text.split())[:limit]


def _title(value: Any, first_question: str, left: Counter[str]) -> str:
    """The title kept: on one line, without control or format characters, at most ``MAX_TITLE`` characters;
    a conversation without one is titled after its first question, as the chat titles one."""
    text = value if isinstance(value, str) else ""
    left[CONTROL_CHARACTER] += len(_CONTROL.findall(text))
    title = " ".join("".join(ch for ch in text if not unicodedata.category(ch).startswith("C")).split())
    if not title or title == "Conversation":
        line = next((ln for ln in first_question.strip().splitlines() if ln.strip()), "")
        title = " ".join("".join(ch for ch in line if not unicodedata.category(ch).startswith("C")).split())[:60]
    return title[:MAX_TITLE] or "Conversation"


def _route(value: Any, left: Counter[str]) -> dict[str, Any]:
    """An answer's route (where it ran, which model wrote it): shown, never acted on.  Only short names with
    plain values are kept."""
    if not isinstance(value, dict):
        return {}
    route: dict[str, Any] = {}
    for key, item in list(value.items())[:MAX_ROUTE_KEYS]:
        if not (isinstance(key, str) and _KEY.match(key)):
            continue
        if (item is None or isinstance(item, bool) or (isinstance(item, int) and abs(item) < 2 ** 53)
                or (isinstance(item, float) and abs(item) < 1e300)):
            route[key] = item
        elif isinstance(item, str):
            route[key] = _line(item, MAX_ROUTE_TEXT, left)
        elif isinstance(item, list) and all(isinstance(x, str) for x in item):
            route[key] = [_line(x, MAX_ROUTE_TEXT, left) for x in item[:MAX_ROUTE_LIST]]
    return route


def _is_stamp(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        time.strptime(value, _STAMP)
    except ValueError:
        return False
    return True


def _kept(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` as an import keeps them: the questions and answers, without control characters."""
    return [{"role": m.get("role"), "content": _without_controls(m["content"])[0]} for m in messages
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]


def _messages_here(store: ConversationStore, conversation_id: str,
                   planned: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]] | None:
    """The messages saved under ``conversation_id`` (by this import, or before it), or None when the id is
    free.  A file there that cannot be read counts as other messages: it is never replaced."""
    if conversation_id in planned:
        return planned[conversation_id]
    if not store.exists(conversation_id):
        return None
    try:
        return store.get(conversation_id).messages
    except (PlatformError, TypeError, ValueError):
        return [{"role": "unreadable", "content": ""}]  # kept as nothing, so it matches no import (each has a question)


def _new_id(store: ConversationStore, created_at: str, planned: dict[str, list[dict[str, Any]]]) -> str:
    """A free id that starts, as every id does, with the conversation's creation time."""
    start = time.strftime("%Y%m%d-%H%M%S", time.strptime(created_at, _STAMP))
    for _ in range(50):
        candidate = f"{start}-{secrets.token_hex(3)}"
        if candidate not in planned and not store.exists(candidate):
            return candidate
    raise PlatformError(f"no free conversation id starting {start} was found; nothing more was imported")


def _mb(size: int) -> str:
    return f"{size / (1024 * 1024):.0f} MB" if size >= 1024 * 1024 else f"{size / 1024:.0f} KB"
