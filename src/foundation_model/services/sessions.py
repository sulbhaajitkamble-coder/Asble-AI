"""Saved conversations: the transcripts of ``asble remote chat``, kept on this computer only.

Each conversation is one JSON file in ``sessions/`` (0600): the messages, and for every answer the
server's report of where it ran and which model wrote it.  Nothing here is sent anywhere.

A conversation is titled after its first question unless it is given a title by hand
(:meth:`ConversationStore.set_title`), and it can carry tags (:meth:`ConversationStore.tag`).  Neither
change counts as a save: the conversation keeps its place in ``--resume last`` and in the clean-up.
:meth:`ConversationStore.search` finds conversations by their words, on this computer.
"""

from __future__ import annotations

import calendar
import json
import os
import re
import secrets
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.services.paths import Home, PlatformError, as_dict, read_json, write_json

__all__ = ["KEEP_SETTING", "MAX_KEEP_DAYS", "MAX_TAGS", "MAX_TITLE", "Conversation", "ConversationStore",
           "clean_tag", "clean_title", "keep_days", "set_keep_days", "valid_tags"]

_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
KEEP_SETTING = "conversations_keep_days"  # in the model store's settings.json; absent: conversations are kept
MAX_KEEP_DAYS = 3650
_DAY = 86_400
MAX_TITLE = 120
MAX_TAGS = 20
MAX_TAG = 40
_SNIPPET = 160


def clean_title(text: str) -> str:
    """A title typed by hand, on one line with single spaces: refused when empty, longer than
    :data:`MAX_TITLE` characters, or holding control characters."""
    title = " ".join(text.split())
    if not title:
        raise PlatformError('give the new title, for example: asble conversations title ID "Garden plans"')
    if len(title) > MAX_TITLE:
        raise PlatformError(f"a title has at most {MAX_TITLE} characters (this one has {len(title)})")
    if any(unicodedata.category(ch).startswith("C") for ch in title):
        raise PlatformError("a title cannot hold control characters")
    return title


def clean_tag(text: str) -> str:
    """A tag as kept: lower case, letters (of any script, with their vowel signs and accents) and digits, with
    ``.``, ``_`` or ``-`` inside, at most :data:`MAX_TAG` characters."""
    tag = unicodedata.normalize("NFC", text.strip().casefold())
    if not (tag and len(tag) <= MAX_TAG and unicodedata.category(tag[0])[0] in "LN"
            and all(unicodedata.category(ch)[0] in "LNM" or ch in "._-" for ch in tag)):
        raise PlatformError(f"{text!r} is not a tag: a tag is one word of letters and digits, with '.', '_' or '-' "
                            f"inside it, at most {MAX_TAG} characters (for example garden or work-2027)")
    return tag


def keep_days(home: Home) -> int | None:
    """After how many days without being saved a conversation is deleted automatically, or None (the
    default: conversations are kept until they are deleted)."""
    value = home.store.load_settings().get(KEEP_SETTING)
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= MAX_KEEP_DAYS:
        return value
    return None


def set_keep_days(home: Home, days: int | None) -> None:
    """Turn the automatic clean-up on for ``days`` days, or off with None."""
    if days is not None and not 1 <= days <= MAX_KEEP_DAYS:
        raise PlatformError(f"conversations can be kept 1 to {MAX_KEEP_DAYS} days, or without a limit (off)")
    settings = home.store.load_settings()
    if days is None:
        settings.pop(KEEP_SETTING, None)
    else:
        settings[KEEP_SETTING] = days
    home.store.save_settings(settings)


@dataclass
class Conversation:
    id: str
    title: str
    server: str
    created_at: str
    updated_at: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    routes: list[dict[str, Any]] = field(default_factory=list)  # one per answer, from the server
    private: bool = False  # never sent to an external provider; once private, it stays private
    # Passages from document memory: None (none), "all", or the files and document ids it may use
    memory: str | list[str] | None = None
    tags: list[str] = field(default_factory=list)
    # Set by ``asble conversations import``: the file it came from, that file's SHA-256, when it was imported,
    # and when it was last saved before (``saved_before``); None for a conversation started here
    imported: dict[str, Any] | None = None

    def markdown(self) -> str:
        uses = ""
        if self.memory == "all":
            uses = " Passages from every document in memory went with the questions."
        elif isinstance(self.memory, list):
            uses = f" Passages from these documents in memory went with the questions: {', '.join(self.memory)}."
        tags = f" Tags: {', '.join(self.tags)}." if self.tags else ""
        imported = (f" Imported from {self.imported.get('from')} on {self.imported.get('at')}."
                    if isinstance(self.imported, dict) else "")
        lines = [f"# {self.title}", "", f"Server: {self.server}. Started {self.created_at}."
                 + (" Private: never sent to an external provider." if self.private else "") + uses + tags + imported,
                 ""]
        answers = iter(self.routes)
        for message in self.messages:
            role = message.get("role")
            if role == "system":
                lines += ["**System prompt:** " + str(message.get("content", "")), ""]
            elif role == "user":
                lines += ["## You", "", str(message.get("content", "")).strip(), ""]
            else:
                route = next(answers, {})
                label = f"{route.get('model', '?')} ({route.get('location', '?')})"
                lines += [f"## {label}", "", str(message.get("content", "")).strip(), ""]
        return "\n".join(lines).rstrip() + "\n"


class ConversationStore:
    def __init__(self, home: Home) -> None:
        self.directory = home.sessions_dir

    def _path(self, conversation_id: str) -> Path:
        if not _ID.match(conversation_id):
            raise PlatformError(f"{conversation_id!r} is not a conversation id (asble conversations list)")
        return self.directory / f"{conversation_id}.json"

    def new(self, server: str, title: str = "") -> Conversation:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        conversation_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
        return Conversation(id=conversation_id, title=title or "Conversation", server=server, created_at=now,
                            updated_at=now)

    def exists(self, conversation_id: str) -> bool:
        """Whether a conversation is saved under this id (a file or a link of that name counts)."""
        path = self._path(conversation_id)
        return path.exists() or path.is_symlink()

    def save(self, conversation: Conversation) -> Path:
        conversation.updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if conversation.title == "Conversation":
            first = next((m.get("content") for m in conversation.messages if m.get("role") == "user"), None)
            if isinstance(first, str) and first.strip():
                conversation.title = first.strip().splitlines()[0][:60]
        path = self._path(conversation.id)
        write_json(path, asdict(conversation), private=True)
        return path

    def get(self, conversation_id: str) -> Conversation:
        data = as_dict(read_json(self._path(conversation_id), None))
        if not data:
            raise PlatformError(f"no conversation {conversation_id}")
        known = {k: data[k] for k in Conversation.__dataclass_fields__ if k in data}
        memory = known.get("memory")
        if not (memory is None or memory == "all"
                or (isinstance(memory, list) and memory and all(isinstance(m, str) for m in memory))):
            known["memory"] = None  # not a choice this version wrote: no passages rather than a guess
        known["tags"] = valid_tags(known.get("tags"))
        if not isinstance(known.get("imported"), dict):
            known["imported"] = None
        return Conversation(**known)

    def _keep_time(self, conversation: Conversation) -> Path:
        """Write ``conversation`` as it is, keeping its file's time and ``updated_at``: a new title or tag is
        not a save, so the conversation keeps its place in ``--resume last`` and in the clean-up."""
        path = self._path(conversation.id)
        before = path.stat()
        write_json(path, asdict(conversation), private=True)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        return path

    def set_title(self, conversation_id: str, title: str) -> Conversation:
        """Give a saved conversation a title by hand (it is then never replaced by its first question)."""
        conversation = self.get(conversation_id)
        conversation.title = clean_title(title)
        self._keep_time(conversation)
        return conversation

    def tag(self, conversation_id: str, tags: Iterable[str], *, remove: bool = False) -> Conversation:
        """Add ``tags`` to a saved conversation, or with ``remove`` take them off (a tag it does not have is
        no error).  A conversation has at most :data:`MAX_TAGS` tags."""
        wanted = list(dict.fromkeys(clean_tag(tag) for tag in tags))
        if not wanted:
            raise PlatformError("name at least one tag")
        conversation = self.get(conversation_id)
        if remove:
            conversation.tags = [tag for tag in conversation.tags if tag not in wanted]
        else:
            conversation.tags = sorted(set(conversation.tags) | set(wanted))
            if len(conversation.tags) > MAX_TAGS:
                raise PlatformError(f"a conversation has at most {MAX_TAGS} tags")
        self._keep_time(conversation)
        return conversation

    def search(self, terms: Iterable[str], *, tag: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """The saved conversations that hold every one of ``terms`` in their title or messages, case and
        spacing aside (a term with spaces is a phrase), the most matches first, then the most recently saved.
        Each row says where the best match is (``where`` and the message number) with a snippet around it.
        ``tag`` keeps to the conversations with that tag.  Runs on this computer only."""
        needles = [" ".join(term.split()).casefold() for term in terms if term.strip()]
        if not needles:
            raise PlatformError('search for what? asble conversations search WORDS (quotes keep a phrase together)')
        wanted_tag = clean_tag(tag) if tag else None
        found = []
        for row, data in self._readable():
            if wanted_tag and wanted_tag not in row["tags"]:
                continue
            texts = []
            for number, message in enumerate(data.get("messages") or [], 1):
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    texts.append((_WHERE.get(str(message.get("role")), "answer"), number, message["content"]))
            title = str(data.get("title") or "")
            first = next((text for where, _, text in texts if where == "you"), "")
            if title and not first.strip().startswith(title):  # a title the first question gave is not counted twice
                texts.insert(0, ("title", 0, title))
            spaced = [(where, number, " ".join(text.split())) for where, number, text in texts]
            folded = [text.casefold() for _, _, text in spaced]
            if not all(any(needle in text for text in folded) for needle in needles):
                continue
            counts = [sum(text.count(needle) for needle in needles) for text in folded]
            kinds = [sum(1 for needle in needles if needle in text) for text in folded]
            best = max(range(len(spaced)), key=lambda i: (kinds[i], counts[i], -i))
            where, number, text = spaced[best]
            found.append({**row, "matches": sum(counts), "where": where, "message": number or None,
                          "snippet": _snippet(text, folded[best], needles)})
        found.sort(key=lambda r: -r["matches"])  # stable: equal counts keep the most recently saved first
        return found[:limit]

    def _readable(self) -> Iterable[tuple[dict[str, Any], dict[str, Any]]]:
        """Each saved conversation that can be read, the most recently saved first: its row and its data."""
        for path in self._recent_paths():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict):
                row = self._row_of(data)
                if row is not None:
                    yield row, data

    def latest(self) -> Conversation:
        """The conversation saved most recently (``asble remote chat --resume last``)."""
        paths = [p for p in self.directory.glob("*.json") if _ID.match(p.stem)] if self.directory.is_dir() else []
        if not paths:
            raise PlatformError("no saved conversation yet (asble conversations list)")
        return self.get(max(paths, key=lambda p: (p.stat().st_mtime, p.stem)).stem)

    def ids(self) -> list[str]:
        """The ids of the saved conversations, oldest first (an id starts with its creation time)."""
        if not self.directory.is_dir():
            return []
        return sorted(p.stem for p in self.directory.glob("*.json") if _ID.match(p.stem))

    @staticmethod
    def _row(path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return ConversationStore._row_of(data) if isinstance(data, dict) else None

    @staticmethod
    def _row_of(data: dict[str, Any]) -> dict[str, Any] | None:
        messages = data.get("messages")
        return {"id": data.get("id"), "title": data.get("title"), "server": data.get("server"),
                "updated_at": data.get("updated_at"), "messages": len(messages) if isinstance(messages, list) else 0,
                "private": bool(data.get("private")), "tags": valid_tags(data.get("tags")),
                "imported": isinstance(data.get("imported"), dict)}

    def older_than(self, days: float, *, now: float | None = None) -> list[dict[str, Any]]:
        """The conversations last saved ``days`` days ago or earlier, oldest first.  The time is the one
        the conversation records (``updated_at``), else its file's; a linked file is left out."""
        cutoff = (now if now is not None else time.time()) - days * _DAY
        found = []
        for conversation_id in self.ids():
            path = self.directory / f"{conversation_id}.json"
            if path.is_symlink() or not path.is_file():
                continue
            row = self._row(path) or {"id": conversation_id, "title": None, "server": None, "updated_at": None,
                                      "messages": 0, "private": False, "unreadable": True}
            saved = _saved_at(path, row.get("updated_at"))
            if saved is not None and saved <= cutoff:
                found.append({**row, "id": conversation_id, "saved_at": saved})
        return sorted(found, key=lambda r: (r["saved_at"], r["id"]))

    def clean(self, days: float, *, now: float | None = None, spare: Iterable[str] = ()) -> list[dict[str, Any]]:
        """Delete the conversations ``older_than(days)``, except the ids in ``spare``, and return them."""
        spared = set(spare)
        removed = []
        for row in self.older_than(days, now=now):
            if row["id"] in spared:
                continue
            try:
                (self.directory / f"{row['id']}.json").unlink()
            except FileNotFoundError:
                continue
            removed.append(row)
        return removed

    def _recent_paths(self) -> list[Path]:
        """The saved conversations' files, the most recently saved first (the order ``latest`` decides by)."""
        if not self.directory.is_dir():
            return []

        def saved(path: Path) -> tuple[float, str]:
            try:
                return path.stat().st_mtime, path.stem
            except OSError:
                return 0.0, path.stem

        return sorted((p for p in self.directory.glob("*.json") if _ID.match(p.stem)), key=saved, reverse=True)

    def recent(self) -> list[dict[str, Any]]:
        """Every saved conversation, the most recently saved first (the order ``latest`` decides by)."""
        rows = (self._row(path) for path in self._recent_paths())
        return [row for row in rows if row is not None]

    def list(self, limit: int = 50, *, tag: str | None = None) -> list[dict[str, Any]]:
        """The newest conversations (by id, so by when they were started); ``tag`` keeps to those with it."""
        if not self.directory.is_dir():
            return []
        wanted = clean_tag(tag) if tag else None
        rows = []
        for path in sorted(self.directory.glob("*.json"), reverse=True):
            row = self._row(path)
            if row is not None and (wanted is None or wanted in row["tags"]):
                rows.append(row)
                if len(rows) >= limit:
                    break
        return rows

    def delete(self, conversation_id: str) -> None:
        path = self._path(conversation_id)
        if not path.exists():
            raise PlatformError(f"no conversation {conversation_id}")
        path.unlink()


_WHERE = {"user": "you", "assistant": "answer", "system": "system prompt", "tool": "tool output"}


def valid_tags(value: Any) -> list[str]:
    """The valid tags of a saved value, sorted; anything else is left out rather than guessed at."""
    if not isinstance(value, list):
        return []
    tags = set()
    for item in value:
        if isinstance(item, str):
            try:
                tags.add(clean_tag(item))
            except PlatformError:
                continue
    return sorted(tags)[:MAX_TAGS]


def _snippet(text: str, folded: str, needles: list[str]) -> str:
    """About :data:`_SNIPPET` characters of ``text`` around the first of ``needles`` in it."""
    if len(folded) != len(text):  # a letter whose lower case is longer: positions would not match
        position = 0
    else:
        position = min((folded.find(needle) for needle in needles if needle in folded), default=0)
    start = max(0, min(position - _SNIPPET // 3, len(text) - _SNIPPET))
    end = min(len(text), start + _SNIPPET)
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")


def _saved_at(path: Path, stamp: Any) -> float | None:
    """When a conversation was last saved, in Unix seconds: its own record, else its file's time."""
    if isinstance(stamp, str):
        try:
            return float(calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")))
        except ValueError:
            pass
    try:
        return path.stat().st_mtime
    except OSError:
        return None
