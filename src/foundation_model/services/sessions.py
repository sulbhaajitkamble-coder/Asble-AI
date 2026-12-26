"""Saved conversations: the transcripts of ``asble remote chat``, kept on this computer only.

Each conversation is one JSON file in ``sessions/`` (0600): the messages, and for every answer the
server's report of where it ran and which model wrote it.  Nothing here is sent anywhere.
"""

from __future__ import annotations

import calendar
import json
import re
import secrets
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.services.paths import Home, PlatformError, as_dict, read_json, write_json

__all__ = ["KEEP_SETTING", "MAX_KEEP_DAYS", "Conversation", "ConversationStore", "keep_days", "set_keep_days"]

_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
KEEP_SETTING = "conversations_keep_days"  # in the model store's settings.json; absent: conversations are kept
MAX_KEEP_DAYS = 3650
_DAY = 86_400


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

    def markdown(self) -> str:
        uses = ""
        if self.memory == "all":
            uses = " Passages from every document in memory went with the questions."
        elif isinstance(self.memory, list):
            uses = f" Passages from these documents in memory went with the questions: {', '.join(self.memory)}."
        lines = [f"# {self.title}", "", f"Server: {self.server}. Started {self.created_at}."
                 + (" Private: never sent to an external provider." if self.private else "") + uses, ""]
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
        return Conversation(**known)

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
        if not isinstance(data, dict):
            return None
        return {"id": data.get("id"), "title": data.get("title"), "server": data.get("server"),
                "updated_at": data.get("updated_at"), "messages": len(data.get("messages") or []),
                "private": bool(data.get("private"))}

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

    def recent(self) -> list[dict[str, Any]]:
        """Every saved conversation, the most recently saved first (the order ``latest`` decides by)."""
        if not self.directory.is_dir():
            return []

        def saved(path: Path) -> tuple[float, str]:
            try:
                return path.stat().st_mtime, path.stem
            except OSError:
                return 0.0, path.stem

        paths = sorted((p for p in self.directory.glob("*.json") if _ID.match(p.stem)), key=saved, reverse=True)
        rows = (self._row(path) for path in paths)
        return [row for row in rows if row is not None]

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.directory.is_dir():
            return []
        rows = (self._row(path) for path in sorted(self.directory.glob("*.json"), reverse=True)[:limit])
        return [row for row in rows if row is not None]

    def delete(self, conversation_id: str) -> None:
        path = self._path(conversation_id)
        if not path.exists():
            raise PlatformError(f"no conversation {conversation_id}")
        path.unlink()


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
