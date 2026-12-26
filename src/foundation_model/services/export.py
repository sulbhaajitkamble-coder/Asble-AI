"""Export my data: what a person keeps in Asble on this computer, in one zip archive.

``asble conversations export --all`` writes a new private file (0600) holding:

    conversations/ID.json   each saved conversation, as Asble stores it
    conversations/ID.md     the same conversation to read, with the model that wrote each answer
    settings/               profiles, routing rules, providers (no tokens), servers (no keys), the
                            model store's settings, favourite models, the kill switch
    memory/                 the documents added with ``asble memory add``, as passages
    history/                what was typed in the chat, and the speeds measured with ``asble bench``
    asble-export.json       the list of files, each with its size and SHA-256
    README.txt              the same in plain words

Never in it: credentials (server keys, provider tokens), model weights, plugins, and the server's own
state (its keys, usage ledger and audit log), which ``asble backup create`` keeps.  Nothing is sent
anywhere: the archive is written on this computer.  A symbolic link is not followed.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

from foundation_model.services.paths import Home, PlatformError

__all__ = ["EXPORT_FORMAT", "NOT_INCLUDED", "counted", "default_export_name", "export_user_data"]

EXPORT_FORMAT = "asble-export-1"
NOT_INCLUDED = ("keys and tokens", "model weights", "plugins",
                "the server's own keys, usage ledger and audit log (asble backup create keeps those)")
_ENTRY_MODE = (stat.S_IFREG | 0o600) << 16  # each file in the archive: readable by its owner only


def counted(count: int, one: str, many: str | None = None) -> str:
    """``1 conversation``, ``2 conversations``."""
    return f"{count} {one if count == 1 else many or one + 's'}"


def default_export_name(now: float | None = None) -> str:
    return time.strftime("asble-export-%Y%m%d-%H%M%S.zip", time.gmtime(now if now is not None else time.time()))


def _settings(home: Home) -> list[tuple[str, Path]]:
    return [("settings/profiles.json", home.profiles_path), ("settings/router.json", home.router_path),
            ("settings/router.disabled", home.kill_switch_path), ("settings/providers.json", home.providers_path),
            ("settings/remotes.json", home.remotes_path), ("settings/store-settings.json", home.store.settings_path),
            ("settings/favorites.json", home.favorites_path)]


def _history(home: Home) -> list[tuple[str, Path]]:
    from foundation_model.app.benchmarks import history_path

    return [("history/chat-input-history", home.store.history_path),
            ("history/bench_history.jsonl", history_path(home.root))]


def _plain_file(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def _memory_files(home: Home) -> Iterator[tuple[str, Path]]:
    directory = home.root / "memory"
    if not directory.is_dir() or directory.is_symlink():
        return
    for root, folders, names in os.walk(directory):  # a linked folder is listed but not entered
        folders.sort()
        for name in sorted(names):
            path = Path(root) / name
            if _plain_file(path):
                yield "memory/" + path.relative_to(directory).as_posix(), path


def _entry(name: str, when: tuple[int, int, int, int, int, int]) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=when)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = _ENTRY_MODE
    return info


class _Writer:
    """Adds files to the archive and keeps the list of what was added."""

    def __init__(self, archive: zipfile.ZipFile) -> None:
        self.archive = archive
        self.when = time.localtime()[:6]
        self.files: list[dict[str, Any]] = []

    def add_bytes(self, name: str, data: bytes) -> None:
        self.archive.writestr(_entry(name, self.when), data)
        self.files.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})

    def add_file(self, name: str, path: Path) -> None:
        digest, size = hashlib.sha256(), 0
        with path.open("rb") as source, self.archive.open(_entry(name, self.when), "w", force_zip64=True) as sink:
            for block in iter(lambda: source.read(1 << 20), b""):
                digest.update(block)
                sink.write(block)
                size += len(block)
        self.files.append({"path": name, "bytes": size, "sha256": digest.hexdigest()})


def _readme(created: str, counts: dict[str, int]) -> str:
    return "\n".join([
        f"Your Asble data, exported {created} (UTC).",
        "",
        f"conversations/     {counted(counts['conversations'], 'saved conversation')}, each twice: as JSON (as "
        "Asble stores it) and as Markdown (to read)",
        "settings/          your profiles, routing rules, providers and servers (without keys or tokens)",
        "memory/            the documents you added to memory, split into passages",
        "history/           what you typed in the chat, and the speeds you measured",
        "asble-export.json  the list of files, each with its size and SHA-256 checksum",
        "",
        "Not included: " + "; ".join(NOT_INCLUDED) + ".",
        "",
        "The conversations are as you wrote them: keep this file private.",
        "",
    ])


def _new_private_file(path: Path) -> IO[bytes]:
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def export_user_data(home: Home, target: Path) -> dict[str, Any]:
    """Write the archive to ``target`` (a folder gets a dated name inside it) and say what is in it.
    An existing file is never replaced, and an archive cut short by an error is removed."""
    from foundation_model.services.sessions import ConversationStore
    from foundation_model.services.storage import file_sha256

    target = Path(target).expanduser()
    if target.is_dir():
        target = target / default_export_name()
    if target.exists() or target.is_symlink():
        raise PlatformError(f"{target} exists; nothing was written")
    if not target.parent.is_dir():
        raise PlatformError(f"the folder {target.parent} does not exist; nothing was written")
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    store = ConversationStore(home)
    counts = {"conversations": 0, "settings": 0, "memory": 0, "history": 0}
    unreadable: list[str] = []
    try:
        raw = _new_private_file(target)
    except FileExistsError as exc:  # it appeared since the check: it is someone else's, and stays
        raise PlatformError(f"{target} exists; nothing was written") from exc
    try:
        with raw, zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as archive:
            writer = _Writer(archive)
            for conversation_id in store.ids():
                path = home.sessions_dir / f"{conversation_id}.json"
                if not _plain_file(path):
                    continue
                writer.add_file(f"conversations/{conversation_id}.json", path)
                counts["conversations"] += 1
                try:
                    writer.add_bytes(f"conversations/{conversation_id}.md",
                                     store.get(conversation_id).markdown().encode("utf-8"))
                except (PlatformError, TypeError, ValueError, AttributeError):
                    unreadable.append(conversation_id)  # its JSON is in the archive as it is
            for kind, files in (("settings", _settings(home)), ("memory", list(_memory_files(home))),
                                ("history", _history(home))):
                for name, path in files:
                    if _plain_file(path):
                        writer.add_file(name, path)
                        counts[kind] += 1
            writer.add_bytes("README.txt", _readme(created, counts).encode("utf-8"))
            info = {"format": EXPORT_FORMAT, "created_at": created, "counts": counts,
                    "unreadable_conversations": unreadable, "not_included": list(NOT_INCLUDED),
                    "files": list(writer.files)}
            writer.add_bytes("asble-export.json", (json.dumps(info, indent=2) + "\n").encode("utf-8"))
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return {"path": str(target), "bytes": target.stat().st_size, "sha256": file_sha256(target), "created_at": created,
            "counts": counts, "files": len(writer.files), "unreadable_conversations": unreadable,
            "not_included": list(NOT_INCLUDED)}
