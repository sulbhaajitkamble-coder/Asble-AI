"""What a plugin is given, what its trust covers, and which paths its sandbox may never be given.

Kept apart from :mod:`.plugins` and free of Asble's other modules (standard library only), so that
the sandboxed processes (``plugin_runner.py``, ``tool_runner.py``) start quickly and load nothing they
do not need.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ["MAX_PLUGIN_BYTES", "PLUGIN_API_VERSION", "SECRET_FOLDERS", "PluginContext", "PluginTooLarge",
           "folder_digest", "named_paths", "refusal", "resolved", "runtime_paths", "secret_warning", "within"]

# The interface docs/PLUGIN_DEVELOPMENT.md describes; a breaking change raises it.
# 2: plugins run in a sandbox; context.data_dir and context.sandboxed; "permissions" in plugin.json.
PLUGIN_API_VERSION = 2
MAX_PLUGIN_BYTES = 1_000_000

# Files and folders in the user's home that usually hold credentials: named when a plugin asks for them.
SECRET_FOLDERS = (".ssh", ".gnupg", ".aws", ".azure", ".config/gcloud", ".kube", ".docker", ".password-store",
                  ".netrc", ".git-credentials", ".pypirc")
_NEVER = ("credentials", "backups")  # in Asble's home: saved credentials, and backups (which may hold them)


@dataclass
class PluginContext:
    """What a plugin is given: where things are, and the version of this interface."""

    home: Path  # ASBLE_HOME; in the sandbox the plugin cannot read it, unless it asked for a folder in it
    plugin_dir: Path  # the plugin's own folder (read-only in the sandbox)
    api_version: int = PLUGIN_API_VERSION
    data_dir: Path | None = None  # new in version 2: a folder the plugin may write, kept between runs
    sandboxed: bool = False  # new in version 2: True when the plugin runs in its sandbox


class PluginTooLarge(ValueError):
    """The plugin's files hold more than MAX_PLUGIN_BYTES."""


def folder_digest(folder: Path) -> tuple[str, bytes]:
    """The SHA-256 that trust records, and the bytes of ``plugin.py`` as they were read for it.

    It covers the path and content of every file in ``folder`` (``__pycache__`` left out), so a
    change to any of them, a data file included, changes it."""
    digest = hashlib.sha256()
    total = 0
    code = b""
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        data = path.read_bytes()
        total += len(data)
        if total > MAX_PLUGIN_BYTES:
            raise PluginTooLarge(f"larger than {MAX_PLUGIN_BYTES} bytes")
        relative = path.relative_to(folder)
        if relative == Path("plugin.py"):
            code = data
        digest.update(str(relative).encode() + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest(), code


def within(path: Path, folder: Path) -> bool:
    """True when ``path`` is ``folder`` or inside it (both resolved)."""
    return path == folder or folder in path.parents


def refusal(path: Path, *, asble_home: Path, user_home: Path, purpose: str, who: str = "a plugin") -> str:
    """Why ``path`` (resolved) may not be given to a plugin's sandbox (or to ``who``'s), or "" when it may.

    ``purpose`` is ``named`` (a word on the plugin's command line), ``read`` or ``write`` (asked for in
    plugin.json, or given with ``--read`` or ``--write``) or ``runtime`` (Python's own files). Never
    given: the whole file system, the home folder or a folder that holds it, a folder that holds Asble's
    home, and Asble's saved credentials and backups. Nothing in Asble's home is given to change, nor by
    being named on the command line.
    """
    if path == Path(path.anchor):
        return "it is the whole file system"
    if path == user_home:
        return "it is your whole home folder"
    if within(user_home, path):
        return "it holds your home folder"
    if within(asble_home, path):
        return "it holds Asble's home, with your keys, settings and conversations"
    if within(path, asble_home):
        if any(within(path, asble_home / name) for name in _NEVER):
            return "it holds Asble's saved credentials or backups"
        if purpose == "write":
            return f"{who} may not change Asble's own files"
        if purpose == "named":
            return "it is in Asble's home; to give it anyway, add --read PATH before the plugin's name"
    return ""


def runtime_paths(*, asble_home: Path, user_home: Path) -> list[Path]:
    """The folders a sandboxed Python reads its own code from: where it imports from (the standard
    library, site-packages, Asble itself) and its own folders, which a Python it starts reads first (a
    virtual environment's pyvenv.cfg). Each one that exists, less those :func:`refusal` does not give
    (purpose ``runtime``)."""
    found: list[Path] = []
    for place in (*sys.path, sys.prefix, sys.exec_prefix, sys.base_prefix, sys.base_exec_prefix):
        path = Path(place).resolve() if place else None
        if (path is not None and path not in found and path.exists()
                and not refusal(path, asble_home=asble_home, user_home=user_home, purpose="runtime")):
            found.append(path)
    return found


def resolved(path: Path) -> Path | None:
    """``path`` with its links followed, or None when it does not exist or cannot be looked up."""
    try:
        return path.resolve() if path.exists() else None
    except (OSError, RuntimeError, ValueError):  # a loop of links, a name too long, a NUL byte
        return None


def named_paths(arguments: Sequence[str], *, asble_home: Path, user_home: Path) -> tuple[list[Path], list[str]]:
    """The files and folders named on a plugin's command line, which its sandbox lets it read, and a
    note for each that may not be given, or that is given but usually holds keys: each word, and the
    value of each ``--option=value``, that names something that exists (relative names from the
    current folder)."""
    given: list[Path] = []
    notes: list[str] = []
    for word in arguments:
        value = (word.split("=", 1)[1] if "=" in word else "") if word.startswith("-") else word
        path = resolved(Path(value)) if value else None
        if path is None:
            continue
        reason = refusal(path, asble_home=asble_home, user_home=user_home, purpose="named")
        if reason:
            notes.append(f"{value} is not given to the plugin: {reason}")
            continue
        given.append(path)
        warning = secret_warning(path, user_home)
        if warning:
            notes.append(f"{value} is given to the plugin to read: careful, {warning}")
    return given, notes


def secret_warning(path: Path, user_home: Path) -> str:
    """A warning when ``path`` is, is in or holds a place that usually keeps credentials; "" otherwise."""
    for name in SECRET_FOLDERS:
        place = user_home / name
        if within(path, place) or within(place, path):
            return f"~/{name} usually holds keys or passwords"
    return ""
