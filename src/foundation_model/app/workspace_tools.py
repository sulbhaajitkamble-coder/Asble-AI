"""File tools for coding mode: the model can ask to list, read and search the workspace's files.

They exist only in coding mode (``asble code FOLDER``) with tools on, and they keep coding mode's
boundary (:class:`~foundation_model.app.workspace.Workspace`): nothing outside the folder, no link
that leads out of it, never a file that usually holds secrets (``.env``, keys, credentials), and
never version-control data (``.git`` can hold a token in a remote's address).  A search does not
walk into dependency or build folders.  The tools only read.  Like every tool in the chat, each
call is shown and runs only after the owner says yes; a call these rules refuse is refused before
anyone is asked.  The audit log records the tool and the decision but never the path or the text,
and what the tools return goes to the model as untrusted text.

Each tool is bounded: a file is read up to 2 MB and returned at most 400 lines (16,000 characters)
at a time; a listing or a search looks at most at 5,000 files, a search reads files of up to 1 MB
(64 MB in all), and both stop after 8 seconds.  The search is for plain text, not a regular
expression, so no pattern can make it run away.

On Linux each call runs in a process of its own (``services/tool_runner.py``), in the sandbox that
plugins and ``/run`` use (``services/sandbox.py``): it can read the workspace folder and Python's own
files, change nothing and use no network.  So the folder's limit holds in the kernel too: even a link
swapped while a call runs, or a mistake in the rules above, cannot lead a tool to a file outside the
folder; and a call over its time limit is stopped, not left running.  Where no sandbox can be made
(macOS, Windows, a kernel without Landlock), the calls run in the chat's own process, with the same
rules and limits.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foundation_model.app.workspace import SECRET_DIRS, SKIPPED_DIRS, Workspace, WorkspaceError
from foundation_model.core.errors import ToolError, ToolPermissionError, ToolTimeoutError, ToolValidationError

if TYPE_CHECKING:
    from foundation_model.tools.schemas import ToolSpec

__all__ = ["LIST_LIMIT", "MAX_READ_BYTES", "MAX_RESULT_CHARS", "READ_LINES", "TIMEOUT_SECONDS", "TOOLS", "VCS_DIRS",
           "WALK_MAX_FILES", "ToolProcessError", "list_files", "read_file", "run_tool", "sandbox_request",
           "search_files", "workspace_tools"]

MAX_READ_BYTES = 2 * 1024 * 1024
READ_LINES = 400  # lines returned by one read_file call, unless it asks for fewer
MAX_RESULT_CHARS = 16_000
LIST_LIMIT = 200  # files named by one list_files call
WALK_MAX_FILES = 5_000  # files one listing or search looks at
WALK_SECONDS = 8.0  # a listing or search stops itself before the tool's 10-second limit
SEARCH_MAX_FILE_BYTES = 1024 * 1024
SEARCH_MAX_TOTAL_BYTES = 64 * 1024 * 1024
SEARCH_LINE_CHARS = 200
VCS_DIRS = frozenset({".git", ".hg", ".svn"})
TIMEOUT_SECONDS = 10.0  # each call's limit; the walk stops itself before it, and a sandboxed call is stopped at it
_PATH = {"type": "string", "minLength": 1, "maxLength": 1024}
_RUNNER = Path(__file__).resolve().parents[1] / "services" / "tool_runner.py"
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_STOP_EARLY = 0.5  # a sandboxed call is stopped this much before the dispatcher's own limit
_ERRORS: dict[str, type[ToolError]] = {cls.__name__: cls for cls in (ToolPermissionError, ToolValidationError,
                                                                      ToolTimeoutError)}


# ---------------------------------------------------------------------------------- the rules
def _inside(workspace: Workspace, given: str) -> Path:
    """``given`` as a path inside the workspace (links followed), never in version-control data."""
    try:
        path = workspace.resolve(given)
    except WorkspaceError as exc:
        raise ToolPermissionError(str(exc)) from None
    if VCS_DIRS & set(path.relative_to(workspace.root).parts):
        raise ToolPermissionError("coding mode's file tools do not open version-control data (.git can hold "
                                  "credentials in a remote's address)")
    return path


def _folder(workspace: Workspace, folder: str) -> Path:
    start = _inside(workspace, folder)
    if any(part.lower() in SECRET_DIRS for part in start.relative_to(workspace.root).parts):
        raise ToolPermissionError(f"{workspace.relative(start)} usually holds secrets (keys, logins), so coding mode "
                                  "does not open it")
    if not start.is_dir():
        raise ToolValidationError(f"{folder} is not a folder in the workspace")
    return start


def _file(workspace: Workspace, path: str) -> Path:
    file = _inside(workspace, path)
    if workspace.is_secret(file):
        raise ToolPermissionError(f"{workspace.relative(file)} usually holds secrets (keys, tokens, passwords), so "
                                  "coding mode does not read it")
    if not file.is_file():
        raise ToolValidationError(f"{path} is not a file in the workspace")
    return file


def _text(path: Path, shown: str) -> str:
    """The text of a workspace file that may be read, or a clear refusal."""
    size = path.stat().st_size
    if size > MAX_READ_BYTES:
        raise ToolValidationError(f"{shown} is {size / 1024 / 1024:.1f} MB; files up to "
                                  f"{MAX_READ_BYTES // 1024 // 1024} MB can be read")
    data = path.read_bytes()
    if b"\x00" in data[:8192]:
        raise ToolValidationError(f"{shown} looks like a binary file, not text")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ToolValidationError(f"{shown} is not UTF-8 text") from None


class _Walk:
    """The files under a folder, in order: dependency, build, version-control and secret folders are
    not entered and links to folders are not followed.  Stops at ``WALK_MAX_FILES`` or after
    ``WALK_SECONDS``; ``stopped`` then says why."""

    def __init__(self, start: Path) -> None:
        self.start = start
        self.seen = 0
        self.stopped = ""

    def __iter__(self) -> Iterator[Path]:
        deadline = time.monotonic() + WALK_SECONDS
        for current, dirs, files in os.walk(self.start):
            dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS and d not in VCS_DIRS
                             and d.lower() not in SECRET_DIRS)
            for name in sorted(files):
                if self.seen >= WALK_MAX_FILES:
                    self.stopped = f"stopped after {WALK_MAX_FILES} files"
                elif time.monotonic() > deadline:
                    self.stopped = f"stopped after {WALK_SECONDS:g} seconds"
                if self.stopped:
                    return
                self.seen += 1
                yield Path(current) / name


def _unreadable(workspace: Workspace, path: Path) -> tuple[str | None, Path | None]:
    """``(why a listed file is not read or None, where it really is)``: ``outside`` for a link that
    leads out of the workspace, ``secret`` for a file that holds secrets or leads into them."""
    try:
        real = workspace.resolve(path)
    except WorkspaceError:
        return "outside", None
    if workspace.is_secret(path) or workspace.is_secret(real) or VCS_DIRS & set(real.relative_to(workspace.root).parts):
        return "secret", real
    return None, real


_MARKS = {"outside": "  (a link that leads outside the folder: not readable)",
          "secret": "  (usually holds secrets: not readable)", None: ""}


def _size(size: int) -> str:
    if size < 1024:
        return f"{size} bytes"
    return f"{size / 1024:.1f} KB" if size < 1024 * 1024 else f"{size / 1024 / 1024:.1f} MB"


def _plural(count: int, word: str, many: str | None = None) -> str:
    return f"{count} {word if count == 1 else many or word + 's'}"


# ---------------------------------------------------------------------------------- the tools
def list_files(workspace: Workspace, folder: str = ".") -> str:
    start = _folder(workspace, folder)
    walk = _Walk(start)
    rows: list[str] = []
    for path in walk:
        if len(rows) < LIST_LIMIT:
            try:
                size = path.lstat().st_size
            except OSError:
                continue
            rows.append(f"{workspace.relative(path)}  {_size(size)}{_MARKS[_unreadable(workspace, path)[0]]}")
    total = f"more than {walk.seen} files" if walk.stopped else _plural(walk.seen, "file")
    shown = f", the first {len(rows)} shown" if walk.seen > len(rows) or walk.stopped else ""
    notes = [f"the listing {walk.stopped}"] if walk.stopped else []
    notes.append("dependency, build, version-control and secret folders are not listed")
    return "\n".join([f"{workspace.relative(start)}: {total}{shown} ({'; '.join(notes)})", *rows])


def read_file(workspace: Workspace, path: str, start_line: int = 1, max_lines: int = READ_LINES) -> str:
    file = _file(workspace, path)
    shown = workspace.relative(file)
    lines = _text(file, shown).splitlines()
    if not lines:
        return f"{shown} is empty."
    if start_line > len(lines):
        raise ToolValidationError(f"{shown} has {len(lines)} lines; start_line {start_line} is past its end")
    first = start_line - 1
    chunk: list[str] = []
    used = 0
    for line in lines[first:first + max_lines]:
        if chunk and used + len(line) + 1 > MAX_RESULT_CHARS:
            break
        chunk.append(line if len(line) <= MAX_RESULT_CHARS else line[:MAX_RESULT_CHARS] + " [line cut]")
        used += len(chunk[-1]) + 1
    last = first + len(chunk)
    header = f"{shown}, lines {start_line}-{last} of {len(lines)}"
    if last < len(lines):
        header += f" (read_file with start_line={last + 1} gives the next lines)"
    return header + ":\n" + "\n".join(chunk)


def search_files(workspace: Workspace, text: str, folder: str = ".", case_sensitive: bool = False,
                 max_results: int = 40) -> str:
    start = _folder(workspace, folder)
    needle = text if case_sensitive else text.lower()
    walk = _Walk(start)
    matches: list[str] = []
    searched = read_bytes = 0
    skipped = {"secret": 0, "too large": 0, "not text": 0, "outside": 0}
    stopped = ""
    for path in walk:
        if read_bytes >= SEARCH_MAX_TOTAL_BYTES:
            stopped = f"stopped after reading {_size(read_bytes)}"
            break
        why, real = _unreadable(workspace, path)  # a link that leads out of the workspace is not followed
        if why is not None or real is None:
            skipped[why or "outside"] += 1
            continue
        try:
            if not real.is_file():
                continue
            if real.stat().st_size > SEARCH_MAX_FILE_BYTES:
                skipped["too large"] += 1
                continue
            data = real.read_bytes()
        except OSError:
            continue
        searched += 1
        read_bytes += len(data)
        if b"\x00" in data[:8192]:
            skipped["not text"] += 1
            continue
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            if needle in (line if case_sensitive else line.lower()):
                cut = line.strip()
                matches.append(f"{workspace.relative(path)}:{number}: "
                               + (cut if len(cut) <= SEARCH_LINE_CHARS else cut[:SEARCH_LINE_CHARS] + "…"))
                if len(matches) >= max_results:
                    stopped = f"stopped at {_plural(max_results, 'match', 'matches')}"
                    break
        if stopped:
            break
    notes = [note for note in (stopped or walk.stopped,) if note]
    notes += [f"{count} {kind} skipped" for kind, count in skipped.items() if count]
    found = (f"{_plural(len(matches), 'match', 'matches')} for {text!r} in {_plural(searched, 'file')} under "
             f"{workspace.relative(start)}")
    return "\n".join([found + (f" ({'; '.join(notes)})" if notes else ""), *matches])


TOOLS: dict[str, Callable[..., str]] = {"list_files": list_files, "read_file": read_file, "search_files": search_files}


def run_tool(workspace: Workspace, name: str, arguments: Mapping[str, Any]) -> str:
    """Run tool ``name`` here, in this process (the tool runner calls this inside its sandbox)."""
    return TOOLS[name](workspace, **arguments)


# ---------------------------------------------------------------------------------- the sandboxed process
class ToolProcessError(RuntimeError):
    """A sandboxed call that failed for a reason other than the tool's own rules: its sandbox could
    not be set up, or its process stopped without an answer."""


def sandbox_request(workspace: Workspace, *, home: Path | None = None) -> dict[str, Any]:
    """What every sandboxed call of ``workspace``'s tools is given, besides the tool and its arguments:
    the folder (and where Asble's home is inside it), Asble's home and the user's home, and the folders
    the sandbox's check must find closed: those two homes unless they are inside the folder, and ``/``."""
    from foundation_model.services.paths import Home
    from foundation_model.services.plugin_context import within

    asble_home = Path(home or Home().root).expanduser().resolve()
    user_home = Path.home().resolve()
    closed = [str(place) for place in (asble_home, user_home) if not within(place, workspace.root)]
    return {"package_root": str(_PACKAGE_ROOT), "root": str(workspace.root), "home_inside": list(workspace.home_inside),
            "asble_home": str(asble_home), "user_home": str(user_home), "closed": [*closed, "/"]}


def _environment() -> dict[str, str]:
    """The tool process's environment: where programs and the home folder are, and the locale; no
    credential the chat's environment may hold."""
    keep = {name: os.environ[name] for name in ("LANG", "LC_ALL", "LC_CTYPE") if name in os.environ}
    return {"PATH": os.environ.get("PATH", os.defpath), "HOME": os.environ.get("HOME", str(Path.home())), **keep}


def _in_sandbox(base: Mapping[str, Any], name: str, /, **arguments: Any) -> str:
    """Run tool ``name`` with ``arguments`` in a sandboxed process of its own and return its text, or
    raise what the tool raised there."""
    request = json.dumps({**base, "tool": name, "arguments": arguments}).encode("ascii")
    limit = TIMEOUT_SECONDS - _STOP_EARLY
    utf8 = ["-X", "utf8"] if sys.flags.utf8_mode else []
    try:
        done = subprocess.run([sys.executable, "-I", "-B", *utf8, str(_RUNNER)], input=request, capture_output=True,
                              timeout=limit, env=_environment(), cwd=base["root"], check=False)
    except subprocess.TimeoutExpired:
        raise ToolTimeoutError(f"{name} was stopped after {limit:g} seconds") from None
    except OSError as exc:
        raise ToolProcessError(f"{name} could not start its sandboxed process ({exc.strerror or exc})") from None
    try:
        answer = json.loads(done.stdout.decode("utf-8"))
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        said = done.stderr.decode("utf-8", errors="replace").strip().splitlines()
        why = said[-1][:300] if said else f"exit code {done.returncode}"
        raise ToolProcessError(f"{name} stopped in its sandbox without an answer ({why})")
    if answer.get("ok") is True and isinstance(answer.get("value"), str):
        return str(answer["value"])
    message = str(answer.get("message") or f"{name} failed in its sandbox")
    raise _ERRORS.get(str(answer.get("error")), ToolProcessError)(message)


def workspace_tools(workspace: Workspace, *, home: Path | None = None, sandboxed: bool | None = None) -> list[ToolSpec]:
    """``list_files``, ``read_file`` and ``search_files`` for ``workspace``; ``home`` is ASBLE_HOME.

    With ``sandboxed`` left out, each call runs in a sandboxed process where this machine can make one
    (:func:`~foundation_model.services.sandbox.support`), and in this process where it cannot."""
    from foundation_model.services import sandbox
    from foundation_model.tools.schemas import SENSITIVE, ToolSpec

    if sandboxed is None:
        sandboxed = sandbox.support().available
    base = sandbox_request(workspace, home=home) if sandboxed else None

    def handler(name: str) -> Callable[..., str]:
        if base is None:
            return functools.partial(TOOLS[name], workspace)
        return functools.partial(_in_sandbox, base, name)

    def check_folder(folder: str = ".", **_: Any) -> None:
        _folder(workspace, folder)

    def check_file(path: str, **_: Any) -> None:
        _file(workspace, path)

    common: dict[str, Any] = {"permission": SENSITIVE, "timeout_seconds": TIMEOUT_SECONDS,
                              "max_result_chars": MAX_RESULT_CHARS + 2000, "tags": ("workspace",)}
    return [
        ToolSpec(
            name="list_files",
            description="List the files of a folder in the project (the coding-mode workspace), with their sizes.",
            parameters={"type": "object", "properties": {"folder": _PATH}, "additionalProperties": False},
            handler=handler("list_files"), check=check_folder, **common),
        ToolSpec(
            name="read_file",
            description=f"Read a text file of the project, by its path in the project; at most {READ_LINES} lines "
                        "at a time, from start_line (1 is the first line).",
            parameters={"type": "object",
                        "properties": {"path": _PATH,
                                       "start_line": {"type": "integer", "minimum": 1, "maximum": 10_000_000},
                                       "max_lines": {"type": "integer", "minimum": 1, "maximum": READ_LINES}},
                        "required": ["path"], "additionalProperties": False},
            handler=handler("read_file"), check=check_file, **common),
        ToolSpec(
            name="search_files",
            description="Find the lines that contain a text in the project's files (plain text, not a regular "
                        "expression), optionally only under one folder.",
            parameters={"type": "object",
                        "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 200},
                                       "folder": _PATH,
                                       "case_sensitive": {"type": "boolean"},
                                       "max_results": {"type": "integer", "minimum": 1, "maximum": 100}},
                        "required": ["text"], "additionalProperties": False},
            handler=handler("search_files"), check=check_folder, **common),
    ]
