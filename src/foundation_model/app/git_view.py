"""Read-only Git view for coding mode: ``/git status`` and ``/git diff [PATH]``.

``/git`` starts the ``git`` program with fixed arguments, never with text from the model, to show the
workspace's Git state and what changed since the last commit.  It changes nothing, uses no network, and the
repository's own settings cannot make it run a program:

* ``core.fsmonitor`` is off and hooks point nowhere; ``--no-optional-locks`` keeps git from rewriting the
  index, and submodules are not entered;
* ``--no-ext-diff --no-textconv``: no external diff program and no text conversion;
* every clean, smudge and process filter that the repository's own settings define (``.git/config``, a
  worktree's settings, and the files they include) is emptied for the call.  Filters from your own settings
  (global or system, such as Git LFS's) still apply, as they would in your shell;
* every transport is refused, so a partial clone cannot fetch, and git never asks for a password;
* the git that runs is the one found on PATH, never one inside the workspace, and variables that would point
  it at another repository (``GIT_DIR``, ``GIT_WORK_TREE``, ...) are left out.

``/git status`` lists the changed files under the workspace, staged and not, with the branch.  ``/git diff``
shows the changes since the last commit, staged or not, under the workspace or one path in it.  The contents
of files that usually hold secrets (``.env``, keys, ...: the same rules as ``/file``) are never shown, only
their names.  Rows, lines, bytes and time are bounded.  Nothing is attached to the conversation: the model
does not see it.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from foundation_model.app.workspace import Workspace

__all__ = ["MAX_DIFF_LINES", "MAX_STATUS_ROWS", "GitChange", "GitDiff", "GitError", "GitStatus", "git_diff",
           "git_ignored", "git_status"]

TIMEOUT_SECONDS = 20.0
MAX_STATUS_ROWS = 200
MAX_DIFF_LINES = 2000
MAX_LINE_CHARS = 2000  # one line of a minified file can be megabytes long
MAX_OUTPUT_BYTES = 4 * 1024 * 1024
MAX_FILTERS = 100
MAX_SECRET_FILES = 500
MAX_IGNORED_BYTES = 1024 * 1024  # the names of what Git ignores, for /map
IGNORED_SECONDS = 8.0

# Settings that keep git from running what a repository names, and from the network.
_SAFE_SETTINGS = ("core.fsmonitor=false", f"core.hooksPath={os.devnull}", "core.quotePath=true",
                  "color.ui=false", "submodule.recurse=false", "protocol.allow=never",
                  *(f"protocol.{name}.allow=never" for name in ("file", "git", "ssh", "http", "https", "ext")))
# Variables that would point git at another repository, index or object store than the folder's own.
_LOCATION_VARIABLES = frozenset({"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                                 "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_NAMESPACE",
                                 "GIT_PREFIX"})
_REPOSITORY_SCOPES = frozenset({b"local", b"worktree"})  # the settings a folder brings with it
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_DIFF_OPTIONS = ("--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all", "--relative")

_STAGED = {"M": "modified", "T": "type changed", "A": "added", "D": "deleted", "R": "renamed", "C": "copied"}
_NOT_STAGED = {"M": "modified", "T": "type changed", "A": "added", "D": "deleted", "R": "renamed",
               "C": "copied"}
_CONFLICTS = {"DD": "both deleted", "AU": "added by us", "UD": "deleted by them", "UA": "added by them",
              "DU": "deleted by us", "AA": "both added", "UU": "both changed"}


class GitError(Exception):
    """Why /git could not show something: no git, not a repository, or git's own message."""


@dataclass(frozen=True)
class GitChange:
    path: str  # relative to the workspace
    staged: str  # "" when nothing of it is staged
    not_staged: str  # "" when the working copy matches what is staged
    old_path: str | None = None  # a rename's or copy's source
    secret: bool = False  # a file that usually holds secrets: /git diff never shows its contents


@dataclass(frozen=True)
class GitStatus:
    branch: str  # a sentence, such as "On branch main, up to date with origin/main."
    changes: list[GitChange]  # at most the row limit
    total: int  # every changed file under the workspace
    cut: bool = False  # git's list was longer than this reads


@dataclass(frozen=True)
class GitDiff:
    text: str  # the patch, control characters shown as "?"
    files: int  # changed files under the path, secret ones included
    more_lines: int = 0  # lines left out at the line limit
    cut: bool = False  # git's output was longer than this reads
    secret: list[str] = field(default_factory=list)  # changed files whose contents are not shown


def git_status(workspace: Workspace, *, limit: int = MAX_STATUS_ROWS) -> GitStatus:
    """The workspace's changed files (``git status``), at most ``limit`` of them, and the branch."""
    program = _program(workspace)
    prefix = _prefix(program, workspace.root)
    code, out, cut, message = _run(program, workspace.root,
                                   ["status", "--porcelain=v1", "-z", "--branch", "--untracked-files=normal",
                                    "--ignore-submodules=all", "--", "."],
                                   settings=_filter_settings(program, workspace.root))
    if code != 0 and not cut:  # a cut output stopped git early: its exit code then says nothing
        raise GitError(f"git status failed: {message or f'exit code {code}'}")
    fields = out.split(b"\0")
    if cut:
        fields = fields[:-1]  # the last one may be half a name
    branch = "On a branch Git did not name."
    changes: list[GitChange] = []
    total = 0
    items = iter(fields)
    for raw in items:
        entry = _text(raw)
        if not entry:
            continue
        if entry.startswith("## "):
            branch = _branch(entry[3:])
            continue
        state, name = entry[:2], entry[3:]
        old = _text(next(items, b"")) if "R" in state or "C" in state else None  # -z: the new name, then the old
        if state == "!!":
            continue
        total += 1
        if len(changes) >= limit:
            continue
        if state == "??":
            staged, not_staged = "", "new, not tracked"
        elif state in _CONFLICTS:
            staged, not_staged = f"conflict: {_CONFLICTS[state]}", ""
        else:
            staged, not_staged = _STAGED.get(state[0], ""), _NOT_STAGED.get(state[1], "")
        path = _inside(name, prefix)
        changes.append(GitChange(path=_printable(path), staged=staged, not_staged=not_staged,
                                 old_path=None if old is None else _printable(_inside(old, prefix, mark=True)),
                                 secret=workspace.is_secret(workspace.root / path)))
    return GitStatus(branch=branch, changes=changes, total=total, cut=cut)


def git_ignored(workspace: Workspace) -> frozenset[str] | None:
    """What Git ignores under the workspace (``.gitignore``, ``.git/info/exclude`` and your own excludes
    file), relative to it: a folder Git ignores whole ends with ``/``.  ``None`` when Git is not installed
    or the folder is not in a repository.  Git runs as for ``/git status``; a list cut at its limit is used
    as it is, and the folder's own ``.gitignore`` decides nothing but what this list holds."""
    try:
        program = _program(workspace)
        code, out, cut, _message = _run(program, workspace.root,
                                        ["ls-files", "-z", "--others", "--ignored", "--exclude-standard",
                                         "--directory", "--", "."],
                                        limit=MAX_IGNORED_BYTES, timeout=IGNORED_SECONDS)
    except GitError:
        return None
    if code != 0 and not cut:
        return None
    names = out.split(b"\0")
    if cut:
        names = names[:-1]  # the last one may be half a name
    return frozenset(_text(name) for name in names if name)


def git_diff(workspace: Workspace, path: str | None = None, *, max_lines: int = MAX_DIFF_LINES) -> GitDiff:
    """What changed since the last commit, staged or not, under the workspace or ``path`` in it; never the
    contents of a file that usually holds secrets."""
    program = _program(workspace)
    root = workspace.root
    _prefix(program, root)  # a repository, or GitError
    target = "."
    if path:
        target = workspace.relative(workspace.resolve(path))  # WorkspaceError for a path outside it
    pathspec = "." if target == "." else f":(literal){target}"
    code, _out, _cut, _message = _run(program, root, ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
                                      limit=4096)
    if code != 0:
        raise GitError("this repository has no commit yet, so there is nothing to compare with; /git status lists "
                       "its files")
    settings = _filter_settings(program, root)
    code, out, cut, message = _run(program, root, ["diff", "HEAD", *_DIFF_OPTIONS, "--name-status", "-z", "--",
                                                   pathspec], settings=settings)
    if cut:  # a file past the cut could not be checked for secrets
        raise GitError("more files changed than /git diff can check for files that hold secrets; name a file or a "
                       "folder: /git diff PATH")
    if code != 0:
        raise GitError(f"git diff failed: {message or f'exit code {code}'}")
    files, names = _changed(out, cut)
    secret = sorted({name for name in names if workspace.is_secret(root / name)})
    if len(secret) > MAX_SECRET_FILES:
        raise GitError(f"{len(secret)} changed files usually hold secrets; /git diff shows changes only when "
                       f"there are at most {MAX_SECRET_FILES} of them")
    shown = [name for name in names if name not in secret]
    if not shown:
        return GitDiff(text="", files=files, secret=[_printable(name) for name in secret])
    excluded = [f":(exclude,literal){name}" for name in secret]
    code, out, cut, message = _run(program, root, ["diff", "HEAD", *_DIFF_OPTIONS, "--", pathspec, *excluded],
                                   settings=settings)
    if code != 0 and not cut:  # a cut output stopped git early: its exit code then says nothing
        raise GitError(f"git diff failed: {message or f'exit code {code}'}")
    text = out.decode("utf-8", "replace")
    if cut:
        text = text[:text.rfind("\n") + 1]  # no half line
    lines = _printable(text.replace("\r\n", "\n")).split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    more = max(0, len(lines) - max_lines)
    shown_lines = [line if len(line) <= MAX_LINE_CHARS else
                   f"{line[:MAX_LINE_CHARS]} ... [{len(line) - MAX_LINE_CHARS} more characters]"
                   for line in lines[:max_lines]]
    return GitDiff(text="\n".join(shown_lines), files=files, more_lines=more, cut=cut,
                   secret=[_printable(name) for name in secret])


# ------------------------------------------------------------------------------------------ running git
def _program(workspace: Workspace) -> str:
    found = shutil.which("git")
    if found is None:
        raise GitError("Git is not installed (or not on PATH); /git needs it")
    program = Path(found).resolve()
    if program == workspace.root or workspace.root in program.parents:
        raise GitError(f"the git found first on PATH ({program}) is inside this workspace; /git never runs a "
                       "program from it")
    return str(program)


def _environment() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key.upper() not in _LOCATION_VARIABLES}
    # No password prompt, no index rewrite, no transport (GIT_ALLOW_PROTOCOL overrides every setting), no fetch.
    env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_ALLOW_PROTOCOL="none", GIT_NO_LAZY_FETCH="1")
    return env


def _run(program: str, root: Path, args: list[str], *, settings: list[str] | None = None,
         limit: int | None = None, timeout: float | None = None) -> tuple[int, bytes, bool, str]:
    """``(exit code, output up to limit bytes, whether it was cut, git's first message line)``."""
    limit = MAX_OUTPUT_BYTES if limit is None else limit
    timeout = TIMEOUT_SECONDS if timeout is None else timeout
    command = [program, "--no-pager", "--no-optional-locks"]
    for setting in (*_SAFE_SETTINGS, *(settings or [])):
        command += ["-c", setting]
    command += args
    with tempfile.TemporaryFile() as errors:
        try:
            process = subprocess.Popen(command, cwd=root, env=_environment(), stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=errors)
        except OSError as exc:
            raise GitError(f"git could not start: {exc}") from None
        out = bytearray()
        cut = False

        def read() -> None:
            nonlocal cut
            stream = cast(io.BufferedReader, process.stdout)  # bytes, buffered: Popen's default
            while chunk := stream.read1(65536):
                if len(out) + len(chunk) > limit:
                    out.extend(chunk[:limit - len(out)])
                    cut = True
                    return
                out.extend(chunk)

        reader = threading.Thread(target=read, name="fm-git", daemon=True)
        reader.start()
        reader.join(timeout)
        late = reader.is_alive()
        if late or cut:
            process.kill()
        reader.join(5)
        try:
            code = process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
        if process.stdout is not None:
            process.stdout.close()
        if late:
            raise GitError(f"git did not finish within {timeout:g} s (a very large folder?); nothing is shown")
        errors.seek(0)
        message = errors.read(4096).decode("utf-8", "replace")
    return code, bytes(out), cut, _first_line(message)


def _prefix(program: str, root: Path) -> str:
    """Where the workspace is inside its repository, such as ``"sub/"`` (``""`` at the top)."""
    code, out, _cut, message = _run(program, root, ["rev-parse", "--show-prefix"], limit=64 * 1024)
    if code != 0:
        if "not a git repository" in message.lower():
            raise GitError(f"{root} is not in a Git repository")
        raise GitError(f"git: {message or f'exit code {code}'}")
    return _text(out).strip("\n")


def _filter_settings(program: str, root: Path) -> list[str]:
    """Settings that empty every filter the repository's own settings define."""
    code, out, cut, _message = _run(program, root, ["config", "--list", "--show-scope", "-z"],
                                    limit=8 * 1024 * 1024)
    if code == 0 and not cut:
        fields = out.split(b"\0")
        keys = [entry.split(b"\n", 1)[0] for scope, entry in zip(fields[0::2], fields[1::2], strict=False)
                if scope in _REPOSITORY_SCOPES]
    else:  # a git older than 2.26 cannot say where a setting comes from: empty every filter
        code, out, cut, message = _run(program, root, ["config", "--list", "-z"], limit=8 * 1024 * 1024)
        if cut:
            raise GitError("this repository's Git settings are larger than /git reads (8 MB); use git in your own "
                           "terminal if you trust this folder")
        if code != 0:
            raise GitError(f"could not read the repository's Git settings: {message or f'exit code {code}'}")
        keys = [entry.split(b"\n", 1)[0] for entry in out.split(b"\0") if entry]
    drivers = set()
    for raw in keys:
        key = _text(raw)
        if key.lower().startswith("filter.") and key.count(".") >= 2:
            drivers.add(key[len("filter."):key.rindex(".")])
    if len(drivers) > MAX_FILTERS or any("=" in driver or _CONTROL.search(driver) for driver in drivers):
        raise GitError("this repository's Git settings name filters that /git cannot switch off safely; use git "
                       "in your own terminal if you trust this folder")
    settings: list[str] = []
    for driver in sorted(drivers):
        settings += [f"filter.{driver}.clean=", f"filter.{driver}.smudge=", f"filter.{driver}.process=",
                     f"filter.{driver}.required=false"]
    return settings


# --------------------------------------------------------------------------------------- reading output
def _changed(out: bytes, cut: bool) -> tuple[int, list[str]]:
    """``(changed files, every name involved)`` from ``git diff --name-status -z``."""
    fields = out.split(b"\0")
    if cut:
        fields = fields[:-1]
    files = 0
    names: list[str] = []
    index = 0
    while index < len(fields):
        state = _text(fields[index])
        if not state:
            index += 1
            continue
        width = 2 if state[:1] in ("R", "C") else 1  # a rename or copy names the old file, then the new one
        names += [_text(name) for name in fields[index + 1:index + 1 + width] if name]
        files += 1
        index += 1 + width
    return files, names


def _branch(header: str) -> str:
    header = _printable(header)
    for start in ("No commits yet on ", "Initial commit on "):
        if header.startswith(start):
            return f"On branch {header[len(start):]}, with no commits yet."
    if header.startswith("HEAD (no branch)"):
        return "Not on a branch (a detached HEAD)."
    name, _, rest = header.partition("...")
    if not rest:
        return f"On branch {name}."
    upstream, _, state = rest.partition(" [")
    state = state.rstrip("]")
    if not state:
        return f"On branch {name}, up to date with {upstream}."
    if state == "gone":
        return f"On branch {name}; its upstream {upstream} is gone."
    counts = re.sub(r"(ahead|behind) (\d+)", r"\2 \1", state)  # "ahead 1, behind 2": "1 ahead, 2 behind"
    return f"On branch {name}: {counts} compared with {upstream}."


def _inside(name: str, prefix: str, *, mark: bool = False) -> str:
    """``name`` (relative to the repository's top folder) relative to the workspace."""
    if not prefix:
        return name
    if name.startswith(prefix):
        return name[len(prefix):]
    return f"{name} (outside this folder)" if mark else name


def _text(raw: bytes) -> str:
    return raw.decode("utf-8", "surrogateescape")


def _printable(text: str) -> str:
    """``text`` with control characters (an escape sequence in a file name, say) shown as ``?``."""
    return _CONTROL.sub("?", text.encode("utf-8", "surrogateescape").decode("utf-8", "replace"))


def _first_line(message: str) -> str:
    """Git's reason: its first ``fatal:`` or ``error:`` line, else its first line."""
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    for line in lines:
        for start in ("fatal: ", "error: "):
            if line.startswith(start):
                return _printable(line[len(start):])[:300]
    return _printable(lines[0])[:300] if lines else ""
