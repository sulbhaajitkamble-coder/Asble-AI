"""Coding mode's project map (``/map [FOLDER]``): a short overview of the workspace for the model.

The map names the folders and files of the workspace (or of one folder in it) with their line counts and
languages; for a Python file it adds the first line of the module's docstring and its top-level classes
and functions, read with Python's own parser (:mod:`ast`), so no file is run or imported; for a Markdown
file, its first heading.  It is shown to you and goes with your next message, as ``/file`` does with a
file; the model sees nothing else of the folder.

It keeps coding mode's rules (:mod:`foundation_model.app.workspace`): dependency, build, version-control
and secret folders are not entered, a file that usually holds secrets (``.env``, keys, ...) is named but
never opened, a link that leads out of the folder is not followed, and Asble's own folder (ASBLE_HOME) is
left out.  In a Git repository, what Git ignores (``.gitignore``) is left out too, unless you map an
ignored folder by name; Git then runs with the same protections as ``/git``.

The map is bounded like the file tools: it looks at most at 5,000 files and stops after 8 seconds, reads
files of up to 1 MB (32 MB in all), and stays under a length that depends on the model's context (see
:func:`map_budget`).  When the whole map would be longer, the deeper folders are shortened first: to the
names of their files, then to their counts, and only then are the deepest ones left out.  The map says
when that happened, and ``/map FOLDER`` maps one folder in more detail.
"""

from __future__ import annotations

import ast
import os
import stat
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from foundation_model.app.workspace import SECRET_DIRS, SKIPPED_DIRS, Workspace, WorkspaceError
from foundation_model.app.workspace_tools import VCS_DIRS, WALK_MAX_FILES, WALK_SECONDS, _unreadable

__all__ = ["MAP_LABEL", "MAX_FILE_BYTES", "MAX_MAP_CHARS", "MAX_TOTAL_BYTES", "MIN_MAP_CHARS", "MapFile",
           "MapFolder", "ProjectMap", "build_map", "map_budget"]

MAP_LABEL = "project map"  # how the attachment is named among those that go with the next message
MAX_MAP_CHARS = 12_000
MIN_MAP_CHARS = 1_500
MAX_FILE_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024
NAMES_SHOWN = 8  # classes or functions named for one file
FILES_NAMED = 30  # files named on a shortened folder's line
SUMMARY_CHARS = 90
# Kinds of text that are not code: a folder's code, not its prose or data, decides how soon it gets details.
PROSE = frozenset({"Markdown", "reStructuredText", "Text", "JSON", "JSON Lines", "YAML", "TOML", "INI", "XML", "CSV"})

LANGUAGES = {".py": "Python", ".pyi": "Python", ".ipynb": "Jupyter", ".js": "JavaScript", ".mjs": "JavaScript",
             ".cjs": "JavaScript", ".jsx": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript", ".rs": "Rust",
             ".go": "Go", ".java": "Java", ".kt": "Kotlin", ".swift": "Swift", ".c": "C", ".h": "C", ".cc": "C++",
             ".cpp": "C++", ".hpp": "C++", ".cs": "C#", ".rb": "Ruby", ".php": "PHP", ".lua": "Lua", ".r": "R",
             ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell", ".fish": "Shell", ".ps1": "PowerShell",
             ".sql": "SQL", ".html": "HTML", ".css": "CSS", ".scss": "CSS", ".vue": "Vue", ".svelte": "Svelte",
             ".md": "Markdown", ".rst": "reStructuredText", ".txt": "Text", ".json": "JSON", ".jsonl": "JSON Lines",
             ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML", ".ini": "INI", ".cfg": "INI", ".xml": "XML",
             ".csv": "CSV", ".service": "systemd", ".timer": "systemd"}
NAMED_FILES = {"makefile": "Makefile", "dockerfile": "Dockerfile", "license": "Text", "copying": "Text",
               "readme": "Text", "changelog": "Text", "authors": "Text", "notice": "Text", "procfile": "Text",
               "gemfile": "Ruby", "rakefile": "Ruby", "vagrantfile": "Ruby", "jenkinsfile": "Groovy"}


@dataclass
class MapFile:
    name: str
    language: str | None
    size: int = 0
    lines: int | None = None  # None: not read
    note: str = ""  # why it was not read, or what was wrong with it
    summary: str = ""  # a Python module's first docstring line, a Markdown file's first heading
    classes: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    tests: int = 0


@dataclass
class MapFolder:
    path: str  # relative to the workspace, "." for its top folder
    depth: int  # below the folder that was mapped
    files: list[MapFile] = field(default_factory=list)


@dataclass
class ProjectMap:
    where: str  # what was mapped, in words
    lines: list[str]  # the map, as shown and attached
    files: int
    folders: int  # folders with files in the map
    folders_shown: int
    shortened: bool  # some folders show fewer details than the rest, or are not shown
    stopped: str = ""

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def attachment(self) -> str:
        """The map as it goes with the next message."""
        fence = "````" if "```" in self.text else "```"
        return (f"Map of {self.where}, made by /map from the folder's file names, line counts, each Python "
                f"module's first docstring line and top-level classes and functions, and each Markdown file's "
                f"first heading (no file was run):\n{fence}text\n{self.text}\n{fence}")


def map_budget(context_tokens: int) -> int:
    """How long a map may be, in characters, for a model with ``context_tokens`` of context: about a
    quarter of it (a token is three to four characters), between 1,500 and 12,000 characters."""
    return max(MIN_MAP_CHARS, min(MAX_MAP_CHARS, context_tokens * 3 // 4))


# ---------------------------------------------------------------------------------- reading the folder
def build_map(workspace: Workspace, folder: str = ".", *, budget: int = MAX_MAP_CHARS // 2) -> ProjectMap:
    """The map of ``folder`` (relative to the workspace), at most ``budget`` characters long."""
    start = _start(workspace, folder or ".")
    ignored, start_ignored = _git_ignored(workspace, start)
    deadline = time.monotonic() + WALK_SECONDS
    base = len(start.relative_to(workspace.root).parts)
    folders: list[MapFolder] = []
    seen = read = 0
    stopped = ""
    for current, dirs, files in os.walk(start):
        here = Path(current)
        dirs[:] = sorted(name for name in dirs if _enter(workspace, here / name, name, ignored))
        entry = MapFolder(path=_printable(workspace.relative(here)),
                          depth=len(here.relative_to(workspace.root).parts) - base)
        for name in sorted(files):
            path = here / name
            if ignored is not None and workspace.relative(path) in ignored:
                continue
            if seen >= WALK_MAX_FILES:
                stopped = f"stopped after {WALK_MAX_FILES:,} files"
            elif time.monotonic() > deadline:
                stopped = f"stopped after {WALK_SECONDS:g} seconds"
            if stopped:
                break
            seen += 1
            described, used = _describe(workspace, path, MAX_TOTAL_BYTES - read)
            read += used
            entry.files.append(described)
        if entry.files:
            folders.append(entry)
        if stopped:
            break
    return _render(workspace, start, folders, budget, ignored=ignored is not None, start_ignored=start_ignored,
                   stopped=stopped)


def _start(workspace: Workspace, folder: str) -> Path:
    start = workspace.resolve(folder)
    parts = start.relative_to(workspace.root).parts
    shown = workspace.relative(start)
    if VCS_DIRS & set(parts):
        raise WorkspaceError("/map does not enter version-control data (.git can hold credentials in a remote's "
                             "address)")
    if any(part.lower() in SECRET_DIRS for part in parts) or workspace.in_asble_home(start):
        raise WorkspaceError(f"{shown} holds secrets (keys, logins, or Asble's own settings and keys), so coding "
                             "mode does not map it")
    if not start.is_dir():
        raise WorkspaceError(f"{folder} is not a folder in the workspace (/file attaches a file)")
    return start


def _git_ignored(workspace: Workspace, start: Path) -> tuple[frozenset[str] | None, bool]:
    """``(what Git ignores, or None outside a repository, whether the folder to map is itself ignored)``;
    an ignored folder that was asked for is mapped whole."""
    from foundation_model.app.git_view import git_ignored

    names = git_ignored(workspace)
    if names is None:
        return None, False
    parts = start.relative_to(workspace.root).parts
    if any("/".join(parts[:end]) + "/" in names for end in range(1, len(parts) + 1)):
        return None, True
    return names, False


def _enter(workspace: Workspace, path: Path, name: str, ignored: frozenset[str] | None) -> bool:
    if name in SKIPPED_DIRS or name in VCS_DIRS or name.lower() in SECRET_DIRS or workspace.in_asble_home(path):
        return False
    return ignored is None or workspace.relative(path) + "/" not in ignored


def _language(name: str) -> str | None:
    """The kind of text a file holds, by its name (``Makefile``, ``Dockerfile.dev`` and ``LICENSE`` too)."""
    lower = name.lower()
    return LANGUAGES.get(os.path.splitext(lower)[1]) or NAMED_FILES.get(lower.split(".", 1)[0])


def _describe(workspace: Workspace, path: Path, room: int) -> tuple[MapFile, int]:
    """``(what the map says of the file at path, bytes read)``: it reads at most ``room`` bytes."""
    name = _printable(path.name)
    why, real = _unreadable(workspace, path)
    if why == "outside" or real is None:
        return MapFile(name, None, note="a link that leads outside the folder: not read"), 0
    if why == "secret":
        return MapFile(name, None, note="usually holds secrets: not read"), 0
    file = MapFile(name, _language(path.name))
    try:
        info = real.stat()
    except OSError:
        file.note = "cannot be read"
        return file, 0
    if not stat.S_ISREG(info.st_mode):
        file.note = "not a regular file"
        return file, 0
    file.size = info.st_size
    if file.language is None:
        return file, 0  # not a kind of text the map knows: its size only
    if file.size > MAX_FILE_BYTES:
        file.note = f"larger than {_size(MAX_FILE_BYTES)}: not read"
        return file, 0
    if file.size > room:
        file.note = f"not read: the map reads {_size(MAX_TOTAL_BYTES)} at most"
        return file, 0
    data = _read(real)
    if data is None:
        file.note = "cannot be read"
        return file, 0
    if len(data) > MAX_FILE_BYTES:  # it grew since it was looked at
        file.note = f"larger than {_size(MAX_FILE_BYTES)}: not read"
        return file, len(data)
    if b"\0" in data[:8192]:
        file.note = "binary"
        return file, len(data)
    file.lines = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
    if file.language == "Python":
        _python(data, file)
    elif file.language == "Markdown":
        file.summary = _heading(data)
    return file, len(data)


def _read(path: Path) -> bytes | None:
    """The bytes of a regular file, up to just over ``MAX_FILE_BYTES``; ``None`` for anything else.  A
    named pipe put in its place is not waited for: it is opened without blocking and refused."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    except OSError:
        return None
    with os.fdopen(fd, "rb") as handle:
        try:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
            return handle.read(MAX_FILE_BYTES + 1)
        except OSError:
            return None


def _python(data: bytes, file: MapFile) -> None:
    try:
        with warnings.catch_warnings():  # "invalid escape sequence" and the like are the project's own business
            warnings.simplefilter("ignore")
            tree = ast.parse(data)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        file.note = "does not parse as Python"
        return
    docstring = ast.get_docstring(tree)
    if docstring:
        file.summary = _short(next((line for line in docstring.splitlines() if line.strip()), ""))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test"):
                file.tests += 1
            elif not node.name.startswith("_"):
                file.functions.append(node.name)
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("Test"):
                file.tests += sum(isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                                  and item.name.startswith("test") for item in node.body)
            elif not node.name.startswith("_"):
                file.classes.append(node.name)


def _heading(data: bytes) -> str:
    for line in data.decode("utf-8", "replace").splitlines()[:200]:
        if line.startswith("#"):
            return _short(line.lstrip("#").strip())
    return ""


def _printable(text: str) -> str:
    """``text`` with control and invisible characters (an escape sequence in a file name) shown as ``?``."""
    return "".join(ch if ch.isprintable() else "?" for ch in text)


def _short(text: str) -> str:
    text = _printable(" ".join(text.split()))
    return text if len(text) <= SUMMARY_CHARS else text[:SUMMARY_CHARS - 1].rstrip() + "…"


# ---------------------------------------------------------------------------------- writing the map
def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def _size(size: int) -> str:
    if size < 1024:
        return f"{size} bytes"
    return f"{size / 1024:.1f} KB" if size < 1024 * 1024 else f"{size / 1024 / 1024:.1f} MB"


def _names(kind: str, names: list[str]) -> str:
    if not names:
        return ""
    more = f" and {len(names) - NAMES_SHOWN} more" if len(names) > NAMES_SHOWN else ""
    return f"{kind} {', '.join(names[:NAMES_SHOWN])}{more}"


def _file_line(file: MapFile) -> str:
    if file.lines is not None:
        size = _plural(file.lines, "line")
    else:
        size = _size(file.size) if file.size else ""
    text = f"  {file.name}" + (f"  {size}" if size else "") + (f" ({file.note})" if file.note else "")
    names = "; ".join(part for part in (_names("classes", file.classes), _names("functions", file.functions),
                                        _plural(file.tests, "test") if file.tests else "") if part)
    summary = file.summary
    if summary and names and not summary.endswith((".", "!", "?", ":", "…")):
        summary += "."
    details = " ".join(part for part in (summary, names[:1].upper() + names[1:]) if part)
    return text + (f": {details}" if details else "")


def _folder_head(folder: MapFolder) -> str:
    lines = sum(file.lines or 0 for file in folder.files)
    path = "./" if folder.path == "." else folder.path + "/"
    return f"{path}  {_plural(len(folder.files), 'file')}" + (f", {_plural(lines, 'line')}" if lines else "")


def _levels(folder: MapFolder) -> tuple[str, str, str]:
    """The folder at three lengths: its counts, the names of its files, each file with what is known of it."""
    head = _folder_head(folder)
    kinds = Counter(file.language for file in folder.files if file.language)
    counts = head + (f" ({', '.join(f'{name} {count}' for name, count in kinds.most_common(3))})" if kinds else "")
    named = [file.name for file in folder.files[:FILES_NAMED]]
    more = f" and {len(folder.files) - FILES_NAMED} more" if len(folder.files) > FILES_NAMED else ""
    names = f"{head}: {', '.join(named)}{more}"
    return counts, names, "\n".join([head, *(_file_line(file) for file in folder.files)])


def _summary(folders: list[MapFolder]) -> str:
    files = [file for folder in folders for file in folder.files]
    lines = sum(file.lines or 0 for file in files)
    count: Counter[str] = Counter()
    line_count: Counter[str] = Counter()
    for file in files:
        if file.language:
            count[file.language] += 1
            line_count[file.language] += file.lines or 0
    parts = [_plural(n, f"{name} file") + (f" ({_plural(line_count[name], 'line')})" if line_count[name] else "")
             for name, n in count.most_common(5)]
    other = len(files) - sum(n for _name, n in count.most_common(5))
    if other:
        parts.append(_plural(other, "other file"))
    text = f"{_plural(len(files), 'file')} in {_plural(len(folders), 'folder')}" + (f", {_plural(lines, 'line')}"
                                                                                  if lines else "")
    return text + (": " + ", ".join(parts) if parts else "") + "."


SHORTENED = ("To keep the map short, some folders show only their files' names or counts: /map FOLDER maps one "
             "folder in more detail.")


def _cut(count: int) -> str:
    return (f"To keep the map short, folders show only their counts and {_plural(count, 'deeper folder')} "
            f"{'is' if count == 1 else 'are'} not shown: /map FOLDER maps one folder in more detail.")


def _weight(folder: MapFolder) -> tuple[int, int]:
    """``(lines of code that are not tests, all lines)``: the folders with more code get details first."""
    code = sum(file.lines or 0 for file in folder.files
               if file.language and file.language not in PROSE and not file.tests)
    return code, sum(file.lines or 0 for file in folder.files)


def _render(workspace: Workspace, start: Path, folders: list[MapFolder], budget: int, *, ignored: bool,
            start_ignored: bool, stopped: str) -> ProjectMap:
    left_out = "dependency, build, version-control and secret folders" + (", and what Git ignores" if ignored else "")
    notes = [f"Left out: {left_out}."]
    if start_ignored:
        notes.append("Git ignores this folder; its files are mapped all the same.")
    if stopped:
        notes.append(f"The map {stopped}: the folders after that are not in it.")
    head = [_summary(folders)]
    room = budget - sum(len(line) + 1 for line in head + notes) - max(len(_cut(99_999)), len(SHORTENED)) - 1
    texts = [_levels(folder) for folder in folders]
    levels: dict[int, int] = {}
    used = 0
    for index in sorted(range(len(folders)), key=lambda index: (folders[index].depth, index)):
        cost = len(texts[index][0]) + 1  # every folder at its shortest first, the shallow ones before the deep ones
        if used + cost > room:
            break
        levels[index] = 0
        used += cost
    if len(levels) == len(folders):
        # then the names of the files wherever they fit, then everything known of them: the folder that was
        # mapped first, then the folders with the most code
        order = sorted(range(len(folders)), key=lambda index: (folders[index].depth > 0,
                                                               *(-n for n in _weight(folders[index])), index))
        for level in (1, 2):
            for index in order:
                more = len(texts[index][level]) - len(texts[index][levels[index]])
                if used + more <= room:
                    levels[index] = level
                    used += more
    if len(levels) < len(folders):
        notes.append(_cut(len(folders) - len(levels)))
    elif any(level < 2 for level in levels.values()):
        notes.append(SHORTENED)
    shown = workspace.relative(start)
    name = _printable(workspace.root.name)
    where = f"the workspace `{name}`" if shown == "." else f"`{_printable(shown)}` in the workspace `{name}`"
    lines = head + [texts[index][levels[index]] for index in sorted(levels)] + notes
    return ProjectMap(where=where, lines=lines, files=sum(len(folder.files) for folder in folders),
                      folders=len(folders), folders_shown=len(levels),
                      shortened=len(levels) < len(folders) or any(level < 2 for level in levels.values()),
                      stopped=stopped)
