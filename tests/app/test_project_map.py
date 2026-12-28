"""Coding mode's project map (/map): what it shows, what it never opens or runs, and that it stays short.

The files are real (a temporary project folder); the model in the chat test is scripted."""

from __future__ import annotations

import io
import itertools
import os
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Any

import pytest
from test_workspace import coder  # noqa: F401 - the scripted model fixture, shared

from foundation_model.app import git_view
from foundation_model.app import project_map as map_module
from foundation_model.app.chat import ChatApp, ChatOptions
from foundation_model.app.input import COMMANDS, SlashCompleter
from foundation_model.app.project_map import MAX_MAP_CHARS, MIN_MAP_CHARS, build_map, map_budget
from foundation_model.app.screen import PlainScreen
from foundation_model.app.workspace import Workspace, WorkspaceError

APP = ('"""The app: adds numbers."""\n\nfrom src.util import add\n\n\nclass Calculator:\n    pass\n\n\n'
       'def main():\n    print(add(1, 2))\n\n\ndef _helper():\n    pass\n')
TESTS = ("def test_a():\n    pass\n\n\ndef test_b():\n    pass\n\n\nclass TestThing:\n    def test_c(self):\n"
         "        pass\n\n    def helper(self):\n        pass\n")
NEVER = ("not-a-real-token-4711", "private notes", "a remote's secret", "the pipe's words")


@pytest.fixture(autouse=True)
def no_outer_repository(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No Git settings of this computer, and no repository above the test folders, take part."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    for sub in ("src", "tests", "docs", "node_modules/pkg", ".git", ".ssh"):
        (folder / sub).mkdir(parents=True)
    (folder / "app.py").write_text(APP)
    (folder / "src" / "util.py").write_text("def add(a, b):\n    return a + b\n")
    (folder / "src" / "broken.py").write_text("def (:\n")
    (folder / "src" / "escapes.py").write_text('"""Bad\x1b[2J docstring."""\nPATTERN = "\\d+"\n')
    (folder / "tests" / "test_app.py").write_text(TESTS)
    (folder / "README.md").write_text("Some words first.\n# Project Title\n\nMore.\n")
    (folder / "docs" / "guide.md").write_text("## The Guide\n")
    (folder / ".env").write_text("TOKEN=not-a-real-token-4711\n")
    (folder / ".ssh" / "config").write_text("Host x\n")
    (folder / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1\n")
    (folder / ".git" / "config").write_text("[remote]\n\turl = a remote's secret\n")
    (folder / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(4))
    (folder / "blob.txt").write_bytes(b"text\0more")
    (folder / "red\x1b[31m.py").write_text("x = 1\n")
    (tmp_path / "outside.txt").write_text("private notes\n")
    (folder / "notes.txt").symlink_to(tmp_path / "outside.txt")  # a link that leads out of the folder
    if hasattr(os, "mkfifo"):
        os.mkfifo(folder / "pipe.txt")
    return folder


def test_the_map_names_files_lines_and_the_definitions_of_python_files(project: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # parsing a project file never prints a warning of Python's own
        result = build_map(Workspace.open(project))
    text = result.text
    assert f"  app.py  {APP.count(chr(10))} lines: The app: adds numbers. Classes Calculator; functions main" in text
    assert "_helper" not in text and "  util.py  2 lines: Functions add" in text
    assert "  broken.py  1 line (does not parse as Python)" in text
    assert "  escapes.py  2 lines: Bad?[2J docstring." in text and "\x1b" not in text
    assert "  test_app.py  14 lines: 3 tests" in text and "helper" not in text
    assert "  README.md  4 lines: Project Title" in text and "  guide.md  1 line: The Guide" in text
    assert "  .env (usually holds secrets: not read)" in text
    assert "  notes.txt (a link that leads outside the folder: not read)" in text
    assert "  image.png  12 bytes" in text and "  blob.txt  9 bytes (binary)" in text
    assert "  red?[31m.py  1 line" in text
    if hasattr(os, "mkfifo"):
        assert "  pipe.txt (not a regular file)" in text  # not waited for: it is never opened
    for word in ("node_modules", ".ssh", ".git/", "index.js", *NEVER):
        assert word not in text
    files = 13 if hasattr(os, "mkfifo") else 12
    assert text.startswith(f"{files} files in 4 folders, ") and result.files == files
    assert text.splitlines()[1].startswith("./  ") and "docs/  1 file, 1 line\n  guide.md" in text
    assert text.splitlines()[-1] == "Left out: dependency, build, version-control and secret folders."
    assert not result.shortened and result.folders_shown == result.folders == 4
    attached = result.attachment()
    assert attached.startswith("Map of the workspace `project`, made by /map") and "no file was run" in attached
    assert "```text\n" in attached and attached.endswith("```")


def test_a_named_pipe_put_in_a_files_place_is_refused_without_waiting(tmp_path: Path) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("named pipes are POSIX")
    os.mkfifo(tmp_path / "pipe")
    assert map_module._read(tmp_path / "pipe") is None
    (tmp_path / "file").write_text("words\n")
    assert map_module._read(tmp_path / "file") == b"words\n"


def test_one_folder_and_what_is_refused(project: Path, tmp_path: Path) -> None:
    space = Workspace.open(project)
    text = build_map(space, "src").text
    assert "util.py" in text and "app.py" not in text and text.splitlines()[1].startswith("src/  3 files")
    assert build_map(space, "src").attachment().startswith("Map of `src` in the workspace `project`")
    for folder, reason in ((".git", "version-control data"), (".ssh", "holds secrets"), ("..", "outside the workspace"),
                           ("app.py", "not a folder"), (str(tmp_path), "outside the workspace")):
        with pytest.raises(WorkspaceError, match=reason):
            build_map(space, folder)
    home = project / "asble-home"
    (home / "server").mkdir(parents=True)
    (home / "server" / "keys.json").write_text("{}")
    inside = Workspace.open(project, home=home)
    assert "keys.json" not in build_map(inside).text and "asble-home" not in build_map(inside).text
    with pytest.raises(WorkspaceError, match="Asble's own settings"):
        build_map(inside, "asble-home/server")


def test_files_and_bytes_read_and_time_are_bounded(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    space = Workspace.open(project)
    monkeypatch.setattr(map_module, "MAX_FILE_BYTES", 40)
    text = build_map(space).text
    assert f"  app.py  {len(APP)} bytes (larger than 40 bytes: not read)" in text and "  util.py  2 lines" in text
    monkeypatch.setattr(map_module, "MAX_FILE_BYTES", 1024 * 1024)
    monkeypatch.setattr(map_module, "MAX_TOTAL_BYTES", 100)
    text = build_map(space).text
    assert "not read: the map reads 100 bytes at most" in text
    monkeypatch.setattr(map_module, "MAX_TOTAL_BYTES", 32 * 1024 * 1024)
    monkeypatch.setattr(map_module, "WALK_MAX_FILES", 3)
    result = build_map(space)
    assert result.files == 3 and result.stopped == "stopped after 3 files"
    assert "The map stopped after 3 files: the folders after that are not in it." in result.text
    monkeypatch.setattr(map_module, "WALK_MAX_FILES", 5000)
    clock = itertools.count()
    monkeypatch.setattr(map_module, "time", type("Clock", (), {"monotonic": staticmethod(lambda: next(clock))}))
    monkeypatch.setattr(map_module, "WALK_SECONDS", 2.5)  # the clock moves one second each time it is read
    result = build_map(space)
    assert result.files == 2 and "The map stopped after 2.5 seconds" in result.text


def _big_project(folder: Path) -> Path:
    (folder / "pkg").mkdir(parents=True)
    (folder / "README.md").write_text("# Big\n")
    (folder / "pkg" / "__init__.py").write_text('"""The package."""\n')
    for number in range(30):
        sub = folder / "pkg" / f"sub{number:02d}"
        sub.mkdir()
        for module in range(10 if number == 29 else 3):
            body = "".join(f"def function_{n}():\n    return {n}\n\n\n" for n in range(12 if number == 29 else 2))
            (sub / f"module{module}.py").write_text(f'"""Module {module} of part {number}."""\n\n{body}')
    return folder


def _detail(text: str, folder: str) -> int:
    """How much the map shows of pkg/FOLDER: -1 nothing, 0 its counts, 1 its files' names, 2 each file."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith(f"pkg/{folder}/  "):
            if ": module0.py" in line:
                return 1
            return 2 if index + 1 < len(lines) and lines[index + 1].startswith("  module0.py  ") else 0
    return -1


def test_a_long_map_is_shortened_where_it_matters_least(tmp_path: Path) -> None:
    space = Workspace.open(_big_project(tmp_path / "big"))
    whole = build_map(space, budget=100_000)
    assert not whole.shortened and len(whole.text) > 9000 and whole.folders == whole.folders_shown == 32
    assert "  module9.py  50 lines: Module 9 of part 29. Functions function_0, function_1" in whole.text
    assert "function_7 and 4 more" in whole.text and "pkg/sub00/  3 files, 30 lines" in whole.text
    names_first = details_first = False
    for budget in range(MIN_MAP_CHARS, len(whole.text) + 200, 100):
        result = build_map(space, budget=budget)
        assert len(result.text) <= budget
        big, first, last = (_detail(result.text, name) for name in ("sub29", "sub00", "sub28"))
        # the folder with more code gets its files' names before the small folders after it, and its details
        # before any of them; room that is left goes to the next ones, in the order the folders are listed
        names_first |= (big, last) == (1, 0)
        details_first |= (big, first, last) == (2, 1, 1)
        if 2 in (big, first, last):
            assert "  README.md  1 line: Big" in result.text  # the folder that was mapped comes before them
        if result.shortened and result.folders_shown == result.folders:
            assert result.text.splitlines()[-1].startswith("To keep the map short, some folders show only")
    assert names_first and details_first
    cut = build_map(space, budget=MIN_MAP_CHARS)
    assert len(cut.text) <= MIN_MAP_CHARS and cut.folders_shown < cut.folders
    assert "./  1 file" in cut.text and "pkg/  1 file" in cut.text and "pkg/sub29/" not in cut.text
    assert f"{cut.folders - cut.folders_shown} deeper folders are not shown" in cut.text


def test_the_budget_follows_the_models_context() -> None:
    assert map_budget(8192) == 6144 and map_budget(1024) == MIN_MAP_CHARS and map_budget(10**6) == MAX_MAP_CHARS


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_what_git_ignores_is_left_out_unless_its_folder_is_asked_for(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "repo"
    for sub in ("build_out", "data", "sub"):
        (folder / sub).mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    (folder / ".gitignore").write_text("build_out/\n*.log\ndata/\n")
    for name in ("app.py", "build_out/out.py", "x.log", "data/rows.csv", "sub/keep.py", "sub/y.log"):
        (folder / name).write_text("x = 1\n")
    space = Workspace.open(folder)
    text = build_map(space).text
    assert "app.py" in text and "keep.py" in text and ".gitignore" in text
    for word in ("build_out", "out.py", "x.log", "y.log", "data/", "rows.csv"):
        assert word not in text
    assert "and what Git ignores." in text
    text = build_map(space, "data").text
    assert "rows.csv" in text and "Git ignores this folder; its files are mapped all the same." in text
    assert "and what Git ignores" not in text
    monkeypatch.setattr(git_view.shutil, "which", lambda name: None)  # no git: nothing is known to be ignored
    text = build_map(space).text
    assert "x.log" in text and "out.py" in text and "what Git ignores" not in text


def _chat(store: Any, lines: list[str], workspace: Path | None = None) -> str:
    screen = PlainScreen(out=io.StringIO(), err=io.StringIO(), stdin=io.StringIO("\n".join(lines) + "\n"),
                         interactive=True)
    app = ChatApp(store, screen, ChatOptions(threads=1, workspace=str(workspace) if workspace else None))
    app.open(store.get("medium"))
    assert app.run() == 0
    return screen.out.getvalue() + screen.err.getvalue()  # type: ignore[attr-defined]


def test_the_chat_command(tiny_store: Any, coder: Any, project: Path) -> None:  # noqa: F811 - the shared fixture
    coder.replies = ["I see the project."]
    out = _chat(tiny_store, ["/map", "/map src", "What is in it?", "/map .git", "/map app.py", "/help", "/exit"],
                project)
    assert "  util.py  2 lines: Functions add" in out and "  app.py  15 lines" in out  # shown before it is sent
    assert "Attached this map of the workspace `project`" in out and "It goes with your next message." in out
    assert "Attached this map of `src` in the workspace `project`" in out
    assert "it replaces the map attached before" in out and "With it, the next prompt takes" in out
    sent = next(messages[-1].content for messages in reversed(coder.conversations)
                if messages[-1].content.endswith("What is in it?"))  # the message the model answered
    assert sent.count("Map of ") == 1 and "Map of `src` in the workspace `project`" in sent
    assert sent.endswith("What is in it?") and "app.py" not in sent
    for word in NEVER:
        assert word not in sent and word not in out
    assert "/map does not enter version-control data" in out and "not a folder in the workspace" in out
    assert "/map attaches a short map of the folder's files" in out
    plain = _chat(tiny_store, ["/map", "/exit"])
    assert "start one with asble code FOLDER" in plain


def test_an_empty_folder_attaches_nothing(tiny_store: Any, coder: Any, tmp_path: Path) -> None:  # noqa: F811
    (tmp_path / "empty" / "node_modules").mkdir(parents=True)
    (tmp_path / "empty" / "node_modules" / "x.js").write_text("1\n")
    coder.replies = ["Nothing there."]
    out = _chat(tiny_store, ["/map", "Hello", "/exit"], tmp_path / "empty")
    assert "There is no file to map in the workspace `empty`" in out and "Attached" not in out
    assert "Map of" not in coder.conversations[-1][-1].content


def test_help_and_completion_name_it(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    assert "/map" in COMMANDS and "short map" in COMMANDS["/map"]
    completer = SlashCompleter(None)

    def words(text: str) -> list[str]:
        return [c.text for c in completer.get_completions(Document(text, len(text)), CompleteEvent())]

    assert words("/map") == ["/map"]
    monkeypatch.chdir(project)
    assert any(word.startswith("rc") for word in words("/map s"))  # folder names complete as for /ls
