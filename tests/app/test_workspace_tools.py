"""Coding mode's file tools: the model can ask to list, read and search the workspace, never beyond it.

The files are real (a temporary project folder); the model's words in the chat test are scripted. The
tools' tests run twice: in the chat's own process, and in the sandboxed process each call gets on Linux
(tests/app/test_tool_sandbox.py tests that process itself)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from test_chat_tools import ToolRuntime, audited, call

import foundation_model.app.workspace_tools as workspace_tools_module
from foundation_model.app import chat as chat_module
from foundation_model.app.catalog import resolve
from foundation_model.app.chat import ChatApp, ChatOptions, LoadedModel
from foundation_model.app.screen import PlainScreen
from foundation_model.app.tools import ChatTools
from foundation_model.app.workspace import Workspace
from foundation_model.app.workspace_tools import MAX_RESULT_CHARS, READ_LINES, workspace_tools
from foundation_model.conversation.messages import ToolCall
from foundation_model.services import sandbox
from foundation_model.services.audit import AuditLog
from foundation_model.services.paths import Home
from foundation_model.tools.builtin import default_registry
from foundation_model.tools.dispatcher import ToolResult

APP = "from src.util import add\nprint(add(1, 2))\n"
UTIL = "def add(a, b):\n    return a + b\n"
NOT_LISTED = "(dependency, build, version-control and secret folders are not listed)"


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    (folder / "src").mkdir(parents=True)
    (folder / "app.py").write_text(APP)
    (folder / "src" / "util.py").write_text(UTIL)
    (folder / ".env").write_text("TOKEN=not-a-real-token\n")
    (folder / ".env.example").write_text("TOKEN=\n")
    (folder / ".ssh").mkdir()
    (folder / ".ssh" / "config").write_text("Host add\n")
    for skipped in ("node_modules/pkg", ".git"):
        (folder / skipped).mkdir(parents=True)
    (folder / "node_modules" / "pkg" / "index.js").write_text("function add(a, b) { return a + b }\n")
    (folder / ".git" / "config").write_text('[remote "origin"]\n\turl = https://add:not-a-real-token@example.com/x\n')
    (tmp_path / "outside.txt").write_text("private notes about add\n")
    (folder / "notes.txt").symlink_to(tmp_path / "outside.txt")  # a link that leads out of the folder
    return folder


SANDBOXED = sandbox.support().available


def _chat_tools(project: Path, *, sandboxed: bool) -> ChatTools:
    registry = default_registry()
    for spec in workspace_tools(Workspace.open(project), sandboxed=sandboxed):
        registry.register(spec)
    return ChatTools(registry, calls_per_minute=None)  # these tests call each tool many times by hand


@pytest.fixture(params=[False, True], ids=["in-process", "sandboxed"])
def tools(project: Path, request: pytest.FixtureRequest) -> Any:
    if request.param and not SANDBOXED:
        pytest.skip(f"no sandbox here: {sandbox.support().reason}")
    chat_tools = _chat_tools(project, sandboxed=request.param)
    yield chat_tools
    chat_tools.close()


@pytest.fixture()
def local_tools(project: Path) -> Any:
    """The tools in this process, where a test can change their limits."""
    chat_tools = _chat_tools(project, sandboxed=False)
    yield chat_tools
    chat_tools.close()


def run(tools: ChatTools, name: str, **arguments: Any) -> ToolResult:
    return tools.run(ToolCall(name, arguments))  # as the chat runs a call after the owner's yes


def refused(tools: ChatTools, name: str, **arguments: Any) -> str:
    """The check before asking and the tool itself both refuse; the message (the same from both)."""
    before = tools.refusal(ToolCall(name, arguments))
    result = run(tools, name, **arguments)
    assert before is not None and not result.ok and result.content == f"error: {before[1]}", (name, arguments)
    return before[1]


# ------------------------------------------------------------------------------------------- the tools
def test_listing_shows_the_project_and_marks_what_cannot_be_read(tools: ChatTools, project: Path) -> None:
    result = run(tools, "list_files")
    assert result.ok and result.content.splitlines() == [
        f".: 5 files {NOT_LISTED}",
        ".env  23 bytes  (usually holds secrets: not readable)",
        ".env.example  7 bytes",
        f"app.py  {len(APP)} bytes",
        f"notes.txt  {(project / 'notes.txt').lstat().st_size} bytes  (a link that leads outside the folder: not readable)",
        f"src/util.py  {len(UTIL)} bytes"]
    assert run(tools, "list_files", folder="src").content == f"src: 1 file {NOT_LISTED}\nsrc/util.py  {len(UTIL)} bytes"
    assert "outside the workspace" in refused(tools, "list_files", folder="..")
    assert "version-control data" in refused(tools, "list_files", folder=".git")
    assert "usually holds secrets" in refused(tools, "list_files", folder=".ssh")
    assert "is not a folder in the workspace" in refused(tools, "list_files", folder="app.py")


def test_reading_stays_inside_the_folder_and_never_opens_secrets(tools: ChatTools, tmp_path: Path) -> None:
    result = run(tools, "read_file", path="src/util.py")
    assert result.ok and result.content == "src/util.py, lines 1-2 of 2:\ndef add(a, b):\n    return a + b"
    for path in ("../outside.txt", str(tmp_path / "outside.txt"), "notes.txt", "src/../../outside.txt"):
        message = refused(tools, "read_file", path=path)
        assert "outside the workspace" in message and "private notes" not in message, path
    for path in (".env", ".ssh/config"):
        assert "usually holds secrets" in refused(tools, "read_file", path=path)
    assert "version-control data" in refused(tools, "read_file", path=".git/config")
    assert tools.refusal(ToolCall("read_file", {"path": ".git/config"}))[0] == "not allowed"  # type: ignore[index]
    assert run(tools, "read_file", path=".env.example").ok  # a template, not a secret
    assert "is not a file in the workspace" in refused(tools, "read_file", path="src")
    assert "is not a file in the workspace" in refused(tools, "read_file", path="missing.py")
    assert tools.refusal(ToolCall("read_file", {"path": "missing.py"}))[0] == "invalid arguments"  # type: ignore[index]


def test_reading_is_bounded_and_says_where_to_go_on(tools: ChatTools, project: Path) -> None:
    (project / "long.py").write_text("".join(f"line {n}\n" for n in range(1, 1001)))
    first = run(tools, "read_file", path="long.py")
    assert first.content.startswith(f"long.py, lines 1-{READ_LINES} of 1000 (read_file with start_line="
                                    f"{READ_LINES + 1} gives the next lines):\nline 1\n")
    assert first.content.endswith(f"\nline {READ_LINES}")
    window = run(tools, "read_file", path="long.py", start_line=995, max_lines=10)
    assert window.content == "long.py, lines 995-1000 of 1000:\n" + "\n".join(f"line {n}" for n in range(995, 1001))
    past = run(tools, "read_file", path="long.py", start_line=1001)
    assert not past.ok and "has 1000 lines; start_line 1001 is past its end" in past.content
    assert tools.refusal(ToolCall("read_file", {"path": "long.py", "max_lines": READ_LINES + 1})) is not None
    (project / "wide.txt").write_text("x" * (MAX_RESULT_CHARS + 50) + "\nshort\n")
    wide = run(tools, "read_file", path="wide.txt")
    assert wide.ok and "[line cut]" in wide.content and wide.content.startswith("wide.txt, lines 1-1 of 2 (")
    assert len(wide.content) < MAX_RESULT_CHARS + 200
    (project / "empty.txt").write_text("")
    assert run(tools, "read_file", path="empty.txt").content == "empty.txt is empty."
    (project / "image.png").write_bytes(b"\x89PNG\x00\x01\x02")
    (project / "latin1.txt").write_bytes(b"caf\xe9\n")
    (project / "huge.log").write_bytes(b"a" * (2 * 1024 * 1024 + 1))
    assert "looks like a binary file" in run(tools, "read_file", path="image.png").content
    assert "is not UTF-8 text" in run(tools, "read_file", path="latin1.txt").content
    assert "files up to 2 MB can be read" in run(tools, "read_file", path="huge.log").content


def test_search_is_plain_text_inside_the_folder_and_skips_what_it_must(tools: ChatTools, project: Path) -> None:
    found = run(tools, "search_files", text="ADD")
    assert found.ok and found.content.splitlines() == [
        "3 matches for 'ADD' in 3 files under . (1 secret skipped; 1 outside skipped)",
        "app.py:1: from src.util import add", "app.py:2: print(add(1, 2))", "src/util.py:1: def add(a, b):"]
    # never .env, .ssh, .git, node_modules or the file the link leads to
    for text in ("not-a-real", "private notes", "Host add", "function add"):
        assert run(tools, "search_files", text=text).content.startswith("0 matches"), text
    assert run(tools, "search_files", text="ADD", case_sensitive=True).content.startswith("0 matches")
    assert run(tools, "search_files", text="a + b").content.splitlines()[1:] == ["src/util.py:2: return a + b"]
    (project / "regex.txt").write_text("(a+b)*[c]\n")
    assert run(tools, "search_files", text="(a+b)*[").content.splitlines()[1:] == ["regex.txt:1: (a+b)*[c]"]
    only_src = run(tools, "search_files", text="add", folder="src")
    assert only_src.content.splitlines() == ["1 match for 'add' in 1 file under src", "src/util.py:1: def add(a, b):"]
    one = run(tools, "search_files", text="add", max_results=1)
    assert one.content.splitlines()[0] == "1 match for 'add' in 2 files under . (stopped at 1 match; 1 secret skipped)"
    assert "outside the workspace" in refused(tools, "search_files", text="notes", folder="..")
    assert "version-control data" in refused(tools, "search_files", text="token", folder=".git")
    assert "usually holds secrets" in refused(tools, "search_files", text="Host", folder=".ssh")


def test_a_listing_and_a_search_stop_at_their_limits(local_tools: ChatTools, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = local_tools
    monkeypatch.setattr(workspace_tools_module, "WALK_MAX_FILES", 2)
    assert run(tools, "list_files").content.splitlines()[0] == (
        f".: more than 2 files, the first 2 shown (the listing stopped after 2 files; {NOT_LISTED[1:]}")
    assert "(stopped after 2 files; 1 secret skipped)" in run(tools, "search_files", text="add").content
    monkeypatch.setattr(workspace_tools_module, "WALK_MAX_FILES", 5000)

    class Clock:  # each reading moves five seconds on: the walk's eight seconds pass at the second file
        now = 0.0

        def monotonic(self) -> float:
            self.now += 5.0
            return self.now

    monkeypatch.setattr(workspace_tools_module, "time", Clock())
    assert "(the listing stopped after 8 seconds;" in run(tools, "list_files").content
    monkeypatch.undo()
    monkeypatch.setattr(workspace_tools_module, "SEARCH_MAX_FILE_BYTES", 10)
    assert "2 too large skipped" in run(tools, "search_files", text="add").content
    monkeypatch.setattr(workspace_tools_module, "SEARCH_MAX_FILE_BYTES", 1024 * 1024)
    monkeypatch.setattr(workspace_tools_module, "SEARCH_MAX_TOTAL_BYTES", 1)
    assert "(stopped after reading 7 bytes;" in run(tools, "search_files", text="add").content


def test_each_call_needs_the_owners_yes_and_the_tools_exist_only_in_coding_mode(tools: ChatTools, project: Path,
                                                                                tiny_store: Any) -> None:
    unapproved = tools.dispatcher.execute(ToolCall("read_file", {"path": "app.py"}))  # never through run(): no yes
    assert not unapproved.ok and "approval for 'read_file' was denied" in unapproved.content
    screen = PlainScreen(out=io.StringIO(), err=io.StringIO(), stdin=io.StringIO(""), interactive=False)
    plain = ChatApp(tiny_store, screen, ChatOptions(threads=1))._make_tools()
    coding = ChatApp(tiny_store, screen, ChatOptions(threads=1, workspace=str(project)))._make_tools()
    assert plain.names == ["calculator", "current_time", "text_statistics"]
    assert coding.names == ["calculator", "current_time", "list_files", "read_file", "search_files", "text_statistics"]
    plain.close()
    coding.close()


# ------------------------------------------------------------------------------------------- the chat
@pytest.fixture()
def coder(monkeypatch: pytest.MonkeyPatch) -> ToolRuntime:
    runtime = ToolRuntime([])
    runtime.chat_settings = resolve("qwen2.5-1.5b").chat_settings()

    def load(store: Any, installed: Any, options: Any, screen: Any) -> LoadedModel:
        entry = installed.catalog
        return LoadedModel(name=installed.name, label=entry.aliases[0], path=installed.path, entry=entry,
                           runtime=runtime, precision="bf16", weights_bytes=10**6, load_seconds=0.1, training={})

    monkeypatch.setattr(chat_module, "load_model", load)
    return runtime


def test_the_model_reads_a_file_after_a_yes_and_a_secret_is_refused_without_asking(
        tiny_store: Any, coder: ToolRuntime, project: Path) -> None:
    coder.replies = ["Let me look.\n" + call("read_file", path="src/util.py"), "It adds two numbers.",
                     call("read_file", path=".env"), "I may not read it.",
                     call("search_files", text="add"), "Then I will not search."]
    screen = PlainScreen(out=io.StringIO(), err=io.StringIO(),
                         stdin=io.StringIO("\n".join(["/tools on", "/tools", "What does util do?", "y",
                                                      "Show me the token",  # refused: no question, no answer
                                                      "Where is add used?", "n", "/exit"]) + "\n"),
                         interactive=True)
    app = ChatApp(tiny_store, screen, ChatOptions(threads=1, workspace=str(project)))
    app.open(tiny_store.get("medium"))
    assert app.run() == 0
    out = screen.out.getvalue() + screen.err.getvalue()  # type: ignore[attr-defined]
    assert "List the files of a folder in the project" in out  # /tools lists the file tools
    # said after /tools on and in /tools, where the machine can make a sandbox
    assert out.count("The file tools run in a sandbox that can read only this folder.") == (2 if SANDBOXED else 0)
    assert 'The model asks to run read_file(path="src/util.py"). Run it? [y/N]' in out
    assert 'read_file(path=".env")' in out and 'run read_file(path=".env")' not in out  # never asked about
    assert "which cannot run: .env usually holds secrets" in out
    assert 'The model asks to run search_files(text="add"). Run it? [y/N]' in out and "search_files was not run." in out
    tools_said = [m for m in coder.conversations[-1] if m.role == "tool"]
    assert [m.untrusted for m in tools_said] == [True, True, True]
    assert tools_said[0].content == "src/util.py, lines 1-2 of 2:\ndef add(a, b):\n    return a + b"
    assert "usually holds secrets" in tools_said[1].content and tools_said[2].content == "not run: the user said no"
    everything = json.dumps([m.content for conversation in coder.conversations for m in conversation])
    assert "not-a-real-token" not in everything and "private notes" not in everything
    assert audited(tiny_store) == [("read_file", "ran", None, True), ("read_file", "refused", "not allowed", None),
                                   ("search_files", "declined", None, None)]
    log = json.dumps(AuditLog(Home.of(tiny_store).audit_dir).tail(1000))
    assert "util.py" not in log and ".env" not in log and "add" not in log  # never the path or the text
    system = coder.conversations[0][0].content
    assert "the files the user attaches or lets you read" in system and "cannot open files" not in system
