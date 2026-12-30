"""Coding mode's file tools in their sandboxed process (services/tool_runner.py): what the sandbox
itself keeps a tool from, the time limit, and what happens where no sandbox can be made.

tests/app/test_workspace_tools.py runs the tools' own tests in this process and in the sandbox; these
tests go further: with coding mode's folder rules switched off inside the tool's process, only the
sandbox is left between the tool and the files outside its folder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import foundation_model.app.workspace_tools as workspace_tools_module
from foundation_model.app.tools import ChatTools
from foundation_model.app.workspace import Workspace
from foundation_model.app.workspace_tools import sandbox_request, workspace_tools
from foundation_model.conversation.messages import ToolCall
from foundation_model.core.errors import ToolTimeoutError
from foundation_model.services import sandbox
from foundation_model.tools.registry import ToolRegistry

SANDBOXED = sandbox.support().available
needs_sandbox = pytest.mark.skipif(not SANDBOXED, reason=f"no sandbox here: {sandbox.support().reason}")
PACKAGE_ROOT = Path(workspace_tools_module.__file__).resolve().parents[2]
RUNNER = PACKAGE_ROOT / "foundation_model" / "services" / "tool_runner.py"

# Runs the tool runner with coding mode's folder rules turned off (links taken as they are, nothing
# refused as secret), and, when told so, with the sandbox turned off as well.
UNCHECKED = '''
import runpy, sys
package_root, runner, keep_sandbox = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
sys.path.append(package_root)
from foundation_model.app import workspace
workspace.Workspace.resolve = lambda self, given: self.root / str(given)
workspace.Workspace.is_secret = lambda self, path: False
if not keep_sandbox:
    from foundation_model.services import sandbox
    sandbox.restrict = lambda policy: None
    sandbox.verify = lambda forbidden, network: None
sys.argv = [runner]
runpy.run_path(runner, run_name="__main__")
'''


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    (folder / "src").mkdir(parents=True)
    (folder / "app.py").write_text("print('add')\n")
    (folder / "src" / "util.py").write_text("def add(a, b):\n    return a + b\n")
    (tmp_path / "outside.txt").write_text("private notes about add\n")
    (folder / "notes.txt").symlink_to(tmp_path / "outside.txt")  # a link that leads out of the folder
    keys = tmp_path / "asble-home" / "credentials"
    keys.mkdir(parents=True)
    (keys / "providers.json").write_text('{"key": "not-a-real-key, add"}\n')
    (folder / "keys.json").symlink_to(keys / "providers.json")  # a link into Asble's home
    return folder


def unchecked(project: Path, tool: str, arguments: dict[str, Any], *, keep_sandbox: bool) -> dict[str, Any]:
    """The answer of the tool runner with the folder rules off (and the sandbox, unless kept)."""
    script = project.parent / "unchecked.py"
    script.write_text(UNCHECKED)
    workspace = Workspace.open(project)
    request = {**sandbox_request(workspace, home=project.parent / "asble-home"), "tool": tool, "arguments": arguments}
    done = subprocess.run([sys.executable, "-I", "-B", str(script), str(PACKAGE_ROOT), str(RUNNER),
                           "1" if keep_sandbox else "0"], input=json.dumps(request).encode(), capture_output=True,
                          timeout=60, check=False)
    assert done.stdout, done.stderr.decode()
    answer: dict[str, Any] = json.loads(done.stdout)
    return answer


def chat_tools(workspace: Workspace, **options: Any) -> ChatTools:
    registry = ToolRegistry()
    for spec in workspace_tools(workspace, **options):
        registry.register(spec)
    return ChatTools(registry, calls_per_minute=None)


# ------------------------------------------------------------------------------------------- the sandbox
@needs_sandbox
def test_with_the_folder_rules_off_the_sandbox_alone_keeps_a_tool_inside_its_folder(project: Path) -> None:
    # without the sandbox, the tool with its rules off reads what the links lead to: the test is real
    for link, text in (("notes.txt", "private notes"), ("keys.json", "not-a-real-key")):
        loose = unchecked(project, "read_file", {"path": link}, keep_sandbox=False)
        assert loose["ok"] and text in loose["value"], loose
        held = unchecked(project, "read_file", {"path": link}, keep_sandbox=True)
        assert not held["ok"] and "Permission denied" in held["message"] and text not in json.dumps(held), held
    loose_search = unchecked(project, "search_files", {"text": "add"}, keep_sandbox=False)
    assert "private notes" in loose_search["value"] and "not-a-real-key" in loose_search["value"]
    search = unchecked(project, "search_files", {"text": "add"}, keep_sandbox=True)
    assert search["ok"], search
    assert search["value"].splitlines()[1:] == ["app.py:1: print('add')", "src/util.py:1: def add(a, b):"]


@needs_sandbox
def test_a_tool_whose_sandbox_cannot_be_set_up_does_not_run(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = Workspace.open(project)
    real = sandbox_request(workspace)
    # a check that must find the folder itself closed cannot pass: the runner stops before the tool runs
    monkeypatch.setattr(workspace_tools_module, "sandbox_request",
                        lambda ws, home=None: {**real, "closed": [str(ws.root), "/"]})
    tools = chat_tools(workspace, sandboxed=True)
    result = tools.run(ToolCall("read_file", {"path": "app.py"}))
    tools.close()
    assert not result.ok and result.error_type == "ToolExecutionError"
    assert result.content.startswith("error: tool failed: read_file did not run: its sandbox could not be set up (")
    assert "could still be read" in result.content and "print" not in result.content


@needs_sandbox
def test_asbles_home_inside_the_folder_stays_refused_and_the_sandbox_still_holds(tmp_path: Path) -> None:
    folder = tmp_path / "project"
    (folder / ".asble" / "credentials").mkdir(parents=True)
    (folder / ".asble" / "credentials" / "providers.json").write_text('{"key": "not-a-real-key"}\n')
    (folder / "app.py").write_text("print(1)\n")
    workspace = Workspace.open(folder, home=folder / ".asble")
    closed = sandbox_request(workspace, home=folder / ".asble")["closed"]
    assert closed == [str(Path.home().resolve()), "/"]  # Asble's home is in the folder, so it cannot be closed
    tools = chat_tools(workspace, home=folder / ".asble", sandboxed=True)
    assert tools.run(ToolCall("read_file", {"path": "app.py"})).content == "app.py, lines 1-1 of 1:\nprint(1)"
    refused = tools.run(ToolCall("read_file", {"path": ".asble/credentials/providers.json"}))
    tools.close()
    assert not refused.ok and "usually holds secrets" in refused.content and "not-a-real-key" not in refused.content


def test_the_check_closes_both_homes_unless_they_are_in_the_folder(project: Path) -> None:
    request = sandbox_request(Workspace.open(project), home=project.parent / "asble-home")
    assert request["closed"] == [str((project.parent / "asble-home").resolve()), str(Path.home().resolve()), "/"]
    assert request["root"] == str(project.resolve()) and request["home_inside"] == []


@needs_sandbox
def test_names_and_text_that_are_not_ascii_come_back_the_same(project: Path) -> None:
    (project / "café.txt").write_text("naïve ✓ add\n", encoding="utf-8")
    (project / os.fsdecode(b"raw\xff.txt")).write_text("add\n")  # a name that is not UTF-8
    workspace = Workspace.open(project)
    here, boxed = chat_tools(workspace, sandboxed=False), chat_tools(workspace, sandboxed=True)
    for name, arguments in (("list_files", {}), ("read_file", {"path": "café.txt"}), ("search_files", {"text": "add"})):
        local, isolated = here.run(ToolCall(name, arguments)), boxed.run(ToolCall(name, arguments))
        assert isolated.ok and isolated.content == local.content, name
    here.close()
    boxed.close()


# ------------------------------------------------------------------------------------------- the process
def test_a_call_over_its_time_limit_is_stopped_not_left_running(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pid_file = project.parent / "runner.pid"
    slow = project.parent / "slow_runner.py"  # stands in for the runner: it answers nothing for a minute
    slow.write_text(f"import os, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
    monkeypatch.setattr(workspace_tools_module, "_RUNNER", slow)
    monkeypatch.setattr(workspace_tools_module, "TIMEOUT_SECONDS", 2.0)
    spec = next(s for s in workspace_tools(Workspace.open(project), sandboxed=True) if s.name == "read_file")
    started = time.monotonic()
    with pytest.raises(ToolTimeoutError, match=r"^read_file was stopped after 1\.5 seconds$"):
        spec.handler(path="app.py")
    assert time.monotonic() - started < 10
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # stopped and gone, not left running


def test_without_a_sandbox_the_file_tools_run_in_the_chats_process(project: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "support", lambda: sandbox.Support(False, reason="a sandbox can be made only on Linux"))

    def no_process(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no process is started for a tool where no sandbox can be made")

    monkeypatch.setattr(workspace_tools_module.subprocess, "run", no_process)
    tools = chat_tools(Workspace.open(project))
    result = tools.run(ToolCall("read_file", {"path": "src/util.py"}))
    tools.close()
    assert result.ok and result.content == "src/util.py, lines 1-2 of 2:\ndef add(a, b):\n    return a + b"


def test_the_tool_process_gets_no_credentials_from_the_chats_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASBLE_SERVER_KEY", "not-a-real-key")
    monkeypatch.setenv("SOME_SERVICE_TOKEN", "not-a-real-token")
    monkeypatch.setenv("LANG", "C.UTF-8")
    environment = workspace_tools_module._environment()
    assert set(environment) <= {"PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE"}
    assert environment["LANG"] == "C.UTF-8" and "not-a-real" not in json.dumps(environment)
