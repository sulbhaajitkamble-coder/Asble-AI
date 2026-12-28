"""Coding mode's allowed commands (/run) run in a sandbox on Linux (services/command_runner.py): what a
command can reach and what it cannot, what the owner can give it, and what happens where no sandbox can
be made or the owner allowed the command with --no-sandbox."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from foundation_model.app.cli import main
from foundation_model.app.workspace import WORKSPACES_FILE, Workspace
from foundation_model.app.workspace_commands import (
    MAX_GIVEN_PATHS,
    AllowedCommand,
    CommandError,
    allow,
    allowed_commands,
    program_folders,
    run_command,
    sandbox_plan,
)
from foundation_model.services import sandbox

SUPPORT = sandbox.support()
needs_sandbox = pytest.mark.skipif(not SUPPORT.available, reason=f"no sandbox on this machine: {SUPPORT.reason}")
RUNNER = Path(sandbox.__file__).with_name("command_runner.py")
PACKAGE_ROOT = Path(sandbox.__file__).resolve().parents[2]


@pytest.fixture()
def home(tmp_path: Path) -> Path:
    """ASBLE_HOME as the app tests set it (tests/app/conftest.py), with a key file in it."""
    folder = tmp_path / "asble-home"
    (folder / "credentials").mkdir(parents=True)
    (folder / "server").mkdir()
    (folder / "server" / "keys.json").write_text('{"keys": "secret"}')
    return folder


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


@pytest.fixture()
def outside(tmp_path: Path) -> Path:
    """A folder beside the project, with a file the command must not read."""
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "private.txt").write_text("not for the command")
    return folder


def _script(folder: Path, name: str, body: str) -> Path:
    path = folder / name
    path.write_text(textwrap.dedent(body))
    return path


PROBE = """
    import os, socket, sys, tempfile

    def attempt(label, action):
        try:
            action()
            print(label, "allowed")
        except OSError as exc:
            print(label, "refused", type(exc).__name__)

    def write(path):
        with open(path, "w") as handle:
            handle.write("x")

    for argument in sys.argv[1:]:
        label, _, path = argument.partition("=")
        if label.startswith("read"):
            attempt(label, lambda: open(path).read())
        elif label.startswith("write"):
            attempt(label, lambda: write(path))
        elif label.startswith("list"):
            attempt(label, lambda: os.listdir(path))
    attempt("socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).close())
    attempt("unix-socket", lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close())
    with tempfile.NamedTemporaryFile() as handle:
        handle.write(b"x")
        print("tempfile in TMPDIR", os.path.dirname(handle.name) == os.environ["TMPDIR"])
    print("TMPDIR", os.environ["TMPDIR"])
    print("USER", bool(os.environ.get("USER")))
"""


def _probe_command(*arguments: str, in_sandbox: bool = True) -> AllowedCommand:
    return AllowedCommand(name="probe", argv=(sys.executable, "probe.py", *arguments), timeout=60, sandbox=in_sandbox)


# ---------------------------------------------------------------------------------- what it reaches
@needs_sandbox
def test_a_sandboxed_command_changes_only_its_folder_and_has_no_network(
        home: Path, project: Path, outside: Path) -> None:
    _script(project, "probe.py", PROBE)
    command = _probe_command(
        f"write-inside={project / 'made.txt'}", f"read-outside={outside / 'private.txt'}",
        f"write-outside={outside / 'new.txt'}", f"read-keys={home / 'server' / 'keys.json'}",
        f"list-home={Path.home()}", "list-tmp=/tmp", "list-root=/", "read-passwd=/etc/passwd",
        "list-proc=/proc/self/fd")
    result = run_command(Workspace.open(project, home=home), command, home=home)
    assert result.sandboxed and result.ok, result.output
    lines = set(result.output.splitlines())
    assert "write-inside allowed" in lines and (project / "made.txt").read_text() == "x"
    for label in ("read-outside", "write-outside", "read-keys", "list-home", "list-tmp", "list-root",
                  "read-passwd", "list-proc", "socket", "unix-socket"):
        assert f"{label} refused PermissionError" in lines, (label, result.output)
    assert not (outside / "new.txt").exists()
    assert "tempfile in TMPDIR True" in lines and "USER True" in lines
    private = next(line.split(" ", 1)[1] for line in result.output.splitlines() if line.startswith("TMPDIR "))
    assert Path(private).name.startswith("asble-run-probe-") and not Path(private).exists()  # removed afterwards


@needs_sandbox
def test_a_projects_tests_run_in_the_sandbox(home: Path, project: Path) -> None:
    _script(project, "test_sample.py", """
        import asyncio, os, subprocess, sys

        import pytest

        def test_files_in_the_project():
            with open("made-by-test.txt", "w") as handle:
                handle.write("ok")
            assert open("made-by-test.txt").read() == "ok"

        def test_a_temporary_folder(tmp_path):
            (tmp_path / "x").write_text("y")
            assert (tmp_path / "x").read_text() == "y"

        def test_asyncio_and_subprocesses():
            async def answer():
                return 42
            assert asyncio.run(answer()) == 42
            done = subprocess.run([sys.executable, "-c", "print(6 * 7)"], capture_output=True, text=True)
            assert done.stdout.strip() == "42"

        def test_the_home_folder_stays_closed():
            with pytest.raises(PermissionError):
                os.listdir(os.path.expanduser("~"))
    """)
    command = AllowedCommand(name="tests", argv=(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                                 "test_sample.py"), timeout=120)
    result = run_command(Workspace.open(project, home=home), command, home=home)
    assert result.sandboxed and result.ok, result.output
    assert "4 passed" in result.output and (project / "made-by-test.txt").exists()


@needs_sandbox
def test_the_owner_gives_more_with_read_write_and_network(home: Path, project: Path, tmp_path: Path) -> None:
    data, results = tmp_path / "data", tmp_path / "results"
    data.mkdir()
    results.mkdir()
    (data / "input.txt").write_text("input")
    _script(project, "probe.py", PROBE)
    root, command, _ = allow(home, project, "probe", [
        sys.executable, "probe.py", f"read-data={data / 'input.txt'}", f"write-results={results / 'out.txt'}",
        f"write-data={data / 'changed.txt'}"], read=[str(data)], write=[str(results)], network=True)
    stored = allowed_commands(home, project)["probe"]
    assert stored == command and stored.read == (str(data.resolve()),) and stored.write == (str(results.resolve()),)
    assert stored.network and stored.sandbox
    plan = sandbox_plan(Workspace.open(root, home=home), stored, sys.executable, home=home)
    words = plan.describe(root)
    assert "in a sandbox" in words and str(results.resolve()) in words and str(data.resolve()) in words
    assert "may use the network" in words
    result = run_command(Workspace.open(root, home=home), stored, home=home)
    lines = set(result.output.splitlines())
    assert result.sandboxed and result.ok, result.output
    assert {"read-data allowed", "write-results allowed", "write-data refused PermissionError",
            "socket allowed", "unix-socket refused PermissionError"} <= lines  # only read, as given
    assert (results / "out.txt").exists() and not (data / "changed.txt").exists()


def test_paths_that_may_not_be_given_are_refused(home: Path, project: Path, tmp_path: Path) -> None:
    (home / "models").mkdir()
    cases = [
        ({"read": ["/"]}, "it is the whole file system"),
        ({"read": [str(Path.home())]}, "it is your whole home folder"),
        ({"write": [str(home / "models")]}, "a command may not change Asble's own files"),
        ({"read": [str(home / "credentials")]}, "it holds Asble's saved credentials or backups"),
        ({"read": [str(tmp_path)]}, "it holds Asble's home"),
        ({"read": [str(tmp_path / "missing")]}, "there is no such file or folder"),
        ({"read": [str(project)] * (MAX_GIVEN_PATHS + 1)}, f"at most {MAX_GIVEN_PATHS} paths"),
        ({"sandbox": False, "network": True}, "--read, --write and --network give a sandboxed command more"),
    ]
    for fields, message in cases:
        with pytest.raises(CommandError, match=message):
            allow(home, project, "tests", ["python3", "-m", "pytest"], **fields)  # type: ignore[arg-type]
    assert allowed_commands(home, project) == {}


@needs_sandbox
def test_a_path_given_earlier_is_checked_again_before_each_run(home: Path, project: Path, tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    allow(home, project, "tests", [sys.executable, "-c", "print(1)"], read=[str(data)])
    data.rmdir()
    command = allowed_commands(home, project)["tests"]
    with pytest.raises(CommandError, match="given when tests was allowed, cannot be given now: it no longer exists"):
        sandbox_plan(Workspace.open(project, home=home), command, sys.executable, home=home)


@needs_sandbox
def test_a_workspace_that_holds_asbles_home_is_not_given_to_a_sandboxed_command(home: Path, tmp_path: Path) -> None:
    workspace = Workspace.open(tmp_path, home=home)  # holds ASBLE_HOME (tmp_path/asble-home)
    command = AllowedCommand(name="tests", argv=(sys.executable, "-c", "print(1)"))
    with pytest.raises(CommandError, match=r"it holds Asble's home.*--no-sandbox"):
        sandbox_plan(workspace, command, sys.executable, home=home)


# ---------------------------------------------------------------------------------- without a sandbox
def test_without_a_sandbox_the_command_runs_with_the_owners_rights_and_says_so(
        home: Path, project: Path, outside: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _script(project, "probe.py", PROBE)
    command = _probe_command(f"read-outside={outside / 'private.txt'}")
    monkeypatch.setattr(sandbox, "support", lambda: sandbox.Support(False, reason="testing"))
    plan = sandbox_plan(Workspace.open(project, home=home), command, sys.executable, home=home)
    assert not plan.sandboxed and plan.describe(project) == (
        "with your rights, because this computer cannot make a sandbox (testing): it can read and change your "
        "files and use the network")
    result = run_command(Workspace.open(project, home=home), command, home=home)
    assert not result.sandboxed and result.ok and "read-outside allowed" in result.output
    monkeypatch.undo()
    unsandboxed = _probe_command(in_sandbox=False)
    assert sandbox_plan(Workspace.open(project, home=home), unsandboxed, sys.executable,
                        home=home).why == "you allowed it with --no-sandbox"


def test_a_command_allowed_before_sandboxes_runs_in_one(home: Path, project: Path) -> None:
    (home / WORKSPACES_FILE).write_text(json.dumps({"commands": {str(project.resolve()): {
        "tests": {"argv": ["python3", "-m", "pytest"], "timeout": 60, "keep_env": [], "allowed_at": ""}}}}))
    command = allowed_commands(home, project)["tests"]
    assert command.sandbox and not command.network and command.read == () and command.write == ()


# ---------------------------------------------------------------------------------- the program's own files
def test_a_program_gets_its_own_installation_and_no_more(tmp_path: Path) -> None:
    user_home, asble_home = tmp_path / "home", tmp_path / "home" / ".local" / "share" / "asble"
    base = tmp_path / "pythons" / "3.13"
    (base / "bin").mkdir(parents=True)
    (base / "bin" / "python").write_text("")
    venv = user_home / "projects" / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(base / "bin" / "python")
    (venv / "pyvenv.cfg").write_text(f"home = {base / 'bin'}\nversion = 3.13.0\n")
    folders = program_folders(str(venv / "bin" / "python"), asble_home=asble_home, user_home=user_home)
    assert folders == [venv.resolve(), base.resolve()]
    tool = user_home / ".local" / "bin" / "tool"  # ~/.local holds other programs' data: only its bin is given
    tool.parent.mkdir(parents=True)
    tool.write_text("")
    assert program_folders(str(tool), asble_home=asble_home, user_home=user_home) == [tool.parent.resolve()]
    loose = user_home / "bin" / "loose"  # its installation would be the whole home folder
    loose.parent.mkdir()
    loose.write_text("")
    assert program_folders(str(loose), asble_home=asble_home, user_home=user_home) == [loose.parent.resolve()]
    assert program_folders("/usr/bin/env", asble_home=asble_home, user_home=user_home) == []  # the system's own


@needs_sandbox
def test_a_script_also_gets_the_program_that_runs_it(
        home: Path, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = tmp_path / "runtime"
    (runtime / "bin").mkdir(parents=True)
    (runtime / "bin" / "asble-test-python").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", f"{runtime / 'bin'}{os.pathsep}{os.environ.get('PATH', os.defpath)}")
    script = _script(project, "check.py", "#!/usr/bin/env asble-test-python\nimport sys\nprint('ran by', "
                                          "sys.version_info[0])\n")
    script.chmod(0o755)
    command = AllowedCommand(name="tests", argv=("./check.py",))
    plan = sandbox_plan(Workspace.open(project, home=home), command, str(script), home=home)
    assert str(runtime.resolve()) in plan.spec["run"]
    result = run_command(Workspace.open(project, home=home), command, home=home)
    assert result.sandboxed and result.ok and "ran by 3" in result.output, result.output


@needs_sandbox
@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_runs_in_the_sandbox_without_the_owners_settings_unless_they_are_given(
        home: Path, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    owner = tmp_path / "owner-home"
    owner.mkdir()
    (owner / ".gitconfig").write_text("[alias]\n\thello = status --short\n")
    monkeypatch.setenv("HOME", str(owner))
    for name in [name for name in os.environ if name.startswith("GIT_CONFIG")]:
        monkeypatch.delenv(name)
    subprocess.run(["git", "init", "-q", str(project)], check=True, capture_output=True)
    (project / "new.txt").write_text("x")
    workspace = Workspace.open(project, home=home)
    result = run_command(workspace, AllowedCommand(name="tests", argv=("git", "status", "--short")), home=home)
    assert result.sandboxed and result.ok and "?? new.txt" in result.output, result.output
    assert "unable to access" not in result.output  # told to skip the settings it may not read
    assert not run_command(workspace, AllowedCommand(name="hello", argv=("git", "hello")), home=home).ok
    allow(home, project, "hello", ["git", "hello"], read=[str(owner / ".gitconfig")])
    result = run_command(workspace, allowed_commands(home, project)["hello"], home=home)
    assert result.ok and "?? new.txt" in result.output, result.output  # the alias from the owner's settings


# ---------------------------------------------------------------------------------- the runner itself
def _runner(spec: dict[str, object], program: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-I", "-B", str(RUNNER), json.dumps(spec), "--", *program],
                          cwd=cwd, capture_output=True, text=True, timeout=60, check=False)


def _spec(project: Path, home: Path, **changes: object) -> dict[str, object]:
    spec: dict[str, object] = {"name": "tests", "package_root": str(PACKAGE_ROOT), "network": False,
                               "run": [*sandbox.SYSTEM, str(project)], "read": list(sandbox.SYSTEM_FILES),
                               "write": [str(project)], "closed": [str(home), str(Path.home()), "/"]}
    spec.update(changes)
    return spec


@needs_sandbox
def test_the_runner_starts_nothing_when_the_sandbox_does_not_hold(home: Path, project: Path) -> None:
    done = _runner(_spec(project, home, closed=[str(project)]), ["/bin/sh", "-c", "echo ran > ran.txt"], project)
    assert done.returncode == 126 and "tests did not run: its sandbox could not be set up" in done.stderr
    assert not (project / "ran.txt").exists()


@needs_sandbox
def test_the_runner_says_which_program_cannot_start_in_the_sandbox(home: Path, project: Path, tmp_path: Path) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    tool = tools / "tool.sh"
    tool.write_text("#!/bin/sh\necho ran\n")
    tool.chmod(0o755)
    done = _runner(_spec(project, home), [str(tool)], project)
    assert done.returncode == 126 and f"could not start {tool} in its sandbox (Permission denied)" in done.stderr
    assert "--read FOLDER" in done.stderr and "ran" not in done.stdout
    done = _runner(_spec(project, home), ["/bin/sh", "-c", "echo ran"], project)
    assert done.returncode == 0 and done.stdout == "ran\n"


# ---------------------------------------------------------------------------------- asble workspace allow
@needs_sandbox
def test_workspace_allow_and_list_show_how_a_command_runs(project: Path, tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    home, data = str(tmp_path / "asble-home"), tmp_path / "data"
    data.mkdir()
    assert main(["workspace", "allow", str(project), "probe", "--read", str(data), "--network", "--home", home,
                 "--", sys.executable, "probe.py"]) == 0
    out = capsys.readouterr().out
    assert "in a sandbox: it can change only" in out and "may use the network" in out and str(data.resolve()) in out
    assert main(["workspace", "allow", str(project), "loose", "--no-sandbox", "--home", home, "--",
                 sys.executable, "-c", "print(1)"]) == 0
    assert "with your rights, because you allowed it with --no-sandbox" in capsys.readouterr().out
    assert main(["workspace", "allow", str(project), "both", "--no-sandbox", "--network", "--home", home, "--",
                 "python3"]) == 1
    assert "with --no-sandbox it already runs with all your rights" in capsys.readouterr().err
    assert main(["workspace", "list", "--home", home]) == 0
    listed = capsys.readouterr().out
    assert "yes, + network, + 1 read" in listed and "no (--no-sandbox)" in listed
    assert main(["workspace", "list", "--json", "--commands", "--home", home]) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["probe"]["sandbox"] and rows["probe"]["network"] and rows["probe"]["read"] == [str(data.resolve())]
    assert rows["loose"]["sandbox"] is False and set(rows) == {"probe", "loose"}
