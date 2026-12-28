"""Plugins run in a sandbox (services/sandbox.py, services/plugin_runner.py): Landlock limits the files a
plugin can open, seccomp the sockets it can make, and its environment holds no keys.

The tests that need the kernel's sandbox run real plugins in it and skip where this machine has none;
the seccomp filter's decisions are also checked without the kernel, by running its BPF program here."""

from __future__ import annotations

import json
import os
import pty
import signal
import socket
import stat
import struct
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services import sandbox
from foundation_model.services.paths import Home
from foundation_model.services.plugins import PLUGIN_API_VERSION, PluginManager

SUPPORT = sandbox.support()
needs_sandbox = pytest.mark.skipif(not SUPPORT.available, reason=f"no sandbox here: {SUPPORT.reason}")

# A plugin that tries what its first argument lists, [[label, kind, target], ...], and prints what happened.
PROBE = '''
import fcntl, json, os, socket, termios
from pathlib import Path


def attempt(kind, target):
    if kind == "read":
        return Path(target).read_text()
    if kind == "list":
        return sorted(os.listdir(target))
    if kind == "write":
        Path(target).write_text("written")
        return "written"
    if kind == "socket":
        socket.socket(getattr(socket, target), socket.SOCK_STREAM).close()
        return "made"
    if kind == "connect":
        host, port = target.rsplit(":", 1)
        with socket.create_connection((host, int(port)), timeout=10) as connection:
            return connection.recv(16).decode()
    if kind == "env":
        return os.environ.get(target)
    if kind == "kill":
        os.kill(int(target), 0)
        return "sent"
    if kind == "tiocsti":
        fcntl.ioctl(0, termios.TIOCSTI, b"x")
        return "typed"
    raise ValueError(kind)


def main(argv, context):
    report = {"sandboxed": context.sandboxed, "data_dir": str(context.data_dir), "HOME": os.environ.get("HOME"),
              "api_version": context.api_version}
    for label, kind, target in json.loads(argv[0]):
        try:
            report[label] = ["ok", attempt(kind, target)]
        except PermissionError as exc:
            report[label] = ["refused", exc.errno]
        except OSError as exc:
            report[label] = ["error", f"{type(exc).__name__}: {exc}"]
    print(json.dumps(report))
    return 0
'''


@pytest.fixture()
def home(tmp_path: Path) -> Home:
    return Home(tmp_path / "home")


@pytest.fixture(autouse=True)
def _no_debug(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ASBLE_DEBUG", raising=False)


def run(home: Home, capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = dispatch([*argv, "--home", str(home.root)])
    out, err = capsys.readouterr()
    return code, out, err


def plugin(home: Home, name: str, code: str, *, trust: bool = True, sandboxed: bool = True, **manifest: Any) -> Path:
    folder = home.plugins_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plugin.json").write_text(json.dumps({"name": name, "version": "1.0", "description": "test plugin",
                                                    **manifest}))
    (folder / "plugin.py").write_text(code)
    if trust:
        PluginManager(home).trust(name, sandboxed=sandboxed)
    return folder


def probe(home: Home, capsys: pytest.CaptureFixture[str], steps: list[list[str]], *words: str,
          before: tuple[str, ...] = ()) -> tuple[dict[str, Any], str]:
    code = dispatch(["plugins", "run", "--home", str(home.root), *before, "probe", json.dumps(steps), *words])
    out, err = capsys.readouterr()
    assert code == 0, err
    return json.loads(out.strip().splitlines()[-1]), err


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


# ---------------------------------------------------------------------------------- files and environment
@needs_sandbox
def test_a_sandboxed_plugin_reads_only_its_own_files_and_writes_only_its_data(
        home: Home, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-" + "a" * 24)
    monkeypatch.setenv("HF_TOKEN", "hf_" + "b" * 24)
    monkeypatch.setenv("SSH_AUTH_SOCK", str(tmp_path / "agent.sock"))
    home.server_dir.mkdir(parents=True)
    home.keys_path.write_text("{}")
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    folder = plugin(home, "probe", PROBE)
    data = home.plugin_data_dir / "probe"
    report, _ = probe(home, capsys, [
        ["own file", "read", str(folder / "plugin.json")], ["server keys", "read", str(home.keys_path)],
        ["asble home", "list", str(home.root)], ["a file elsewhere", "read", str(outside)],
        ["passwd", "read", "/etc/passwd"], ["the root folder", "list", "/"],
        ["data", "write", str(data / "note.txt")], ["temporary", "write", str(data / "tmp" / "t.txt")],
        ["own folder", "write", str(folder / "extra.py")], ["elsewhere", "write", str(tmp_path / "escape.txt")],
        ["openai", "env", "OPENAI_API_KEY"], ["hf", "env", "HF_TOKEN"], ["agent", "env", "SSH_AUTH_SOCK"]])
    assert report["sandboxed"] is True and report["api_version"] == PLUGIN_API_VERSION
    assert report["data_dir"] == str(data) and report["HOME"] == str(data)
    assert report["own file"][0] == "ok"
    for label in ("server keys", "asble home", "a file elsewhere", "passwd", "the root folder", "own folder",
                  "elsewhere"):
        assert report[label][0] == "refused", label
    assert report["data"] == ["ok", "written"] == report["temporary"]
    assert (data / "note.txt").read_text() == "written"
    assert not (tmp_path / "escape.txt").exists() and not (folder / "extra.py").exists()
    assert report["openai"] == report["hf"] == report["agent"] == ["ok", None]
    assert stat.S_IMODE(data.stat().st_mode) == 0o700


@needs_sandbox
def test_links_in_its_data_folder_lead_nowhere(home: Home, tmp_path: Path,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "secret.txt").write_text("private")
    plugin(home, "probe", PROBE)
    link = PluginManager(home).data_dir("probe") / "link.txt"
    link.symlink_to(tmp_path / "secret.txt")
    report, _ = probe(home, capsys, [["through a link", "read", str(link)]])
    assert report["through a link"][0] == "refused"


@needs_sandbox
def test_files_named_on_the_command_line_can_be_read(home: Home, tmp_path: Path,
                                                     capsys: pytest.CaptureFixture[str],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    notes, option, other = tmp_path / "notes.txt", tmp_path / "option.txt", tmp_path / "other.txt"
    notes.write_text("my notes")
    option.write_text("from an option")
    other.write_text("not named")
    plugin(home, "probe", PROBE)
    steps = [["notes", "read", str(notes)], ["option", "read", str(option)], ["other", "read", str(other)]]
    report, _ = probe(home, capsys, steps, str(notes), f"--config={option}")
    assert report["notes"] == ["ok", "my notes"] and report["option"] == ["ok", "from an option"]
    assert report["other"][0] == "refused"
    monkeypatch.chdir(tmp_path)  # a relative name counts from the current folder
    report, _ = probe(home, capsys, [["relative", "read", "notes.txt"]], "notes.txt")
    assert report["relative"] == ["ok", "my notes"]


@needs_sandbox
def test_naming_a_folder_of_keys_gives_it_with_a_warning(home: Home, tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str],
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    user = tmp_path / "user"
    (user / ".ssh").mkdir(parents=True)
    (user / ".ssh" / "config").write_text("Host example.org")
    monkeypatch.setenv("HOME", str(user))
    plugin(home, "probe", PROBE)
    report, err = probe(home, capsys, [["ssh", "read", str(user / ".ssh" / "config")]], str(user / ".ssh"))
    assert report["ssh"] == ["ok", "Host example.org"]  # the owner named it
    assert f"({user / '.ssh'} is given to the plugin to read: careful, ~/.ssh usually holds keys or passwords)" in err


@needs_sandbox
def test_asbles_own_files_are_not_given_by_naming_them(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    profiles = home.root / "profiles.json"
    plugin(home, "probe", PROBE)
    profiles.write_text("{}")
    report, err = probe(home, capsys, [["profiles", "read", str(profiles)]], str(profiles))
    assert report["profiles"][0] == "refused"
    assert f"({profiles} is not given to the plugin: it is in Asble's home; to give it anyway, add --read" in err
    report, _ = probe(home, capsys, [["profiles", "read", str(profiles)]], before=("--read", str(profiles)))
    assert report["profiles"] == ["ok", "{}"]


@needs_sandbox
def test_the_owner_can_give_a_folder_to_change_for_one_run(home: Home, tmp_path: Path,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    out.mkdir()
    plugin(home, "probe", PROBE)
    report, _ = probe(home, capsys, [["out", "write", str(out / "a.txt")]], before=("--write", str(out)))
    assert report["out"] == ["ok", "written"]
    report, _ = probe(home, capsys, [["out", "write", str(out / "b.txt")]])  # the next run has not got it
    assert report["out"][0] == "refused" and not (out / "b.txt").exists()


@pytest.mark.parametrize(("flag", "where", "problem"), [
    ("--write", "home", "it holds Asble's home"), ("--write", "profiles", "a plugin may not change Asble's own files"),
    ("--read", "credentials", "it holds Asble's saved credentials or backups"),
    ("--read", "missing", "there is no such file or folder"), ("--read", "/", "it is the whole file system"),
    ("--read", "user home", "it is your whole home folder")])
def test_what_the_owner_gives_cannot_be_asbles_home_or_everything(home: Home, tmp_path: Path,
                                                                 capsys: pytest.CaptureFixture[str], flag: str,
                                                                 where: str, problem: str) -> None:
    plugin(home, "probe", PROBE)
    (home.root / "profiles.json").write_text("{}")
    home.credentials_dir.mkdir()
    path = {"home": str(home.root), "profiles": str(home.root / "profiles.json"), "credentials":
            str(home.credentials_dir), "missing": str(tmp_path / "missing"), "user home": str(Path.home())}.get(
        where, where)
    code = dispatch(["plugins", "run", "--home", str(home.root), flag, path, "probe", "[]"])
    assert code == 1 and problem in capsys.readouterr().err


# ---------------------------------------------------------------------------------- permissions in plugin.json
@needs_sandbox
def test_permissions_in_plugin_json_give_what_they_name_and_nothing_more(home: Home, tmp_path: Path,
                                                                        capsys: pytest.CaptureFixture[str]) -> None:
    shared, other, exports = tmp_path / "shared", tmp_path / "other", tmp_path / "exports"
    for folder in (shared, other, exports):
        folder.mkdir()
    (shared / "a.txt").write_text("shared text")
    (other / "b.txt").write_text("not shared")
    home.root.mkdir(parents=True)
    (home.root / "profiles.json").write_text("{}")
    plugin(home, "probe", PROBE, permissions={"read": [str(shared), str(tmp_path / "missing")],
                                              "write": [str(exports), str(home.root / "profiles.json")]})
    report, err = probe(home, capsys, [
        ["shared", "read", str(shared / "a.txt")], ["other", "read", str(other / "b.txt")],
        ["export", "write", str(exports / "out.txt")], ["into shared", "write", str(shared / "new.txt")],
        ["profiles", "write", str(home.root / "profiles.json")], ["socket", "socket", "AF_INET"]])
    assert report["shared"] == ["ok", "shared text"] and report["other"][0] == "refused"
    assert report["export"] == ["ok", "written"] and report["into shared"][0] == "refused"
    assert report["profiles"][0] == "refused" and report["socket"][0] == "refused"
    assert f"({tmp_path / 'missing'}, which plugin probe asks to read, is not given to it: it does not exist)" in err
    assert "profiles.json, which plugin probe asks to change, is not given to it: a plugin may not change Asble's own " \
           "files" in err


@pytest.mark.parametrize(("asked", "problem"), [
    ({"read": ["relative/path"]}, "is not a full path (start it with / or ~/)"),
    ({"read": "/etc"}, "read must be a list of paths"), ({"network": "yes"}, "network must be true or false"),
    ({"devices": ["/dev/sda"]}, "has devices, which this Asble does not know"),
    ({"read": [f"/srv/{i}" for i in range(21)]}, "asks for more than 20 paths"), (["read"], "must be an object")])
def test_permissions_that_are_not_well_formed_are_refused_before_any_code_runs(
        home: Home, capsys: pytest.CaptureFixture[str], asked: Any, problem: str) -> None:
    plugin(home, "probe", PROBE, trust=False, permissions=asked)
    code, _, err = run(home, capsys, "plugins", "trust", "probe", "--yes")
    assert code == 1 and problem in err and "it was not loaded" in err
    code, out, _ = run(home, capsys, "plugins", "list", "--json")
    assert json.loads(out)[0]["asks_for"] == "invalid permissions" and json.loads(out)[0]["sandbox"] is None


def test_trust_says_what_the_plugin_will_be_able_to_do(home: Home, tmp_path: Path,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "exports").mkdir()
    plugin(home, "probe", PROBE, trust=False, permissions={
        "read": ["~/.ssh", "~", str(home.root / "sessions")], "write": [str(tmp_path / "exports")], "network": True})
    code, out, _ = run(home, capsys, "plugins", "trust", "probe", "--yes")
    assert code == 0
    assert f"keep data in {home.plugin_data_dir / 'probe'}" in out
    assert "  read ~/.ssh  (careful: ~/.ssh usually holds keys or passwords)" in out
    assert "  read ~: not given (it is your whole home folder)" in out
    assert f"  read {home.root / 'sessions'}  (careful: it is in Asble's home)  (it does not exist now" in out
    assert f"  read and change {tmp_path / 'exports'}\n" in out
    assert "  use the network: whatever it can read, it can send anywhere" in out
    code, out, _ = run(home, capsys, "plugins", "list")
    assert "network, 3 to read, 1 to change" in out and "sandbox on this machine:" in out


# ---------------------------------------------------------------------------------- network
@needs_sandbox
def test_no_sockets_without_the_network_and_only_internet_ones_with_it(home: Home, tmp_path: Path,
                                                                      capsys: pytest.CaptureFixture[str]) -> None:
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(30)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(tmp_path / "agent.sock"))
    listener.listen()

    def answer() -> None:
        try:
            connection, _ = server.accept()
            connection.sendall(b"hello")
            connection.close()
        except OSError:
            pass

    steps = [["tcp", "socket", "AF_INET"], ["tcp6", "socket", "AF_INET6"], ["unix", "socket", "AF_UNIX"],
             ["connect", "connect", f"127.0.0.1:{server.getsockname()[1]}"]]
    try:
        plugin(home, "probe", PROBE)
        report, _ = probe(home, capsys, steps)
        assert [report[label] for label in ("tcp", "tcp6", "unix", "connect")] == [["refused", 13]] * 4
        plugin(home, "probe", PROBE, permissions={"network": True})
        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        report, _ = probe(home, capsys, steps)
        thread.join(timeout=30)
        assert report["tcp"] == ["ok", "made"] and report["connect"] == ["ok", "hello"]
        assert report["unix"] == ["refused", 13]  # local sockets stay closed: no SSH agent, Docker or desktop bus
    finally:
        server.close()
        listener.close()


# ---------------------------------------------------------------------------------- terminal, signals, processes
@needs_sandbox
def test_a_plugin_cannot_type_into_the_terminal_or_signal_asble(home: Home, capsys: pytest.CaptureFixture[str],
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    master, terminal = pty.openpty()
    try:
        with open(terminal, "rb", buffering=0, closefd=False) as stdin:
            monkeypatch.setattr(sys, "stdin", stdin)
            plugin(home, "probe", PROBE)
            report, _ = probe(home, capsys, [["type", "tiocsti", ""], ["signal", "kill", str(os.getpid())]])
    finally:
        os.close(master)
        os.close(terminal)
    assert report["type"] == ["refused", 13]  # EACCES: seccomp's answer, whatever the terminal is
    if SUPPORT.landlock >= 6:
        assert report["signal"] == ["refused", 1]


@needs_sandbox
def test_programs_a_plugin_leaves_running_are_stopped_with_it(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    plugin(home, "spawner", "import subprocess\n\n\ndef main(argv, context):\n"
                            "    print(subprocess.Popen(['sleep', '60']).pid)\n    return 0\n")
    assert dispatch(["plugins", "run", "--home", str(home.root), "spawner"]) == 0
    pid = int(capsys.readouterr().out.split()[-1])
    deadline = time.monotonic() + 10
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive(pid)


@pytest.mark.parametrize("sandboxed", [True, False])
@pytest.mark.parametrize(("body", "expected"), [("return 3", 3), ("return 300", 1), ("raise SystemExit(4)", 4),
                                                ("return None", 0)])
def test_the_plugins_exit_code_is_the_commands(home: Home, capsys: pytest.CaptureFixture[str], body: str,
                                               expected: int, sandboxed: bool) -> None:
    if sandboxed and not SUPPORT.available:
        pytest.skip(f"no sandbox here: {SUPPORT.reason}")
    plugin(home, "exits", f"def main(argv, context):\n    {body}\n", sandboxed=sandboxed)
    command = ["plugins", "run", "--home", str(home.root), "exits"]
    if sandboxed or "SystemExit" not in body:
        assert dispatch(command) == expected
    else:  # in Asble's own process, SystemExit ends the command with its code, as it always did
        with pytest.raises(SystemExit) as stopped:
            dispatch(command)
        assert stopped.value.code == expected


@needs_sandbox
def test_ctrl_c_stops_a_sandboxed_plugin(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    plugin(home, "sleeper", "import time\n\n\ndef main(argv, context):\n    time.sleep(60)\n    return 0\n")

    def interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 1.5)
    started = time.monotonic()
    try:
        result = PluginManager(home).run("sleeper", [])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert result == 130 and time.monotonic() - started < 20


# ---------------------------------------------------------------------------------- trust records and machines
@needs_sandbox
def test_plugins_trusted_before_the_sandbox_run_in_it(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    plugin(home, "probe", PROBE, trust=False)
    digest = PluginManager(home).digest("probe")  # a record from interface version 1 has no "sandbox"
    (home.plugins_dir / "trusted.json").write_text(json.dumps(
        {"plugins": {"probe": {"sha256": digest, "trusted_at": "2026-01-01T00:00:00Z"}}}))
    report, _ = probe(home, capsys, [])
    assert report["sandboxed"] is True


@needs_sandbox
def test_code_changed_after_the_check_is_not_run(home: Home, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    folder = plugin(home, "late", "def main(argv, context):\n    print('trusted code')\n")
    trusted = PluginManager(home).digest("late")
    (folder / "plugin.py").write_text("def main(argv, context):\n    print('other code')\n")
    monkeypatch.setattr(PluginManager, "digest", lambda self, name: trusted)  # as if it changed just after the check
    assert dispatch(["plugins", "run", "--home", str(home.root), "late"]) == 1
    out, err = capsys.readouterr()
    assert "plugin late changed since you trusted it, so it was not loaded" in err and "other code" not in out


def test_where_there_is_no_sandbox_a_plugin_runs_only_if_trusted_without_one(
        home: Home, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "support", lambda: sandbox.Support(False, reason="plugins can be sandboxed only "
                                                                                    "on Linux"))
    marker = tmp_path / "ran"
    plugin(home, "plain", trust=False, code="from pathlib import Path\n\n\ndef main(argv, context):\n"
                                            f"    Path({str(marker)!r}).write_text(str(context.sandboxed))\n")
    code, out, _ = run(home, capsys, "plugins", "trust", "plain", "--yes")
    assert code == 0 and "so it will not run here unless you trust it with --no-sandbox" in out
    assert dispatch(["plugins", "run", "--home", str(home.root), "plain"]) == 1
    err = capsys.readouterr().err
    assert "this machine cannot make one: plugins can be sandboxed only on Linux" in err
    assert "asble plugins trust plain --no-sandbox" in err and not marker.exists()
    code, out, _ = run(home, capsys, "plugins", "trust", "plain", "--yes", "--no-sandbox")
    assert code == 0 and "it can read, change and send any file you can" in out and "without a sandbox" in out
    assert dispatch(["plugins", "run", "--home", str(home.root), "plain"]) == 0
    assert marker.read_text() == "False" and "runs without a sandbox, with all your rights" in capsys.readouterr().err
    code, out, _ = run(home, capsys, "plugins", "list", "--json")
    assert json.loads(out)[0]["sandbox"] is False
    code, out, _ = run(home, capsys, "security", "audit", "--json")
    check = next(c for c in json.loads(out) if c["check"] == "plugins")
    assert check["status"] == "warn" and "without a sandbox, with all your rights: plain" in check["detail"]


@needs_sandbox
def test_the_security_audit_says_trusted_plugins_are_sandboxed(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    plugin(home, "probe", PROBE)
    _, out, _ = run(home, capsys, "security", "audit", "--json")
    check = next(c for c in json.loads(out) if c["check"] == "plugins")
    assert check["status"] == "ok" and f"run in a sandbox (Landlock {SUPPORT.landlock} and seccomp" in check["detail"]


def test_backups_keep_a_plugins_data_but_not_its_temporary_files(home: Home,
                                                                  capsys: pytest.CaptureFixture[str]) -> None:
    data = PluginManager(home).data_dir("probe")
    (data / "index.json").write_text("{}")
    (data / "tmp" / "scratch.bin").write_bytes(b"x" * 64)
    code, out, err = run(home, capsys, "backup", "create", "--json")
    assert code == 0, err
    with tarfile.open(json.loads(out)["path"]) as archive:
        names = archive.getnames()
    assert "plugin-data/probe/index.json" in names and not any("/tmp/" in name for name in names)
    assert [oct(stat.S_IMODE(folder.stat().st_mode)) for folder in (home.plugin_data_dir, data, data / "tmp")] == \
        ["0o700"] * 3


# ---------------------------------------------------------------------------------- the mechanism itself
ALLOW, EACCES, ENOSYS = 0x7FFF0000, 0x00050000 | 13, 0x00050000 | 38
ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}
NUMBERS = {"x86_64": {"read": 0, "socket": 41, "ioctl": 16, "io_uring_setup": 425, "keyctl": 250, "truncate": 76,
                      "openat": 257, "open": 2, "openat2": 437, "ptrace": 101},
           "aarch64": {"read": 63, "socket": 198, "ioctl": 29, "io_uring_setup": 425, "keyctl": 219, "truncate": 45,
                       "openat": 56, "openat2": 437, "ptrace": 117}}


def decide(program: list[tuple[int, int, int, int]], arch: int, nr: int, *args: int) -> int:
    """Run a classic BPF seccomp program on one system call, as the kernel would."""
    data = struct.pack("<iIQ6Q", nr, arch, 0, *(list(args) + [0] * (6 - len(args))))
    accumulator, pc = 0, 0
    while True:
        code, jt, jf, k = program[pc]
        if code == 0x20:
            accumulator, pc = struct.unpack_from("<I", data, k)[0], pc + 1
        elif code == 0x54:
            accumulator, pc = accumulator & k, pc + 1
        elif code in (0x15, 0x35):
            taken = accumulator == k if code == 0x15 else accumulator >= k
            pc += 1 + (jt if taken else jf)
        elif code == 0x06:
            return k
        else:
            raise AssertionError(f"unexpected instruction {code:#x}")


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_the_seccomp_filter_decides_as_intended(machine: str) -> None:
    n, arch = NUMBERS[machine], ARCH[machine]
    closed = sandbox.seccomp_program(machine, network=False)
    open_ = sandbox.seccomp_program(machine, network=True)
    guarded = sandbox.seccomp_program(machine, network=False, guard_truncate=True)
    for program in (closed, open_, guarded):
        assert decide(program, arch, n["read"]) == ALLOW and decide(program, arch, n["ptrace"]) == ALLOW
        assert decide(program, arch, n["ioctl"], 0, 0x5401) == ALLOW  # TCGETS: is it a terminal
        assert decide(program, arch, n["ioctl"], 0, 0x5412) == EACCES == decide(program, arch, n["ioctl"], 0, 0x541C)
        assert decide(program, arch, n["socket"], socket.AF_UNIX) == EACCES
        assert decide(program, arch, n["socket"], 16) == EACCES == decide(program, arch, n["socket"], 17)  # netlink
        assert decide(program, arch, n["io_uring_setup"]) == EACCES == decide(program, arch, n["keyctl"])
        assert decide(program, 0x40000003, n["read"]) == EACCES  # the 32-bit convention
    if machine == "x86_64":
        assert decide(closed, arch, 0x40000000 | n["read"]) == EACCES  # x32
    for family in (socket.AF_INET, socket.AF_INET6):
        assert decide(closed, arch, n["socket"], family) == EACCES and decide(open_, arch, n["socket"], family) == ALLOW
    read_only_trunc, write_trunc = os.O_RDONLY | os.O_TRUNC, os.O_WRONLY | os.O_TRUNC
    assert decide(closed, arch, n["truncate"]) == ALLOW == decide(closed, arch, n["openat"], 0, 0, read_only_trunc)
    assert decide(guarded, arch, n["truncate"]) == EACCES and decide(guarded, arch, n["openat2"]) == ENOSYS
    assert decide(guarded, arch, n["openat"], 0, 0, read_only_trunc) == EACCES
    assert decide(guarded, arch, n["openat"], 0, 0, write_trunc) == ALLOW == decide(guarded, arch, n["openat"], 0, 0,
                                                                                    os.O_RDONLY)
    if "open" in n:
        assert decide(guarded, arch, n["open"], 0, read_only_trunc) == EACCES
        assert decide(guarded, arch, n["open"], 0, os.O_RDWR | os.O_TRUNC) == ALLOW


@pytest.mark.skipif(not sys.platform.startswith("linux") or os.uname().machine not in ARCH,
                    reason="the seccomp filter is for Linux on x86-64 and ARM64")
def test_the_kernel_applies_the_filter(tmp_path: Path) -> None:
    target = tmp_path / "kept.txt"
    target.write_text("kept")
    script = f"""
import ctypes, os, socket, sys
sys.path.insert(0, {str(Path(sandbox.__file__).parents[2])!r})
from foundation_model.services import sandbox
libc = ctypes.CDLL(None, use_errno=True)
assert sandbox._prctl(libc, 38, 1) == 0  # no_new_privs, then the filter alone, as Landlock 1 and 2 need it
sandbox._install_seccomp(libc, os.uname().machine, False, True)
results = []
for attempt in (lambda: os.truncate({str(target)!r}, 0), lambda: os.open({str(target)!r}, os.O_RDONLY | os.O_TRUNC),
                lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM),
                lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)):
    try:
        attempt()
        results.append("allowed")
    except PermissionError as exc:
        results.append(exc.errno)
libc.syscall.restype = ctypes.c_long
results.append(ctypes.get_errno() if libc.syscall(ctypes.c_long(437), -100, b"/", None, 0) == -1 else "allowed")
os.close(os.open({str(target)!r}, os.O_RDONLY))
results.append(open({str(target)!r}).read())
print(results)
"""
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[13, 13, 13, 13, 38, 'kept']"


def test_a_process_that_is_not_sandboxed_fails_the_check(tmp_path: Path) -> None:
    with pytest.raises(sandbox.SandboxError, match="no_new_privs or the seccomp filter is not in place"):
        sandbox.verify([tmp_path], network=False)


@needs_sandbox
def test_the_sandbox_is_not_applied_while_another_thread_runs() -> None:
    script = f"""
import sys, threading, time
sys.path.insert(0, {str(Path(sandbox.__file__).parents[2])!r})
from foundation_model.services import sandbox
threading.Thread(target=time.sleep, args=(5,), daemon=True).start()
try:
    sandbox.restrict(sandbox.Policy())
except sandbox.SandboxError as exc:
    print(exc)
"""
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60)
    assert "another thread is running in this process" in done.stdout, done.stderr
