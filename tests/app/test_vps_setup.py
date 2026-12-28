"""asble vps setup: the address checks, the read-only look, the plan, the code archive, the
command sent to the server, the server-side script and the tunnel.  No real server is used:
the look runs on this machine, and a fake ``ssh`` runs the server's side here too."""

from __future__ import annotations

import copy
import gzip
import io
import json
import os
import platform
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from foundation_model.app.screen import PlainScreen
from foundation_model.services import tunnel as tunnels
from foundation_model.services import vps_setup as vs
from foundation_model.services.paths import Home, PlatformError

GIB = 1024**3
REPO = Path(__file__).resolve().parents[2]
HOSTS = ("pypi.org", "files.pythonhosted.org", "download.pytorch.org", "huggingface.co", "github.com")
TOOLS = ("bash", "systemctl", "runuser", "apt-get", "tar", "gzip", "sha256sum", "sudo", "restorecon", "ssh", "curl")

GOOD: dict[str, Any] = {
    "probe": 1, "python": [3, 12, 3], "python_path": "/usr/bin/python3", "system": "Linux", "machine": "x86_64",
    "kernel": "6.8.0", "os": {"name": "Ubuntu 24.04.1 LTS", "id": "ubuntu", "version": "24.04", "like": "debian"},
    "user": "root", "home": "/root", "uid": 0, "sudo": None,
    "memory": {"total": 8 * GIB, "available": 6 * GIB, "swap_total": 0, "swap_free": 0},
    "cpu": {"model": "Example CPU", "cores": 2, "features": ["avx2"]}, "load": [0.1, 0.1, 0.1],
    "disk": {"path": "/opt", "free": 60 * GIB, "total": 100 * GIB},
    "tools": {**dict.fromkeys(TOOLS, True), "dnf": False, "docker": True}, "systemd": True, "venv_module": True,
    "install": {"prefix": "/opt/asble", "exists": False, "launcher": None, "unit": None, "service_user": None},
    "listening": [22, 25565], "port_owner": {"8000": None}, "docker": {"running": 2},
    "reach": dict.fromkeys(HOSTS, "ok"), "openssh": "OpenSSH_9.6p1 Ubuntu-3ubuntu13.5, OpenSSL 3.0.13",
    "sshd": {"allowtcpforwarding": "yes", "permitopen": "any", "authorizedkeysfile": ".ssh/authorized_keys"},
}


def probe_of(**changes: Any) -> vs.Probe:
    data = copy.deepcopy(GOOD)
    for dotted, value in changes.items():
        keys = dotted.split("__")
        place = data
        for key in keys[:-1]:
            place = place[key]
        place[keys[-1]] = value
    return vs.Probe(data)


# ------------------------------------------------------------------------------------- addresses
def test_targets_accept_addresses_and_names() -> None:
    assert vs.parse_target("203.0.113.10") == vs.Target("203.0.113.10", "root", 22)
    assert vs.parse_target(" admin@vps.example.org ", port="2222") == vs.Target("vps.example.org", "admin", 2222)
    assert vs.parse_target("[2001:db8::10]").host == "2001:db8::10"
    assert vs.parse_target("203.0.113.10", user="deploy").destination == "deploy@203.0.113.10"
    assert vs.parse_target("203.0.113.10", port=2222).label == "root@203.0.113.10 (port 2222)"


@pytest.mark.parametrize("text", ["", "-oProxyCommand=touch x", "203.0.113.10;reboot", "a b", "1.2.3", "x..y",
                                  "$(id)", "host/path", "999.1.1.1"])
def test_targets_refuse_anything_else(text: str) -> None:
    with pytest.raises(PlatformError):
        vs.parse_target(text)


def test_user_and_port_are_checked() -> None:
    with pytest.raises(PlatformError, match="user name"):
        vs.parse_target("203.0.113.10", user="-oProxy")
    with pytest.raises(PlatformError, match="give one"):
        vs.parse_target("admin@203.0.113.10", user="root")
    with pytest.raises(PlatformError, match="1 to 65535"):
        vs.parse_target("203.0.113.10", port=0)
    with pytest.raises(PlatformError):
        vs.check_remote_path("/opt/../etc", "folder")
    with pytest.raises(PlatformError):
        vs.check_remote_path("/", "folder")
    assert vs.check_remote_path("/opt/asble/", "folder") == "/opt/asble"


# ------------------------------------------------------------------------------------- ssh
def test_ssh_options_depend_on_the_client_version() -> None:
    target = vs.Target("203.0.113.10")
    new = vs.ssh_base(vs.SshTools("ssh", version=(9, 6)), target)
    assert "StrictHostKeyChecking=accept-new" in new and new[-1] == "root@203.0.113.10"
    old = vs.ssh_base(vs.SshTools("ssh", version=(7, 4)), target)
    assert not any("StrictHostKeyChecking" in a for a in old)  # 7.4 has no accept-new: ssh asks, as usual
    tunnel = vs.ssh_base(vs.SshTools("ssh", version=(9, 6)), target, batch=True, identity="/k", host_keys="yes")
    assert "StrictHostKeyChecking=yes" in tunnel and "BatchMode=yes" in tunnel
    assert tunnel[tunnel.index("-i") + 1] == "/k" and "IdentitiesOnly=yes" in tunnel


def test_missing_ssh_says_how_to_get_it() -> None:
    with pytest.raises(PlatformError, match="ssh"):
        vs.find_ssh(which=lambda name: None, version=lambda path: None)
    found = vs.find_ssh(which=lambda name: f"/usr/bin/{name}", version=lambda path: (9, 6))
    assert found == vs.SshTools("/usr/bin/ssh", "/usr/bin/ssh-keygen", (9, 6))


# ------------------------------------------------------------------------------------- the look
def test_the_look_runs_for_real_here_and_changes_nothing(tmp_path: Path) -> None:
    prefix = tmp_path / "opt" / "asble"
    command = vs.probe_command(str(prefix), str(tmp_path / "bin"), 8000, network=False)
    before = sorted(p.name for p in tmp_path.iterdir())
    done = subprocess.run(command, input=vs.PROBE_SCRIPT.encode(), capture_output=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr.decode()
    found = vs.parse_probe("a login banner\n" + done.stdout.decode())
    assert found.get("system") == platform.system() and found.python == tuple(sys.version_info[:3])
    assert found.memory_total > 0 and found.get("cpu", "cores") >= 1 and found.root == (os.geteuid() == 0)
    inst = found.install
    assert inst["prefix"] == str(prefix) and inst["exists"] is False and inst["launcher"] is None
    assert "entries" not in inst and "marker" not in inst
    assert found.get("reach") == {}  # network=False: no site was asked
    assert found.get("disk", "path") == str(tmp_path)  # the nearest folder that exists
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_the_look_reads_an_earlier_setup(tmp_path: Path) -> None:
    prefix = tmp_path / "asble"
    (prefix / "src").mkdir(parents=True)
    (prefix / ".installed-by-asble-install-vps").touch()
    (prefix / "src" / ".asble-uploaded").write_text(json.dumps({"from": "laptop-3f9a", "at": "2026-12-28T10:00:00Z"}))
    (prefix / "server").mkdir()
    (prefix / "server" / "server.json").write_text(json.dumps({"port": 8010}))
    (prefix / "models" / "qwen3-0.6b").mkdir(parents=True)
    (prefix / "models" / "qwen3-0.6b" / "metadata.json").write_text("{}")
    (prefix / "profiles.json").write_text(json.dumps({"selected": "light"}))
    done = subprocess.run(vs.probe_command(str(prefix), str(tmp_path / "bin"), 8000, network=False),
                          input=vs.PROBE_SCRIPT.encode(), capture_output=True, timeout=120, check=False)
    inst = vs.parse_probe(done.stdout.decode()).install
    assert inst["marker"] and inst["src"] == "uploaded" and inst["uploaded"]["from"] == "laptop-3f9a"
    assert inst["server_port"] == 8010 and inst["models"] == ["qwen3-0.6b"] and inst["profile"] == "light"


def test_answers_without_the_result_are_refused() -> None:
    with pytest.raises(PlatformError, match="not with the result"):
        vs.parse_probe("Welcome!\nlast login: yesterday\n")
    with pytest.raises(PlatformError, match="could not be read"):
        vs.parse_probe("ASBLE-PROBE {not json")
    assert vs.parse_probe('motd\nASBLE-PROBE {"probe": 1, "python": null}\n').python is None


def test_a_failed_login_is_explained() -> None:
    def runner(command: list[str], **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(command, 255, stdout=b"")

    with pytest.raises(PlatformError, match="could not log in"):
        vs.probe(vs.SshTools("ssh", version=(9, 6)), vs.Target("203.0.113.10"), runner=runner)


# ------------------------------------------------------------------------------------- the plan
def test_a_good_server_gets_pro_and_a_plan_in_words() -> None:
    plan = vs.plan_setup(probe_of(), code_bytes=3_000_000)
    assert plan.ok, plan.problems
    assert (plan.profile, plan.model, plan.precision, plan.server_port) == ("pro", "qwen2.5-1.5b", "bf16", 8000)
    assert plan.recommended and not plan.update
    words = " ".join(plan.changes)
    assert "127.0.0.1:8000 only" in words and "authorized_keys" in words and "nothing is downloaded from GitHub" in words
    assert any("Docker" in line for line in plan.untouched) and any("25565" in line for line in plan.untouched)
    assert any("firewall" in line for line in plan.untouched)


def test_little_free_memory_gets_light() -> None:
    plan = vs.plan_setup(probe_of(memory__available=3 * GIB))
    assert plan.ok and plan.profile == "light" and plan.precision in ("bf16", "int8", "int4")


def test_the_model_must_fit_under_the_services_memory_cap() -> None:
    plan = vs.plan_setup(probe_of(memory__total=4 * GIB, memory__available=4 * GIB), profile="pro")
    assert not plan.ok and "3/4" in plan.problems[0]
    big = vs.plan_setup(probe_of(), profile="max")  # 6 GiB free: the int8 copy (about 6.4 GB) does not fit
    assert big.ok and big.precision == "int4"
    assert any("1.3 tokens a second" in w for w in big.warnings)


def test_an_update_keeps_the_profile_and_port() -> None:
    install = {"prefix": "/opt/asble", "exists": True, "marker": True, "entries": ["src", "venv"], "src": "uploaded",
               "server_port": 8000, "models": ["qwen3-0.6b"], "profile": "light", "unit": "ours",
               "service": "active", "launcher": "ours", "service_user": "nologin"}
    plan = vs.plan_setup(probe_of(install=install, listening=[22, 8000], port_owner={"8000": "asble-server"}))
    assert plan.ok and plan.profile == "light" and plan.kept and not plan.recommended and plan.update
    assert plan.server_port == 8000 and plan.download_bytes == 0
    assert any("src.previous" in c for c in plan.changes)


def test_a_taken_port_moves_unless_it_was_asked_for() -> None:
    taken = probe_of(listening=[22, 8000, 8001], port_owner={"8000": None})
    plan = vs.plan_setup(taken)
    assert plan.ok and plan.server_port == 8002 and plan.port_moved
    assert any("8002" in w for w in plan.warnings)
    asked = vs.plan_setup(probe_of(listening=[22, 8010], port_owner={"8010": None}), server_port=8010)
    assert not asked.ok and "--server-port" in asked.problems[0]


@pytest.mark.parametrize(("changes", "words"), [
    ({"python": [3, 8, 10]}, "3.10 or newer"),
    ({"python": None}, "python3 is not installed"),
    ({"systemd": False}, "systemd"),
    ({"tools__runuser": False}, "runuser"),
    ({"uid": 1000, "user": "ubuntu", "sudo": False}, "passwordless sudo"),
    ({"system": "FreeBSD"}, "not a Linux server"),
    ({"machine": "riscv64"}, "riscv64"),
    ({"disk__free": 1 * GIB}, "free disk space"),
    ({"reach__download.pytorch.org": "timed out"}, "download.pytorch.org"),
    ({"install": {"exists": True, "marker": False, "entries": ["data", "notes.txt"]}}, "did not put there"),
    ({"install": {"exists": False, "launcher": "other"}}, "--bin-dir"),
    ({"install": {"exists": False, "unit": "other"}}, "asble-server.service"),
    ({"install": {"exists": False, "service_user": "login"}}, "can log in"),
    ({"memory__total": 1 * GIB, "memory__available": 1 * GIB}, "at least 2 GB"),
])
def test_problems_stop_the_plan(changes: dict[str, Any], words: str) -> None:
    plan = vs.plan_setup(probe_of(**changes))
    assert not plan.ok and any(words in p for p in plan.problems), plan.problems


def test_huggingface_matters_only_for_a_download() -> None:
    blocked = probe_of(**{"reach__huggingface.co": "blocked"})
    assert not vs.plan_setup(blocked).ok
    install = {"prefix": "/opt/asble", "exists": True, "marker": True, "entries": ["model"], "src": "git",
               "models": ["model"], "adapter": True}
    assert vs.plan_setup(probe_of(install=install, **{"reach__huggingface.co": "blocked"}), profile="pro").ok


def test_a_non_root_user_with_sudo_is_fine() -> None:
    plan = vs.plan_setup(probe_of(uid=1000, user="ubuntu", sudo=True))
    assert plan.ok and any("ubuntu's ~/.ssh/authorized_keys" in c for c in plan.changes)


def test_ssh_without_forwarding_is_a_warning() -> None:
    plan = vs.plan_setup(probe_of(sshd__allowtcpforwarding="no"))
    assert plan.ok and any("AllowTcpForwarding" in w for w in plan.warnings)


# ------------------------------------------------------------------------------------- the code
def make_tree(root: Path, *, setup_script: str = "#!/usr/bin/env bash\necho hello\n") -> Path:
    (root / "src" / "foundation_model" / "__pycache__").mkdir(parents=True)
    (root / "src" / "foundation_model" / "__init__.py").write_text("__version__ = '0'\n")
    (root / "src" / "foundation_model" / "__pycache__" / "x.cpython-313.pyc").write_bytes(b"\0")
    (root / "src" / "foundation_model.egg-info").mkdir()
    (root / "src" / "foundation_model.egg-info" / "PKG-INFO").write_text("x")
    (root / "deploy").mkdir()
    (root / "deploy" / "remote_setup.sh").write_text(setup_script)
    (root / "deploy" / "install_vps.sh").write_text("#!/usr/bin/env bash\n")
    (root / "configs").mkdir()
    (root / "configs" / "a.yaml").write_text("a: 1\n")
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (root / "README.md").write_text("# x\n")
    (root / ".env").write_text("SECRET=1\n")
    (root / "docs").mkdir()
    (root / "docs" / "big.md").write_text("not sent\n")
    (root / "tests").mkdir()
    (root / "tests" / "t.py").write_text("not sent\n")
    (root / "configs" / "id_ed25519").write_text("a private key\n")
    (root / "configs" / "server.pem").write_text("a certificate key\n")
    (root / ".git" / "refs" / "heads").mkdir(parents=True)
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (root / ".git" / "refs" / "heads" / "main").write_text("0123456789abcdef0123456789abcdef01234567\n")
    if hasattr(os, "symlink"):
        os.symlink(root / "README.md", root / "configs" / "link.md")
    return root


def read_archive(archive: vs.Archive) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(fileobj=io.BytesIO(archive.data), mode="r:gz") as tar:
        return {member.name: member for member in tar.getmembers()}


def test_the_archive_holds_the_code_and_nothing_private(tmp_path: Path) -> None:
    tree = make_tree(tmp_path / "tree")
    archive = vs.build_archive(tree, client="laptop-3f9a", version="1.2.3", now=1_800_000_000)
    members = read_archive(archive)
    assert set(members) == {"asble/pyproject.toml", "asble/README.md", "asble/src/foundation_model/__init__.py",
                            "asble/deploy/remote_setup.sh", "asble/deploy/install_vps.sh", "asble/configs/a.yaml",
                            "asble/.asble-uploaded"}
    assert members["asble/deploy/remote_setup.sh"].mode == 0o755 and members["asble/README.md"].mode == 0o644
    assert all(m.uid == 0 and m.gid == 0 and m.isfile() for m in members.values())
    with tarfile.open(fileobj=io.BytesIO(archive.data), mode="r:gz") as tar:
        marker = json.loads(tar.extractfile("asble/.asble-uploaded").read())  # type: ignore[union-attr]
    assert marker["from"] == "laptop-3f9a" and marker["version"] == "1.2.3"
    assert marker["commit"] == "0123456789abcdef0123456789abcdef01234567"
    import hashlib

    assert archive.sha256 == hashlib.sha256(archive.data).hexdigest() and not archive.adapter
    assert gzip.decompress(archive.data)  # a plain gzip stream: the server unpacks it with tar -xzf


def test_only_the_published_adapter_is_sent(tmp_path: Path) -> None:
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_config.json").write_text("{}")
    (folder / "adapter.safetensors").write_bytes(b"x" * 10)
    assert vs.local_adapter([folder, tmp_path / "missing"]) is None


def test_the_source_tree_is_found_from_the_environment(tmp_path: Path) -> None:
    tree = make_tree(tmp_path / "tree")
    assert vs.find_source_tree({"ASBLE_SOURCE": str(tree)}) == tree
    assert vs.find_source_tree({}) == REPO  # the checkout these tests run from


# ------------------------------------------------------------------------------------- the command
def test_the_setup_command_needs_no_quoting_in_any_shell() -> None:
    plan = vs.plan_setup(probe_of())
    args = vs.remote_setup_args(plan, key_name="client-laptop-3f9a", login_user="root", key_type="ssh-ed25519",
                                key_data="AAAAC3NzaC1lZDI1NTE5AAAAIExampleExampleExample", comment="asble-tunnel-laptop-3f9a",
                                adapter=False)
    command = vs.bootstrap_command("a" * 64, args, sudo=False)
    inner = command[len("sh -c '"):-1]
    assert command.startswith("sh -c '") and command.endswith("'")
    assert "'" not in inner and "\\" not in inner and "!" not in inner
    assert "sudo" not in command and "sudo -n bash" in vs.bootstrap_command("a" * 64, args, sudo=True)
    with pytest.raises(ValueError):
        vs.bootstrap_command("a" * 64, ["--profile", "pro; reboot"], sudo=False)
    with pytest.raises(PlatformError):
        vs.remote_setup_args(plan, key_name="x y", login_user="root", key_type="ssh-ed25519", key_data="A" * 30,
                             comment="asble-tunnel-x", adapter=False)


def test_the_command_runs_in_sh_and_refuses_a_broken_upload(tmp_path: Path) -> None:
    command = vs.bootstrap_command("0" * 64, ["--profile", "pro"], sudo=False)
    done = subprocess.run(["sh", "-c", command], input=b"not the archive", capture_output=True, timeout=60,
                          check=False, env={**os.environ, "HOME": str(tmp_path)})
    assert done.returncode == 91 and b"did not arrive whole" in done.stdout


def test_the_result_line_is_never_shown() -> None:
    shown: list[str] = []
    lines = vs._Lines(shown.append)
    lines.feed(b"== 1/6 checking this machine\n")
    lines.feed(b'ASBLE-SETUP-RESULT {"key": "asb_secret", "port": 8000}\n')
    lines.feed(b"ASBLE-SETUP-RESULT not json\n")
    assert shown == ["== 1/6 checking this machine"] and lines.result == {"key": "asb_secret", "port": 8000}


# ------------------------------------------------------------------------------------- this computer
def test_the_client_id_stays_the_same(tmp_path: Path) -> None:
    first = vs.client_id(tmp_path / "ssh")
    assert first == vs.client_id(tmp_path / "ssh") and len(first) <= 31
    assert first.rsplit("-", 1)[0]


def write_fake_keygen(path: Path) -> Path:
    path.write_text(f"""#!{sys.executable}
import os, sys
args = sys.argv[1:]
key, comment = args[args.index("-f") + 1], args[args.index("-C") + 1]
with open(key, "w") as f:
    f.write("a stand-in for the private half\\n")
os.chmod(key, 0o600)
with open(key + ".pub", "w") as f:
    f.write("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFakeTunnelKeyForTheTestsOnly0123456789 " + comment + "\\n")
""")
    path.chmod(0o755)
    return path


def test_the_tunnel_key_is_made_once(tmp_path: Path) -> None:
    keygen = write_fake_keygen(tmp_path / "ssh-keygen")
    tools = vs.SshTools("ssh", str(keygen), (9, 6))
    calls: list[list[str]] = []

    def runner(command: list[str], **kwargs: Any) -> Any:
        calls.append(command)
        return subprocess.run(command, **kwargs)

    path = tmp_path / "home" / "ssh" / "tunnel-vps"
    assert vs.tunnel_key(tools, path, "asble-tunnel-x", runner=runner)[0] == "ssh-ed25519"
    vs.tunnel_key(tools, path, "asble-tunnel-x", runner=runner)
    assert len(calls) == 1
    if os.name != "nt":
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


# ------------------------------------------------------------------------------------- the server side
def load_add_key() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("add_tunnel_key", REPO / "deploy" / "add_tunnel_key.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_tunnel_key_line_can_only_forward() -> None:
    add = load_add_key()
    line = add.key_line("ssh-ed25519", "A" * 40, "asble-tunnel-laptop-3f9a", 8000, (9, 6))
    assert line.startswith('restrict,port-forwarding,permitopen="127.0.0.1:8000",command="cat >/dev/null" ')
    old = add.key_line("ssh-ed25519", "A" * 40, "asble-tunnel-laptop-3f9a", 8000, (6, 6))
    assert old.startswith("no-agent-forwarding,no-X11-forwarding,no-pty,no-user-rc,permitopen=")
    with pytest.raises(ValueError):
        add.key_line("ssh-ed25519", "A b", "asble-tunnel-x", 8000, None)
    with pytest.raises(ValueError):
        add.key_line("ssh-ed25519", "A" * 40, "evil comment", 8000, None)


def test_authorized_keys_keeps_the_owners_keys(tmp_path: Path) -> None:
    add = load_add_key()
    ssh = tmp_path / ".ssh"
    ssh.mkdir(mode=0o700)
    keys = ssh / "authorized_keys"
    keys.write_text("ssh-ed25519 AAAAOWNER owner@laptop\nrestrict ssh-ed25519 AAAAOLD asble-tunnel-x")  # no newline
    keys.chmod(0o600)
    line = add.key_line("ssh-ed25519", "B" * 40, "asble-tunnel-x", 8000, (9, 6))
    add.install(str(tmp_path), line, "asble-tunnel-x")
    add.install(str(tmp_path), line, "asble-tunnel-x")  # a second setup: still one line for this computer
    lines = keys.read_text().splitlines()
    assert lines == ["ssh-ed25519 AAAAOWNER owner@laptop", line.strip()]
    assert stat.S_IMODE(keys.stat().st_mode) == 0o600
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    add.install(str(fresh), line, "asble-tunnel-x")
    assert stat.S_IMODE((fresh / ".ssh").stat().st_mode) == 0o700
    assert stat.S_IMODE((fresh / ".ssh" / "authorized_keys").stat().st_mode) == 0o600
    linked = tmp_path / "linked"
    (linked / ".ssh").mkdir(parents=True)
    os.symlink(tmp_path / "elsewhere", linked / ".ssh" / "authorized_keys")
    with pytest.raises(OSError, match="symbolic link"):
        add.install(str(linked), line, "asble-tunnel-x")


STUB_ASBLE = """#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
case "$1 $2 $3" in
  "server keys list") echo "${STUB_KEYS:-[]}" ;;
  "server keys create"|"server keys rotate")
    while [ $# -gt 0 ]; do if [ "$1" = --output ]; then echo "asb_madebythestub_0123456789" > "$2"; fi; shift; done ;;
esac
"""

STUB_INSTALLER = """#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
prefix=""
while [ $# -gt 0 ]; do if [ "$1" = --prefix ]; then prefix="$2"; fi; shift; done
mkdir -p "$prefix/venv/bin"
ln -sf "$STUB_PYTHON" "$prefix/venv/bin/python"
cp "$STUB_ASBLE_FILE" "$prefix/venv/bin/asble"
chmod 755 "$prefix/venv/bin/asble"
echo "== 1/6 checking this machine"
"""

STUB_RUNUSER = """#!/bin/sh
# runuser -u USER -- COMMAND...: here every user is this one; env -i keeps the test's home for the login user
shift 2
[ "$1" = "--" ] && shift
if [ "$1" = env ] && [ "$2" = -i ]; then
  shift 2
  exec env -i HOME="$STUB_HOME" STUB_LOG="$STUB_LOG" STUB_KEYS="${STUB_KEYS:-}" "$@"
fi
exec "$@"
"""


@pytest.mark.skipif(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() != 0 or not shutil.which("bash")
                    or not shutil.which("getent"), reason="the server-side script runs as root on Linux")
def test_the_server_side_script_places_the_code_makes_a_key_and_adds_the_tunnel_key(tmp_path: Path) -> None:
    if subprocess.run(["getent", "passwd", "nobody"], capture_output=True, check=False).returncode != 0:
        pytest.skip("no user nobody here")
    code = tmp_path / "upload" / "asble"
    (code / "deploy").mkdir(parents=True)
    shutil.copy(REPO / "deploy" / "remote_setup.sh", code / "deploy" / "remote_setup.sh")
    shutil.copy(REPO / "deploy" / "add_tunnel_key.py", code / "deploy" / "add_tunnel_key.py")
    (code / "deploy" / "install_vps.sh").write_text(STUB_INSTALLER)
    (code / "pyproject.toml").write_text("[project]\n")
    (code / ".asble-uploaded").write_text("{}")
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "runuser").write_text(STUB_RUNUSER)
    (stubs / "runuser").chmod(0o755)
    (stubs / "asble").write_text(STUB_ASBLE)
    home = tmp_path / "login-home"
    home.mkdir()
    prefix = tmp_path / "opt" / "asble"
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "STUB_LOG": str(tmp_path / "log"),
           "STUB_PYTHON": sys.executable, "STUB_ASBLE_FILE": str(stubs / "asble"), "STUB_HOME": str(home)}
    args = ["--profile", "light", "--server-port", "8000", "--precision", "int8", "--prefix", str(prefix),
            "--bin-dir", str(tmp_path / "bin"), "--key-name", "client-laptop-3f9a", "--login-user", "nobody",
            "--tunnel-key-type", "ssh-ed25519", "--tunnel-key", "A" * 40, "--tunnel-comment", "asble-tunnel-laptop-3f9a"]

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(["bash", str(code / "deploy" / "remote_setup.sh"), *args], capture_output=True, text=True,
                              env=env, timeout=120, check=False, stdin=subprocess.DEVNULL)

    first = run()
    assert first.returncode == 0, first.stdout + first.stderr
    result = json.loads(next(line for line in first.stdout.splitlines()
                             if line.startswith("ASBLE-SETUP-RESULT "))[len("ASBLE-SETUP-RESULT "):])
    assert result == {"key": "asb_madebythestub_0123456789", "port": 8000, "profile": "light", "model": "qwen3-0.6b",
                      "key_name": "client-laptop-3f9a", "prefix": str(prefix)}
    assert (prefix / "src" / ".asble-uploaded").is_file() and (prefix / ".installed-by-asble-install-vps").is_file()
    log = (tmp_path / "log").read_text()
    assert "--server --skip-test --brief" in log and "--no-model" in log and "--port 8000" in log
    assert "pull qwen3-0.6b --yes --plain --precision int8" in log and "profile use light" in log
    assert "server keys create client-laptop-3f9a --scope admin" in log
    keys = (home / ".ssh" / "authorized_keys").read_text().splitlines()
    assert len(keys) == 1 and keys[0].endswith("ssh-ed25519 " + "A" * 40 + " asble-tunnel-laptop-3f9a")
    assert 'permitopen="127.0.0.1:8000"' in keys[0]
    assert not list(prefix.glob(".new-key.*"))  # the key file is gone

    env["STUB_KEYS"] = '[{"name": "client-laptop-3f9a", "active": true}]'
    second = run()  # again: the code before is kept, the key is replaced, still one tunnel line
    assert second.returncode == 0, second.stdout + second.stderr
    assert (prefix / "src.previous" / ".asble-uploaded").is_file()
    assert "server keys rotate client-laptop-3f9a" in (tmp_path / "log").read_text()
    assert len((home / ".ssh" / "authorized_keys").read_text().splitlines()) == 1

    (prefix / "src").rename(tmp_path / "moved")
    (prefix / "src").mkdir()
    (prefix / "src" / "someone-elses.txt").write_text("x")
    refused = run()
    assert refused.returncode != 0 and "not installed by Asble" in refused.stdout
    assert (prefix / "src" / "someone-elses.txt").is_file()


@pytest.mark.parametrize("bad", [["--profile", "huge"], ["--tunnel-key", "a b"], ["--login-user", "-x"],
                                 ["--prefix", "relative"], ["--server-port", "99999"], ["--frobnicate"]])
def test_the_server_side_script_checks_every_value(bad: list[str], tmp_path: Path) -> None:
    good = {"--profile": "light", "--server-port": "8000", "--key-name": "k", "--login-user": "root",
            "--tunnel-key-type": "ssh-ed25519", "--tunnel-key": "A" * 40, "--tunnel-comment": "asble-tunnel-x"}
    args: list[str] = []
    for key, value in good.items():
        if key != bad[0]:
            args += [key, value]
    args += bad
    done = subprocess.run(["bash", str(REPO / "deploy" / "remote_setup.sh"), *args], capture_output=True, text=True,
                          timeout=60, check=False)
    assert done.returncode != 0 and "error:" in done.stdout


# ------------------------------------------------------------------------------------- end to end
FAKE_SSH = """#!{python}
# A stand-in for ssh: "the server" is this machine.  The look prints a fixed result; the setup
# command runs in sh, as sshd would run it; -L forwards a local port to a local one.
import os, socket, subprocess, sys, threading
args = sys.argv[1:]
with open(os.environ["FAKE_SSH_LOG"], "a") as log:
    log.write(repr(args) + "\\n")
forward, i = None, 0
while i < len(args):
    if args[i] in ("-p", "-o", "-i", "-L"):
        if args[i] == "-L":
            forward = args[i + 1]
        i += 2
    elif args[i] == "-T":
        i += 1
    else:
        break
command = " ".join(args[i + 1:])
if forward:
    _, local, _, remote = forward.split(":")
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", int(local)))
    listener.listen(8)

    def pipe(a, b):
        try:
            while True:
                data = a.recv(65536)
                if not data:
                    break
                b.sendall(data)
        except OSError:
            pass
        finally:
            try:
                b.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def serve():
        while True:
            client, _ = listener.accept()
            upstream = socket.create_connection(("127.0.0.1", int(remote)))
            threading.Thread(target=pipe, args=(client, upstream), daemon=True).start()
            threading.Thread(target=pipe, args=(upstream, client), daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    sys.stdin.buffer.read()  # the forced command, cat >/dev/null: ends when the other side's input closes
    sys.exit(0)
if command.startswith("sh -s"):
    sys.stdin.buffer.read()
    sys.stdout.write("Welcome to the server!\\n" + open(os.environ["FAKE_PROBE"]).read())
    sys.exit(0)
sys.exit(subprocess.call(["sh", "-c", command]))
"""

STUB_REMOTE_SETUP = """#!/usr/bin/env bash
printf '%s\\n' "$@" > "$FAKE_ARGS"
ls -A "$(dirname "$0")/.." > "$FAKE_LIST"
echo "ASBLE-STEP 1/5 Asble's code in /opt/asble/src"
echo "the code is in /opt/asble/src"
echo
echo "== 1/6 checking this machine"
echo "warning: under 6 GiB of memory; long conversations may not fit"
echo "ASBLE-SETUP-RESULT {\\"key\\": \\"asb_secretfromtheserver_0123456789\\", \\"port\\": $FAKE_PORT, \\"profile\\": \\"pro\\"}"
"""


class FakeServer(BaseHTTPRequestHandler):
    requests: ClassVar[list[tuple[str, str, dict[str, Any]]]] = []

    def log_message(self, *args: Any) -> None:
        pass

    def _json(self, data: dict[str, Any]) -> None:
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        FakeServer.requests.append(("GET", self.path, {"auth": self.headers.get("authorization")}))
        self._json({"service": "asble-server", "version": "test"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        FakeServer.requests.append(("POST", self.path, {"auth": self.headers.get("authorization"), "body": body}))
        self._json({"choices": [{"message": {"role": "assistant", "content": "I am Asble, answering from your server."},
                                 "finish_reason": "stop"}], "asble": {"model": "qwen2.5-1.5b"}})


@pytest.mark.skipif(os.name == "nt" or not shutil.which("sha256sum") or not shutil.which("tar"),
                    reason="the fake server side needs sh, sha256sum and tar")
def test_the_whole_setup_with_a_fake_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app.vps_flow import SetupOptions, run_vps_setup
    from foundation_model.services.remote import RemoteStore

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeServer.requests = []
    tree = make_tree(tmp_path / "tree", setup_script=STUB_REMOTE_SETUP)
    (tmp_path / "probe.txt").write_text("ASBLE-PROBE " + json.dumps(GOOD) + "\n")
    ssh = tmp_path / "ssh"
    ssh.write_text(FAKE_SSH.replace("{python}", sys.executable))
    ssh.chmod(0o755)
    tools = vs.SshTools(str(ssh), str(write_fake_keygen(tmp_path / "ssh-keygen")), (9, 6))
    for name, value in {"ASBLE_SOURCE": str(tree), "FAKE_PROBE": str(tmp_path / "probe.txt"),
                        "FAKE_SSH_LOG": str(tmp_path / "ssh.log"), "FAKE_ARGS": str(tmp_path / "args"),
                        "FAKE_LIST": str(tmp_path / "list"), "FAKE_PORT": str(server.server_address[1])}.items():
        monkeypatch.setenv(name, value)
    out, err = io.StringIO(), io.StringIO()
    screen = PlainScreen(out=out, err=err, interactive=False)
    home = Home(tmp_path / "home")
    try:
        status = run_vps_setup(screen, home, SetupOptions(address="203.0.113.10", assume_yes=True), tools=tools)
        shown = out.getvalue() + err.getvalue()
        assert status == 0, shown
    finally:
        tunnels.close_all()
        server.shutdown()
        server.server_close()
    assert "asb_secretfromtheserver" not in shown and "ASBLE-SETUP-RESULT" not in shown
    assert "> 1/5  Asble's code in /opt/asble/src" in shown and "- 1/6 checking this machine" in shown
    assert "warning: under 6 GiB of memory" in shown
    assert "I am Asble, answering from your server." in shown
    sent = (tmp_path / "args").read_text().split("\n")
    assert sent[sent.index("--profile") + 1] == "pro" and sent[sent.index("--login-user") + 1] == "root"
    assert sent[sent.index("--tunnel-key") + 1].startswith("AAAAC3NzaC1lZDI1NTE5")
    assert sent[sent.index("--tunnel-comment") + 1].startswith("asble-tunnel-")
    assert ".asble-uploaded" in (tmp_path / "list").read_text().split()
    store = RemoteStore(home)
    config = store.get("vps")
    assert config.ssh is not None and config.ssh.remote_port == server.server_address[1]
    assert config.ssh.host == "203.0.113.10" and Path(config.ssh.identity).is_file()
    assert store.key(config) == "asb_secretfromtheserver_0123456789"
    assert stat.S_IMODE(store.key_path("vps").stat().st_mode) == 0o600
    assert store.selected_name() == "vps" and "SSH tunnel to root@203.0.113.10" in config.where
    chat = [r for r in FakeServer.requests if r[0] == "POST"]
    assert len(chat) == 1 and chat[0][2]["auth"] == "Bearer asb_secretfromtheserver_0123456789"
    assert chat[0][2]["body"]["asble"]["private"] is True
    calls = (tmp_path / "ssh.log").read_text().splitlines()
    assert len(calls) == 3  # the look, the setup, the tunnel
    assert "BatchMode=yes" in calls[2] and "StrictHostKeyChecking=yes" in calls[2]


def test_a_declined_plan_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app.vps_flow import SetupOptions, run_vps_setup

    tree = make_tree(tmp_path / "tree")
    monkeypatch.setenv("ASBLE_SOURCE", str(tree))
    seen: list[list[str]] = []

    def runner(command: list[str], **kwargs: Any) -> Any:
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=("ASBLE-PROBE " + json.dumps(GOOD) + "\n").encode())

    def popen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no setup connection after a no")

    out = io.StringIO()
    screen = PlainScreen(out=out, err=out, stdin=io.StringIO("n\n"), interactive=True)
    status = run_vps_setup(screen, Home(tmp_path / "home"), SetupOptions(address="203.0.113.10"),
                           tools=vs.SshTools("ssh", "ssh-keygen", (9, 6)), runner=runner, popen=popen)
    assert status == 1 and "Nothing was changed on the server." in out.getvalue()
    assert len(seen) == 1 and seen[0][-4:-1] == ["/opt/asble", "/usr/local/bin", "8000"]
    assert not (tmp_path / "home" / "ssh" / "tunnel-vps").exists()


def test_problems_are_shown_and_nothing_is_set_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app.vps_flow import SetupOptions, run_vps_setup

    monkeypatch.setenv("ASBLE_SOURCE", str(make_tree(tmp_path / "tree")))
    bad = {**GOOD, "systemd": False}

    def runner(command: list[str], **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(command, 0, stdout=("ASBLE-PROBE " + json.dumps(bad) + "\n").encode())

    out = io.StringIO()
    status = run_vps_setup(PlainScreen(out=out, err=out, interactive=False), Home(tmp_path / "home"),
                           SetupOptions(address="203.0.113.10", assume_yes=True),
                           tools=vs.SshTools("ssh", "ssh-keygen", (9, 6)), runner=runner)
    assert status == 1 and "systemd" in out.getvalue() and "Nothing was changed" in out.getvalue()


# ------------------------------------------------------------------------------------- the tunnel
def test_a_tunnel_that_cannot_open_says_why(tmp_path: Path) -> None:
    ssh = tmp_path / "ssh"
    ssh.write_text(f"#!{sys.executable}\nimport sys\nsys.stderr.write('root@203.0.113.10: Permission denied "
                   "(publickey).\\n')\nsys.exit(255)\n")
    ssh.chmod(0o755)
    key = tmp_path / "tunnel-vps"
    key.write_text("k")
    settings = tunnels.SshSettings("203.0.113.10", "root", 22, str(key), 8000)
    with pytest.raises(PlatformError, match="refused this computer's tunnel key"):
        tunnels.open_tunnel(settings, tools=vs.SshTools(str(ssh), None, (9, 6)), ready_seconds=10)
    missing = tunnels.SshSettings("203.0.113.10", "root", 22, str(tmp_path / "none"), 8000)
    with pytest.raises(PlatformError, match="is missing"):
        tunnels.open_tunnel(missing, tools=vs.SshTools(str(ssh), None, (9, 6)))


class Echo(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        data = self.request.recv(4)
        if data:
            self.request.sendall(data)


def test_the_tunnel_ends_when_its_input_closes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ssh = tmp_path / "ssh"
    ssh.write_text(FAKE_SSH.replace("{python}", sys.executable))
    ssh.chmod(0o755)
    monkeypatch.setenv("FAKE_SSH_LOG", str(tmp_path / "log"))
    target = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=target.serve_forever, daemon=True).start()
    key = tmp_path / "tunnel-vps"
    key.write_text("k")
    settings = tunnels.SshSettings("203.0.113.10", "root", 22, str(key), target.server_address[1])
    tunnel = tunnels.open_tunnel(settings, tools=vs.SshTools(str(ssh), None, (9, 6)))
    try:
        assert tunnel.alive() and tunnel.url.startswith("http://127.0.0.1:")
        with socket.create_connection(("127.0.0.1", tunnel.local_port), timeout=5) as client:
            client.sendall(b"ping")
            assert client.recv(4) == b"ping"  # there and back through the forward
    finally:
        tunnel.close()
        target.shutdown()
        target.server_close()
    assert not tunnel.alive()
    assert "-L" in (tmp_path / "log").read_text()


def test_settings_survive_the_remotes_file(tmp_path: Path) -> None:
    from foundation_model.services.remote import RemoteStore

    store = RemoteStore(Home(tmp_path / "home"))
    key = tmp_path / "home" / "ssh" / "tunnel-vps"
    key.parent.mkdir(parents=True)
    key.write_text("k")
    key.with_name("tunnel-vps.pub").write_text("p")
    settings = tunnels.SshSettings("203.0.113.10", "root", 22, str(key), 8000)
    store.add("vps", "http://127.0.0.1:8000", key="asb_x", ssh=settings)
    assert store.get("vps").ssh == settings
    store.remove("vps")
    assert not key.exists() and not key.with_name("tunnel-vps.pub").exists()


# ------------------------------------------------------------------------------------- plain asble and asble setup
def test_plain_asble_chats_with_the_server_when_nothing_runs_here(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app import cli
    from foundation_model.services.remote import RemoteStore

    home = tmp_path / "home"
    store = RemoteStore(Home(home))
    store.add("vps", "http://127.0.0.1:8000", key="asb_" + "x" * 40)
    called: list[str] = []

    def chat_with_remote(args: Any, local: Any, name: str) -> int:
        called.append(name)
        return 0

    monkeypatch.setattr(cli, "_chat_with_remote", chat_with_remote)
    assert cli.main(["--home", str(home), "--plain"]) == 0
    assert called == ["vps"]
    monkeypatch.setattr(cli, "_local_ready", lambda local: True)  # a model here: the server is not used by itself
    monkeypatch.setattr(cli, "_open_app", lambda *args, **kwargs: None)
    assert cli.main(["--home", str(home), "--plain"]) == 2 and called == ["vps"]


def test_asble_setup_needs_a_terminal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from foundation_model.app import cli

    assert cli.main(["setup", "--home", str(tmp_path / "home"), "--plain"]) == 2
    assert "asble vps setup ADDRESS" in capsys.readouterr().err


def test_asble_setup_can_go_to_the_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app import cli, vps_flow
    from foundation_model.app.screen import PlainScreen as Plain
    from foundation_model.app.store import Store

    asked: list[Any] = []

    def setup(screen: Any, home: Any, options: Any, **kwargs: Any) -> int:
        asked.append(options)
        return 0

    monkeypatch.setattr(vps_flow, "run_vps_setup", setup)
    out = io.StringIO()
    screen = Plain(out=out, err=out, stdin=io.StringIO("2\nadmin@203.0.113.10\n"), interactive=True)
    store = Store(tmp_path / "home")
    args = cli.build_parsers()["setup"].parse_args([])
    assert cli.cmd_setup(args, store, screen) == 0
    assert asked[0].address == "admin@203.0.113.10" and asked[0].user is None
    assert "Where should Asble run?" in out.getvalue()


def test_update_on_the_server_refuses_code_sent_by_the_setup(tmp_path: Path) -> None:
    from foundation_model.services import update as updates

    prefix = tmp_path / "asble"
    (prefix / "src" / "deploy").mkdir(parents=True)
    (prefix / ".installed-by-asble-install-vps").touch()
    (prefix / "src" / ".asble-uploaded").write_text("{}")
    (prefix / "src" / "deploy" / "install_vps.sh").write_text("#!/usr/bin/env bash\n")
    if not sys.platform.startswith("linux"):
        pytest.skip("asble update is for the Linux installer")
    with pytest.raises(updates.UpdateError, match="asble vps setup again on that computer"):
        updates.find_installation(prefix)
