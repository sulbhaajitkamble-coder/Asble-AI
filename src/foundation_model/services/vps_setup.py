"""Set up Asble on a VPS from this computer, over SSH: ``asble vps setup 203.0.113.10``.

Everything goes through the system's own ``ssh`` program (OpenSSH: part of Windows 10 and 11,
macOS and Linux).  When the server asks for a password, ssh asks for it itself, in the terminal:
Asble never sees it.  There are two connections:

1. **A read-only look** (``probe``): the operating system, memory, CPU, free disk, Python,
   systemd, what Asble's installer already put in /opt/asble, which ports are in use, which
   other services and containers run, and whether pypi.org, download.pytorch.org, huggingface.co
   and github.com answer.  Nothing on the server is changed.
2. **The setup**, only after the plan (``plan_setup``) was shown and the person said yes.  The
   code of this computer's Asble (``build_archive``) goes to the server through that same
   connection, so nothing has to be downloaded from GitHub and a private repository works.  On
   the server, deploy/remote_setup.sh then runs as root: deploy/install_vps.sh installs the
   Python environment and the Asble server (the systemd service ``asble-server``, listening on
   127.0.0.1 only, as its own system user), the model of the chosen profile is downloaded there
   (from huggingface.co), an API key is made for this computer, and a key that can do nothing but
   open the SSH tunnel to the server's port is added to the login user's
   ``~/.ssh/authorized_keys``.  The firewall, other services and containers are left alone, and
   nothing is opened to the internet.

The API key comes back on the same encrypted connection, in one line (``RESULT_MARK``) that is
never shown or written to a log, and is stored here like any server key (``asble remote``, a 0600
file).  From then on ``asble`` and ``asble remote ...`` open the tunnel by themselves
(services/tunnel.py) with the tunnel-only key.

The functions here make no connection unless they are given a runner: ``probe`` and ``run_setup``
start ssh, everything else (the address checks, the plan, the archive, the commands) is pure and
tested without a network.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.services.paths import PlatformError

__all__ = [
    "PROBE_MARK", "PROFILES", "RESULT_MARK", "Archive", "Plan", "Probe", "SshTools", "Target",
    "bootstrap_command", "build_archive", "client_id", "find_source_tree", "find_ssh", "local_adapter",
    "parse_probe", "parse_target", "plan_setup", "probe", "probe_command", "remote_setup_args", "run_setup",
    "ssh_base", "tunnel_key",
]

PROFILES = ("light", "pro", "max")
PROBE_MARK = "ASBLE-PROBE "
RESULT_MARK = "ASBLE-SETUP-RESULT "
DEFAULT_PREFIX = "/opt/asble"
DEFAULT_BIN_DIR = "/usr/local/bin"
DEFAULT_SERVER_PORT = 8000
GIB = 1024**3
MIB = 1024**2
CODE_DISK_BYTES = 2 * GIB  # the Python environment with PyTorch, and the code (what install_vps.sh asks for)
PRO_DISK_BYTES = 9 * GIB  # install_vps.sh's figure with --download-base-model: download, import and code
MIN_MEMORY_BYTES = 2 * GIB  # below this, even the light model and the server do not fit
SERVICE_MEMORY_SHARE = 0.75  # install_vps.sh's MemoryMax for the asble-server service: 3/4 of the memory
MAX_ARCHIVE_BYTES = 200 * MIB
INSTALLER_MARKER = ".installed-by-asble-install-vps"
UPLOAD_MARKER = ".asble-uploaded"
# What of the code tree goes to the server: enough to install and run it (no tests, documents or data).
ARCHIVE_TOP = ("pyproject.toml", "README.md", "LICENSE", "install.sh", "src", "configs", "deploy")
_SKIP_DIRS = {".git", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", "node_modules", "build", "dist",
              ".venv", "venv", ".tox", ".idea", ".vscode"}
_SKIP_FILE = re.compile(r"(\.py[co]$|\.egg-info$|^\.env(\..*)?$|\.pem$|\.key$|^id_[a-z0-9]+(\.pub)?$|^\.DS_Store$)")

_HOSTNAME = re.compile(r"^(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
                       r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\.?$")
_USER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,31}$")
_PATH = re.compile(r"^/[A-Za-z0-9_./-]{0,200}$")
_SAFE_ARG = re.compile(r"^[A-Za-z0-9_./:=+@-]{1,800}$")  # every word of the remote command (no quotes or spaces)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


# ------------------------------------------------------------------------------------- address
@dataclass(frozen=True)
class Target:
    """Where to connect: ``user@host``, SSH port ``port``."""

    host: str
    user: str = "root"
    port: int = 22

    @property
    def destination(self) -> str:
        return f"{self.user}@{self.host}"

    @property
    def label(self) -> str:
        return self.destination + (f" (port {self.port})" if self.port != 22 else "")


def check_host(host: str) -> str:
    """An IP address (IPv4 or IPv6) or a DNS name; anything else is refused before ssh sees it."""
    value = host.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        pass
    if _HOSTNAME.fullmatch(value) and not value.replace(".", "").isdigit():
        return value.rstrip(".")
    raise PlatformError(f"{host!r} is not a server address: give its IP address (such as 203.0.113.10) or its "
                        "host name (such as vps.example.org)")


def check_user(user: str) -> str:
    if not _USER.fullmatch(user):
        raise PlatformError(f"{user!r} is not a user name for the server (letters, digits, '_', '.', '-')")
    return user


def check_port(port: int | str, what: str = "port") -> int:
    try:
        number = int(port)
    except (TypeError, ValueError):
        raise PlatformError(f"the {what} must be a number from 1 to 65535") from None
    if not 1 <= number <= 65535:
        raise PlatformError(f"the {what} must be a number from 1 to 65535")
    return number


def check_remote_path(path: str, what: str) -> str:
    value = path.rstrip("/") or "/"
    if not _PATH.fullmatch(value) or "/../" in value + "/" or value in ("/", "/usr", "/etc", "/root", "/home"):
        raise PlatformError(f"{path!r} cannot be the {what} on the server: give an absolute path such as /opt/asble")
    return value


def parse_target(text: str, *, user: str | None = None, port: int | str = 22) -> Target:
    """``203.0.113.10``, ``root@203.0.113.10``, ``vps.example.org`` or ``[2001:db8::10]``."""
    value = text.strip()
    if "@" in value:
        given, value = value.rsplit("@", 1)
        if user and given != user:
            raise PlatformError(f"the address names the user {given!r} and --user says {user!r}: give one")
        user = given
    return Target(host=check_host(value), user=check_user(user or "root"), port=check_port(port, "SSH port"))


# ------------------------------------------------------------------------------------- ssh itself
@dataclass(frozen=True)
class SshTools:
    """The system's OpenSSH programs and the client's version (``(9, 6)``; None when unknown)."""

    ssh: str
    keygen: str | None = None
    version: tuple[int, int] | None = None


def _ssh_version(ssh: str) -> tuple[int, int] | None:
    try:
        done = subprocess.run([ssh, "-V"], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"OpenSSH_(?:for_Windows_)?(\d+)\.(\d+)", (done.stderr or "") + (done.stdout or ""))
    return (int(found.group(1)), int(found.group(2))) if found else None


def _missing_ssh_message() -> str:
    if os.name == "nt":
        return ("Windows' own SSH client is not installed.  Add it in Settings > System > Optional features > "
                "Add a feature > OpenSSH Client, then open a new terminal and run this again.")
    if sys.platform == "darwin":
        return "the ssh command is missing from this Mac (it is normally part of macOS)"
    return ("the ssh command is not installed on this computer.  Install your system's OpenSSH client "
            "(Debian or Ubuntu: sudo apt install openssh-client; Fedora: sudo dnf install openssh-clients) "
            "and run this again.")


def find_ssh(*, which: Callable[[str], str | None] = shutil.which,
             version: Callable[[str], tuple[int, int] | None] = _ssh_version) -> SshTools:
    ssh = which("ssh")
    keygen = which("ssh-keygen")
    if ssh is None and os.name == "nt":  # installed but not on PATH (an old PATH in this terminal)
        folder = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "OpenSSH"
        if (folder / "ssh.exe").is_file():
            ssh = str(folder / "ssh.exe")
            keygen = keygen or (str(folder / "ssh-keygen.exe") if (folder / "ssh-keygen.exe").is_file() else None)
    if ssh is None:
        raise PlatformError(_missing_ssh_message())
    if keygen is None:
        sibling = Path(ssh).with_name("ssh-keygen" + (".exe" if ssh.lower().endswith(".exe") else ""))
        keygen = str(sibling) if sibling.is_file() else None
    return SshTools(ssh=ssh, keygen=keygen, version=version(ssh))


def ssh_base(tools: SshTools, target: Target, *, batch: bool = False, identity: str | Path | None = None,
             host_keys: str | None = None, options: Sequence[str] = ()) -> list[str]:
    """The ssh command up to (and with) the destination.

    A server seen for the first time is remembered in the person's own ``known_hosts``
    (``StrictHostKeyChecking=accept-new``, what answering yes would do); a server whose key
    changed since is refused by ssh.  ``host_keys="yes"`` accepts only a server already known
    (the tunnel: the setup met it).  ``batch`` never asks for anything."""
    args = [tools.ssh, "-p", str(target.port), "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=4"]
    if host_keys is not None:
        args += ["-o", f"StrictHostKeyChecking={host_keys}"]
    elif tools.version is None or tools.version >= (7, 6):  # accept-new came with OpenSSH 7.6 (2017)
        args += ["-o", "StrictHostKeyChecking=accept-new"]
    if batch:
        args += ["-o", "BatchMode=yes"]
    if identity is not None:
        args += ["-i", str(identity), "-o", "IdentitiesOnly=yes"]
    args += list(options)
    args.append(target.destination)
    return args


# ------------------------------------------------------------------------------------- the look
# Runs on the server as the login user, read from ssh's standard input by `sh -s`, so it needs no
# quoting in any login shell.  The Python part is written for any Python 3 (even one too old for
# Asble), so that it can say which version is there.  It changes nothing.
PROBE_SCRIPT = r"""
if command -v python3 >/dev/null 2>&1; then
  exec python3 - "$@" <<'ASBLE_PROBE_PY'
import json, os, platform, subprocess, sys, threading
try:
    import shutil
    which = shutil.which
except Exception:
    which = lambda name: None
args = sys.argv[1:] + [None, None, None, None]
prefix, bin_dir, port = args[0] or "/opt/asble", args[1] or "/usr/local/bin", int(args[2] or 8000)
network = (args[3] or "1") != "0"
out = {"probe": 1, "python": list(sys.version_info[:3]), "python_path": sys.executable,
       "system": platform.system(), "machine": platform.machine(), "kernel": platform.release()}

def run(cmd, timeout=10):
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        text = p.communicate(timeout=timeout)[0]
        return p.returncode, text.decode("utf-8", "replace").strip()
    except Exception as exc:
        try:
            p.kill()
        except Exception:
            pass
        return None, str(exc)

def read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace")
    except Exception:
        return None

info = {}
for line in (read("/etc/os-release") or read("/usr/lib/os-release") or "").splitlines():
    if "=" in line:
        key, value = line.split("=", 1)
        info[key] = value.strip().strip('"').strip("'")
out["os"] = {"name": info.get("PRETTY_NAME") or info.get("NAME"), "id": info.get("ID"),
             "version": info.get("VERSION_ID"), "like": info.get("ID_LIKE")}
try:
    import pwd
    me = pwd.getpwuid(os.getuid())
    out["user"], out["home"] = me.pw_name, me.pw_dir
except Exception:
    out["user"], out["home"] = None, os.environ.get("HOME")
out["uid"] = os.getuid()
out["sudo"] = None if os.getuid() == 0 else (which("sudo") is not None and run(["sudo", "-n", "true"])[0] == 0)

mem = {}
for line in (read("/proc/meminfo") or "").splitlines():
    parts = line.split()
    if len(parts) >= 2 and parts[1].isdigit():
        mem[parts[0].rstrip(":")] = int(parts[1]) * 1024
out["memory"] = {"total": mem.get("MemTotal", 0), "available": mem.get("MemAvailable", mem.get("MemFree", 0)),
                 "swap_total": mem.get("SwapTotal", 0), "swap_free": mem.get("SwapFree", 0)}
cpu, flags = None, set()
for line in (read("/proc/cpuinfo") or "").splitlines():
    if cpu is None and line.lower().startswith(("model name", "hardware")) and ":" in line:
        cpu = line.split(":", 1)[1].strip()
    if not flags and line.lower().startswith(("flags", "features")) and ":" in line:
        flags = set(line.split(":", 1)[1].split())
try:
    cores = len(os.sched_getaffinity(0))
except Exception:
    cores = os.cpu_count() or 1
wanted = ("avx2", "avx512f", "avx512_bf16", "amx_bf16", "avx512_vnni", "asimd", "sve")
out["cpu"] = {"model": cpu, "cores": cores, "features": sorted(f for f in wanted if f in flags)}
try:
    out["load"] = list(os.getloadavg())
except Exception:
    out["load"] = None

place = prefix
while not os.path.isdir(place) and place not in ("", "/"):
    place = os.path.dirname(place)
try:
    st = os.statvfs(place or "/")
    out["disk"] = {"path": place or "/", "free": st.f_bavail * st.f_frsize, "total": st.f_blocks * st.f_frsize}
except Exception:
    out["disk"] = {"path": place, "free": None, "total": None}

tools = {}
for name in ("bash", "systemctl", "runuser", "apt-get", "dnf", "tar", "gzip", "sha256sum", "sudo", "docker",
             "restorecon", "ssh", "curl"):
    tools[name] = which(name) is not None
out["tools"] = tools
out["systemd"] = os.path.isdir("/run/systemd/system") and tools["systemctl"]
code, _ = run([sys.executable, "-c", "import ensurepip, venv"])
out["venv_module"] = code == 0

inst = {"prefix": prefix, "exists": os.path.isdir(prefix)}
if inst["exists"]:
    try:
        entries = sorted(os.listdir(prefix))
    except Exception:
        entries = None
    inst["entries"] = entries[:60] if entries is not None else None
    inst["readable"] = entries is not None
    inst["marker"] = os.path.exists(os.path.join(prefix, ".installed-by-asble-install-vps"))
    inst["server_marker"] = os.path.exists(os.path.join(prefix, ".asble-server"))
    src = os.path.join(prefix, "src")
    if os.path.isdir(os.path.join(src, ".git")):
        inst["src"] = "git"
    elif os.path.isfile(os.path.join(src, ".asble-uploaded")):
        inst["src"] = "uploaded"
        try:
            inst["uploaded"] = json.loads(read(os.path.join(src, ".asble-uploaded")) or "{}")
        except Exception:
            inst["uploaded"] = {}
    elif os.path.isdir(src):
        try:
            inst["src"] = "empty" if not os.listdir(src) else "other"
        except Exception:
            inst["src"] = "other"
    else:
        inst["src"] = None
    prev = os.path.join(prefix, "src.previous")
    inst["src_previous"] = (None if not os.path.exists(prev) else "git" if os.path.isdir(os.path.join(prev, ".git"))
                            else "uploaded" if os.path.isfile(os.path.join(prev, ".asble-uploaded")) else "other")
    try:
        inst["server_port"] = int(json.loads(read(os.path.join(prefix, "server", "server.json")) or "{}").get("port"))
    except Exception:
        inst["server_port"] = None
    models = []
    if os.path.isfile(os.path.join(prefix, "model", "metadata.json")):
        models.append("model")
    try:
        for name in sorted(os.listdir(os.path.join(prefix, "models"))):
            if os.path.isfile(os.path.join(prefix, "models", name, "metadata.json")):
                models.append(name)
    except Exception:
        pass
    inst["models"] = models
    inst["adapter"] = os.path.isfile(os.path.join(prefix, "adapter", "adapter.safetensors"))
    try:
        inst["profile"] = json.loads(read(os.path.join(prefix, "profiles.json")) or "{}").get("selected")
    except Exception:
        inst["profile"] = None
launcher = os.path.join(bin_dir, "asble")
text = read(launcher)
inst["launcher"] = None if text is None and not os.path.exists(launcher) else (
    "ours" if text and "installed by deploy/install_vps.sh" in text else "other")
unit = read("/etc/systemd/system/asble-server.service")
inst["unit"] = None if unit is None else ("ours" if "Description=Asble AI server" in unit else "other")
if out["systemd"]:
    inst["service"] = run(["systemctl", "is-active", "asble-server.service"])[1].splitlines()[-1:] or ["unknown"]
    inst["service"] = inst["service"][0]
try:
    import pwd
    entry = pwd.getpwnam("asble")
    inst["service_user"] = "nologin" if entry.pw_shell.endswith(("nologin", "false")) else "login"
except Exception:
    inst["service_user"] = None
out["install"] = inst

ports = set()
for path in ("/proc/net/tcp", "/proc/net/tcp6"):
    for line in (read(path) or "").splitlines()[1:]:
        parts = line.split()
        if len(parts) > 3 and parts[3] == "0A":
            try:
                ports.add(int(parts[1].rsplit(":", 1)[1], 16))
            except Exception:
                pass
out["listening"] = sorted(ports)

def health(number):
    try:
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:%d/health" % number, timeout=4) as answer:
            return json.loads(answer.read(65536).decode("utf-8", "replace")).get("service")
    except Exception:
        return None
checked = sorted({port, inst.get("server_port") or port})
out["port_owner"] = {str(n): (health(n) if n in ports else None) for n in checked}

out["docker"] = None
if tools["docker"]:
    code, text = run(["docker", "ps", "-q"], timeout=10)
    out["docker"] = {"running": len(text.split()) if code == 0 else None}

reach = {}
def reachable(host):
    try:
        import urllib.request, urllib.error
        request = urllib.request.Request("https://%s/" % host, method="HEAD", headers={"User-Agent": "asble-probe"})
        try:
            urllib.request.urlopen(request, timeout=8).close()
        except urllib.error.HTTPError:
            pass
        reach[host] = "ok"
    except Exception as exc:
        reach[host] = (str(getattr(exc, "reason", "") or exc) or type(exc).__name__)[:160]
threads = [threading.Thread(target=reachable, args=(h,)) for h in
           ("pypi.org", "files.pythonhosted.org", "download.pytorch.org", "huggingface.co", "github.com") if network]
for t in threads:
    t.daemon = True
    t.start()
for t in threads:
    t.join(12)
out["reach"] = reach

code, text = run(["ssh", "-V"])
out["openssh"] = text if code is not None else None
if os.getuid() == 0:
    sshd = which("sshd") or ("/usr/sbin/sshd" if os.path.exists("/usr/sbin/sshd") else None)
    if sshd:
        code, text = run([sshd, "-T"])
        if code == 0:
            settings = dict(l.split(None, 1) for l in text.splitlines() if " " in l)
            out["sshd"] = {k: settings.get(k) for k in ("allowtcpforwarding", "permitopen", "authorizedkeysfile",
                                                         "permitrootlogin")}
print("ASBLE-PROBE " + json.dumps(out, sort_keys=True))
ASBLE_PROBE_PY
fi
echo "ASBLE-PROBE {\"probe\": 1, \"python\": null, \"system\": \"$(uname -s 2>/dev/null)\", \"machine\": \"$(uname -m 2>/dev/null)\"}"
"""


def probe_command(prefix: str = DEFAULT_PREFIX, bin_dir: str = DEFAULT_BIN_DIR,
                  port: int = DEFAULT_SERVER_PORT, *, network: bool = True) -> list[str]:
    """The remote command of the look: the script comes on standard input.  ``network`` False skips
    the check of which download sites answer (the tests run the script on this machine)."""
    return ["sh", "-s", "--", check_remote_path(prefix, "folder"), check_remote_path(bin_dir, "command folder"),
            str(check_port(port)), "1" if network else "0"]


@dataclass
class Probe:
    """What the look found (the JSON the script printed), with readable accessors."""

    data: dict[str, Any]

    def get(self, *keys: str, default: Any = None) -> Any:
        value: Any = self.data
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                return default
            value = value[key]
        return default if value is None else value

    @property
    def python(self) -> tuple[int, ...] | None:
        version = self.data.get("python")
        return tuple(int(v) for v in version) if isinstance(version, list) else None

    @property
    def root(self) -> bool:
        return self.data.get("uid") == 0

    @property
    def os_name(self) -> str:
        return str(self.get("os", "name", default="") or self.get("system", default="unknown system"))

    @property
    def memory_total(self) -> int:
        return int(self.get("memory", "total", default=0))

    @property
    def memory_available(self) -> int:
        return int(self.get("memory", "available", default=0))

    @property
    def disk_free(self) -> int | None:
        free = self.get("disk", "free")
        return int(free) if free is not None else None

    @property
    def install(self) -> dict[str, Any]:
        value = self.data.get("install")
        return value if isinstance(value, dict) else {}

    def tool(self, name: str) -> bool:
        return bool(self.get("tools", name, default=False))

    def reach(self, host: str) -> str:
        return str(self.get("reach", host, default="not checked"))

    @property
    def listening(self) -> list[int]:
        return [int(p) for p in self.data.get("listening") or []]

    def port_owner(self, port: int) -> str | None:
        owners = self.data.get("port_owner")
        return owners.get(str(port)) if isinstance(owners, dict) else None

    @property
    def openssh(self) -> tuple[int, int] | None:
        found = re.search(r"OpenSSH_(\d+)\.(\d+)", str(self.data.get("openssh") or ""))
        return (int(found.group(1)), int(found.group(2))) if found else None


def parse_probe(output: str) -> Probe:
    """The look's result from what the connection printed (the login banner and other lines are skipped)."""
    for line in reversed(output.splitlines()):
        if line.startswith(PROBE_MARK):
            try:
                data = json.loads(line[len(PROBE_MARK):])
            except json.JSONDecodeError as exc:
                raise PlatformError(f"the server's answer could not be read ({exc})") from exc
            if isinstance(data, dict) and data.get("probe") == 1:
                return Probe(data)
    raise PlatformError("the server answered, but not with the result of the check (is the login shell "
                        "printing a menu, or is this not a Linux server?)")


def probe(tools: SshTools, target: Target, *, prefix: str = DEFAULT_PREFIX, bin_dir: str = DEFAULT_BIN_DIR,
          port: int = DEFAULT_SERVER_PORT, runner: Callable[..., Any] = subprocess.run) -> Probe:
    """Connection 1: the read-only look.  ssh's own messages (and its password question) stay on
    this terminal; only the script's output is read."""
    command = ssh_base(tools, target) + probe_command(prefix, bin_dir, port)
    try:
        done = runner(command, input=PROBE_SCRIPT.encode("utf-8"), stdout=subprocess.PIPE, timeout=600, check=False)
    except subprocess.TimeoutExpired as exc:
        raise PlatformError(f"{target.label} did not answer within 10 minutes") from exc
    except OSError as exc:
        raise PlatformError(f"ssh could not be started: {exc}") from exc
    output = (done.stdout or b"").decode("utf-8", "replace")
    if PROBE_MARK not in output:
        if done.returncode == 255:
            raise PlatformError(f"could not log in to {target.label} over SSH (ssh said why, above).  Check the "
                                "address, the user name and the password, and that the server accepts SSH"
                                + (f" on port {target.port}" if target.port != 22 else "") + ".")
        raise PlatformError(f"{target.label} answered, but the check did not run (exit status {done.returncode})")
    return parse_probe(output)


# ------------------------------------------------------------------------------------- the plan
@dataclass
class Plan:
    """What the setup would do on this server, decided from the look; ``problems`` stop it."""

    profile: str
    model: str
    model_title: str
    precision: str
    server_port: int
    prefix: str
    bin_dir: str
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)
    untouched: list[str] = field(default_factory=list)
    memory_needed: int = 0
    disk_needed: int = 0
    download_bytes: int = 0
    fit: str = "unknown"
    update: bool = False  # Asble was set up there before
    port_moved: bool = False  # the usual port was taken, so another one is used
    recommended: bool = True  # the profile was chosen here, not asked for
    kept: bool = False  # the profile the server already used (an update)

    @property
    def ok(self) -> bool:
        return not self.problems


def _gb(value: int) -> str:
    return f"{value / 1e9:.1f} GB"


def _machine(probe_: Probe) -> Any:
    from foundation_model.app.system import Machine

    return Machine(system=probe_.os_name, cpu=str(probe_.get("cpu", "model", default="unknown CPU")),
                   cores=int(probe_.get("cpu", "cores", default=1)), memory_total=probe_.memory_total,
                   memory_available=probe_.memory_available, features=list(probe_.get("cpu", "features", default=[])),
                   swap_total=int(probe_.get("memory", "swap_total", default=0)),
                   swap_free=int(probe_.get("memory", "swap_free", default=0)))


def _free_port(probe_: Probe, first: int) -> int | None:
    used = set(probe_.listening)
    for number in range(first + 1, first + 100):
        if number not in used:
            return number
    return None


def plan_setup(probe_: Probe, *, profile: str | None = None, server_port: int | None = None,
               prefix: str = DEFAULT_PREFIX, bin_dir: str = DEFAULT_BIN_DIR, adapter_upload: bool = False,
               code_bytes: int = 0) -> Plan:
    """The plan for this server.  ``profile`` None picks the best one that fits the memory free now
    (pro, else light); max is used only when asked for.  Every refusal says how to fix it."""
    from foundation_model.app.catalog import resolve
    from foundation_model.app.system import fit, memory_needed
    from foundation_model.services.profiles import BUILTIN

    if profile is not None and profile not in PROFILES:
        raise PlatformError(f"the profile is one of {', '.join(PROFILES)}")
    host = _machine(probe_)
    inst = probe_.install
    problems: list[str] = []
    warnings: list[str] = []

    # -- the machine itself
    if probe_.get("system") != "Linux":
        problems.append(f"this is not a Linux server ({probe_.get('system', default='unknown system')}); Asble's "
                        "server setup is for Linux")
    machine_arch = str(probe_.get("machine", default=""))
    if machine_arch and machine_arch not in ("x86_64", "amd64", "aarch64", "arm64"):
        problems.append(f"the processor type {machine_arch} has no PyTorch build; x86_64 or aarch64 is needed")
    version = probe_.python
    if version is None:
        problems.append("python3 is not installed on the server; install it first (Debian or Ubuntu: "
                        "apt-get install -y python3 python3-venv) and run this again")
    elif version < (3, 10):
        problems.append(f"the server's Python is {'.'.join(map(str, version))}; 3.10 or newer is needed (Ubuntu 22.04 "
                        "or newer, Debian 12 or newer have it)")
    if version is not None:
        if not probe_.get("systemd", default=False):
            problems.append("the server does not run systemd, which keeps the Asble server running; on such a "
                            "machine install by hand (docs/VPS_DEPLOYMENT.md)")
        if not probe_.tool("bash"):
            problems.append("bash is not installed on the server (the installer is a bash script)")
        if not probe_.tool("runuser"):
            problems.append("runuser (from util-linux) is missing on the server; the server's commands run as its "
                            "own user with it")
        for tool in ("tar", "sha256sum"):
            if not probe_.tool(tool):
                problems.append(f"the {tool} command is missing on the server (coreutils / tar package)")
        if not probe_.root and not probe_.get("sudo", default=False):
            problems.append(f"{probe_.get('user', default='this user')} is not root and cannot use sudo without "
                            "a password; log in as root (asble vps setup root@ADDRESS), or allow this user "
                            "passwordless sudo")

    # -- what is already there
    installed_models = list(inst.get("models") or [])
    if inst.get("exists"):
        entries = inst.get("entries")
        if entries and not inst.get("marker"):
            shown = ", ".join(entries[:5]) + (" ..." if len(entries) > 5 else "")
            problems.append(f"{prefix} already holds files that Asble's installer did not put there ({shown}); "
                            "nothing was changed.  Choose another folder with --prefix")
        if inst.get("src") == "other":
            problems.append(f"{prefix}/src holds files that were not installed by Asble; move them away first")
        if inst.get("src_previous") == "other":
            problems.append(f"{prefix}/src.previous holds files that were not installed by Asble; move them away first")
    if inst.get("launcher") == "other":
        problems.append(f"{bin_dir}/asble exists and was not installed by Asble; choose another folder with --bin-dir")
    if inst.get("unit") == "other":
        problems.append("/etc/systemd/system/asble-server.service exists and was not written by Asble's installer")
    if inst.get("service_user") == "login":
        problems.append("a user named asble already exists and can log in; the server needs its own user without "
                        "a login, so it was left alone")
    update = bool(inst.get("marker"))

    # -- the port of the server (127.0.0.1 only)
    ours = inst.get("server_port") or DEFAULT_SERVER_PORT
    port = server_port or ours
    port_moved = False
    owner = probe_.port_owner(port)
    if port in probe_.listening and owner != "asble-server":
        if server_port is not None:
            problems.append(f"another program already listens on port {port} of the server; choose another with "
                            "--server-port")
        else:
            free = _free_port(probe_, port)
            if free is None:
                problems.append(f"port {port} is taken and no free port was found near it; give one with --server-port")
            else:
                warnings.append(f"port {port} is used by another program on the server, so Asble's server uses "
                                f"port {free} (on 127.0.0.1 only)")
                port, port_moved = free, True

    # -- the profile and its model.  The installer caps the service at 3/4 of the memory (MemoryMax), so
    # a model must fit under that cap, whatever is free now.
    cap = int(probe_.memory_total * SERVICE_MEMORY_SHARE)

    def under_cap(model: Any, precision: str) -> bool:
        return not cap or memory_needed(model, precision) <= cap

    def pick_precision(model: Any) -> str:
        offered = [p for p in ("bf16", "int8", "int4") if p in model.weights_bytes]
        for precision in offered:  # the best copy that fits what is free now, under the cap
            if fit(model, precision, host) in ("yes", "tight") and under_cap(model, precision):
                return precision
        return next((p for p in offered if under_cap(model, p)), offered[-1])  # else the best under the cap

    pro_model = resolve(BUILTIN["pro"].model)
    chosen = profile
    recommended = profile is None
    kept = inst.get("profile") if inst.get("marker") and inst.get("profile") in PROFILES else None
    if chosen is None and kept:
        chosen, recommended = str(kept), False  # an update keeps the profile the server uses
    elif chosen is None:
        pro_ok = under_cap(pro_model, "bf16") and fit(pro_model, "bf16", host) in ("yes", "tight")
        chosen = "pro" if pro_ok else "light"
    model = resolve(BUILTIN[chosen].model)
    # pro is the pinned bf16 import that the published adapter was trained on
    precision: str = "bf16" if chosen == "pro" else pick_precision(model)
    needed = memory_needed(model, precision)
    model_fit = fit(model, precision, host)
    if probe_.memory_total and probe_.memory_total < MIN_MEMORY_BYTES:
        problems.append(f"the server has {_gb(probe_.memory_total)} of memory; Asble needs at least 2 GB")
    elif probe_.memory_total and not under_cap(model, precision):
        smaller = " (--profile light)" if chosen != "light" else ""
        problems.append(f"{model.name} needs about {_gb(needed)} of memory while it answers, and the Asble server "
                        f"may use at most 3/4 of this server's {_gb(probe_.memory_total)} ({_gb(cap)}): choose a "
                        f"smaller profile{smaller}, or a server with more memory")
    elif model_fit == "no":
        warnings.append(f"{model.name} needs about {_gb(needed)} of memory and {_gb(probe_.memory_available)} is free "
                        "right now: other programs on the server use the rest, and the model may not load until "
                        "some of them stop")
    elif model_fit == "tight":
        warnings.append(f"{model.name} needs about {_gb(needed)} of the {_gb(probe_.memory_available)} free right now: "
                        "it fits, with little to spare")
    if chosen == "max":
        warnings.append("max runs a 4-billion-parameter model on the server's CPU: answers are slow (about 1.3 "
                        "tokens a second measured on a 4-core test machine with the int4 copy)")

    # -- disk
    have_model = (chosen == "pro" and "model" in installed_models) or model.name in installed_models
    if chosen == "pro":
        download = 0 if have_model else model.download_bytes
        disk = CODE_DISK_BYTES if have_model else PRO_DISK_BYTES
    else:
        download = 0 if have_model else model.download_bytes
        disk = CODE_DISK_BYTES + (0 if have_model else download + model.weights_bytes[precision] + 512 * MIB)
    free_disk = probe_.disk_free
    if free_disk is not None and free_disk < disk:
        problems.append(f"the setup needs about {_gb(disk)} of free disk space under {prefix} and "
                        f"{_gb(free_disk)} is free")

    # -- the network the setup needs
    if version is not None:
        for need, why in (("pypi.org", "Python packages"), ("files.pythonhosted.org", "Python packages"),
                          ("download.pytorch.org", "PyTorch")):
            if probe_.reach(need) not in ("ok", "not checked"):
                problems.append(f"the server cannot reach {need} ({why}): {probe_.reach(need)}")
        if download and probe_.reach("huggingface.co") not in ("ok", "not checked"):
            problems.append(f"the server cannot reach huggingface.co, where the model is downloaded from: "
                            f"{probe_.reach('huggingface.co')}")

    # -- the server's SSH: the tunnel needs TCP forwarding
    forwarding = str(probe_.get("sshd", "allowtcpforwarding", default="")).lower()
    if forwarding in ("no", "remote"):
        warnings.append("the server's SSH does not allow local port forwarding (AllowTcpForwarding "
                        f"{forwarding}), so the tunnel to Asble will not open until that is allowed in "
                        "/etc/ssh/sshd_config")

    # -- what will be done, in words
    changes: list[str] = []
    src_state = inst.get("src")
    size = f"{code_bytes / MIB:.1f} MB" if code_bytes >= MIB / 10 else "under 0.1 MB"
    code_words = f"Asble's code from this computer ({size})" if code_bytes else "Asble's code from this computer"
    if src_state in ("git", "uploaded"):
        changes.append(f"replace the code in {prefix}/src with {code_words}; the old copy is kept in {prefix}/src.previous")
    else:
        changes.append(f"copy {code_words} to {prefix}/src (nothing is downloaded from GitHub)")
    venv_words = "update" if update else "create"
    changes.append(f"{venv_words} the Python environment {prefix}/venv: PyTorch for the CPU (about 200 MB from "
                   "download.pytorch.org) and Asble's other packages (from pypi.org)")
    if version is not None and not probe_.get("venv_module", default=True) and probe_.tool("apt-get"):
        changes.append("install the python3-venv system package (Python needs it to make the environment)")
    if chosen == "pro":
        if have_model:
            changes.append(f"keep the installed {model.title} (checked against its pinned hashes)")
        else:
            changes.append(f"download {model.title} ({_gb(model.download_bytes)} from huggingface.co, "
                           f"{model.license}) and import it")
        if inst.get("adapter"):
            changes.append("keep the installed LoRA adapter that this project fine-tuned for it")
        elif adapter_upload:
            changes.append("install the LoRA adapter this project fine-tuned for it (66 MB, sent from this computer)")
        else:
            changes.append("download the LoRA adapter this project fine-tuned for it (66 MB from github.com); "
                           "if that fails, pro answers with the base model")
    elif have_model:
        changes.append(f"keep the installed {model.title}")
    else:
        changes.append(f"download {model.title} ({_gb(model.download_bytes)} from huggingface.co, {model.license}) "
                       f"and store it as {precision} ({_gb(model.weights_bytes[precision])})")
    service = "keep running" if inst.get("unit") == "ours" else "run"
    changes.append(f"{service} the Asble server as the systemd service asble-server, as its own user asble, on "
                   f"127.0.0.1:{port} only (it cannot be reached from the internet)")
    changes.append(f"select the {chosen} profile ({model.name}) for questions that name no model")
    changes.append("make an API key for this computer; it is stored on this computer only")
    changes.append(f"add a key for this computer to {probe_.get('user', default='the login user')}'s "
                   f"~/.ssh/authorized_keys that can only open the tunnel to 127.0.0.1:{port}: no shell, no "
                   "commands")

    untouched = ["the firewall, other services and other users' files are left alone; no port is opened to the internet"]
    docker = probe_.get("docker", "running")
    if docker:
        untouched.append(f"Docker and its {docker} running container{'s' if docker != 1 else ''} are left alone")
    others = [str(p) for p in probe_.listening if p not in (22, port)][:8]
    if others:
        untouched.append("the programs listening on port " + ", ".join(others) + " are left alone")
    if installed_models:
        untouched.append("models already on the server are kept")

    return Plan(profile=chosen, model=model.name, model_title=model.title, precision=precision, server_port=port,
                prefix=prefix, bin_dir=bin_dir, problems=problems, warnings=warnings, changes=changes,
                untouched=untouched, memory_needed=needed, disk_needed=disk, download_bytes=download, fit=model_fit,
                update=update, port_moved=port_moved, recommended=recommended, kept=bool(kept) and profile is None)


# ------------------------------------------------------------------------------------- the code
@dataclass
class Archive:
    """The gzip'ed tar sent to the server: ``asble/`` (the code) and, if given, ``adapter/``."""

    data: bytes
    sha256: str
    files: int
    code_bytes: int
    adapter: bool = False


def find_source_tree(env: dict[str, str] | None = None) -> Path:
    """This computer's copy of Asble's code: ``$ASBLE_SOURCE``, else the installers' ``src``
    folder next to the Python environment, else the checkout this package runs from."""
    env = dict(os.environ) if env is None else env
    candidates: list[Path] = []
    if env.get("ASBLE_SOURCE"):
        candidates.append(Path(env["ASBLE_SOURCE"]).expanduser())
    candidates.append(Path(sys.prefix).parent / "src")  # /opt/asble/venv and /opt/asble/src; %LOCALAPPDATA%\Asble
    import foundation_model

    candidates.extend(Path(foundation_model.__file__).resolve().parents)
    for candidate in candidates:
        if ((candidate / "pyproject.toml").is_file() and (candidate / "src" / "foundation_model").is_dir()
                and (candidate / "deploy" / "remote_setup.sh").is_file()):
            return candidate
    raise PlatformError("Asble's code was not found on this computer, so it cannot be sent to the server.  "
                        "Set ASBLE_SOURCE to a folder with a copy of the Asble repository (one that has "
                        "deploy/remote_setup.sh) and run this again.")


def _commit(tree: Path) -> str | None:
    """The commit of a git checkout (read from .git, without git), or the Windows installer's record."""
    head = tree / ".git" / "HEAD"
    try:
        text = head.read_text().strip()
        if text.startswith("ref: "):
            ref = text[5:]
            path = tree / ".git" / ref
            if path.is_file():
                return path.read_text().strip()[:40]
            packed = tree / ".git" / "packed-refs"
            for line in packed.read_text().splitlines() if packed.is_file() else []:
                if line.endswith(" " + ref):
                    return line.split()[0][:40]
            return None
        return text[:40] or None
    except OSError:
        pass
    version = tree / ".asble-version"
    try:
        return version.read_text().strip()[:40] or None
    except OSError:
        return None


def _code_files(tree: Path) -> Iterator[tuple[Path, str]]:
    for top in ARCHIVE_TOP:
        path = tree / top
        if path.is_file() and not path.is_symlink():
            yield path, top
        elif path.is_dir() and not path.is_symlink():
            for folder, dirs, files in os.walk(path):
                dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.endswith(".egg-info")
                                 and not Path(folder, d).is_symlink())
                for name in sorted(files):
                    full = Path(folder, name)
                    if _SKIP_FILE.search(name) or full.is_symlink() or not full.is_file():
                        continue
                    yield full, full.relative_to(tree).as_posix()


def _add(tar: tarfile.TarFile, name: str, data: bytes, mode: int, mtime: float) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = len(data), mode, int(mtime)
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    tar.addfile(info, io.BytesIO(data))


def build_archive(tree: Path, *, adapter: Path | None = None, client: str = "", version: str = "",
                  now: float | None = None) -> Archive:
    """The code (``ARCHIVE_TOP`` of ``tree``, without caches, version-control data or key files)
    and, when given, the adapter folder's two files, as a gzip'ed tar with plain permissions."""
    stamp = time.time() if now is None else now
    buffer = io.BytesIO()
    files = code_bytes = 0
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=6, mtime=int(stamp)) as zipped, \
            tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path, name in _code_files(tree):
            data = path.read_bytes()
            executable = name.endswith(".sh") or bool(path.stat().st_mode & 0o111 and name.startswith("deploy/"))
            _add(tar, f"asble/{name}", data, 0o755 if executable else 0o644, path.stat().st_mtime)
            files += 1
            code_bytes += len(data)
            if code_bytes > MAX_ARCHIVE_BYTES:
                raise PlatformError(f"the code folder {tree} holds more than {MAX_ARCHIVE_BYTES // MIB} MB: is it "
                                    "the right folder?")
        marker = {"uploaded_by": "asble vps setup", "from": client, "version": version, "commit": _commit(tree),
                  "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stamp))}
        _add(tar, f"asble/{UPLOAD_MARKER}", (json.dumps(marker, indent=2) + "\n").encode(), 0o644, stamp)
        if adapter is not None:
            for name in ("adapter_config.json", "adapter.safetensors"):
                path = adapter / name
                _add(tar, f"adapter/{name}", path.read_bytes(), 0o644, path.stat().st_mtime)
                files += 1
    data = buffer.getvalue()
    return Archive(data=data, sha256=hashlib.sha256(data).hexdigest(), files=files, code_bytes=code_bytes,
                   adapter=adapter is not None)


def local_adapter(folders: Iterable[Path]) -> Path | None:
    """The first of ``folders`` holding exactly the published Run 2 adapter (its pinned sizes and
    SHA-256): it is sent along with the code, so the server need not download it from GitHub."""
    from foundation_model.app.catalog import RUN_002_ADAPTER

    for folder in folders:
        try:
            if all((folder / f.name).is_file() and (folder / f.name).stat().st_size == f.size
                   for f in RUN_002_ADAPTER.files) and all(_sha256(folder / f.name) == f.sha256
                                                          for f in RUN_002_ADAPTER.files):
                return folder
        except OSError:
            continue
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------------------------- this computer
def client_id(ssh_dir: Path) -> str:
    """A name for this computer, the same on every run (``laptop-3f9a``): it names the API key and
    the tunnel key on the server, so a second run replaces them instead of adding more."""
    path = ssh_dir / "client-id"
    try:
        value = path.read_text().strip()
        if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,30}", value):
            return value
    except OSError:
        pass
    host = re.sub(r"[^a-z0-9-]+", "-", socket.gethostname().lower()).strip("-")[:20] or "computer"
    value = f"{host}-{secrets.token_hex(2)}"
    ssh_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(value + "\n")
    return value


def tunnel_key(tools: SshTools, path: Path, comment: str, *,
               runner: Callable[..., Any] = subprocess.run) -> tuple[str, str]:
    """The tunnel key of this computer, made with ssh-keygen when missing: ``(type, base64)`` of
    its public half.  The private half stays in ``path`` (mode 600, set by ssh-keygen)."""
    public = path.with_name(path.name + ".pub")
    if not (path.is_file() and public.is_file()):
        if tools.keygen is None:
            raise PlatformError("ssh-keygen is missing next to ssh on this computer (it is part of OpenSSH)")
        path.parent.mkdir(parents=True, exist_ok=True)
        _make_private(path.parent)
        for leftover in (path, public):
            if leftover.exists():
                leftover.unlink()
        done = runner([tools.keygen, "-q", "-t", "ed25519", "-N", "", "-C", comment, "-f", str(path)],
                      stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False)
        if done.returncode != 0 or not public.is_file():
            raise PlatformError(f"ssh-keygen could not make the tunnel key: {(done.stderr or '').strip()[:300]}")
    parts = public.read_text().split()
    if len(parts) < 2 or not parts[0].startswith(("ssh-ed25519", "ssh-rsa", "ecdsa-")) or not re.fullmatch(
            r"[A-Za-z0-9+/=]{20,800}", parts[1]):
        raise PlatformError(f"{public} is not an SSH public key; delete it and {path}, then run this again")
    return parts[0], parts[1]


def _make_private(folder: Path) -> None:
    """Readable by its owner only (POSIX; on Windows a folder in the user's own profile already is)."""
    if os.name != "nt":
        os.chmod(folder, 0o700)


# ------------------------------------------------------------------------------------- the setup
def remote_setup_args(plan: Plan, *, key_name: str, login_user: str, key_type: str, key_data: str, comment: str,
                      adapter: bool) -> list[str]:
    """The words after ``remote_setup.sh``; every one is checked, so the command needs no quoting."""
    args = ["--profile", plan.profile, "--server-port", str(plan.server_port), "--prefix", plan.prefix,
            "--bin-dir", plan.bin_dir, "--key-name", key_name, "--login-user", login_user,
            "--tunnel-key-type", key_type, "--tunnel-key", key_data, "--tunnel-comment", comment]
    if plan.precision:
        args += ["--precision", plan.precision]
    if adapter:
        args.append("--with-adapter")
    for word in args:
        if not _SAFE_ARG.fullmatch(word):
            raise PlatformError(f"cannot send {word!r} to the server")
    return args


def bootstrap_command(sha256: str, args: Sequence[str], *, sudo: bool) -> str:
    """The remote command of the setup: save standard input (the archive), check its SHA-256,
    unpack it in a private temporary folder, run deploy/remote_setup.sh as root, remove the folder.

    It is one ``sh -c '...'`` with no quote or backslash inside, so any login shell (bash, dash,
    zsh, fish) passes it to sh unchanged."""
    if not _SHA256.fullmatch(sha256):
        raise ValueError("not a SHA-256")
    for word in args:
        if not _SAFE_ARG.fullmatch(word):
            raise ValueError(f"unsafe word {word!r}")
    root = "sudo -n " if sudo else ""
    script = (
        'd=$(mktemp -d /tmp/asble-setup.XXXXXX 2>/dev/null || mktemp -d "$HOME/.asble-setup.XXXXXX") || exit 90; '
        'cat > "$d/code.tgz"; '
        f'[ "$(sha256sum "$d/code.tgz" | cut -c1-64)" = "{sha256}" ] || '
        '{ echo "error: the code did not arrive whole; nothing was changed"; rm -rf "$d"; exit 91; }; '
        'tar -xzf "$d/code.tgz" -C "$d" < /dev/null || '
        '{ echo "error: the code could not be unpacked on the server; nothing was changed"; rm -rf "$d"; exit 92; }; '
        f'{root}bash "$d/asble/deploy/remote_setup.sh" {" ".join(args)} < /dev/null 2>&1; s=$?; rm -rf "$d"; exit $s'
    )
    assert "'" not in script and "\\" not in script and "!" not in script
    return "sh -c '" + script + "'"


class _Lines:
    """Splits what the setup prints into lines for the screen; the result line is kept apart and never shown."""

    def __init__(self, on_line: Callable[[str], None]) -> None:
        self.on_line = on_line
        self.result: dict[str, Any] | None = None

    def feed(self, raw: bytes) -> None:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith(RESULT_MARK):
            try:
                value = json.loads(line[len(RESULT_MARK):])
            except json.JSONDecodeError:
                value = None
            if isinstance(value, dict):
                self.result = value
            return  # never shown, whatever it holds
        self.on_line(line)


def run_setup(tools: SshTools, target: Target, archive: Archive, args: Sequence[str], *, sudo: bool,
              on_line: Callable[[str], None], on_upload: Callable[[int, int], None] | None = None,
              popen: Callable[..., Any] = subprocess.Popen) -> tuple[int, dict[str, Any] | None]:
    """Connection 2: send the archive on standard input and show what the setup prints, line by
    line.  Returns ssh's exit status and the result (None when the setup did not finish)."""
    command = ssh_base(tools, target) + [bootstrap_command(archive.sha256, args, sudo=sudo)]
    try:
        process = popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    except OSError as exc:
        raise PlatformError(f"ssh could not be started: {exc}") from exc
    lines = _Lines(on_line)

    def send() -> None:
        done, total, step = 0, len(archive.data), 0
        try:
            view = memoryview(archive.data)
            while done < total:
                process.stdin.write(view[done:done + 256 * 1024])
                done = min(total, done + 256 * 1024)
                share = int(10 * done / total)
                # nothing is shown before 2 MB went out: until then ssh may still be asking for the password
                if on_upload is not None and total > 4 * MIB and done > 2 * MIB and share > step:
                    step = share
                    on_upload(done, total)
            process.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass  # the connection ended early; its exit status says why

    writer = threading.Thread(target=send, name="asble-upload", daemon=True)
    writer.start()
    try:
        for raw in iter(process.stdout.readline, b""):
            lines.feed(raw)
    finally:
        status = process.wait()
        writer.join(5)
        with contextlib.suppress(OSError, ValueError):
            process.stdout.close()
    return int(status), lines.result
