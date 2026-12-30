"""The SSH tunnel to an Asble server that ``asble vps setup`` set up.

That server listens on 127.0.0.1 only, so this computer reaches it through ``ssh -L``, with the
tunnel key the setup added on the server: a key that can open this one forward and do nothing
else (no shell, no commands).  ``open_tunnel`` starts the system's ssh on a free local port
(bound to 127.0.0.1), waits until the port accepts connections and returns; ``RemoteStore.client``
does it by itself for such a server, so ``asble`` and ``asble remote ...`` need no tunnel kept open
by hand.

The tunnel cannot outlive this program.  ssh's standard input is a pipe that only this program
holds; the key's forced command on the server (``cat >/dev/null``) reads it.  When the program
ends in any way (it exits, it is killed, its terminal is closed), the pipe closes, the command on
the server ends and ssh exits with it.  ssh also runs in its own process group, so Ctrl-C, which
stops an answer in the chat, does not close the tunnel.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from foundation_model.services.paths import PlatformError

__all__ = ["SshSettings", "Tunnel", "close_all", "free_local_port", "open_tunnel", "shared_tunnel", "tunnel_command"]

READY_SECONDS = 30.0


@dataclass(frozen=True)
class SshSettings:
    """How to reach a server's port 127.0.0.1:``remote_port`` (stored with the remote in remotes.json)."""

    host: str
    user: str
    port: int
    identity: str  # this computer's tunnel key (the private half; the server holds the public half)
    remote_port: int

    @classmethod
    def from_dict(cls, data: Any) -> SshSettings | None:
        if not isinstance(data, dict):
            return None
        try:
            return cls(host=str(data["host"]), user=str(data["user"]), port=int(data.get("port", 22)),
                       identity=str(data["identity"]), remote_port=int(data["remote_port"]))
        except (KeyError, TypeError, ValueError):
            return None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def label(self) -> str:
        return f"{self.user}@{self.host}" + (f" (port {self.port})" if self.port != 22 else "")


def free_local_port() -> int:
    """A port on 127.0.0.1 that nothing listens on now (ssh binds it a moment later; a clash is retried)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def tunnel_command(tools: Any, settings: SshSettings, local_port: int) -> list[str]:
    """``ssh -T -L 127.0.0.1:LOCAL:127.0.0.1:REMOTE ...``, never asking for anything (BatchMode)
    and only with the tunnel key.  The server must be the one the setup met (StrictHostKeyChecking=yes)."""
    from foundation_model.services.vps_setup import Target, ssh_base

    target = Target(host=settings.host, user=settings.user, port=settings.port)
    return ssh_base(tools, target, batch=True, identity=settings.identity, host_keys="yes",
                    options=["-T", "-o", "ExitOnForwardFailure=yes",
                             "-L", f"127.0.0.1:{local_port}:127.0.0.1:{settings.remote_port}"])


def _accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _explain(settings: SshSettings, text: str) -> str:
    said = " ".join(text.split())[-400:]
    lower = text.lower()
    if "permission denied" in lower:
        return (f"{settings.label} refused this computer's tunnel key; run asble vps setup {settings.host} again "
                f"to add it back (ssh said: {said})")
    if "host key verification failed" in lower or "remote host identification has changed" in lower:
        return (f"{settings.label} is not the server that was set up: its identity (host key) is not the one "
                "this computer remembers.  If the server was reinstalled, forget the old key with "
                f"ssh-keygen -R {settings.host} and run asble vps setup {settings.host} again (ssh said: {said})")
    if "administratively prohibited" in lower or "open failed" in lower:
        return (f"{settings.label} does not let this key open the tunnel (is TCP forwarding allowed in its "
                f"sshd_config?) (ssh said: {said})")
    return f"the SSH tunnel to {settings.label} did not open" + (f": {said}" if said else "")


class Tunnel:
    """A running ``ssh -L``; ``url`` is the server's base URL through it."""

    def __init__(self, process: Any, local_port: int, settings: SshSettings, errors: Any) -> None:
        self.process = process
        self.local_port = local_port
        self.settings = settings
        self._errors = errors

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}"

    def alive(self) -> bool:
        return self.process.poll() is None

    def error_text(self) -> str:
        with contextlib.suppress(OSError, ValueError):
            self._errors.seek(0)
            return self._errors.read().decode("utf-8", "replace")
        return ""

    def close(self) -> None:
        stdin = getattr(self.process, "stdin", None)
        if stdin is not None:
            with contextlib.suppress(OSError, ValueError):
                stdin.close()  # the server's cat ends, and ssh with it
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
        with contextlib.suppress(OSError, ValueError):
            self._errors.close()

    def __enter__(self) -> Tunnel:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_tunnel(settings: SshSettings, *, local_port: int | None = None, tools: Any = None,
                popen: Callable[..., Any] = subprocess.Popen, ready_seconds: float = READY_SECONDS) -> Tunnel:
    """Start the tunnel and wait until it accepts connections.  With ``local_port`` None a free port
    is used (tried again on a clash); a given port that is taken is an error."""
    from foundation_model.services.vps_setup import find_ssh

    tools = tools or find_ssh()
    if not os.path.isfile(settings.identity):
        raise PlatformError(f"this computer's tunnel key {settings.identity} is missing; run asble vps setup "
                            f"{settings.host} again to make a new one")
    extra: dict[str, Any] = {}
    if os.name == "nt":
        extra["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        extra["start_new_session"] = True
    last = ""
    for _attempt in range(3):
        port = local_port or free_local_port()
        errors = tempfile.TemporaryFile()  # noqa: SIM115 - open as long as the tunnel; Tunnel.close closes it
        process = popen(tunnel_command(tools, settings, port), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                        stderr=errors, **extra)
        tunnel = Tunnel(process, port, settings, errors)
        deadline = time.monotonic() + ready_seconds
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            if _accepts(port):
                return tunnel
            time.sleep(0.1)
        last = tunnel.error_text()
        tunnel.close()
        clash = "address already in use" in last.lower() or "cannot listen" in last.lower()
        if not clash or local_port is not None:
            if process.poll() is None or not last:
                raise PlatformError(f"the SSH tunnel to {settings.label} did not open within {ready_seconds:.0f} "
                                    "seconds" + (f": {_explain(settings, last)}" if last else ""))
            raise PlatformError(_explain(settings, last))
    raise PlatformError(_explain(settings, last))


_OPEN: dict[SshSettings, Tunnel] = {}
_LOCK = threading.Lock()


def shared_tunnel(settings: SshSettings, **kwargs: Any) -> Tunnel:
    """One tunnel per server for this program (opened on first use, closed when it exits)."""
    with _LOCK:
        tunnel = _OPEN.get(settings)
        if tunnel is not None and tunnel.alive():
            return tunnel
        tunnel = open_tunnel(settings, **kwargs)
        _OPEN[settings] = tunnel
        return tunnel


def close_all() -> None:
    with _LOCK:
        for tunnel in list(_OPEN.values()):
            tunnel.close()
        _OPEN.clear()


atexit.register(close_all)
