"""Starting the Asble server, checking it, and the systemd unit that keeps it running.

``asble server start`` runs the server in the foreground (systemd runs exactly that).  It binds to
127.0.0.1 unless the owner deliberately allows more, refuses to start without at least one API key
(so it is never reachable without one), and loads the selected profile's model in the background
so ``/health`` answers at once.  Nothing here edits a firewall, a reverse proxy or another service.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import socket
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from foundation_model.services.paths import Home, PlatformError

__all__ = ["BACKUP_CREDENTIAL", "BACKUP_UNIT", "SERVICE_NAME", "apply_retention", "asble_server", "backup_timer_units",
           "health", "port_free", "preload_selected", "ready", "run_server", "systemd_unit", "uvicorn_config"]

SERVICE_NAME = "asble-server"
BACKUP_UNIT = "asble-backup"


def port_free(host: str, port: int) -> bool:
    """True when nothing listens on ``host:port`` (checked by binding, then letting go)."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def health(url: str, *, timeout: float = 5.0) -> dict[str, Any]:
    """``GET url/health``; raises PlatformError with the reason when the server does not answer."""
    target = url.rstrip("/") + "/health"
    request = urllib.request.Request(target, headers={"user-agent": "asble/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read(65536).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise PlatformError(f"{target} answered HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        raise PlatformError(f"no answer from {target}: {reason}") from exc
    if not isinstance(data, dict) or data.get("service") != "asble-server":
        raise PlatformError(f"{target} answered, but it is not an Asble server")
    return data


def ready(url: str, *, timeout: float = 5.0) -> bool | None:
    """``GET url/ready``: True when a model is loaded, False when not yet, None when the server
    is older than ``/ready``; raises PlatformError when it does not answer."""
    target = url.rstrip("/") + "/ready"
    request = urllib.request.Request(target, headers={"user-agent": "asble/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read(4096).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            return False
        if exc.code == 404:
            return None
        raise PlatformError(f"{target} answered HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        raise PlatformError(f"no answer from {target}: {reason}") from exc
    if not isinstance(data, dict) or data.get("ready") is not True:
        raise PlatformError(f"{target} answered 200, but not as an Asble server does")
    return True


def preload_selected(ctx: Any) -> None:
    """Load the selected profile's model, so the first question does not wait for it."""
    try:
        decision = ctx.router.decide(None, [], max_tokens=1)
        if not decision.ok or decision.location != "server":
            ctx.audit.event("preload_skipped", reason=decision.error or "the selected profile has no model here")
            return
        context = ctx.router.profiles.get(decision.profile).context
        ctx.manager.preload(decision.installed, adapter=decision.adapter, context=context)
    except Exception as exc:  # noqa: BLE001 - the server keeps running; the first request reports the problem
        from foundation_model.services.manager import Stopping

        if not isinstance(exc, Stopping):  # stopping before the model was loaded is no failure
            ctx.audit.event("preload_failed", error=str(exc)[:300])


def uvicorn_config(app: Any, host: str, port: int, *, log_level: str = "warning") -> Any:
    """How the server is run: no proxy headers trusted by uvicorn (the API decides, from its own
    settings), no ``Server`` banner, no access log (requests are counted in the usage ledger)."""
    import uvicorn

    return uvicorn.Config(app, host=host, port=port, log_level=log_level, proxy_headers=False, server_header=False,
                          date_header=True, access_log=False, timeout_keep_alive=10, timeout_graceful_shutdown=30)


def asble_server(config: Any, on_stop: Callable[[], None]) -> Any:
    """A uvicorn server that tells the app as soon as it is asked to stop (SIGTERM from systemd, or
    Ctrl-C), before uvicorn's own graceful shutdown starts waiting for open connections: answers
    being written then end at once with a ``server_stopping`` error event (``on_stop``), instead of
    running until uvicorn's timeout cuts the connection."""
    import uvicorn

    class _AsbleServer(uvicorn.Server):  # type: ignore[misc]
        def handle_exit(self, sig: int, frame: Any) -> None:
            on_stop()
            super().handle_exit(sig, frame)

    return _AsbleServer(config)


RETENTION_EVERY_SECONDS = 6 * 3600


def apply_retention(ctx: Any) -> dict[str, Any]:
    """Delete the usage months and audit events older than the server's ``usage_retention_months``
    and ``audit_retention_days`` (both 0, keep everything, by default), and record in the audit log
    what went (``retention_applied``, counts and month names only)."""
    settings = ctx.settings
    months = ctx.usage.prune(settings.usage_retention_months)
    audit = ctx.audit.prune(settings.audit_retention_days)
    result = {"usage_months_removed": months, "audit_files_removed": audit["files"],
              "audit_events_removed": audit["events"]}
    if months or audit["files"] or audit["events"]:
        ctx.audit.event("retention_applied", **result)
    return result


def watch_retention(ctx: Any, stop: threading.Event, every: float = RETENTION_EVERY_SECONDS) -> None:
    """Apply the retention settings every ``every`` seconds until ``stop`` is set."""
    while not stop.wait(every):
        try:
            apply_retention(ctx)
        except (OSError, PlatformError) as exc:  # a full or read-only disk must not stop the server
            print(f"asble-server: retention not applied: {exc}", file=sys.stderr, flush=True)


def run_server(home: Home, *, overrides: dict[str, Any] | None = None, log_level: str = "warning") -> int:
    """Run the server until it is stopped.  Returns the process exit status.

    On SIGTERM, answers being written end with a ``server_stopping`` error event, requests waiting
    for the model are refused (503), uvicorn finishes the open connections (within 30 s, below the
    unit's ``TimeoutStopSec`` of 40 s), and the process exits with status 0 after writing
    ``server_stopped`` to the audit log."""
    from foundation_model.services.api import ServerContext, create_server_app, load_settings

    settings = load_settings(home, **(overrides or {}))
    ctx = ServerContext(home, settings)
    if not ctx.keys.active():
        raise PlatformError("no API key exists yet, so nobody could use the server: create one first with\n"
                            "  asble server keys create NAME --scope admin")
    if not port_free(settings.host, settings.port):
        raise PlatformError(f"{settings.host}:{settings.port} is already in use; stop what uses it or choose "
                            "another port (asble server config --set port=8010)")
    app = create_server_app(ctx)
    ctx.audit.event("server_started", host=settings.host, port=settings.port, pid=os.getpid())
    if settings.preload:
        threading.Thread(target=preload_selected, args=(ctx,), name="asble-preload", daemon=True).start()
    stop_watchers = threading.Event()
    if settings.idle_unload_minutes > 0:
        threading.Thread(target=ctx.manager.watch_idle, args=(stop_watchers,), name="asble-idle-unload",
                         daemon=True).start()
    if settings.usage_retention_months > 0 or settings.audit_retention_days > 0:
        try:
            apply_retention(ctx)
        except (OSError, PlatformError) as exc:
            print(f"asble-server: retention not applied: {exc}", file=sys.stderr, flush=True)
        threading.Thread(target=watch_retention, args=(ctx, stop_watchers), name="asble-retention",
                         daemon=True).start()
    print(f"Asble server on http://{settings.host}:{settings.port} (API keys required; /health is open)",
          file=sys.stderr, flush=True)
    server = asble_server(uvicorn_config(app, settings.host, settings.port, log_level=log_level), ctx.begin_shutdown)

    def stop_requested(_sig: int, _frame: Any) -> None:
        ctx.begin_shutdown()
        server.should_exit = True

    # uvicorn sends SIGTERM to the handler it found once its graceful shutdown is over; left at the
    # default, that would end the process before the lines below record the stop and free the model.
    previous: Any = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGTERM, stop_requested)
    try:
        server.run()
    finally:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)
        stop_watchers.set()
        ctx.audit.event("server_stopped", pid=os.getpid())
        with contextlib.suppress(Exception):  # an answer that ignored the stop must not hold the exit
            ctx.manager.unload(timeout=5)
    return 0


def _check_unit_values(user: str, paths: list[tuple[str, str]]) -> None:
    if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", user):
        raise PlatformError(f"{user!r} is not a system user name")
    for label, path in paths:
        if not path.startswith("/") or not re.fullmatch(r"[A-Za-z0-9._/+-]+", path):
            raise PlatformError(f"{label} {path!r} must be an absolute path without spaces or special characters")


BACKUP_CREDENTIAL = "backup-passphrase"


def backup_timer_units(*, launcher: str, home: Path, user: str = "asble", at: str = "03:30",
                       keep: int = 14, passphrase_file: str | None = None) -> dict[str, str]:
    """``asble-backup.service`` and ``asble-backup.timer``: a state backup each night at ``at`` (the
    machine's local time, up to 15 minutes later), keeping the newest ``keep``.  A run missed while
    the machine was off happens when it starts again.  The backup has no network and writes only
    inside ``home``.  Values are checked as for the server's unit.

    With ``passphrase_file`` each backup is encrypted.  systemd reads that file (it can stay readable
    by root only) and hands it to the service as a credential, which the service user can read only
    while the backup runs."""
    if not re.fullmatch(r"([01][0-9]|2[0-3]):[0-5][0-9]", at):
        raise PlatformError(f"time {at!r}: use 24-hour HH:MM, such as 03:30")
    if not 1 <= keep <= 365:
        raise PlatformError("--keep must be between 1 and 365")
    _check_unit_values(user, [("launcher", launcher), ("home", str(home)),
                              *([("passphrase file", passphrase_file)] if passphrase_file is not None else [])])
    create = f"{launcher} backup create --keep {keep}"
    credential = ""
    if passphrase_file is not None:
        create += f" --encrypt --passphrase-credential {BACKUP_CREDENTIAL}"
        credential = f"LoadCredential={BACKUP_CREDENTIAL}:{passphrase_file}\n"
    service = f"""[Unit]
Description=Asble AI state backup (settings, key hashes, usage, memory; not model weights)
Documentation=https://github.com/sulbhaajitkamble-coder/Asble-AI/blob/main/docs/BACKUPS.md

[Service]
Type=oneshot
User={user}
Group={user}
Environment=ASBLE_HOME={home}
Environment=ASBLE_SHARED_HOME={home}
Environment=PYTHONUNBUFFERED=1
{credential}ExecStart={create}
Nice=10
IOSchedulingClass=idle
TimeoutStartSec=30min
NoNewPrivileges=yes
ProtectSystem=strict
ReadWritePaths={home}
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
PrivateNetwork=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
RestrictSUIDSGID=yes
RestrictRealtime=yes
RestrictNamespaces=yes
LockPersonality=yes
RestrictAddressFamilies=AF_UNIX
CapabilityBoundingSet=
AmbientCapabilities=
SystemCallArchitectures=native
UMask=0077
"""
    timer = f"""[Unit]
Description=Asble AI state backup each night
Documentation=https://github.com/sulbhaajitkamble-coder/Asble-AI/blob/main/docs/BACKUPS.md

[Timer]
OnCalendar=*-*-* {at}:00
RandomizedDelaySec=15min
Persistent=true
Unit={BACKUP_UNIT}.service

[Install]
WantedBy=timers.target
"""
    return {f"{BACKUP_UNIT}.service": service, f"{BACKUP_UNIT}.timer": timer}


def systemd_unit(*, launcher: str, home: Path, user: str = "asble", memory_max: str = "6G",
                 read_write: list[str] | None = None) -> str:
    """The unit file text.  ``memory_max`` caps the server so the rest of the machine keeps working.

    Every value is checked before it goes into the file: a stray space or line break would let a
    value add settings of its own to the unit."""
    if not re.fullmatch(r"[1-9][0-9]*[KMGT]?|[1-9][0-9]?%", memory_max):
        raise PlatformError(f"memory limit {memory_max!r}: use a size such as 6G or 5500M, or a percentage such as 75%")
    _check_unit_values(user, [("launcher", launcher), ("home", str(home)),
                              *(("writable path", p) for p in read_write or [])])
    writable = " ".join(sorted({str(home), *(read_write or [])}))
    return f"""[Unit]
Description=Asble AI server (OpenAI-compatible API on 127.0.0.1)
Documentation=https://github.com/sulbhaajitkamble-coder/Asble-AI/blob/main/docs/VPS_DEPLOYMENT.md
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User={user}
Group={user}
Environment=ASBLE_HOME={home}
Environment=ASBLE_SHARED_HOME={home}
Environment=PYTHONUNBUFFERED=1
ExecStart={launcher} server start
Restart=always
RestartSec=5
TimeoutStopSec=40
# Resource limits: the model server must never starve the rest of this machine.
MemoryMax={memory_max}
MemorySwapMax=0
OOMScoreAdjust=500
Nice=5
CPUWeight=80
TasksMax=256
LimitNOFILE=4096
# Hardening: the server reads its models and writes only its own state.
NoNewPrivileges=yes
ProtectSystem=strict
ReadWritePaths={writable}
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
RestrictSUIDSGID=yes
RestrictRealtime=yes
RestrictNamespaces=yes
LockPersonality=yes
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
CapabilityBoundingSet=
AmbientCapabilities=
SystemCallArchitectures=native
UMask=0077

[Install]
WantedBy=multi-user.target
"""
