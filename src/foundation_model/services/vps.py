"""``asble vps audit``: a read-only look at the server this runs on.

It reads ``/proc`` for listening sockets, memory and load, and asks ``ufw``, ``systemctl``,
``docker``, ``apt-config`` and ``timedatectl`` for their status when they are installed (fixed
commands, no shell, short timeouts).  It changes nothing: no firewall rule, no service, no
container, no package, no clock setting.  Run it on the VPS itself.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import ipaddress
import os
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from foundation_model.services.monitor import snapshot, storage_report
from foundation_model.services.paths import Home

__all__ = ["audit_vps", "clock_sync", "kernel_clock", "listening_sockets", "security_updates"]

_STATES = {"0A": "listen"}


def _decode(address: str, ipv6: bool) -> tuple[str, int]:
    host_hex, port_hex = address.split(":")
    port = int(port_hex, 16)
    raw = bytes.fromhex(host_hex)
    if ipv6:
        words = [raw[i:i + 4][::-1] for i in range(0, 16, 4)]
        host = str(ipaddress.IPv6Address(b"".join(words)))
    else:
        host = socket.inet_ntoa(raw[::-1])
    return host, port


def _owners() -> dict[str, str]:
    """socket inode -> process name, for the processes this user may look at."""
    owners: dict[str, str] = {}
    for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not pid.isdigit():
            continue
        try:
            name = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
            for fd in os.listdir(f"/proc/{pid}/fd"):
                target = os.readlink(f"/proc/{pid}/fd/{fd}")
                if target.startswith("socket:["):
                    owners[target[8:-1]] = f"{name} (pid {pid})"
        except OSError:
            continue
    return owners


def listening_sockets() -> list[dict[str, Any]]:
    """TCP sockets in LISTEN state and bound UDP sockets, from ``/proc/net``."""
    owners = _owners()
    rows: list[dict[str, Any]] = []
    for proto, name in (("tcp", "tcp"), ("tcp6", "tcp"), ("udp", "udp"), ("udp6", "udp")):
        path = Path("/proc/net") / proto
        try:
            lines = path.read_text(encoding="ascii").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 10:
                continue
            state = fields[3]
            if name == "tcp" and state != "0A":
                continue
            host, port = _decode(fields[1], proto.endswith("6"))
            if name == "udp" and port == 0:
                continue
            try:
                public = not ipaddress.ip_address(host).is_loopback
            except ValueError:
                public = True
            rows.append({"protocol": name, "address": host, "port": port, "reachable_from": "the network" if public
                         else "this machine only", "process": owners.get(fields[9], "unknown (run as root to see)")})
    unique = {(r["protocol"], r["address"], r["port"]): r for r in rows}
    return sorted(unique.values(), key=lambda r: (r["port"], r["protocol"], r["address"]))


def _run(command: list[str], timeout: float = 10.0) -> dict[str, Any]:
    if shutil.which(command[0]) is None:
        return {"command": " ".join(command), "available": False}
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": " ".join(command), "available": True, "error": str(exc)}
    output = (done.stdout or done.stderr).strip()
    return {"command": " ".join(command), "available": True, "exit": done.returncode, "output": output[:4000]}


# APT's periodic jobs (apt.systemd.daily): Enable is the master switch (default on); the other two
# are the days between runs (default 0, never).
_PERIODIC = {"ENABLE": "APT::Periodic::Enable", "LISTS": "APT::Periodic::Update-Package-Lists",
             "UPGRADE": "APT::Periodic::Unattended-Upgrade"}
_OFF = {"", "0", "false", "no", "off"}
TURN_ON = "sudo apt install unattended-upgrades && sudo dpkg-reconfigure -plow unattended-upgrades"


def security_updates(*, run: Callable[[list[str]], dict[str, Any]] | None = None,
                     root: Path = Path("/")) -> dict[str, Any]:
    """Does this machine install security updates by itself?  ``status`` is on, off or unknown.

    Debian and Ubuntu only (unattended-upgrades and APT's periodic settings); elsewhere the status
    is unknown.  It reads settings and asks ``apt-config`` and ``systemctl``; it installs nothing."""
    run = run or _run
    reboot = any((root / name).exists() for name in ("var/run/reboot-required", "run/reboot-required"))
    shell = run(["apt-config", "shell", *[part for item in _PERIODIC.items() for part in item]])
    if not shell.get("available") or shell.get("exit") != 0:
        return {"status": "unknown", "reboot_required": reboot,
                "detail": "not a Debian or Ubuntu system (or apt-config failed): check the distribution's own "
                          "automatic updates, such as dnf-automatic on Fedora, RHEL or AlmaLinux"}
    values = dict(re.findall(r"^(\w+)='([^']*)'$", str(shell.get("output", "")), flags=re.M))
    settings = {key: values.get(name, "1" if name == "ENABLE" else "0") for name, key in _PERIODIC.items()}
    installed = any((root / path).exists() for path in ("usr/bin/unattended-upgrade", "usr/bin/unattended-upgrades"))
    timer = run(["systemctl", "is-enabled", "apt-daily-upgrade.timer"])
    timer_state = str(timer.get("output", "")).splitlines()[0].strip() if timer.get("available") and \
        timer.get("output") else None
    problems = []
    if not installed:
        problems.append("unattended-upgrades is not installed")
    if settings["APT::Periodic::Enable"].lower() in _OFF:
        problems.append("APT's periodic jobs are switched off (APT::Periodic::Enable is 0)")
    for key, what in (("APT::Periodic::Update-Package-Lists", "the package lists are never refreshed"),
                      ("APT::Periodic::Unattended-Upgrade", "updates are never installed by themselves")):
        if settings[key].lower() in _OFF:
            problems.append(f"{what} ({key} is {settings[key] or 'empty'})")
    if timer_state in ("disabled", "masked"):
        problems.append(f"the apt-daily-upgrade timer is {timer_state}")
    report: dict[str, Any] = {"status": "off" if problems else "on", "settings": settings,
                              "unattended_upgrades_installed": installed, "upgrade_timer": timer_state,
                              "reboot_required": reboot}
    report["detail"] = "; ".join(problems) if problems else (
        f"unattended-upgrades runs every {settings['APT::Periodic::Unattended-Upgrade']} day(s)"
        + ("" if timer_state == "enabled" else " (the timer's state could not be read)"))
    if problems:
        report["turn_on"] = TURN_ON + ("" if settings["APT::Periodic::Enable"].lower() not in _OFF else
                                       "; and remove the setting that switches the periodic jobs off "
                                       "(grep -rn 'Periodic::Enable' /etc/apt/apt.conf.d/)")
    return report


# The kernel keeps a bound on how wrong its clock may be (the maximum error).  A time service lowers
# it each time it sets the clock; without one it climbs to 16 seconds and stays there.  systemd's
# timedatectl calls the clock synchronised when the bound is below that ceiling, and so does this.
_MAX_ERROR_CEILING_US = 16_000_000
SET_NTP = "sudo timedatectl set-ntp true"


class _Timex(ctypes.Structure):
    """The first fields of the kernel's struct timex (sys/timex.h); the buffer passed is larger."""

    _fields_ = [("modes", ctypes.c_uint), ("offset", ctypes.c_long), ("freq", ctypes.c_long),
                ("maxerror", ctypes.c_long), ("esterror", ctypes.c_long), ("status", ctypes.c_int)]


def kernel_clock() -> dict[str, Any] | None:
    """The kernel's own view of its clock, read with adjtimex(2) and ``modes`` 0, which sets nothing
    and needs no privilege.  None where it cannot be read (not Linux, or the call failed)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        buffer = ctypes.create_string_buffer(512)  # struct timex is 208 bytes on x86-64; all zero: read only
        state = int(libc.adjtimex(buffer))
    except (OSError, AttributeError):
        return None
    if state < 0:
        return None
    fields = _Timex.from_buffer(buffer)
    return {"state": state, "max_error_us": int(fields.maxerror), "estimated_error_us": int(fields.esterror),
            "status_flags": int(fields.status)}


def clock_sync(*, run: Callable[[list[str]], dict[str, Any]] | None = None,
               kernel: Callable[[], dict[str, Any] | None] | None = None, root: Path = Path("/")) -> dict[str, Any]:
    """Does a time service keep this machine's clock right?  ``status`` is synchronised, not
    synchronised or unknown.  Server keys expire by it, audit entries and backups are timed by it and
    HTTPS certificates are checked against it.  It asks ``timedatectl`` where systemd runs, and
    otherwise reads the kernel's own state; it changes no setting."""
    run = run or _run
    shown = run(["timedatectl", "show"])
    if shown.get("available") and shown.get("exit") == 0:
        values = dict(line.split("=", 1) for line in str(shown.get("output", "")).splitlines() if "=" in line)
        synced = values.get("NTPSynchronized") == "yes"
        service = {"yes": "on", "no": "off"}.get(values.get("NTP", ""))
        report: dict[str, Any] = {"status": "synchronised" if synced else "not synchronised",
                                  "source": "timedatectl", "time_service": service,
                                  "timezone": values.get("Timezone") or None}
        if synced:
            report["detail"] = "a time service keeps the clock synchronised"
        elif service == "on":
            report["detail"] = ("the time service is on but has not synchronised the clock yet: see "
                                "timedatectl timesync-status (systemd-timesyncd) or chronyc tracking (chrony)")
        elif values.get("CanNTP") == "no":
            report["detail"] = "no time service is installed"
            report["turn_on"] = ("install one (on Debian or Ubuntu: sudo apt install systemd-timesyncd), then "
                                 + SET_NTP)
        else:
            report["detail"] = "time synchronisation is switched off"
            report["turn_on"] = SET_NTP
        return report
    state = (kernel or kernel_clock)()
    if state is None:
        return {"status": "unknown", "source": None, "time_service": None,
                "detail": "neither timedatectl nor the kernel's clock state could be read"}
    max_error = int(state["max_error_us"])
    synced = max_error < _MAX_ERROR_CEILING_US
    report = {"status": "synchronised" if synced else "not synchronised", "source": "the kernel (adjtimex)",
              "time_service": None, "max_error_seconds": round(max_error / 1e6, 3)}
    if synced:
        report["detail"] = f"the kernel's clock is within {max_error / 1e6:.3f} s, as a time service keeps it"
        return report
    report["detail"] = ("no time service has set the clock: the kernel's bound on its error is at the 16 s "
                        "it reaches without one")
    container = any((root / name).exists() for name in (".dockerenv", "run/.containerenv"))
    report["turn_on"] = ("this runs in a container, whose clock is the host's: synchronise the host machine"
                         if container else f"start a time service: {SET_NTP} where systemd runs, or install chrony")
    return report


def audit_vps(home: Home) -> dict[str, Any]:
    sockets = listening_sockets()
    findings = []
    for row in sockets:
        if row["port"] == 8000 and row["reachable_from"] == "the network":
            findings.append(f"port 8000 is reachable from the network ({row['process']}); the Asble server should "
                            "listen on 127.0.0.1 only")
    public = [r for r in sockets if r["reachable_from"] == "the network"]
    report: dict[str, Any] = {"machine": snapshot(), "storage": storage_report(home.root), "listening": sockets,
              "publicly_reachable_ports": sorted({f"{r['protocol']}/{r['port']}" for r in public}),
              "firewall": _run(["ufw", "status", "verbose"]),
              "asble_service": _run(["systemctl", "is-active", "asble-server"]),
              "docker": _run(["docker", "ps", "--format", "{{.Names}}\t{{.Image}}\t{{.Ports}}"]),
              "security_updates": security_updates(),
              "clock": clock_sync(),
              "findings": findings,
              "note": "read-only: nothing was changed. A provider-level firewall (outside this machine) is not "
                      "visible from here."}
    firewall = report["firewall"]
    if firewall.get("available") and "inactive" in str(firewall.get("output", "")):
        findings.append("ufw is installed but inactive: only a provider firewall (if any) filters traffic")
    updates = report["security_updates"]
    if updates["status"] == "off":
        findings.append(f"automatic security updates are off: {updates['detail']}. To turn them on: "
                        f"{updates['turn_on']}")
    if updates["reboot_required"]:
        findings.append("a reboot is pending to finish installing updates (/var/run/reboot-required)")
    clock = report["clock"]
    if clock["status"] == "not synchronised":
        findings.append(f"the clock is not synchronised ({clock['detail']}): server keys expire, audit entries "
                        "are timed and HTTPS certificates are checked by it"
                        + (f". To fix: {clock['turn_on']}" if clock.get("turn_on") else ""))
    if os.geteuid() != 0 if hasattr(os, "geteuid") else False:
        report["note"] += " Run as root to see which process owns each port."
    return report
