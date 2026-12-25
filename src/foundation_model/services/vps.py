"""``asble vps audit``: a read-only look at the server this runs on.

It reads ``/proc`` for listening sockets, memory and load, and asks ``ufw``, ``systemctl``,
``docker`` and ``apt-config`` for their status when they are installed (fixed commands, no shell,
short timeouts).  It changes nothing: no firewall rule, no service, no container, no package.  Run
it on the VPS itself.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import socket
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from foundation_model.services.monitor import snapshot, storage_report
from foundation_model.services.paths import Home

__all__ = ["audit_vps", "listening_sockets", "security_updates"]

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
    if os.geteuid() != 0 if hasattr(os, "geteuid") else False:
        report["note"] += " Run as root to see which process owns each port."
    return report
