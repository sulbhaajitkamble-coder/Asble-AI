"""``asble vps audit``: a read-only look at the server this runs on.

It reads ``/proc`` for listening sockets, memory and load, and asks ``ufw``, ``systemctl`` and
``docker`` for their status when they are installed (fixed commands, no shell, short timeouts).  It
changes nothing: no firewall rule, no service, no container.  Run it on the VPS itself.
"""

from __future__ import annotations

import ipaddress
import os
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any

from foundation_model.services.monitor import snapshot, storage_report
from foundation_model.services.paths import Home

__all__ = ["audit_vps", "listening_sockets"]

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
              "findings": findings,
              "note": "read-only: nothing was changed. A provider-level firewall (outside this machine) is not "
                      "visible from here."}
    firewall = report["firewall"]
    if firewall.get("available") and "inactive" in str(firewall.get("output", "")):
        findings.append("ufw is installed but inactive: only a provider firewall (if any) filters traffic")
    if os.geteuid() != 0 if hasattr(os, "geteuid") else False:
        report["note"] += " Run as root to see which process owns each port."
    return report
