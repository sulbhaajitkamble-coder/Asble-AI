"""``asble vps audit``: the security-updates and clock checks read settings and change nothing.

The commands it would run are answered by a fake here, as apt-config, systemctl and timedatectl
answer on Ubuntu; the files it looks for are made in a temporary root."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from foundation_model.services import vps
from foundation_model.services.paths import Home
from foundation_model.services.vps import SET_NTP, TURN_ON, clock_sync, kernel_clock, security_updates


def _runner(apt: str | None, timer: str = "enabled") -> Any:
    calls: list[list[str]] = []

    def run(command: list[str], timeout: float = 10.0) -> dict[str, Any]:
        calls.append(command)
        if command[0] == "apt-config":
            if apt is None:
                return {"command": " ".join(command), "available": False}
            return {"command": " ".join(command), "available": True, "exit": 0, "output": apt}
        if command[:2] == ["systemctl", "is-enabled"]:
            return {"command": " ".join(command), "available": True, "exit": 0, "output": timer}
        return {"command": " ".join(command), "available": False}

    run.calls = calls  # type: ignore[attr-defined]
    return run


def _root(tmp_path: Path, *, installed: bool = True, reboot: bool = False) -> Path:
    if installed:
        (tmp_path / "usr/bin").mkdir(parents=True)
        (tmp_path / "usr/bin/unattended-upgrade").write_text("#!/usr/bin/python3\n")
    if reboot:
        (tmp_path / "var/run").mkdir(parents=True)
        (tmp_path / "var/run/reboot-required").write_text("*** System restart required ***\n")
    return tmp_path


def test_a_stock_ubuntu_setup_installs_updates_by_itself(tmp_path: Path) -> None:
    run = _runner("LISTS='1'\nUPGRADE='1'\n")  # 20auto-upgrades; Enable unset means on
    report = security_updates(run=run, root=_root(tmp_path))
    assert report["status"] == "on" and report["reboot_required"] is False
    assert report["detail"] == "unattended-upgrades runs every 1 day(s)" and "turn_on" not in report
    assert report["settings"]["APT::Periodic::Enable"] == "1" and report["upgrade_timer"] == "enabled"
    assert run.calls[0] == ["apt-config", "shell", "ENABLE", "APT::Periodic::Enable", "LISTS",
                            "APT::Periodic::Update-Package-Lists", "UPGRADE", "APT::Periodic::Unattended-Upgrade"]


def test_each_reason_for_off_is_named_with_the_fix(tmp_path: Path) -> None:
    # As in a Docker image of Ubuntu: periodic jobs switched off, the package missing.
    report = security_updates(run=_runner("ENABLE='0'\n"), root=_root(tmp_path, installed=False))
    assert report["status"] == "off"
    for part in ("unattended-upgrades is not installed", "APT::Periodic::Enable is 0",
                 "Update-Package-Lists is 0", "Unattended-Upgrade is 0"):
        assert part in report["detail"]
    assert report["turn_on"].startswith(TURN_ON) and "grep -rn 'Periodic::Enable'" in report["turn_on"]
    masked = security_updates(run=_runner("LISTS='1'\nUPGRADE='1'\n", timer="masked"), root=_root(tmp_path / "b",
                                                                                                    reboot=True))
    assert masked["status"] == "off" and masked["detail"] == "the apt-daily-upgrade timer is masked"
    assert masked["turn_on"] == TURN_ON and masked["reboot_required"] is True


def test_other_systems_are_unknown_not_off(tmp_path: Path) -> None:
    report = security_updates(run=_runner(None), root=tmp_path)
    assert report["status"] == "unknown" and "dnf-automatic" in report["detail"]


def test_the_audit_reports_it_and_names_the_fix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    from foundation_model.app.groups import dispatch

    monkeypatch.setattr(vps, "_run", _runner("ENABLE='0'\n"))  # no real ufw, systemctl or docker calls
    report = vps.audit_vps(Home(tmp_path / "home"))
    assert report["security_updates"]["status"] == "off"
    assert any(f.startswith("automatic security updates are off") and TURN_ON in f for f in report["findings"])
    assert dispatch(["vps", "audit", "--home", str(tmp_path / "home")]) == 0
    assert "security updates: off (" in capsys.readouterr().out
    assert dispatch(["vps", "audit", "--json", "--home", str(tmp_path / "home")]) == 0
    assert json.loads(capsys.readouterr().out)["security_updates"]["status"] == "off"


SHOW = ("Timezone=Etc/UTC\nLocalRTC=no\nCanNTP={can}\nNTP={ntp}\nNTPSynchronized={synced}\n"
        "TimeUSec=Sat 2026-12-26 13:25:00 UTC\n")


def _timedatectl(output: str | None) -> Any:
    """timedatectl as it answers with systemd (``output``), or without it (None)."""

    def run(command: list[str], timeout: float = 10.0) -> dict[str, Any]:
        assert command == ["timedatectl", "show"]
        if output is None:
            return {"command": "timedatectl show", "available": True, "exit": 1,
                    "output": "System has not been booted with systemd as init system (PID 1). Can't operate."}
        return {"command": "timedatectl show", "available": True, "exit": 0, "output": output}

    return run


def _kernel(max_error_us: int) -> Any:
    return lambda: {"state": 5 if max_error_us >= 16_000_000 else 0, "max_error_us": max_error_us,
                    "estimated_error_us": max_error_us, "status_flags": 0x40 if max_error_us >= 16_000_000 else 0}


def _never() -> None:
    raise AssertionError("the kernel is asked only when timedatectl cannot answer")


def test_timedatectl_says_whether_the_clock_is_synchronised_and_what_to_do() -> None:
    ok = clock_sync(run=_timedatectl(SHOW.format(can="yes", ntp="yes", synced="yes")), kernel=_never)
    assert ok["status"] == "synchronised" and ok["source"] == "timedatectl" and ok["time_service"] == "on"
    assert ok["timezone"] == "Etc/UTC" and "turn_on" not in ok
    waiting = clock_sync(run=_timedatectl(SHOW.format(can="yes", ntp="yes", synced="no")), kernel=_never)
    assert waiting["status"] == "not synchronised" and "turn_on" not in waiting
    assert "has not synchronised the clock yet" in waiting["detail"]
    off = clock_sync(run=_timedatectl(SHOW.format(can="yes", ntp="no", synced="no")), kernel=_never)
    assert off["detail"] == "time synchronisation is switched off" and off["turn_on"] == SET_NTP
    missing = clock_sync(run=_timedatectl(SHOW.format(can="no", ntp="no", synced="no")), kernel=_never)
    assert missing["detail"] == "no time service is installed"
    assert "sudo apt install systemd-timesyncd" in missing["turn_on"] and missing["turn_on"].endswith(SET_NTP)


def test_without_systemd_the_kernel_is_asked(tmp_path: Path) -> None:
    kept = clock_sync(run=_timedatectl(None), kernel=_kernel(123_456), root=tmp_path)
    assert kept["status"] == "synchronised" and kept["source"] == "the kernel (adjtimex)"
    assert kept["max_error_seconds"] == 0.123 and "turn_on" not in kept
    unset = clock_sync(run=_timedatectl(None), kernel=_kernel(16_000_000), root=tmp_path)
    assert unset["status"] == "not synchronised" and unset["max_error_seconds"] == 16.0
    assert "no time service has set the clock" in unset["detail"] and "install chrony" in unset["turn_on"]
    (tmp_path / ".dockerenv").write_text("")
    inside = clock_sync(run=_timedatectl(None), kernel=_kernel(16_000_000), root=tmp_path)
    assert inside["turn_on"] == "this runs in a container, whose clock is the host's: synchronise the host machine"
    absent = clock_sync(run=lambda command, timeout=10.0: {"command": "timedatectl show", "available": False},
                        kernel=lambda: None)
    assert absent["status"] == "unknown" and absent["source"] is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="adjtimex is Linux's")
def test_the_kernel_reading_is_real_and_sets_nothing() -> None:
    first, second = kernel_clock(), kernel_clock()
    assert first is not None and second is not None
    assert 0 <= first["state"] <= 5 and 0 <= first["max_error_us"] <= 16_000_000
    assert second["status_flags"] == first["status_flags"]  # reading twice changed no flag


def test_the_audit_reports_an_unsynchronised_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    from foundation_model.app.groups import dispatch

    monkeypatch.setattr(vps, "_run", _runner("LISTS='1'\nUPGRADE='1'\n"))  # timedatectl is "not installed"
    monkeypatch.setattr(vps, "kernel_clock", _kernel(16_000_000))
    report = vps.audit_vps(Home(tmp_path / "home"))
    assert report["clock"]["status"] == "not synchronised"
    assert any(f.startswith("the clock is not synchronised (no time service has set the clock") and
               "HTTPS certificates are checked by it. To fix: " in f for f in report["findings"])
    assert dispatch(["vps", "audit", "--home", str(tmp_path / "home")]) == 0
    assert "clock: not synchronised (no time service has set the clock" in capsys.readouterr().out
    monkeypatch.setattr(vps, "kernel_clock", _kernel(2_000))
    assert not any("clock" in f for f in vps.audit_vps(Home(tmp_path / "home"))["findings"])
