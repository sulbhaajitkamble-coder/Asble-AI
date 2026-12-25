"""``asble vps audit``: the security-updates check reads settings and changes nothing.

The commands it would run are answered by a fake here, as apt-config and systemctl answer on
Ubuntu; the files it looks for are made in a temporary root."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from foundation_model.services import vps
from foundation_model.services.paths import Home
from foundation_model.services.vps import TURN_ON, security_updates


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
