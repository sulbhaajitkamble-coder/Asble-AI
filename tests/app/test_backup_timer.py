"""Nightly backups: the systemd timer and service, and keeping only the newest backups."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.serverctl import backup_timer_units
from foundation_model.services.storage import backup_prune


def _backup(folder: Path, stamp: str) -> Path:
    path = folder / f"asble-state-{stamp}.tar.gz"
    path.write_bytes(b"backup")
    (folder / (path.name + ".sha256")).write_text("x  " + path.name + "\n", encoding="utf-8")
    return path


def test_pruning_keeps_the_newest_and_touches_nothing_else(tmp_path: Path) -> None:
    for stamp in ("20261201-033000", "20261202-033000", "20261203-033000"):
        _backup(tmp_path, stamp)
    others = [tmp_path / "notes.txt", tmp_path / "asble-state-old.tar.gz", tmp_path / "asble-state-20261130-033000.tar"]
    for path in others:
        path.write_text("keep me", encoding="utf-8")
    (tmp_path / "asble-state-20261129-033000.tar.gz").mkdir()  # a folder with a backup's name
    (tmp_path / "asble-state-20261128-033000.tar.gz").symlink_to(tmp_path / "notes.txt")
    removed = backup_prune(tmp_path, 2)
    assert sorted(Path(p).name for p in removed) == ["asble-state-20261201-033000.tar.gz",
                                                     "asble-state-20261201-033000.tar.gz.sha256"]
    assert all(path.exists() for path in others) and (tmp_path / "notes.txt").read_text(encoding="utf-8") == "keep me"
    assert (tmp_path / "asble-state-20261203-033000.tar.gz.sha256").exists()
    with pytest.raises(PlatformError, match="at least 1"):
        backup_prune(tmp_path, 0)
    assert backup_prune(tmp_path / "missing", 3) == []


def test_create_keep_leaves_the_newest_backups(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    folder = home.backups_dir
    folder.mkdir(parents=True)
    for stamp in ("20200101-000000", "20200102-000000", "20200103-000000"):
        _backup(folder, stamp)
    assert dispatch(["backup", "create", "--keep", "2", "--home", str(home.root)]) == 0
    assert "removed 4 older file(s), keeping the newest 2 backups" in capsys.readouterr().out
    names = sorted(p.name for p in folder.iterdir())
    assert names[:2] == ["asble-state-20200103-000000.tar.gz", "asble-state-20200103-000000.tar.gz.sha256"]
    assert len(names) == 4 and dispatch(["backup", "verify", str(folder / names[2]), "--home", str(home.root)]) == 0
    capsys.readouterr()
    assert dispatch(["backup", "create", "--keep", "0", "--home", str(home.root)]) != 0
    assert "at least 1" in capsys.readouterr().err and len(list(folder.iterdir())) == 4  # nothing made or removed


def test_the_units_back_up_each_night_without_network() -> None:
    units = backup_timer_units(launcher="/usr/local/bin/asble", home=Path("/opt/asble"), at="04:15", keep=7)
    service, timer = units["asble-backup.service"], units["asble-backup.timer"]
    assert "ExecStart=/usr/local/bin/asble backup create --keep 7\n" in service
    assert "User=asble\n" in service and "ReadWritePaths=/opt/asble\n" in service and "PrivateNetwork=yes\n" in service
    assert "Environment=ASBLE_HOME=/opt/asble\n" in service and "Type=oneshot\n" in service
    assert "OnCalendar=*-*-* 04:15:00\n" in timer and "Persistent=true\n" in timer
    assert "Unit=asble-backup.service\n" in timer and "WantedBy=timers.target\n" in timer


@pytest.mark.parametrize(("option", "value", "message"), [
    ("at", "25:00", "24-hour"), ("at", "3:30", "24-hour"), ("at", "03:30\nExecStartPre=/bin/sh", "24-hour"),
    ("keep", 0, "between 1 and 365"), ("keep", 400, "between 1 and 365"),
    ("user", "root user", "system user"), ("launcher", "asble", "absolute path"),
    ("launcher", "/usr/bin/asble --x", "absolute path"), ("home", Path("/opt/my asble"), "absolute path"),
])
def test_unit_values_are_checked(option: str, value: object, message: str) -> None:
    options: dict[str, object] = {"launcher": "/usr/local/bin/asble", "home": Path("/opt/asble")}
    options[option] = value
    with pytest.raises(PlatformError, match=message):
        backup_timer_units(**options)  # type: ignore[arg-type]


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze is not installed")
def test_systemd_accepts_the_units(tmp_path: Path) -> None:
    for name, text in backup_timer_units(launcher="/bin/true", home=tmp_path).items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    checked = subprocess.run(["systemd-analyze", "verify", str(tmp_path / "asble-backup.service"),
                              str(tmp_path / "asble-backup.timer")], capture_output=True, text=True, timeout=60)
    assert checked.returncode == 0, checked.stderr


def test_the_timer_command_prints_or_writes_and_never_replaces_another_unit(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = ["--home", str(tmp_path / "home")]
    assert dispatch(["backup", "timer", "--at", "02:10", *home]) == 0
    printed = capsys.readouterr().out
    assert "# ---- asble-backup.service ----" in printed and "OnCalendar=*-*-* 02:10:00" in printed
    folder = tmp_path / "units"
    folder.mkdir()
    assert dispatch(["backup", "timer", "--write", str(folder), *home]) == 0
    assert "systemctl enable --now asble-backup.timer" in capsys.readouterr().out
    timer = folder / "asble-backup.timer"
    assert timer.stat().st_mode & 0o777 == 0o644 and "OnCalendar=*-*-* 03:30:00" in timer.read_text(encoding="utf-8")
    assert dispatch(["backup", "timer", "--write", str(folder), *home]) == 0
    assert capsys.readouterr().out.count(": unchanged") == 2
    timer.write_text("[Timer]\nOnCalendar=hourly\n", encoding="utf-8")  # someone else's unit
    assert dispatch(["backup", "timer", "--write", str(folder), *home]) != 0
    assert "exists with other contents; nothing was written" in capsys.readouterr().err
    assert timer.read_text(encoding="utf-8") == "[Timer]\nOnCalendar=hourly\n"
    assert dispatch(["backup", "timer", "--write", str(folder), "--force", *home]) == 0
    assert "OnCalendar=*-*-* 03:30:00" in timer.read_text(encoding="utf-8")
    capsys.readouterr()
    assert dispatch(["backup", "timer", "--write", str(tmp_path / "missing"), *home]) != 0
    assert "is not a folder" in capsys.readouterr().err
