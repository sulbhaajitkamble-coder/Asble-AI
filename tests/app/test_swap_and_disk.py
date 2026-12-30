"""Swap and free disk space (backlog 48 and 50): read from the system, and the warnings they give."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from foundation_model.app import system
from foundation_model.app.cli import main
from foundation_model.app.system import Machine, low_disk, needs_swap
from foundation_model.services.manager import LOAD_LIMIT, model_memory_needed

GIB = 1024**3


def test_linux_swap_reads_meminfo_and_the_cgroup_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system, "_meminfo", lambda: {"MemTotal": 8 * GIB, "SwapTotal": 4 * GIB, "SwapFree": 3 * GIB})
    files: dict[str, str] = {}
    original = Path.read_text

    def read(self: Path, *args: Any, **kwargs: Any) -> str:
        if str(self).startswith("/sys/fs/cgroup/"):
            if str(self) not in files:
                raise FileNotFoundError(self)
            return files[str(self)]
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    assert system._linux_swap() == (4 * GIB, 3 * GIB)  # no cgroup file: the machine's swap
    files["/sys/fs/cgroup/memory.swap.max"] = "max\n"
    assert system._linux_swap() == (4 * GIB, 3 * GIB)  # no limit
    files["/sys/fs/cgroup/memory.swap.max"] = f"{GIB}\n"
    files["/sys/fs/cgroup/memory.swap.current"] = f"{GIB // 4}\n"
    assert system._linux_swap() == (GIB, GIB * 3 // 4)  # the container may use 1 GiB, a quarter of it used
    files["/sys/fs/cgroup/memory.swap.max"] = "0\n"
    assert system._linux_swap() == (0, 0)  # no swap allowed in this container


def test_macos_and_windows_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system, "_sysctl", lambda name: "total = 2048.00M  used = 1015.25M  free = 1032.75M  (encrypted)"
                        if name == "vm.swapusage" else "")
    assert system._darwin_swap() == (2 * GIB, int(1032.75 * 1024**2))
    monkeypatch.setattr(system, "_sysctl", lambda name: "")
    assert system._darwin_swap() == (0, 0)
    status = SimpleNamespace(ullTotalPhys=8 * GIB, ullAvailPhys=3 * GIB, ullTotalPageFile=10 * GIB,
                             ullAvailPageFile=4 * GIB)
    monkeypatch.setattr(system, "_windows_status", lambda: status)
    assert system._windows_swap() == (2 * GIB, GIB) and system._windows_memory() == (8 * GIB, 3 * GIB)


def test_unreadable_swap_counts_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system.platform, "system", lambda: "Linux")

    def broken() -> tuple[int, int]:
        raise OSError("no /proc here")

    monkeypatch.setattr(system, "_linux_swap", broken)
    assert system._swap() == (0, 0)
    monkeypatch.setattr(system.platform, "system", lambda: "Plan 9")
    assert system._swap() == (0, 0)


def test_needs_swap_and_low_disk() -> None:
    host = Machine("Linux", "test CPU", 4, 8 * GIB, 4 * GIB, swap_total=4 * GIB, swap_free=2 * GIB)
    assert not needs_swap(3 * GIB, host, 0.9)  # fits in memory
    assert needs_swap(5 * GIB, host, 0.9) and needs_swap(6 * GIB, host, 0.9)  # only with swap
    assert not needs_swap(6 * GIB + 1, host, 0.9)  # not even with swap
    assert not needs_swap(5 * GIB, Machine("Linux", "test CPU", 4, 8 * GIB, 4 * GIB), 0.9)  # no swap at all
    assert not needs_swap(5 * GIB, Machine("Linux", "test CPU", 4, 0, 0, swap_free=GIB), 0.9)  # memory unknown
    assert low_disk(100, 9) and not low_disk(100, 10) and not low_disk(None, 0) and not low_disk(100, None)


def _needs(tiny_store: Any) -> dict[str, int]:
    return {m.name: model_memory_needed(m, system.DEFAULT_CONTEXT) for m in tiny_store.installed()}


def test_doctor_names_models_that_fit_only_with_swap(tiny_store: Any, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    needs = _needs(tiny_store)
    assert len(needs) >= 2
    small, large = min(needs, key=needs.__getitem__), max(needs, key=needs.__getitem__)
    assert needs[large] > needs[small] / LOAD_LIMIT  # memory where the small one is tight and the large one is not
    free = int(needs[small] / 0.75)  # the small model takes 75% of it: tight, under the 90% load limit
    host = Machine("Linux", "test CPU", 4, 4 * free, free, swap_total=8 * needs[large], swap_free=4 * needs[large])
    monkeypatch.setattr("foundation_model.app.commands.machine", lambda: host)
    home = str(tiny_store.home)
    assert main(["--home", home, "doctor", "--plain"]) == 0
    out = capsys.readouterr().out
    assert f"{small}:" in out and "tight" in out and "only with swap" in out
    assert f"{large} (" in out and "it would run only by using swap" in out and "The server does not load it" in out
    assert "There is no swap" not in out and "swap " in out
    host = Machine("Linux", "test CPU", 4, 4 * free, free)  # the same memory without swap
    monkeypatch.setattr("foundation_model.app.commands.machine", lambda: host)
    assert main(["--home", home, "doctor", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "only with swap" not in out and "too big now" in out and "close other programs" in out
    assert "There is no swap here" in out and "out-of-memory killer" in out
    roomy = Machine("Linux", "test CPU", 4, 64 * needs[large], 32 * needs[large])
    monkeypatch.setattr("foundation_model.app.commands.machine", lambda: roomy)
    assert main(["--home", home, "doctor", "--plain"]) == 0
    out = capsys.readouterr().out
    assert out.count(": fits") == len(needs) and "There is no swap" not in out and "swap " in out


def test_doctor_and_storage_warn_when_the_disk_is_nearly_full(tiny_store: Any, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    home = str(tiny_store.home)
    monkeypatch.setattr("foundation_model.app.commands.disk_space", lambda path: (500 * 10**9, 40 * 10**9))
    assert main(["--home", home, "doctor", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "40.0 GB free of 500.0 GB on its disk (low)" in out and "Only 8% of the disk" in out
    monkeypatch.setattr("foundation_model.app.commands.disk_space", lambda path: (500 * 10**9, 60 * 10**9))
    assert main(["--home", home, "doctor", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "(low)" not in out and "of the disk with the models folder is free" not in out

    from collections import namedtuple

    from foundation_model.app.groups import dispatch

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr("foundation_model.services.monitor.shutil.disk_usage", lambda path: usage(1000, 950, 50))
    assert dispatch(["storage", "status", "--home", home]) == 0
    assert "Warning: less than 10% of this disk is free" in capsys.readouterr().out
    assert dispatch(["storage", "status", "--json", "--home", home]) == 0
    assert json.loads(capsys.readouterr().out)["disk"]["low_space"] is True
    monkeypatch.setattr("foundation_model.services.monitor.shutil.disk_usage", lambda path: usage(1000, 800, 200))
    assert dispatch(["storage", "status", "--home", home]) == 0
    assert "Warning" not in capsys.readouterr().out


def test_the_monitor_shows_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app.groups import _monitor_text
    from foundation_model.services import monitor

    monkeypatch.setattr(monitor, "machine", lambda: Machine("Linux", "test CPU", 4, 8 * GIB, 4 * GIB,
                                                            swap_total=2 * GIB, swap_free=GIB))
    data = monitor.snapshot()
    assert data["swap"] == {"total_bytes": 2 * GIB, "free_bytes": GIB}
    assert "swap 1.1 GB free of 2.1 GB" in _monitor_text({**data, "source": "this computer"})
    assert "swap none" in _monitor_text({**data, "swap": {"total_bytes": 0, "free_bytes": 0}})
    assert "swap" not in _monitor_text({k: v for k, v in data.items() if k != "swap"})  # an older server
