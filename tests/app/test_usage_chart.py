"""asble server usage --days: tokens per UTC day for each key, the last N days (backlog: usage chart).
The ledger here holds fictional requests written straight to it; no server runs."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest

from foundation_model.app import groups
from foundation_model.app.groups import _sparkline, dispatch
from foundation_model.services.paths import Home
from foundation_model.services.usage import SECONDS_PER_DAY, UsageLedger, UsageRecord

NOW = time.mktime((2026, 12, 26, 12, 0, 0, 0, 0, 0)) - time.timezone  # 2026-12-26 12:00 UTC
DAY = SECONDS_PER_DAY


def _use(ledger: UsageLedger, key: str, days_ago: float, prompt: int, completion: int) -> None:
    ledger.record(UsageRecord(request_id=f"r{key}{days_ago}", key=key, model="qwen3-0.6b", location="vps", status=200,
                              prompt_tokens=prompt, completion_tokens=completion, ts=NOW - days_ago * DAY))


def test_tokens_per_day_and_key_across_two_months(tmp_path: Path) -> None:
    ledger = UsageLedger(tmp_path / "usage")
    _use(ledger, "laptop", 0, 100, 20)  # today
    _use(ledger, "laptop", 0.25, 30, 0)  # today too (06:00)
    _use(ledger, "phone", 2, 5, 5)
    _use(ledger, "laptop", 29, 1, 1)  # 2026-11-27: the first day of a 30-day window, in November's file
    _use(ledger, "laptop", 30, 999, 999)  # 2026-11-26: just outside it
    chart = ledger.daily(30, now=NOW)
    assert chart["days"][0] == "2026-11-27" and chart["days"][-1] == "2026-12-26" and len(chart["days"]) == 30
    assert chart["tokens_by_key"]["laptop"][-1] == 150 and chart["tokens_by_key"]["laptop"][0] == 2
    assert chart["tokens_by_key"]["phone"][-3] == 10 and sum(chart["tokens_by_key"]["phone"]) == 10
    assert chart["requests_by_key"] == {"laptop": 3, "phone": 1}  # the request outside the window is not counted
    assert chart["total_tokens"][-1] == 150 and sum(chart["total_tokens"]) == 162
    assert ledger.daily(1, now=NOW)["days"] == ["2026-12-26"]
    empty = UsageLedger(tmp_path / "none").daily(7, now=NOW)
    assert empty["tokens_by_key"] == {} and empty["total_tokens"] == [0] * 7
    with pytest.raises(ValueError):
        ledger.daily(0, now=NOW)


def test_marks_share_one_scale_and_fall_back_to_ascii(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _sparkline([0, 1, 50, 100], 100) == "·▁▄█"  # a little use still shows; none is a dot
    assert _sparkline([0, 0], 0) == "··"
    monkeypatch.setattr(groups.sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="ascii"))
    assert _sparkline([0, 1, 50, 100], 100) == "._=@"


def test_the_command_prints_the_chart_and_its_numbers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    ledger = UsageLedger(home.usage_dir)
    now = time.time()
    for key, days_ago, tokens in (("laptop", 0, 120), ("laptop", 3, 40), ("phone", 1, 10)):
        ledger.record(UsageRecord(request_id=f"r{key}{days_ago}", key=key, model="qwen3-0.6b", location="vps",
                                  status=200, prompt_tokens=tokens, ts=now - days_ago * DAY))
    assert dispatch(["server", "usage", "--days", "7", "--home", str(home.root)]) == 0
    out = capsys.readouterr().out
    assert "Tokens read and written per day," in out and "scaled to the busiest day (120 tokens on " in out
    lines = {line.split()[0]: line for line in out.splitlines() if line.split() and line.split()[0] in
             ("laptop", "phone", "all")}
    assert lines["laptop"].rstrip().endswith("█") and " 160 " in lines["laptop"]  # today is the busiest day
    assert " 10 " in lines["phone"] and " 170 " in lines["all"]
    assert dispatch(["server", "usage", "--days", "7", "--json", "--home", str(home.root)]) == 0
    chart = json.loads(capsys.readouterr().out)
    assert len(chart["days"]) == 7 and sum(chart["total_tokens"]) == 170 and chart["requests_by_key"]["laptop"] == 2
    assert dispatch(["server", "usage", "--days", "0", "--home", str(home.root)]) == 1
    assert "--days is 1 to 366" in capsys.readouterr().err
    assert dispatch(["server", "usage", "--days", "7", "--month", "2026-12", "--home", str(home.root)]) == 1
    assert "use one at a time" in capsys.readouterr().err
