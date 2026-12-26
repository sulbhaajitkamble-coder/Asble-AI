"""The spending report (backlog: spending report): the month's requests, tokens and costs grouped by
provider (what a model on the server answered as "this server"), with the server's external budget for
the current month, in ``asble server usage`` and ``asble remote usage``."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.paths import Home
from foundation_model.services.remote import RemoteStore
from foundation_model.services.router import RouterStore
from foundation_model.services.usage import THIS_SERVER, UsageLedger, UsageRecord, month_of, provider_of


def _ledger(home: Home) -> UsageLedger:
    ledger = UsageLedger(home.usage_dir)
    ledger.record(UsageRecord(request_id="r1", key="laptop", model="qwen2.5-1.5b", location="vps", status=200,
                              prompt_tokens=10, completion_tokens=5))
    ledger.record(UsageRecord(request_id="r2", key="laptop", model="qwen3-4b", location="vps", status=200,
                              prompt_tokens=20, completion_tokens=7))
    ledger.record(UsageRecord(request_id="r3", key="phone", model="hf-x", location="external", status=200,
                              prompt_tokens=100, completion_tokens=50, cost_usd=0.002, provider="hf"))
    ledger.record(UsageRecord(request_id="r4", key="laptop", model="hf-x", location="external", status=200,
                              prompt_tokens=40, completion_tokens=10, cost_usd=0.0015, provider="hf"))
    ledger.record(UsageRecord(request_id="r5", key="laptop", model="big", location="external", status=502,
                              prompt_tokens=30, cost_usd=0.0005, provider="myendpoint"))
    return ledger


def _run(home: Home, capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = dispatch([*argv, "--home", str(home.root)])
    out, err = capsys.readouterr()
    return code, out, err


def test_costs_are_grouped_by_provider(tmp_path: Path) -> None:
    summary = _ledger(Home(tmp_path / "home")).summary()
    assert list(summary["by_provider"]) == ["hf", "myendpoint", THIS_SERVER]
    assert summary["by_provider"][THIS_SERVER] == {"requests": 2, "prompt_tokens": 30, "completion_tokens": 12,
                                                    "cost_usd": 0.0}
    assert summary["by_provider"]["hf"]["requests"] == 2
    assert summary["by_provider"]["hf"]["cost_usd"] == pytest.approx(0.0035)
    assert summary["by_provider"]["myendpoint"]["cost_usd"] == pytest.approx(0.0005)
    assert summary["cost_usd"] == pytest.approx(0.004) and summary["errors"] == 1
    assert _ledger(Home(tmp_path / "other")).summary(key="phone")["by_provider"] == {
        "hf": {"requests": 1, "prompt_tokens": 100, "completion_tokens": 50, "cost_usd": 0.002}}
    # an older record without a provider: what this server answered, or an unknown provider outside it
    assert provider_of({"location": "vps"}) == THIS_SERVER
    assert provider_of({"location": "external"}) == "?"


def test_server_usage_shows_providers_and_the_budget(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    _ledger(home)
    code, out, _ = _run(home, capsys, "server", "usage")
    assert code == 0
    assert "spent on external providers" in out and "$0.0040" in out
    assert "the server's external budget this month: none set ($0.0040 spent), so no request with a price" in out
    assert "estimated" not in out  # these records were made before estimates were recorded
    lines = out.splitlines()
    first = lines.index("by provider")
    rows = lines[first + 3:first + 6]  # after the title, the header and its rule
    assert [r.split()[0] for r in rows] == ["hf", "myendpoint", "this"]
    assert "$0.0035" in rows[0] and rows[2].split()[:3] == ["this", "server", "2"]
    assert lines.index("by model") > first  # the provider group comes first: it is the spending report

    RouterStore(home).update(monthly_budget_usd=5.0)
    code, out, _ = _run(home, capsys, "server", "usage")
    assert "the server's external budget this month: $0.0040 spent of $5.00, $4.9960 left" in out
    code, out, _ = _run(home, capsys, "server", "usage", "--json")
    data = json.loads(out)
    assert data["external_budget"] == {"monthly_budget_usd": 5.0, "spent_usd": 0.004}
    assert data["by_provider"]["hf"]["requests"] == 2

    # an earlier month is shown without this month's budget
    earlier = time.strftime("%Y-%m", time.gmtime(time.time() - 40 * 86400))
    assert earlier != month_of()
    code, out, _ = _run(home, capsys, "server", "usage", "--month", earlier, "--json")
    assert code == 0 and "external_budget" not in json.loads(out) and json.loads(out)["requests"] == 0


def test_an_unreadable_policy_still_shows_the_usage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    _ledger(home)
    home.router_path.parent.mkdir(parents=True, exist_ok=True)
    home.router_path.write_text(json.dumps({"monthly_budget": 5}), encoding="utf-8")  # a misspelt setting
    code, out, err = _run(home, capsys, "server", "usage")
    assert code == 0 and "by provider" in out and "budget" not in out
    assert "the spending policy could not be read, so the budget is not shown" in err


def test_remote_usage_prints_the_same_report(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    home = Home(tmp_path / "home")
    summary: dict[str, Any] = {**_ledger(Home(tmp_path / "server")).summary(key="laptop"),
                               "external_budget": {"monthly_budget_usd": 2.0, "spent_usd": 0.004}}
    summary.pop("by_key")  # as the server sends it for a key without the admin scope
    fake = SimpleNamespace(usage=lambda: summary)
    monkeypatch.setattr(RemoteStore, "client", lambda self, name=None, **kw: fake)
    code, out, _ = _run(home, capsys, "remote", "usage")
    assert code == 0 and "4 requests" in out and "$0.0020 spent on external providers" in out
    assert "the server's external budget this month: $0.0040 spent of $2.00, $1.9960 left" in out
    assert "by provider" in out and "by key" not in out
    code, out, _ = _run(home, capsys, "remote", "usage", "--json")
    assert json.loads(out) == summary


def test_the_report_shows_the_estimates_made_before_sending(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    ledger = _ledger(home)
    ledger.record(UsageRecord(request_id="r6", key="laptop", model="hf-x", location="external", status=200,
                              prompt_tokens=40, completion_tokens=10, cost_usd=0.0015, provider="hf",
                              estimated_cost_usd=0.0021))
    ledger.record(UsageRecord(request_id="r7", key="phone", model="big", location="external", status=200,
                              prompt_tokens=40, completion_tokens=10, cost_usd=0.0004, provider="myendpoint",
                              estimated_cost_usd=0.0009))
    raw = [json.loads(line) for line in next(home.usage_dir.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert [r.get("estimated_cost_usd") for r in raw] == [None, None, None, None, None, 0.0021, 0.0009]
    assert "estimated_cost_usd" not in raw[0]  # an answer of this server carries no estimate
    summary = ledger.summary()
    assert summary["estimated_requests"] == 2 and summary["estimated_cost_usd"] == pytest.approx(0.003)
    assert summary["by_provider"]["hf"]["estimated_cost_usd"] == pytest.approx(0.0021)
    assert "estimated_cost_usd" not in summary["by_provider"][THIS_SERVER]
    code, out, _ = _run(home, capsys, "server", "usage")
    assert code == 0 and "estimated before sending: $0.0030 for the 2 external requests that recorded an estimate" in out
    lines = out.splitlines()
    first = lines.index("by provider")
    assert lines[first + 1].split()[-1] == "estimated"
    rows = lines[first + 3:first + 6]
    assert rows[0].split()[-1] == "$0.0021" and rows[2].split()[-1] == "-"  # hf, then this server: none

