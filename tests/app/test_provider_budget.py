"""A provider can have its own monthly budget, inside the router's monthly budget: a request that would
take that provider past it goes to the profile's next candidate, or is refused, before anything is
sent, and so is a request sent again after a refusal.  The providers here are fake transports;
nothing leaves this machine."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from foundation_model.app.groups import dispatch
from foundation_model.services import api as api_module
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.providers import MAX_BUDGET_USD, ProviderConfig, ProviderStore
from foundation_model.services.router import Router, RouterStore
from foundation_model.services.usage import UsageLedger, UsageRecord

QUESTION = [{"role": "user", "content": "What should I plant?"}]
ANSWER = "Plant beans."


def _spend(ledger: UsageLedger, provider: str, dollars: float, request_id: str = "r1") -> None:
    ledger.record(UsageRecord(request_id=request_id, key="laptop", model="big-model", location="external",
                              status=200, cost_usd=dollars, provider=provider))


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    home = Home(tiny_store.home, store=tiny_store)
    profiles = ProfileStore(home)
    profiles.create("cloud", "qwen3-8b", external=["endpoint:office/big-model"])
    profiles.create("both", "qwen3-8b", external=["endpoint:office/big-model", "endpoint:backup/small-model"])
    profiles.create("unpriced", "qwen3-8b", external=["endpoint:lab/any-model"])
    providers = ProviderStore(home)
    for config in (ProviderConfig(name="office", base_url="https://llm.example.org/v1", price_in_per_mtok=1.0,
                                  price_out_per_mtok=2.0, monthly_budget_usd=0.5),
                   ProviderConfig(name="backup", base_url="https://backup.example.net/v1", price_in_per_mtok=1.0,
                                  price_out_per_mtok=2.0),
                   ProviderConfig(name="lab", base_url="https://lab.example.net/v1", monthly_budget_usd=1.0)):
        providers.save(config)
        providers.set_token(config.name, f"{config.name}-token")
    RouterStore(home).update(external_enabled=True, monthly_budget_usd=1.0, confirm_each_request=False)
    return home


# ------------------------------------------------------------------------------------------- the ledger
def test_the_ledger_adds_up_each_providers_spending(tmp_path: Any) -> None:
    ledger = UsageLedger(tmp_path / "usage")
    assert ledger.spent_by_provider("office") == 0.0
    _spend(ledger, "office", 0.25)  # counted although the month was read before it
    _spend(ledger, "office", 0.5, "r2")
    _spend(ledger, "backup", 0.125, "r3")
    ledger.record(UsageRecord(request_id="r4", key="laptop", model="qwen3-8b", location="vps", status=200))
    assert ledger.spent_by_provider("office") == 0.75 and ledger.spent_by_provider("backup") == 0.125
    assert UsageLedger(tmp_path / "usage").spent_by_provider("office") == 0.75  # read again from the file
    assert ledger.spent_usd() == 0.875


def test_a_budget_is_a_number_of_dollars(home: Home) -> None:
    providers = ProviderStore(home)
    for wrong in (-1.0, float("nan"), float("inf"), MAX_BUDGET_USD * 2, "lots"):
        with pytest.raises(PlatformError, match="a provider's monthly budget is from 0 to"):
            providers.save(ProviderConfig(name="office", base_url="https://llm.example.org/v1",
                                          monthly_budget_usd=wrong))  # type: ignore[arg-type]
    assert providers.get("office").monthly_budget_usd == 0.5  # unchanged by the refusals


# ------------------------------------------------------------------------------------------- the router
def test_a_provider_past_its_own_budget_is_passed_over(home: Home) -> None:
    spent = {"office": 0.0}
    router = Router(home, spent_by_provider=lambda name: spent.get(name, 0.0))
    first = router.decide("asble-cloud", QUESTION)
    assert first.ok and first.provider == "office"
    spent["office"] = 0.5
    refused = router.decide("asble-cloud", QUESTION)
    assert not refused.ok
    assert any(reason.startswith("external: provider office's own monthly budget would be exceeded (spent "
                                 "$0.5000 of $0.50; this request: about $") for reason in refused.reasons)
    other = router.decide("asble-both", QUESTION)
    assert other.ok and other.provider == "backup" and other.fallback  # a provider without its own budget
    assert router.may_send_again(first) is not None and "own monthly budget" in str(router.may_send_again(first))


def test_the_routers_budget_still_applies(home: Home) -> None:
    providers = ProviderStore(home)
    office = providers.get("office")
    office.monthly_budget_usd = 100.0
    providers.save(office)
    router = Router(home, spent_usd=lambda: 1.0, spent_by_provider=lambda name: 0.0)
    refused = router.decide("asble-cloud", QUESTION)
    assert not refused.ok and any("the monthly budget would be exceeded" in reason for reason in refused.reasons)


def test_a_provider_with_its_own_budget_needs_a_price(home: Home) -> None:
    RouterStore(home).update(allow_unknown_cost=True)  # unknown prices allowed in general ...
    refused = Router(home).decide("asble-unpriced", QUESTION)
    assert not refused.ok  # ... but not where a budget of its own must be checked
    assert any("provider lab has its own monthly budget ($1.00), but its price is not configured" in reason
               for reason in refused.reasons)


def test_a_budget_edited_by_hand_into_something_else_refuses(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    data = json.loads(home.providers_path.read_text(encoding="utf-8"))
    data["providers"]["office"]["monthly_budget_usd"] = "lots"
    home.providers_path.write_text(json.dumps(data), encoding="utf-8")
    refused = Router(home).decide("asble-cloud", QUESTION)
    assert not refused.ok and any("own monthly budget in its settings is not a number of dollars" in reason
                                  for reason in refused.reasons)
    assert dispatch(["providers", "list", "--home", str(home.root)]) == 0
    assert "$0.0000 of not a number" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------- the server
class Provider:
    def __init__(self) -> None:
        self.hosts: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.hosts.append(request.url.host)
        return httpx.Response(200, json={"model": "small-model", "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                                         "choices": [{"message": {"role": "assistant", "content": ANSWER},
                                                      "finish_reason": "stop"}]})


def test_the_server_keeps_to_each_providers_own_budget(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_module, "_pause", lambda seconds, *events: True)
    fake = Provider()
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False),
                        provider_transport=httpx.MockTransport(fake))
    token = KeyStore(home.keys_path).create("laptop", ["chat", "admin"])[1]
    client = TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")
    auth = {"authorization": f"Bearer {token}"}
    _spend(ctx.usage, "office", 0.5)
    body = {"model": "asble-cloud", "max_tokens": 16, "asble": {"allow_external": True}, "messages": QUESTION}
    refused = client.post("/v1/chat/completions", json=body, headers=auth)
    assert refused.status_code >= 400 and "own monthly budget would be exceeded" in refused.text
    assert fake.hosts == []  # nothing was sent
    answered = client.post("/v1/chat/completions", json={**body, "model": "asble-both"}, headers=auth)
    assert answered.status_code == 200, answered.text
    assert answered.json()["choices"][0]["message"]["content"] == ANSWER and fake.hosts == ["backup.example.net"]
    listed = client.get("/api/v1/server/providers", headers=auth).json()
    by_name = {entry["name"]: entry for entry in listed["providers"]}
    assert by_name["office"]["monthly_budget_usd"] == 0.5 and by_name["office"]["spent_usd_this_month"] == 0.5
    assert by_name["backup"]["monthly_budget_usd"] is None and by_name["backup"]["spent_usd_this_month"] > 0


# ------------------------------------------------------------------------------------------- the commands
def test_setting_and_removing_a_providers_budget(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    root = str(home.root)
    run = lambda *argv: dispatch(["providers", *argv, "--home", root])  # noqa: E731
    assert run("add", "backup", "--monthly-budget", "2") == 0
    capsys.readouterr()
    assert ProviderStore(home).get("backup").monthly_budget_usd == 2.0
    assert run("list", "--json") == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["backup"]["monthly_budget_usd"] == 2.0 and rows["backup"]["spent_usd_this_month"] == 0.0
    _spend(UsageLedger(home.usage_dir), "backup", 0.25)
    assert run("list") == 0
    assert "$0.2500 of $2.00" in capsys.readouterr().out
    assert dispatch(["router", "show", "--home", root]) == 0
    shown = capsys.readouterr().out
    assert "backup" in shown and "its own $2.00 a month (spent $0.2500)" in shown
    for wrong in ("-1", "nan"):
        assert run("add", "backup", "--monthly-budget", wrong) == 1
        assert "a provider's monthly budget is from 0 to" in capsys.readouterr().err
    assert run("add", "backup", "--monthly-budget", "3", "--no-monthly-budget") == 1
    assert "cannot be given together" in capsys.readouterr().err
    assert ProviderStore(home).get("backup").monthly_budget_usd == 2.0  # unchanged by the refusals
    assert run("add", "backup", "--no-monthly-budget") == 0
    capsys.readouterr()
    assert ProviderStore(home).get("backup").monthly_budget_usd is None
    assert dispatch(["router", "show", "--json", "--home", root]) == 0
    assert sorted(own["provider"] for own in json.loads(capsys.readouterr().out)["provider_budgets"]) == ["lab",
                                                                                                         "office"]
