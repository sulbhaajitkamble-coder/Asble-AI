"""A provider's prices carry the day the owner entered or confirmed them, so that old prices (which
budgets are checked against) are shown as old.  Asble cannot read a provider's prices: the day is
never invented.  Nothing here leaves this machine."""

from __future__ import annotations

import datetime
import json
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services import providers as providers_module
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.providers import (
    PRICES_OLD_DAYS,
    ProviderConfig,
    ProviderStore,
    check_prices_checked,
    price_note,
    prices_age_days,
)
from foundation_model.services.router import Router, RouterStore

TODAY = datetime.date(2026, 12, 27)
QUESTION = [{"role": "user", "content": "What should I plant?"}]


@pytest.fixture(autouse=True)
def today(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(providers_module, "_today", lambda: TODAY)


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    home = Home(tiny_store.home, store=tiny_store)
    ProfileStore(home).create("cloud", "qwen3-8b", external=["endpoint:office/big-model"])
    providers = ProviderStore(home)
    providers.save(ProviderConfig(name="office", base_url="https://llm.example.org/v1", price_in_per_mtok=1.0,
                                  price_out_per_mtok=2.0))
    providers.save(ProviderConfig(name="lab", base_url="https://lab.example.net/v1"))
    for name in ("office", "lab"):
        providers.set_token(name, f"{name}-token")
    RouterStore(home).update(external_enabled=True, monthly_budget_usd=1.0, confirm_each_request=False)
    return home


def test_the_day_is_a_real_day_and_not_one_to_come() -> None:
    assert check_prices_checked("today") == check_prices_checked(" Today ") == "2026-12-27"
    assert check_prices_checked("2026-08-01") == "2026-08-01"
    assert check_prices_checked("2026-12-28") == "2026-12-28"  # a clock a few hours ahead of UTC
    for wrong in ("2026/08/01", "20260801", "2026-02-30", "last week", ""):
        with pytest.raises(PlatformError, match="is YYYY-MM-DD, or today"):
            check_prices_checked(wrong)
    for wrong in ("2026-12-29", "2031-01-01", "1999-12-31"):
        with pytest.raises(PlatformError, match="cannot be in the future"):
            check_prices_checked(wrong)


def test_how_current_the_prices_are() -> None:
    office = ProviderConfig(name="office", base_url="https://llm.example.org/v1", price_in_per_mtok=1.0,
                            price_out_per_mtok=2.0)
    assert prices_age_days(office) is None and price_note(office) == "the day its prices were checked is not recorded"
    office.prices_checked = "2026-12-17"
    assert prices_age_days(office) == 10 and price_note(office) == "prices checked 2026-12-17"
    office.prices_checked = (TODAY - datetime.timedelta(days=PRICES_OLD_DAYS + 30)).isoformat()
    assert price_note(office) == f"prices checked {office.prices_checked}, 120 days ago: they may have changed"
    office.billable = False
    assert price_note(office) == ""  # a provider that does not bill has no prices to keep current
    assert price_note(ProviderConfig(name="lab", base_url="https://lab.example.net/v1")) == ""  # none set


def test_giving_prices_records_today_and_confirming_them_keeps_them(home: Home,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    root = str(home.root)
    run = lambda *argv: dispatch(["providers", *argv, "--home", root])  # noqa: E731
    store = ProviderStore(home)
    assert store.get("office").prices_checked is None  # saved without a day: none is invented
    assert run("add", "office", "--price-in", "1.5", "--price-out", "3") == 0
    assert store.get("office").prices_checked == "2026-12-27"
    assert run("add", "office", "--prices-checked", "2026-08-01") == 0
    office = store.get("office")
    assert (office.prices_checked, office.price_in_per_mtok, office.price_out_per_mtok) == ("2026-08-01", 1.5, 3.0)
    assert run("add", "office", "--timeout", "60") == 0
    assert store.get("office").prices_checked == "2026-08-01"  # other settings leave the day alone
    capsys.readouterr()
    assert run("list") == 0
    out = capsys.readouterr().out
    assert "$1.5/$3.0 per M tokens, checked 2026-08-01, 148 days ago" in out
    assert "the prices of office were checked more than 90 days ago" in out and "--prices-checked today" in out
    assert run("list", "--json") == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["office"]["prices_checked"] == "2026-08-01" and rows["office"]["prices_age_days"] == 148
    assert run("add", "office", "--prices-checked", "today") == 0
    capsys.readouterr()
    assert run("list") == 0
    out = capsys.readouterr().out
    assert "checked 2026-12-27" in out and "Prices change" not in out
    assert run("add", "lab", "--prices-checked", "today") == 1
    assert "provider lab has no prices to confirm" in capsys.readouterr().err
    assert run("add", "office", "--prices-checked", "2031-01-01") == 1
    assert "cannot be in the future" in capsys.readouterr().err
    assert store.get("office").prices_checked == "2026-12-27"  # unchanged by the refusals


def test_the_routers_reason_says_how_current_the_prices_are(home: Home) -> None:
    def reason() -> str:
        decision = Router(home).decide("asble-cloud", QUESTION)
        assert decision.ok and decision.provider == "office"
        [line] = [r for r in decision.reasons if "office is configured and allowed" in r]
        return line

    assert reason().endswith("(the day its prices were checked is not recorded)")
    store = ProviderStore(home)
    office = store.get("office")
    office.prices_checked = "2026-08-01"
    store.save(office)
    assert reason().endswith("(prices checked 2026-08-01, 148 days ago: they may have changed)")
    office.prices_checked = "2026-12-20"
    store.save(office)
    assert reason().endswith("(prices checked 2026-12-20)")
