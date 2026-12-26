"""Hub lists kept to a licence or a size, and the wait a 429 asks for."""

from __future__ import annotations

import email.utils
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.hub import (
    MAX_RETRY_WAIT,
    HubClient,
    check_license,
    parse_count,
    parse_size,
    retry_after,
)
from foundation_model.services.paths import Home, PlatformError

ENDPOINT = "https://huggingface.co"


def _model(model_id: str, licence: str | None, size: int | None, parameters: int | None) -> dict[str, Any]:
    item: dict[str, Any] = {"id": model_id, "downloads": 5, "likes": 1, "tags": ["safetensors", "text-generation"]}
    if licence:
        item["tags"].append(f"license:{licence}")
    if size is not None:
        item["safetensors"] = {"parameters": {"BF16": parameters}, "total": parameters, "totalFileSize": size}
    return item


PAGE = [_model("small/apache", "apache-2.0", 1_200_000_000, 600_000_000),
        _model("big/apache", "apache-2.0", 8_000_000_000, 4_000_000_000),
        _model("small/mit", "mit", 900_000_000, 450_000_000),
        _model("gguf/apache", "apache-2.0", None, None)]  # the Hub gives no safetensors size for it


class FakeHub:
    """Answers model lists with PAGE; ``statuses`` are answered first, one per request."""

    def __init__(self, *statuses: tuple[int, dict[str, str]]) -> None:
        self.statuses = list(statuses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.statuses:
            status, headers = self.statuses.pop(0)
            return httpx.Response(status, headers=headers, json={"error": "slow down"})
        nxt = f'<{ENDPOINT}/api/models?limit=4&filter=license%3Aapache-2.0&cursor=abc>; rel="next"'
        return httpx.Response(200, json=PAGE, headers={"link": nxt})


def _client(home: Home, hub: FakeHub, slept: list[float] | None = None,
            notices: list[str] | None = None) -> HubClient:
    return HubClient(home, endpoint=ENDPOINT, transport=httpx.MockTransport(hub),
                     sleep=(slept.append if slept is not None else lambda seconds: None),
                     notice=notices.append if notices is not None else None)


@pytest.fixture()
def home(tmp_path: Path) -> Home:
    return Home(tmp_path / "laptop")


def test_a_licence_filter_asks_the_hub_and_checks_each_model(home: Home) -> None:
    hub = FakeHub()
    page = _client(home, hub).models(category="chat", license="Apache-2.0", limit=4)
    filters = hub.requests[0].url.params.get_list("filter")
    assert filters == ["conversational", "license:apache-2.0"]  # the category's filter is kept
    assert "safetensors" in hub.requests[0].url.params.get_list("expand[]")
    assert [m["id"] for m in page.items] == ["small/apache", "big/apache", "gguf/apache"]
    assert all(m["license"] == "apache-2.0" for m in page.items)
    assert page.left_out == {"another licence": 1}  # the Hub sent one under MIT: it is not shown
    assert page.query["filter"] == "conversational,license:apache-2.0" and "expand" not in page.query


def test_a_size_filter_keeps_smaller_models_and_leaves_out_unknown_sizes(home: Home) -> None:
    hub = FakeHub()
    page = _client(home, hub).models(max_bytes=parse_size("4GB"), limit=4)
    assert [m["id"] for m in page.items] == ["small/apache", "small/mit"]
    assert page.left_out == {"too large": 1, "no safetensors files listed": 1}
    assert page.items[0]["size_bytes"] == 1_200_000_000 and page.items[0]["parameters"] == 600_000_000
    assert "num_parameters" not in hub.requests[0].url.params  # the Hub has no size filter: checked here only
    hub = FakeHub()
    by_params = _client(home, hub).models(max_params=parse_count("500M"), limit=4, refresh=True)
    assert hub.requests[0].url.params["num_parameters"] == "min:0,max:500000000"  # the Hub filters too
    assert [m["id"] for m in by_params.items] == ["small/mit"]  # and each model is checked again here
    assert by_params.left_out == {"too many parameters": 2, "no safetensors files listed": 1}
    both = _client(home, FakeHub()).models(license="apache-2.0", max_bytes=parse_size("4GB"), limit=4, refresh=True)
    assert [m["id"] for m in both.items] == ["small/apache"]


def test_filters_apply_to_the_next_page_too(home: Home) -> None:
    first = _client(home, FakeHub()).models(license="apache-2.0", limit=4)
    hub = FakeHub()
    second = _client(home, hub).models(cursor=first.next_cursor, max_bytes=parse_size("2GB"))
    assert hub.requests[0].url.params.get("cursor") == "abc"
    assert "safetensors" in hub.requests[0].url.params.get_list("expand[]")  # a cursor without the fields gets them
    assert [m["id"] for m in second.items] == ["small/apache", "small/mit"]
    assert second.filters == {"max_bytes": 2_000_000_000} and second.query["filter"] == "license:apache-2.0"


def test_sizes_counts_and_licences_are_read_strictly() -> None:
    assert parse_size("4GB") == 4_000_000_000 and parse_size("1.5 gb") == 1_500_000_000
    assert parse_size("500MB") == 500_000_000 and parse_size("4GiB") == 4 * 2**30 and parse_size("123") == 123
    assert parse_count("1.5B") == 1_500_000_000 and parse_count("500m") == 500_000_000
    for bad in ("big", "4 parsecs", "-1GB", ""):
        with pytest.raises(PlatformError, match="is not a size"):
            parse_size(bad)
    with pytest.raises(PlatformError, match="is not a parameter count"):
        parse_count("3 billion")
    assert check_license("license:MIT") == "mit"
    with pytest.raises(PlatformError, match="is not a licence id"):
        check_license("apache 2.0; drop")


def test_the_cli_shows_licence_and_size_and_keeps_the_filters_for_more(
        home: Home, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    hub = FakeHub()
    original = HubClient.__init__

    def fake_init(self: HubClient, home_: Home, **kwargs: Any) -> None:
        original(self, home_, endpoint=ENDPOINT, transport=httpx.MockTransport(hub), notice=kwargs.get("notice"))

    monkeypatch.setattr(HubClient, "__init__", fake_init)
    assert dispatch(["hub", "search", "--home", str(home.root), "--license", "apache-2.0", "--max-size", "4GB"]) == 0
    out = capsys.readouterr().out
    assert "small/apache" in out and "1.2 GB" in out and "apache-2.0" in out
    assert "big/apache" not in out and "gguf/apache" not in out
    assert "left out of this page of the Hub: 1 another licence, 1 no safetensors files listed, 1 too large" in out
    assert "the Hub cannot filter by size; --max-params" in out
    assert "--license apache-2.0 --max-size 4GB" in out  # the next page keeps the filters
    assert dispatch(["hub", "search", "--home", str(home.root), "--max-size", "100MB", "--refresh"]) == 0
    assert "none of the 4 models on this page of the Hub pass these filters" in capsys.readouterr().out
    assert dispatch(["hub", "search", "--home", str(home.root), "--max-size", "lots"]) == 1
    assert "'lots' is not a size" in capsys.readouterr().err
    assert dispatch(["hub", "popular", "--home", str(home.root), "--json", "--max-params", "1B", "--refresh"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["filters"] == {"max_params": 1_000_000_000} and {m["id"] for m in data["items"]} == {
        "small/apache", "small/mit"}


def test_a_429_is_sent_again_after_the_wait_the_hub_asks_for(home: Home) -> None:
    slept: list[float] = []
    notices: list[str] = []
    hub = FakeHub((429, {"retry-after": "3"}))
    page = _client(home, hub, slept, notices).models(limit=4)
    assert slept == [3.0] and len(hub.requests) == 2 and len(page.items) == 4
    assert notices == ["(the Hub asks to wait 3 s before the next request; waiting)"]
    slept.clear()
    hub = FakeHub((429, {"ratelimit": '"api";r=0;t=7'}))  # the Hub's own header, when no Retry-After is sent
    _client(home, hub, slept).models(limit=4, refresh=True)
    assert slept == [7.0]


def test_a_second_429_or_a_long_wait_is_reported_not_waited_for(home: Home) -> None:
    slept: list[float] = []
    hub = FakeHub((429, {"retry-after": "2"}), (429, {"retry-after": "2"}))
    with pytest.raises(PlatformError, match="rate-limiting these requests and asks to wait 2 s"):
        _client(home, hub, slept).models(limit=4)
    assert slept == [2.0] and len(hub.requests) == 2  # one wait, then the second 429 is reported
    slept.clear()
    hub = FakeHub((429, {"retry-after": str(int(MAX_RETRY_WAIT) * 10)}))
    with pytest.raises(PlatformError, match="asks to wait 10 min"):
        _client(home, hub, slept).models(limit=4)
    assert slept == [] and len(hub.requests) == 1


def test_retry_after_reads_seconds_dates_and_the_ratelimit_header() -> None:
    now = 1_800_000_000.0
    assert retry_after({"retry-after": "12"}, now=now) == 12.0
    assert retry_after({"retry-after": email.utils.formatdate(now + 30, usegmt=True)}, now=now) == pytest.approx(30)
    assert retry_after({"ratelimit": '"api";r=0;t=44'}, now=now) == 44.0
    assert retry_after({}, now=now) == 5.0 and retry_after({"retry-after": "0"}, now=now) == 1.0
    assert retry_after({"retry-after": "soon"}, now=now) == 5.0
