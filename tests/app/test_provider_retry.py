"""A request an external provider refuses for a moment (429, 5xx) is sent once more, after the time the
provider asks for, and only while the router's rules, the month's budget included, still allow it.
The provider here is a fake transport; nothing leaves this machine."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from foundation_model.services import api as api_module
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.providers import (
    MAX_RETRY_WAIT,
    OpenAICompatibleClient,
    ProviderConfig,
    ProviderError,
    ProviderStore,
)
from foundation_model.services.router import RouterStore

CONFIG = ProviderConfig(name="office", base_url="https://llm.example.org/v1", price_in_per_mtok=1.0,
                        price_out_per_mtok=2.0)
ANSWER = "Plant beans."
BUSY = {"error": {"message": "the model is busy"}}


class Provider:
    """Refuses with ``refusals`` first, one per request, then answers; ``on_refusal`` runs at each refusal."""

    def __init__(self, *refusals: tuple[int, dict[str, str], Any], on_refusal: Callable[[], None] | None = None):
        self.refusals = list(refusals)
        self.on_refusal = on_refusal
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.refusals:
            status, headers, body = self.refusals.pop(0)
            if self.on_refusal:
                self.on_refusal()
            return httpx.Response(status, headers=headers, json=body)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "big-model"}]})
        if json.loads(request.content).get("stream"):
            chunks: list[dict[str, Any]] = [{"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
                                             for piece in ("Plant ", "beans.")]
            chunks += [{"choices": [{"delta": {}, "finish_reason": "stop"}]},
                       {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}]
            return httpx.Response(200, text="".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")
        return httpx.Response(200, json={"model": "big-model", "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                                         "choices": [{"message": {"role": "assistant", "content": ANSWER},
                                                      "finish_reason": "stop"}]})


def _client(provider: Provider, slept: list[float], *, sleep_result: bool = True,
            before_retry: Callable[[int, float], str | None] | None = None) -> OpenAICompatibleClient:
    def sleep(seconds: float) -> bool:
        slept.append(seconds)
        return sleep_result

    return OpenAICompatibleClient(CONFIG, "office-token", transport=httpx.MockTransport(provider), sleep=sleep,
                                  before_retry=before_retry)


PAYLOAD = {"model": "big-model", "messages": [{"role": "user", "content": "What should I plant?"}], "max_tokens": 16}


# ------------------------------------------------------------------------------------------------ the client
def test_a_503_is_sent_once_more_after_a_wait() -> None:
    slept: list[float] = []
    asked: list[tuple[int, float]] = []

    def before_retry(status: int, wait: float) -> None:
        asked.append((status, wait))

    provider = Provider((503, {}, BUSY))
    data = _client(provider, slept, before_retry=before_retry).chat(PAYLOAD)
    assert data["choices"][0]["message"]["content"] == ANSWER
    assert slept == [2.0] and asked == [(503, 2.0)] and len(provider.requests) == 2  # 2 s when no time is named
    slept.clear()
    provider = Provider((429, {"retry-after": "3"}, {"error": {"message": "slow down"}}))
    _client(provider, slept).chat(PAYLOAD)
    assert slept == [3.0] and len(provider.requests) == 2  # the time the provider asks for


def test_a_second_refusal_a_long_wait_or_a_no_is_reported() -> None:
    slept: list[float] = []
    provider = Provider((503, {}, BUSY), (503, {}, BUSY))
    with pytest.raises(ProviderError, match=r"unavailable for now \(HTTP 503\): the model is busy; it was sent again "
                                            r"after 2 s and failed again"):
        _client(provider, slept).chat(PAYLOAD)
    assert len(provider.requests) == 2 and slept == [2.0]  # sent twice, never a third time
    slept.clear()
    provider = Provider((429, {"retry-after": str(int(MAX_RETRY_WAIT) * 15)}, {"error": "slow down"}))
    with pytest.raises(ProviderError, match="asks to wait 5 min, so it was not sent again") as caught:
        _client(provider, slept).chat(PAYLOAD)
    assert caught.value.status == 429 and slept == [] and len(provider.requests) == 1
    provider = Provider((503, {}, BUSY))
    with pytest.raises(ProviderError, match="it was not sent again: the monthly budget would be exceeded"):
        _client(provider, slept, before_retry=lambda status, wait: "the monthly budget would be exceeded").chat(PAYLOAD)
    assert len(provider.requests) == 1
    provider = Provider((503, {}, BUSY))
    with pytest.raises(ProviderError, match="it was not sent again: the request was stopped"):
        _client(provider, [], sleep_result=False).chat(PAYLOAD)
    assert len(provider.requests) == 1


@pytest.mark.parametrize("status, body", [(400, {"error": {"message": "bad request"}}), (401, BUSY), (404, BUSY),
                                          (501, BUSY), (429, {"error": {"code": "insufficient_quota", "message": "x"}})])
def test_errors_that_do_not_pass_are_not_sent_again(status: int, body: Any) -> None:
    slept: list[float] = []
    provider = Provider((status, {}, body))
    with pytest.raises(ProviderError):
        _client(provider, slept).chat(PAYLOAD)
    assert len(provider.requests) == 1 and slept == []


def test_a_stream_is_sent_again_only_before_any_of_it_arrived() -> None:
    slept: list[float] = []
    provider = Provider((502, {}, BUSY))
    chunks = list(_client(provider, slept).stream_chat(PAYLOAD))
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
    assert text == ANSWER and slept == [2.0] and len(provider.requests) == 2

    def broken(request: httpx.Request) -> httpx.Response:  # part of the answer, then the provider's error
        broken.calls += 1  # type: ignore[attr-defined]
        first = {"choices": [{"delta": {"content": "Plant "}, "finish_reason": None}]}
        return httpx.Response(200, text=f"data: {json.dumps(first)}\n\ndata: {json.dumps({'error': 'overloaded'})}\n\n")

    broken.calls = 0  # type: ignore[attr-defined]
    client = OpenAICompatibleClient(CONFIG, "office-token", transport=httpx.MockTransport(broken),
                                    sleep=slept.append)
    received = []
    with pytest.raises(ProviderError, match="overloaded"):
        for chunk in client.stream_chat(PAYLOAD):
            received.append(chunk)
    assert len(received) == 1 and broken.calls == 1  # type: ignore[attr-defined]


def test_the_model_list_is_asked_again_too() -> None:
    slept: list[float] = []
    provider = Provider((504, {}, BUSY))
    assert [m["id"] for m in _client(provider, slept).models()] == ["big-model"]
    assert slept == [2.0] and len(provider.requests) == 2


# ------------------------------------------------------------------------------------------------ the server
@pytest.fixture()
def home(tiny_store: Any) -> Home:
    home = Home(tiny_store.home, store=tiny_store)
    ProfileStore(home).create("cloud", "qwen3-8b", external=["endpoint:office/big-model"])
    providers = ProviderStore(home)
    providers.save(CONFIG)
    providers.set_token("office", "office-token")
    RouterStore(home).update(external_enabled=True, monthly_budget_usd=1.0, confirm_each_request=False)
    return home


BODY = {"model": "asble-cloud", "max_tokens": 16, "asble": {"allow_external": True},
        "messages": [{"role": "user", "content": "What should I plant?"}]}


def _server(home: Home, provider: Provider, monkeypatch: pytest.MonkeyPatch,
            ) -> tuple[TestClient, dict[str, str], ServerContext, list[float]]:
    waits: list[float] = []

    def pause(seconds: float, *events: Any) -> bool:  # the wait is recorded, not waited
        waits.append(seconds)
        return True

    monkeypatch.setattr(api_module, "_pause", pause)
    token = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False),
                        provider_transport=httpx.MockTransport(provider))
    return (TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000"), {"authorization": f"Bearer {token}"},
            ctx, waits)


def _retries(home: Home) -> list[dict[str, Any]]:
    lines = (home.audit_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    return [entry for entry in map(json.loads, lines) if entry["event"] == "external_retry"]


def test_the_server_sends_a_refused_request_once_more_and_audits_it(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider((503, {"retry-after": "4"}, BUSY))
    client, auth, ctx, waits = _server(home, provider, monkeypatch)
    response = client.post("/v1/chat/completions", json=BODY, headers=auth)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == ANSWER
    assert waits == [4.0] and len(provider.requests) == 2
    [retry] = _retries(home)
    assert retry["status"] == 503 and retry["sent_again"] is True and retry["wait_seconds"] == 4.0
    assert retry["provider"] == "office" and retry["key_name"] == "laptop" and "reason" not in retry
    assert ctx.counters["external_requests"] == 2  # two requests left the server
    assert [record["status"] for record in ctx.usage.records()] == [200]  # one answer, recorded once


def test_a_stream_refused_at_first_is_answered_by_the_second_request(home: Home,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider((429, {"retry-after": "1"}, {"error": "slow down"}))
    client, auth, _ctx, waits = _server(home, provider, monkeypatch)
    with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True}, headers=auth) as stream:
        stream.read()
    events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: {")]
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e.get("choices"))
    assert text == ANSWER and waits == [1.0] and len(provider.requests) == 2
    assert _retries(home)[0]["sent_again"] is True


def test_no_second_request_when_the_budget_was_spent_meanwhile(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    spent = [0.0]
    provider = Provider((503, {}, BUSY), on_refusal=lambda: spent.__setitem__(0, 1.0))  # another request spent it all
    client, auth, ctx, _waits = _server(home, provider, monkeypatch)
    ctx.router.spent_usd = lambda: spent[0]
    response = client.post("/v1/chat/completions", json=BODY, headers=auth)
    assert response.status_code == 502
    assert "it was not sent again: the monthly budget would be exceeded (spent $1.0000 of $1.00" in response.text
    assert len(provider.requests) == 1
    [retry] = _retries(home)
    assert retry["sent_again"] is False and "monthly budget" in retry["reason"]
    assert ctx.counters["external_requests"] == 1


def test_no_second_request_after_the_kill_switch(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Provider((503, {}, BUSY), on_refusal=lambda: RouterStore(home).set_kill_switch(True))
    client, auth, _ctx, _waits = _server(home, provider, monkeypatch)
    response = client.post("/v1/chat/completions", json=BODY, headers=auth)
    assert response.status_code == 502 and "it was not sent again: the kill switch is on" in response.text
    assert len(provider.requests) == 1


def test_a_stopping_server_does_not_wait_to_send_again(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    holder: list[ServerContext] = []
    provider = Provider((503, {"retry-after": "15"}, BUSY), on_refusal=lambda: holder[0].stopping.set())
    token = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False),
                        provider_transport=httpx.MockTransport(provider))
    holder.append(ctx)
    client = TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")
    response = client.post("/v1/chat/completions", json=BODY, headers={"authorization": f"Bearer {token}"})
    assert response.status_code == 502 and "it was not sent again: the request was stopped" in response.text
    assert len(provider.requests) == 1  # the real wait ended at once
