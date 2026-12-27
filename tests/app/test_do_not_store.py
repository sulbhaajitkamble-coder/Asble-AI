"""A request flagged ``asble.do_not_store`` leaves no line in the server's usage ledger, not even its
counts; it is answered on the server only (an external request must be recorded for the budget), and
it is still rate limited.  The models are the tiny test models; nothing leaves this machine."""

from __future__ import annotations

import io
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from foundation_model.app.groups import dispatch
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.providers import ProviderConfig, ProviderStore
from foundation_model.services.remote import RemoteClient, RemoteStore, StreamEvent
from foundation_model.services.router import RouterStore

QUESTION = [{"role": "user", "content": "Say hello."}]
UNSTORED = {"do_not_store": True}


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    home = Home(tiny_store.home, store=tiny_store)
    ProfileStore(home).create("cloud", "qwen3-8b", external=["endpoint:office/big-model"])
    providers = ProviderStore(home)
    providers.save(ProviderConfig(name="office", base_url="https://llm.example.org/v1", price_in_per_mtok=1.0,
                                  price_out_per_mtok=2.0))
    providers.set_token("office", "office-token")
    RouterStore(home).update(external_enabled=True, monthly_budget_usd=1.0, confirm_each_request=False)
    return home


def _server(home: Home, sent: list[Any], **settings: Any) -> tuple[TestClient, dict[str, str], ServerContext]:
    def provider(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.host)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Hi"}}]})

    token = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False, **settings),
                        provider_transport=httpx.MockTransport(provider))
    return (TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000"), {"authorization": f"Bearer {token}"},
            ctx)


def _lines(home: Home) -> int:
    return sum(len(path.read_text(encoding="utf-8").splitlines()) for path in home.usage_dir.glob("*.jsonl"))


def test_a_flagged_request_leaves_no_ledger_line(home: Home) -> None:
    sent: list[Any] = []
    client, auth, ctx = _server(home, sent)
    body = {"model": "qwen2.5-1.5b", "messages": QUESTION, "max_tokens": 4}
    stored = client.post("/v1/chat/completions", json=body, headers=auth)
    assert stored.status_code == 200 and "stored" not in stored.json()["asble"] and _lines(home) == 1

    answer = client.post("/v1/chat/completions", json={**body, "asble": UNSTORED}, headers=auth)
    assert answer.status_code == 200, answer.text
    assert answer.json()["asble"]["stored"] is False and answer.json()["usage"]["completion_tokens"] > 0
    with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True, "asble": UNSTORED},
                       headers=auth) as stream:
        stream.read()
    events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: {")]
    marks = [e["asble"].get("stored") for e in events if "asble" in e]
    assert stream.status_code == 200 and marks and all(mark is False for mark in marks)  # the first and the last
    completion = client.post("/v1/completions", json={"model": "qwen2.5-1.5b", "prompt": "Hello", "max_tokens": 4,
                                                      "asble": UNSTORED}, headers=auth)
    assert completion.status_code == 200 and completion.json()["asble"]["stored"] is False
    assert _lines(home) == 1  # still only the first request
    assert [row["endpoint"] for row in ctx.usage.records()] == ["chat"]
    assert ctx.counters["requests"] == 4  # the counters in memory count them; nothing is written
    assert not sent


def test_a_flagged_request_is_never_sent_outside(home: Home) -> None:
    sent: list[Any] = []
    client, auth, _ctx = _server(home, sent)
    body = {"model": "asble-cloud", "messages": QUESTION, "max_tokens": 4}
    for options in (UNSTORED, {**UNSTORED, "allow_external": True}):
        refused = client.post("/v1/chat/completions", json={**body, "asble": options}, headers=auth)
        message = refused.json()["error"]["message"]
        assert refused.status_code == 503 and "not to be stored (do_not_store)" in message
        assert "answered on this server only" in message and "private" not in message
        named = client.post("/v1/chat/completions", json={**body, "model": "endpoint:office/big-model",
                                                          "asble": options}, headers=auth)
        assert named.status_code == 503
    both = client.post("/v1/chat/completions", json={**body, "asble": {**UNSTORED, "private": True}}, headers=auth)
    assert both.status_code == 503 and "this conversation is private" in both.json()["error"]["message"]
    assert not sent and _lines(home) == 0
    assert client.post("/v1/chat/completions", json={**body, "asble": {"allow_external": True}},
                       headers=auth).status_code == 200 and sent == ["llm.example.org"]  # without the flag it goes


def test_a_flagged_request_is_still_rate_limited(home: Home) -> None:
    client, auth, _ctx = _server(home, [], requests_per_minute=1)
    body = {"model": "qwen2.5-1.5b", "messages": QUESTION, "max_tokens": 2, "asble": UNSTORED}
    statuses = [client.post("/v1/chat/completions", json=body, headers=auth).status_code for _ in range(5)]
    assert 429 in statuses and statuses[0] == 200 and _lines(home) == 0


def test_the_client_sends_the_flag_and_never_consent_with_it() -> None:
    body = RemoteClient._body(QUESTION, None, 8, None, True, None, stream=False, do_not_store=True)
    assert body["asble"] == {"do_not_store": True}  # an older server refuses the field: it fails closed


def test_asble_remote_ask_do_not_store(tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    laptop = Home(tmp_path / "laptop")
    sent: list[dict[str, Any]] = []

    def fake_stream(self: Any, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        sent.append(kwargs)
        info = {"route": {"location": "vps", "model": "qwen2.5-1.5b"}, "stored": False}
        return iter([StreamEvent("route", data=info), StreamEvent("answer", "Hello."),
                     StreamEvent("done", data={"usage": {"prompt_tokens": 3, "completion_tokens": 2}})])

    monkeypatch.setattr(RemoteClient, "stream_chat", fake_stream)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # nothing piped
    RemoteStore(laptop).add("vps", "http://127.0.0.1:9", key="asb_test")
    ask = ["remote", "ask", "Say hello.", "--home", str(laptop.root)]
    assert dispatch([*ask, "--do-not-store"]) == 0
    captured = capsys.readouterr()
    assert "Hello." in captured.out and "not recorded in the server's usage ledger" in captured.err
    assert sent[-1]["do_not_store"] is True and sent[-1]["allow_external"] is False
    assert dispatch(ask) == 0
    assert "do_not_store" not in sent[-1] and "not recorded" not in capsys.readouterr().err
    assert dispatch([*ask, "--do-not-store", "--allow-external"]) == 1
    assert "contradict each other" in capsys.readouterr().err and len(sent) == 2
