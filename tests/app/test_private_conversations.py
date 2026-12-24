"""A private conversation is never sent to an external provider, whatever the router policy and the consent say."""

from __future__ import annotations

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
from foundation_model.services.remote import RemoteClient, RemoteConfig, StreamEvent
from foundation_model.services.router import Router, RouterStore
from foundation_model.services.sessions import ConversationStore

QUESTION = [{"role": "user", "content": "Say hello."}]


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    home = Home(tiny_store.home, store=tiny_store)
    # Everything an external answer needs: a profile with an external model, a provider with a token, a budget,
    # external routing on, and (below) per-request consent turned off, so that nothing but privacy stands in the way.
    ProfileStore(home).create("cloud", "qwen3-8b", external=["endpoint:office/big-model"])
    ProfileStore(home).create("mixed", "qwen2.5-1.5b", external=["endpoint:office/big-model"])
    providers = ProviderStore(home)
    providers.save(ProviderConfig(name="office", base_url="https://llm.example.org/v1", price_in_per_mtok=1.0,
                                  price_out_per_mtok=2.0))
    providers.set_token("office", "office-token")
    RouterStore(home).update(external_enabled=True, monthly_budget_usd=1.0, confirm_each_request=False)
    return home


def test_the_router_never_sends_a_private_request_outside(home: Home) -> None:
    router = Router(home)
    assert router.decide("asble-cloud", QUESTION).location == "external"  # without privacy it would go out
    private = router.decide("asble-cloud", QUESTION, consent_external=True, private=True)
    assert not private.ok and private.status == 503 and private.location != "external"
    assert "this conversation is private: it is never sent outside this server" in private.error
    named = router.decide("endpoint:office/big-model", QUESTION, consent_external=True, private=True)
    assert not named.ok and "private" in named.error  # naming the external model does not override it
    local = router.decide("asble-mixed", QUESTION, private=True)  # a model on this server still answers
    assert local.ok and local.location == "server" and local.model == "qwen2.5-1.5b"


def test_the_server_refuses_to_send_a_private_request_outside(home: Home) -> None:
    sent: list[Any] = []

    def provider(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Hi"}}]})

    token = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False),
                        provider_transport=httpx.MockTransport(provider))
    client = TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")
    auth = {"authorization": f"Bearer {token}"}
    body = {"messages": QUESTION, "model": "asble-cloud", "max_tokens": 4}
    for options in ({"private": True}, {"private": True, "allow_external": True}):
        refused = client.post("/v1/chat/completions", json={**body, "asble": options}, headers=auth)
        assert refused.status_code == 503 and "private" in refused.json()["error"]["message"]
        streamed = client.post("/v1/chat/completions", json={**body, "stream": True, "asble": options}, headers=auth)
        assert streamed.status_code == 503
    explained = client.post("/api/v1/router/explain", json={"model": "asble-cloud", "messages": QUESTION,
                                                            "allow_external": True, "private": True}, headers=auth)
    assert explained.json()["decision"]["ok"] is False and not sent
    assert client.post("/v1/chat/completions", json=body, headers=auth).status_code == 200 and len(sent) == 1


def test_the_client_sends_private_instead_of_consent() -> None:
    body = RemoteClient._body(QUESTION, "asble-pro", 8, None, True, None, stream=False, private=True)
    assert body["asble"] == {"private": True}  # allow_external is never sent with it
    assert "asble" not in RemoteClient._body(QUESTION, None, None, None, False, None, stream=False)
    assert RemoteConfig  # the client used by asble remote chat and ask


def test_the_chat_keeps_a_private_conversation_private(home: Home, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    laptop = Home(tmp_path / "laptop")
    sent: list[dict[str, Any]] = []

    def fake_stream(self: Any, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        sent.append(kwargs)
        return iter([StreamEvent("route", data={"route": {"location": "vps", "model": "qwen2.5-1.5b"}}),
                     StreamEvent("answer", "Hello."), StreamEvent("done", data={"usage": {}})])

    monkeypatch.setattr(RemoteClient, "stream_chat", fake_stream)
    monkeypatch.setattr(RemoteClient, "status", lambda self: {"location": "vps", "selected_profile": "pro"})
    from foundation_model.services.remote import RemoteStore

    RemoteStore(laptop).add("vps", "http://127.0.0.1:9", key="asb_test")
    chat = ["remote", "chat", "--home", str(laptop.root)]
    answers = iter(["/private", "First question.", "/private off", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert dispatch(chat) == 0
    out = capsys.readouterr().out
    assert "never sent to an external provider" in out and "a private conversation stays private" in out
    assert sent == [{"model": None, "think": None, "allow_external": False, "max_tokens": None, "private": True}]
    [saved] = ConversationStore(laptop).list()
    assert saved["private"] is True and ConversationStore(laptop).get(saved["id"]).private is True
    answers = iter(["Second question.", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert dispatch([*chat, "--resume", "last"]) == 0  # resumed without --private: still private
    assert sent[-1]["private"] is True
    assert dispatch([*chat, "--private", "--allow-external"]) != 0
    assert "contradict each other" in capsys.readouterr().err
    answers = iter(["/new", "Third question.", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert dispatch([*chat, "--private"]) == 0
    assert sent[-1]["private"] is False  # /new starts a conversation that is not private
