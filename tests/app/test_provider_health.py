"""A provider that does not answer, or answers 5xx, is passed over by the router for a while, with the
reason, and tried again afterwards; any answer clears the mark.  The providers here are fake
transports; nothing leaves this machine."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from foundation_model.app.groups import _monitor_text, dispatch
from foundation_model.services import api as api_module
from foundation_model.services import providers as providers_module
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.provider_health import LONGEST_PAUSE, ProviderHealth
from foundation_model.services.providers import OpenAICompatibleClient, ProviderConfig, ProviderError, ProviderStore
from foundation_model.services.router import Router, RouterStore

OFFICE = ProviderConfig(name="office", base_url="https://llm.example.org/v1", price_in_per_mtok=1.0,
                        price_out_per_mtok=2.0)
BACKUP = ProviderConfig(name="backup", base_url="https://backup.example.net/v1", price_in_per_mtok=1.0,
                        price_out_per_mtok=2.0)
ANSWER = "Plant beans."
QUESTION = [{"role": "user", "content": "What should I plant?"}]


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Providers:
    """Fake providers by host: ``down`` hosts get no connection; ``status`` hosts answer with that status;
    the others answer the question (as a stream when asked)."""

    def __init__(self) -> None:
        self.down: set[str] = set()
        self.status: dict[str, int] = {}
        self.requests: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        self.requests.append(host)
        if host in self.down:
            raise httpx.ConnectError("connection refused", request=request)
        if host in self.status:
            return httpx.Response(self.status[host], json={"error": {"message": "<b>provider text</b>"}})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "big-model"}, {"id": "small-model"}]})
        if json.loads(request.content).get("stream"):
            chunks: list[dict[str, Any]] = [{"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
                                             for piece in ("Plant ", "beans.")]
            chunks += [{"choices": [{"delta": {}, "finish_reason": "stop"}]},
                       {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}]
            return httpx.Response(200, text="".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")
        return httpx.Response(200, json={"model": "big-model", "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                                         "choices": [{"message": {"role": "assistant", "content": ANSWER},
                                                      "finish_reason": "stop"}]})


# ------------------------------------------------------------------------------------------- the record
def test_pauses_double_with_each_failure_in_a_row_and_an_answer_ends_them() -> None:
    clock, wall = Clock(), Clock()
    health = ProviderHealth(clock=clock, wall=wall)
    assert health.down("office") is None and health.answered("office") == 0 and health.report() == []
    first = health.failed("office", "no answer from llm.example.org (ConnectError)")
    assert first is not None and (first.failures, first.wait) == (1, 30.0)
    clock.now += 10
    assert health.failed("office", "HTTP 503 from llm.example.org") is None  # already passed over: no change
    down = health.down("office")
    assert down is not None and down.failures == 1 and down.wait == 20.0 and "ConnectError" in down.reason
    assert health.down("backup") is None
    clock.now += 21  # the pause is over: tried again
    assert health.down("office") is None
    [entry] = health.report()
    assert entry["passed_over"] is False and entry["failures_in_a_row"] == 1 and entry["since"].endswith("+00:00")
    pauses = []
    for _ in range(8):
        started = health.failed("office", "HTTP 503 from llm.example.org")
        assert started is not None
        pauses.append(started.wait)
        clock.now += started.wait
    assert pauses == [60.0, 120.0, 240.0, 480.0, 600.0, 600.0, 600.0, 600.0] and LONGEST_PAUSE == 600.0
    assert health.answered("office") == 9 and health.down("office") is None and health.report() == []
    with pytest.raises(ValueError):
        ProviderHealth(first_pause=0)
    with pytest.raises(ValueError):
        ProviderHealth(first_pause=60, longest_pause=30)


# ------------------------------------------------------------------------------------------- the client
def _client(fake: Providers, config: ProviderConfig = OFFICE) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(config, "token", transport=httpx.MockTransport(fake), sleep=lambda seconds: True)


PAYLOAD = {"model": "big-model", "messages": QUESTION, "max_tokens": 16}


@pytest.mark.parametrize(("status", "down"), [(503, "HTTP 503 from llm.example.org"), (500, "HTTP 500 from llm.example.org"),
                                              (529, "HTTP 529 from llm.example.org"), (401, None), (404, None),
                                              (429, None), (400, None)])
def test_which_errors_show_a_provider_down(status: int, down: str | None) -> None:
    fake = Providers()
    fake.status["llm.example.org"] = status
    with pytest.raises(ProviderError) as caught:
        _client(fake).chat(PAYLOAD)
    assert caught.value.down == down
    assert "provider text" not in (caught.value.down or "")  # the reason is Asble's own words


def test_no_connection_shows_it_down_for_every_kind_of_request() -> None:
    fake = Providers()
    fake.down.add("llm.example.org")
    for call in (lambda c: c.chat(PAYLOAD), lambda c: list(c.stream_chat(PAYLOAD)), lambda c: c.models()):
        with pytest.raises(ProviderError) as caught:
            call(_client(fake))
        assert caught.value.down == "no answer from llm.example.org (ConnectError)"
    assert "could not reach llm.example.org: ConnectError" in str(caught.value)


def test_a_model_list_that_is_not_json_is_a_provider_error() -> None:
    client = OpenAICompatibleClient(OFFICE, "token", transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text="<html>sign in to the wifi</html>")))
    with pytest.raises(ProviderError, match="returned something that is not JSON") as caught:
        client.models()
    assert caught.value.down is None


# ------------------------------------------------------------------------------------------- the router
@pytest.fixture()
def home(tiny_store: Any) -> Home:
    home = Home(tiny_store.home, store=tiny_store)
    ProfileStore(home).create("cloud", "qwen3-8b", external=["endpoint:office/big-model"])
    ProfileStore(home).create("both", "qwen3-8b", external=["endpoint:office/big-model", "endpoint:backup/small-model"])
    providers = ProviderStore(home)
    for config in (OFFICE, BACKUP):
        providers.save(config)
        providers.set_token(config.name, f"{config.name}-token")
    RouterStore(home).update(external_enabled=True, monthly_budget_usd=1.0, confirm_each_request=False)
    return home


def test_the_router_passes_over_a_provider_that_is_down_and_says_why(home: Home) -> None:
    clock = Clock()
    health = ProviderHealth(clock=clock)
    router = Router(home, health=health)
    assert router.decide("asble-cloud", QUESTION).provider == "office"
    health.failed("office", "no answer from llm.example.org (ConnectError)")
    refused = router.decide("asble-cloud", QUESTION)
    assert not refused.ok and refused.status == 503
    assert ("external: provider office is passed over for 30 s: the last request found it down "
            "(no answer from llm.example.org (ConnectError))") in refused.reasons
    other = router.decide("asble-both", QUESTION)
    assert other.ok and other.provider == "backup" and other.fallback  # the profile's next candidate
    clock.now += 31
    assert router.decide("asble-cloud", QUESTION).provider == "office"  # tried again after the pause


# ------------------------------------------------------------------------------------------- the server
def _server(home: Home, fake: Providers, monkeypatch: pytest.MonkeyPatch,
            ) -> tuple[TestClient, dict[str, str], ServerContext, Clock]:
    monkeypatch.setattr(api_module, "_pause", lambda seconds, *events: True)  # the retry's wait is not waited
    token = KeyStore(home.keys_path).create("laptop", ["chat", "admin"])[1]
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False),
                        provider_transport=httpx.MockTransport(fake))
    clock = Clock()
    ctx.provider_health.clock = clock
    return (TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000"), {"authorization": f"Bearer {token}"},
            ctx, clock)


def _events(home: Home, kind: str) -> list[dict[str, Any]]:
    lines = (home.audit_dir / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    return [entry for entry in map(json.loads, lines) if entry["event"] == kind]


BODY = {"model": "asble-cloud", "max_tokens": 16, "asble": {"allow_external": True}, "messages": QUESTION}


def test_the_server_stops_sending_to_a_provider_that_does_not_answer(home: Home,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Providers()
    fake.down.add("llm.example.org")
    client, auth, ctx, clock = _server(home, fake, monkeypatch)
    first = client.post("/v1/chat/completions", json=BODY, headers=auth)
    assert first.status_code == 502 and "could not reach llm.example.org: ConnectError" in first.text
    [down] = _events(home, "provider_down")
    assert down["provider"] == "office" and down["reason"] == "no answer from llm.example.org (ConnectError)"
    assert down["passed_over_seconds"] == 30.0 and down["failures_in_a_row"] == 1

    second = client.post("/v1/chat/completions", json=BODY, headers=auth)
    assert second.status_code == 503 and fake.requests == ["llm.example.org"]  # not sent again
    assert "provider office is passed over for 30 s: the last request found it down" in second.text
    [entry] = client.get("/api/v1/server/providers", headers=auth).json()["health"]
    assert entry["provider"] == "office" and entry["passed_over"] is True and entry["tried_again_in_seconds"] == 30
    metrics = client.get("/api/v1/server/metrics", headers=auth).json()
    assert [d["provider"] for d in metrics["server"]["providers_down"]] == ["office"]
    assert "providers office passed over for 30 s more (no answer from llm.example.org (ConnectError))" in \
        _monitor_text({**metrics, "source": "test"})
    assert "\nasble_providers_passed_over 1\n" in client.get("/metrics", headers=auth).text

    clock.now += 31  # the pause is over, and the provider is back
    fake.down.clear()
    third = client.post("/v1/chat/completions", json=BODY, headers=auth)
    assert third.status_code == 200 and third.json()["choices"][0]["message"]["content"] == ANSWER
    [back] = _events(home, "provider_answers_again")
    assert back["provider"] == "office" and back["failures_in_a_row"] == 1
    assert ctx.provider_health.report() == [] and "\nasble_providers_passed_over 0\n" in \
        client.get("/metrics", headers=auth).text
    assert not any("provider text" in json.dumps(e) for e in _events(home, "provider_down"))


def test_5xx_marks_it_down_but_a_refusal_does_not(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Providers()
    fake.status["llm.example.org"] = 401
    client, auth, ctx, _clock = _server(home, fake, monkeypatch)
    for _ in range(2):  # the token was refused: the provider answered, so each request is sent
        assert client.post("/v1/chat/completions", json=BODY, headers=auth).status_code == 502
    assert fake.requests == ["llm.example.org"] * 2 and ctx.provider_health.report() == []
    fake.status["llm.example.org"] = 503
    assert client.post("/v1/chat/completions", json=BODY, headers=auth).status_code == 502
    assert fake.requests == ["llm.example.org"] * 4  # sent once more after the wait, as before
    [down] = _events(home, "provider_down")
    assert down["reason"] == "HTTP 503 from llm.example.org"
    assert client.post("/v1/chat/completions", json=BODY, headers=auth).status_code == 503


def test_streams_report_too_and_the_next_candidate_takes_over(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Providers()
    fake.down.add("llm.example.org")
    client, auth, ctx, clock = _server(home, fake, monkeypatch)
    body = {**BODY, "model": "asble-both", "stream": True}
    with client.stream("POST", "/v1/chat/completions", json=body, headers=auth) as stream:
        stream.read()
    assert "connection to llm.example.org failed: ConnectError" in stream.text
    assert [e["provider"] for e in _events(home, "provider_down")] == ["office"]
    with client.stream("POST", "/v1/chat/completions", json=body, headers=auth) as stream:
        stream.read()
    events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: {")]
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events if e.get("choices")) == ANSWER
    assert fake.requests == ["llm.example.org", "backup.example.net"]  # office was passed over
    route = next(e["asble"]["route"] for e in events if "asble" in e)
    assert route["provider"] == "backup" and route["fallback"] is True
    assert any("provider office is passed over for 30 s" in reason for reason in route["reasons"])
    clock.now += 31
    fake.down.clear()
    with client.stream("POST", "/v1/chat/completions", json=body, headers=auth) as stream:
        stream.read()
    assert fake.requests[-1] == "llm.example.org" and ctx.provider_health.report() == []
    assert [e["provider"] for e in _events(home, "provider_answers_again")] == ["office"]


# ------------------------------------------------------------------------------------------- the command
def test_providers_check(home: Home, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = Providers()

    class Client(OpenAICompatibleClient):
        def __init__(self, config: ProviderConfig, token: str | None, **kwargs: Any) -> None:
            super().__init__(config, token, transport=httpx.MockTransport(fake), sleep=lambda seconds: True)

    monkeypatch.setattr(providers_module, "OpenAICompatibleClient", Client)
    run = lambda *argv: dispatch(["providers", "check", *argv, "--home", str(home.root)])  # noqa: E731
    assert run("office") == 0
    assert "office answered in" in capsys.readouterr().out and fake.requests == ["llm.example.org"]
    fake.down.add("llm.example.org")
    assert run("office") == 1
    out = capsys.readouterr().out
    assert "office did not answer" in out and "could not reach llm.example.org: ConnectError" in out
    assert "nothing was generated" in out
    fake.status["backup.example.net"] = 401
    assert run("backup", "--json") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["usable"] is False and result["down"] is False and "the token was refused" in result["error"]
    assert result["provider"] == "backup" and result["host"] == "backup.example.net"
