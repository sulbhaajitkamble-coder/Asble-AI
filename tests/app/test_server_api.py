"""The Asble server's HTTP API, end to end through FastAPI's test client.

Answers come from the suite's tiny random-weight models through the real engine (loading, chat
template, streaming, reasoning split): they test the API, never the quality of an answer."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app, load_settings
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.providers import ProviderConfig, ProviderStore
from foundation_model.services.router import RouterStore

QUESTION = {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 4, "temperature": 0}


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


@pytest.fixture()
def keys(home: Home) -> dict[str, str]:
    store = KeyStore(home.keys_path)
    return {"chat": store.create("laptop", ["chat"])[1], "admin": store.create("owner", ["admin"])[1]}


def _client(home: Home, *, transport: Any = None, **settings: Any) -> TestClient:
    ctx = ServerContext(home, PlatformSettings(**{"location_label": "vps", "preload": False, **settings}),
                        provider_transport=transport)
    return TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")


def _auth(token: str) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


def _sse(response: httpx.Response) -> list[Any]:
    events = []
    for line in response.text.splitlines():
        if line.startswith("data: "):
            data = line[6:]
            events.append(data if data == "[DONE]" else json.loads(data))
    return events


# ---------------------------------------------------------------------------------- access
def test_health_is_open_and_everything_else_needs_a_key(home: Home, keys: dict[str, str]) -> None:
    client = _client(home)
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["service"] == "asble-server"
    assert "model" not in health.json()  # says nothing about what runs here
    for path in ("/v1/models", "/v1/usage", "/api/v1/server/status", "/api/v1/server/metrics"):
        response = client.get(path)
        assert response.status_code == 401, path  # even though the client is on loopback
        assert response.headers["www-authenticate"] == "Bearer"
    assert client.post("/v1/chat/completions", json=QUESTION).status_code == 401
    assert client.get("/v1/models", headers=_auth("asb_" + "x" * 43)).status_code == 401
    assert client.get("/v1/models", headers={"authorization": keys["chat"]}).status_code == 401  # no "Bearer"
    assert client.get("/v1/models", headers=_auth(keys["chat"])).status_code == 200


def test_scopes_and_revocation(home: Home, keys: dict[str, str]) -> None:
    client = _client(home)
    chat = _auth(keys["chat"])
    for path in ("/api/v1/server/providers", "/api/v1/server/audit"):
        assert client.get(path, headers=chat).status_code == 403
    assert client.post("/api/v1/server/models/unload", headers=chat).status_code == 403
    assert client.post("/api/v1/server/profile", json={"profile": "light"}, headers=chat).status_code == 403
    assert client.get("/api/v1/server/providers", headers=_auth(keys["admin"])).status_code == 200
    KeyStore(home.keys_path).revoke("laptop")
    assert client.get("/v1/models", headers=chat).status_code == 401  # takes effect without a restart


def test_rate_limits_for_keys_and_failed_logins(home: Home, keys: dict[str, str]) -> None:
    client = _client(home, requests_per_minute=3, auth_failures_per_minute=2)
    statuses = [client.get("/v1/models", headers=_auth(keys["chat"])).status_code for _ in range(5)]
    assert statuses[:3] == [200, 200, 200] and statuses[-1] == 429
    limited = client.get("/v1/models", headers=_auth(keys["chat"]))
    assert limited.status_code == 429 and int(limited.headers["retry-after"]) >= 1
    bad = [client.get("/v1/models", headers=_auth("asb_wrong")).status_code for _ in range(4)]
    assert bad[:2] == [401, 401] and bad[-1] == 429
    events = [e["event"] for e in ServerContext(home, PlatformSettings()).audit.tail(20)]
    assert events.count("auth_failed") >= 2


def test_host_header_body_size_and_request_ids(home: Home, keys: dict[str, str]) -> None:
    client = _client(home, max_request_bytes=2000)
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400
    huge = {"messages": [{"role": "user", "content": "x" * 5000}]}
    assert client.post("/v1/chat/completions", json=huge, headers=_auth(keys["chat"])).status_code == 413
    response = client.get("/health", headers={"x-request-id": "my-request-0001"})
    assert response.headers["x-request-id"] == "my-request-0001"
    generated = client.get("/health", headers={"x-request-id": "bad id with spaces"}).headers["x-request-id"]
    assert generated.startswith("req_")


def test_public_names_only_when_configured(home: Home, keys: dict[str, str]) -> None:
    assert _client(home).get("/health", headers={"host": "asble.example.org"}).status_code == 400
    named = _client(home, allowed_hosts=["asble.example.org"])
    assert named.get("/health", headers={"host": "asble.example.org"}).status_code == 200


# ---------------------------------------------------------------------------------- models and chat
def test_models_lists_profiles_and_installed_models(home: Home, keys: dict[str, str]) -> None:
    data = _client(home).get("/v1/models", headers=_auth(keys["chat"])).json()["data"]
    ids = [m["id"] for m in data]
    assert ids[:3] == ["asble-light", "asble-pro", "asble-max"]
    assert "qwen2.5-1.5b" in ids and "qwen3-1.7b" in ids
    installed = next(m for m in data if m["id"] == "qwen2.5-1.5b")
    assert installed["asble"]["location"] == "vps" and "not trained by Asble" in installed["asble"]["training_status"]
    assert not any(m["asble"]["kind"] == "external" for m in data)  # external routing is off


def test_chat_runs_on_the_server_and_says_where(home: Home, keys: dict[str, str]) -> None:
    response = _client(home).post("/v1/chat/completions", json=QUESTION,
                                  headers={**_auth(keys["chat"]), "x-request-id": "chat-test-0001"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "chat.completion" and body["model"] == "qwen2.5-1.5b"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert isinstance(body["choices"][0]["message"]["content"], str)
    assert body["usage"]["completion_tokens"] <= 4 and body["usage"]["prompt_tokens"] > 0
    route = body["asble"]["route"]
    assert route["location"] == "vps" and route["profile"] == "pro" and route["provider"] is None
    assert route["billable"] is False and body["asble"]["request_id"] == "chat-test-0001"
    assert body["asble"]["model"]["publisher"]  # where the weights come from
    usage = ServerContext(home, PlatformSettings()).usage.summary()
    assert usage["requests"] == 1 and usage["by_location"]["vps"]["requests"] == 1


def test_streaming_chat(home: Home, keys: dict[str, str]) -> None:
    body = {**QUESTION, "stream": True, "model": "asble-pro"}
    with _client(home).stream("POST", "/v1/chat/completions", json=body, headers=_auth(keys["chat"])) as response:
        assert response.status_code == 200 and response.headers["x-asble-location"] == "vps"
        response.read()
    events = _sse(response)
    assert events[-1] == "[DONE]"
    first, final = events[0], events[-2]
    assert first["choices"][0]["delta"]["role"] == "assistant" and first["asble"]["route"]["location"] == "vps"
    assert final["choices"][0]["finish_reason"] in ("stop", "length") and final["usage"]["completion_tokens"] <= 4


def test_thinking_model_with_reasoning_switched_off(home: Home, keys: dict[str, str]) -> None:
    body = {**QUESTION, "model": "qwen3-1.7b", "asble": {"think": False}}
    response = _client(home).post("/v1/chat/completions", json=body, headers=_auth(keys["chat"]))
    assert response.status_code == 200, response.text
    assert response.json()["asble"]["route"]["step"] == "selected"


def test_unsupported_and_invalid_requests(home: Home, keys: dict[str, str]) -> None:
    client, auth = _client(home), _auth(keys["chat"])
    cases = [({**QUESTION, "tools": [{"type": "function"}]}, "must be {\"type\": \"function\""),
             ({**QUESTION, "n": 2}, "n must be 1"),
             ({**QUESTION, "max_tokens": 10**6}, "server limit"),
             ({**QUESTION, "asble": {"unknown": 1}}, "invalid request"),
             ({"messages": []}, "1..")]
    for body, text in cases:
        response = client.post("/v1/chat/completions", json=body, headers=auth)
        assert response.status_code == 400 and text in response.json()["error"]["message"], (body, response.text)


def test_refused_requests_count_as_errors_once(home: Home, keys: dict[str, str]) -> None:
    client, auth = _client(home), _auth(keys["chat"])

    def counts() -> tuple[int, int]:
        server = client.get("/api/v1/server/metrics", headers=auth).json()["server"]
        return server["requests"], server["errors"]

    assert counts() == (0, 0)
    assert client.post("/v1/chat/completions", json={**QUESTION, "max_tokens": 10**6}, headers=auth).status_code == 400
    assert client.post("/v1/chat/completions", json={"messages": "not a list"}, headers=auth).status_code == 400
    assert client.post("/v1/chat/completions", json={**QUESTION, "model": "gpt-9"}, headers=auth).status_code == 404
    assert client.post("/v1/completions", json={"prompt": ["a", "b"]}, headers=auth).status_code == 400
    assert counts() == (4, 4)
    assert client.post("/v1/chat/completions", json=QUESTION, headers={}).status_code == 401  # not a request: no key
    assert client.post("/v1/chat/completions", json=QUESTION, headers=auth).status_code == 200
    assert counts() == (5, 4)


def test_a_named_model_that_is_not_installed_is_an_error(home: Home, keys: dict[str, str]) -> None:
    response = _client(home).post("/v1/chat/completions", json={**QUESTION, "model": "qwen3-8b"},
                                  headers=_auth(keys["chat"]))
    assert response.status_code == 503 and "no other model was tried" in response.json()["error"]["message"]
    unknown = _client(home).post("/v1/chat/completions", json={**QUESTION, "model": "gpt-9"},
                                 headers=_auth(keys["chat"]))
    assert unknown.status_code == 404


def test_completions_tokenize_and_usage(home: Home, keys: dict[str, str]) -> None:
    client, auth = _client(home), _auth(keys["chat"])
    completion = client.post("/v1/completions", json={"prompt": "Once upon", "max_tokens": 3, "temperature": 0},
                             headers=auth)
    assert completion.status_code == 200, completion.text
    assert completion.json()["object"] == "text_completion" and completion.json()["asble"]["route"]["location"] == "vps"
    tokens = client.post("/v1/tokenize", json={"text": "hello world", "model": "medium"}, headers=auth)
    assert tokens.status_code == 200 and tokens.json()["count"] == len(tokens.json()["tokens"]) > 0
    usage = client.get("/v1/usage", headers=auth).json()
    assert usage["requests"] >= 1 and "by_key" not in usage and usage["external_budget"]["spent_usd"] == 0
    assert client.get("/v1/usage?all_keys=true", headers=auth).status_code == 403
    assert "by_key" in client.get("/v1/usage?all_keys=true", headers=_auth(keys["admin"])).json()
    assert client.get("/v1/usage?month=2026-13x", headers=auth).status_code == 400


# ---------------------------------------------------------------------------------- server endpoints
def test_server_endpoints(home: Home, keys: dict[str, str]) -> None:
    client, chat, admin = _client(home), _auth(keys["chat"]), _auth(keys["admin"])
    status = client.get("/api/v1/server/status", headers=chat).json()
    assert status["selected_profile"] == "pro" and status["external_routing"]["enabled"] is False
    assert "limits" not in status and "home" not in status  # admin only
    assert "limits" in client.get("/api/v1/server/status", headers=admin).json()
    models = client.get("/api/v1/server/models", headers=chat).json()["models"]
    assert models and all("path" not in m for m in models)
    assert any(m["name"] == "qwen2.5-1.5b" and m["publisher"] for m in models)
    profiles = client.get("/api/v1/server/profiles", headers=chat).json()
    pro = next(p for p in profiles["profiles"] if p["profile"] == "pro")
    assert pro["installed"] is True and pro["inference"] == "VPS-hosted"
    storage = client.get("/api/v1/server/storage", headers=chat).json()
    assert storage["parts"]["models"] > 0 and "home" not in storage
    training = client.get("/api/v1/server/training", headers=chat).json()
    assert training["lock"]["message"].startswith("TRAINING LOCKED") and "read-only" in training["note"]
    metrics = client.get("/api/v1/server/metrics", headers=chat).json()
    assert metrics["cpu"]["cores"] >= 1 and metrics["server"]["requests"] >= 0
    explain = client.post("/api/v1/router/explain", json={"messages": [{"role": "user", "content": "hi"}]},
                          headers=chat).json()
    assert explain["decision"]["model"] == "qwen2.5-1.5b" and "nothing was generated" in explain["note"]


def test_admin_load_unload_and_profile(home: Home, keys: dict[str, str]) -> None:
    client, admin = _client(home), _auth(keys["admin"])
    loaded = client.post("/api/v1/server/models/load", json={"model": "medium", "context": 512}, headers=admin)
    assert loaded.status_code == 200, loaded.text
    assert loaded.json()["loaded"]["model"] == "qwen2.5-1.5b" and loaded.json()["loaded"]["context"] <= 512
    assert client.post("/api/v1/server/models/unload", headers=admin).json() == {"unloaded": True}
    assert client.post("/api/v1/server/profile", json={"profile": "max"}, headers=admin).json()["selected"] == "max"
    assert ProfileStore(home).selected_name() == "max"
    assert client.post("/api/v1/server/profile", json={"profile": "nope"}, headers=admin).status_code == 404
    events = [e["event"] for e in client.get("/api/v1/server/audit", headers=admin).json()["events"]]
    assert {"admin_load", "model_loaded", "admin_unload", "profile_selected"} <= set(events)


# ---------------------------------------------------------------------------------- external
def _external_setup(home: Home) -> None:
    ProfileStore(home).create("cloud", "qwen3-8b", external=["endpoint:office/big-model"])
    providers = ProviderStore(home)
    providers.save(ProviderConfig(name="office", base_url="https://llm.example.org/v1", price_in_per_mtok=1.0,
                                  price_out_per_mtok=2.0))
    providers.set_token("office", "office-token")
    RouterStore(home).update(external_enabled=True, monthly_budget_usd=1.0)


def _provider(requests: list[dict[str, Any]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append({"url": str(request.url), "auth": request.headers.get("authorization"), "body": body})
        if body.get("stream"):
            chunks = [{"choices": [{"delta": {"content": "Hi"}, "finish_reason": None}]},
                      {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 1}}]
            return httpx.Response(200, text="".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")
        return httpx.Response(200, json={"model": body["model"], "usage": {"prompt_tokens": 7, "completion_tokens": 1},
                                         "choices": [{"message": {"role": "assistant", "content": "Hi"},
                                                      "finish_reason": "stop"}]})

    return httpx.MockTransport(handler)


def test_every_external_answer_names_its_provider_and_records_its_estimate(home: Home, keys: dict[str, str]) -> None:
    _external_setup(home)
    sent: list[dict[str, Any]] = []
    client, auth = _client(home, transport=_provider(sent)), _auth(keys["chat"])
    body = {**QUESTION, "model": "asble-cloud", "asble": {"allow_external": True}}
    answer = client.post("/v1/chat/completions", json=body, headers=auth)
    assert answer.status_code == 200, answer.text
    # in the headers too, for clients that never read the asble field
    assert answer.headers["x-asble-location"] == "external" and answer.headers["x-asble-provider"] == "office"
    assert "sent to office (llm.example.org)" in answer.json()["asble"]["privacy"]
    estimate = answer.json()["asble"]["route"]["estimated_cost_usd"]
    assert isinstance(estimate, float) and estimate > 0
    with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True}, headers=auth) as stream:
        stream.read()
    assert stream.headers["x-asble-location"] == "external" and stream.headers["x-asble-provider"] == "office"
    assert "sent to office" in _sse(stream)[0]["asble"]["privacy"]
    local = client.post("/v1/chat/completions", json=QUESTION, headers=auth)  # answered by this server
    assert local.status_code == 200 and "x-asble-provider" not in local.headers and "privacy" not in local.json()["asble"]
    usage = ServerContext(home, PlatformSettings()).usage
    rows = usage.records()
    external = [r for r in rows if r["location"] == "external"]
    assert len(external) == 2 and len(sent) == 2
    # the estimate made before sending, next to the cost charged from the provider's own token counts
    assert all(r["estimated_cost_usd"] == pytest.approx(estimate) for r in external)
    assert all(r["cost_usd"] == pytest.approx((7 * 1.0 + 1 * 2.0) / 1e6) for r in external)
    assert all("estimated_cost_usd" not in r for r in rows if r["location"] != "external")
    summary = usage.summary()
    assert summary["estimated_requests"] == 2 and summary["estimated_cost_usd"] == pytest.approx(2 * estimate, abs=1e-6)
    assert summary["by_provider"]["office"]["estimated_cost_usd"] == pytest.approx(2 * estimate, abs=1e-6)
    assert "estimated_cost_usd" not in summary["by_provider"]["this server"]


def test_external_answers_need_consent_and_are_labelled(home: Home, keys: dict[str, str]) -> None:
    _external_setup(home)
    sent: list[dict[str, Any]] = []
    client, auth = _client(home, transport=_provider(sent)), _auth(keys["chat"])
    body = {**QUESTION, "model": "asble-cloud"}
    refused = client.post("/v1/chat/completions", json=body, headers=auth)
    assert refused.status_code == 503 and "did not allow" in refused.json()["error"]["message"] and not sent
    allowed = client.post("/v1/chat/completions", json={**body, "asble": {"allow_external": True}}, headers=auth)
    assert allowed.status_code == 200, allowed.text
    data = allowed.json()
    route = data["asble"]["route"]
    assert route["location"] == "external" and route["provider"] == "office" and route["billable"] is True
    assert "outside this server" in data["asble"]["privacy"]
    assert data["choices"][0]["message"]["content"] == "Hi"
    assert sent[0]["url"] == "https://llm.example.org/v1/chat/completions" and sent[0]["auth"] == "Bearer office-token"
    assert sent[0]["body"]["model"] == "big-model"
    spent = ServerContext(home, PlatformSettings()).usage.spent_usd()
    assert spent == pytest.approx((7 * 1.0 + 1 * 2.0) / 1e6)
    with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True, "asble": {"allow_external": True}},
                       headers=auth) as stream:
        stream.read()
    events = _sse(stream)
    assert events[0]["asble"]["route"]["location"] == "external" and events[-1] == "[DONE]"
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events[1:-1] if e != "[DONE]" and e["choices"])
    assert events[-2]["usage"]["prompt_tokens"] == 7
    models = [m["id"] for m in client.get("/v1/models", headers=auth).json()["data"]]
    assert "endpoint:office/big-model" in models
    providers = client.get("/api/v1/server/providers", headers=_auth(keys["admin"])).json()
    assert "office-token" not in json.dumps(providers)
    RouterStore(home).set_kill_switch(True)
    stopped = client.post("/v1/chat/completions", json={**body, "asble": {"allow_external": True}}, headers=auth)
    assert stopped.status_code == 503 and "kill switch" in stopped.json()["error"]["message"]


# ---------------------------------------------------------------------------------- settings and service
def test_settings_refuse_public_binds_and_typos(home: Home) -> None:
    with pytest.raises(PlatformError, match="expose"):
        load_settings(home, host="0.0.0.0")
    assert load_settings(home, host="0.0.0.0", allow_public_bind=True).host == "0.0.0.0"
    home.server_settings_path.parent.mkdir(parents=True, exist_ok=True)
    home.server_settings_path.write_text('{"prot": 1}', encoding="utf-8")
    with pytest.raises(PlatformError, match="unknown"):
        load_settings(home)
    with pytest.raises(PlatformError, match="cors"):
        PlatformSettings(cors_origins=["*"]).validate()


def test_server_refuses_to_start_without_a_key(home: Home) -> None:
    from foundation_model.services.serverctl import run_server

    with pytest.raises(PlatformError, match="no API key"):
        run_server(home)


def test_systemd_unit_is_hardened_and_holds_no_secret() -> None:
    from pathlib import Path

    from foundation_model.services.serverctl import systemd_unit

    unit = systemd_unit(launcher="/usr/local/bin/asble", home=Path("/opt/asble"))
    for line in ("User=asble", "ExecStart=/usr/local/bin/asble server start", "Restart=always", "MemoryMax=6G",
                 "NoNewPrivileges=yes", "ProtectSystem=strict", "ReadWritePaths=/opt/asble", "ProtectHome=yes",
                 "CapabilityBoundingSet=", "Environment=ASBLE_HOME=/opt/asble"):
        assert line in unit.splitlines(), line
    assert "asb_" not in unit and "TOKEN" not in unit
    assert "MemoryMax=6144M" in systemd_unit(launcher="/opt/asble/venv/bin/asble", home=Path("/opt/asble"),
                                              memory_max="6144M").splitlines()
    for bad in ({"memory_max": "6G\nExecStartPre=/bin/sh"}, {"memory_max": "lots"}, {"user": "root\nUser=x"},
                {"launcher": "asble"}, {"launcher": "/usr/bin/asble --debug"}):
        with pytest.raises(PlatformError):
            systemd_unit(**{"launcher": "/usr/local/bin/asble", "home": Path("/opt/asble"), **bad})


def test_a_real_server_on_loopback(home: Home, keys: dict[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    """The actual uvicorn server, over a real loopback socket."""
    import socket
    import threading
    import time

    import uvicorn

    from foundation_model.app.cli import main
    from foundation_model.services.serverctl import health, port_free, ready, uvicorn_config

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ctx = ServerContext(home, PlatformSettings(port=port, preload=False))
    server = uvicorn.Server(uvicorn_config(create_server_app(ctx), "127.0.0.1", port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        url = f"http://127.0.0.1:{port}"
        assert not port_free("127.0.0.1", port)
        assert health(url)["status"] == "ok"
        assert ready(url) is False  # no preload: nothing is loaded before the first request
        assert main(["server", "health", "--url", url, "--wait-ready", "0"]) == 1
        response = httpx.post(f"{url}/v1/chat/completions", json=QUESTION, headers=_auth(keys["chat"]), timeout=60)
        assert response.status_code == 200 and response.headers["x-request-id"]
        assert "server" not in {k.lower() for k in response.headers}  # no server banner
        assert ready(url) is True
        capsys.readouterr()
        assert main(["server", "health", "--url", url, "--wait-ready", "30", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["ready"] is True
        assert main(["server", "health", "--url", url, "--wait-ready", "-1"]) == 1
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    with pytest.raises(PlatformError, match="no answer"):
        health(f"http://127.0.0.1:{port}", timeout=1)
    with pytest.raises(PlatformError, match="no answer"):
        ready(f"http://127.0.0.1:{port}", timeout=1)


def test_ready_reports_a_server_older_than_the_endpoint() -> None:
    import http.server
    import threading

    from foundation_model.services.serverctl import ready

    class _Older(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # the name http.server calls
            self.send_response(404)
            self.end_headers()

        def log_message(self, *_args: Any) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _Older)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert ready(f"http://127.0.0.1:{server.server_port}") is None
    finally:
        server.shutdown()
        server.server_close()
