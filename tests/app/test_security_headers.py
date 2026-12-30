"""Every response of the Asble server carries the security headers, exactly once each: answers,
streams, refusals made by the routes, by the request checks in front of them (an unknown host, a
body over the limit) and by the handler of unexpected errors."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home

EXPECTED = {"x-content-type-options": "nosniff", "x-frame-options": "DENY", "referrer-policy": "no-referrer",
            "cache-control": "no-store"}
BASE = "http://127.0.0.1:8000"


def _check(response: Any) -> None:
    for name, value in EXPECTED.items():
        assert response.headers.get_list(name) == [value], (response.request.url.path, response.status_code, name,
                                                              response.headers.get_list(name))


@pytest.fixture()
def setup(tiny_store: Any) -> tuple[TestClient, dict[str, str], dict[str, str]]:
    home = Home(tiny_store.home, store=tiny_store)
    app = create_server_app(ServerContext(home, PlatformSettings(location_label="vps", preload=False)))

    def boom() -> None:
        raise RuntimeError("something unexpected")

    app.add_api_route("/test-only/boom", boom)
    keys = KeyStore(home.keys_path)
    chat = {"authorization": f"Bearer {keys.create('laptop', ['chat'])[1]}"}
    admin = {"authorization": f"Bearer {keys.create('owner', ['admin'])[1]}"}
    return TestClient(app, base_url=BASE, raise_server_exceptions=False), chat, admin


def test_answers_and_refusals_carry_the_headers(setup: tuple[TestClient, dict[str, str], dict[str, str]]) -> None:
    client, chat, admin = setup
    responses = {
        "health": client.get("/health"),
        "not ready": client.get("/ready"),
        "no key": client.get("/v1/models"),
        "wrong key": client.get("/v1/models", headers={"authorization": "Bearer " + "x" * 40}),
        "models": client.get("/v1/models", headers=chat),
        "admin scope": client.post("/api/v1/server/models/unload", headers=chat),
        "admin": client.get("/api/v1/server/status", headers=admin),
        "unknown path": client.get("/no/such/path", headers=chat),
        "bad request": client.post("/v1/chat/completions", json={"messages": "not a list"}, headers=chat),
        "too large": client.post("/v1/chat/completions", content=b"{" + b" " * (2 * 1024 * 1024) + b"}",
                                 headers={**chat, "content-type": "application/json"}),
        "unknown host": client.get("/health", headers={"host": "unknown.example"}),
        "unexpected error": client.get("/test-only/boom"),
    }
    statuses = {name: r.status_code for name, r in responses.items()}
    assert statuses == {"health": 200, "not ready": 503, "no key": 401, "wrong key": 401, "models": 200,
                        "admin scope": 403, "admin": 200, "unknown path": 404, "bad request": 400, "too large": 413,
                        "unknown host": 400, "unexpected error": 500}
    for response in responses.values():
        _check(response)


def test_a_streamed_answer_carries_the_headers(setup: tuple[TestClient, dict[str, str], dict[str, str]]) -> None:
    client, chat, _admin = setup
    body = {"model": "qwen2.5-1.5b", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 3, "stream": True}
    with client.stream("POST", "/v1/chat/completions", json=body, headers=chat) as response:
        assert response.status_code == 200
        response.read()
    assert response.headers["content-type"].startswith("text/event-stream")
    _check(response)
