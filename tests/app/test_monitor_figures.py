"""The server's monitor figures: error answers by status code, the queue, the last load time, and
latency per profile (MONITOR-010, -011, -012, -015).

Answers come from the suite's tiny random-weight models; the times are measured, so the tests
check how they relate (never what they are)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from foundation_model.app.groups import _load_text, _monitor_text
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.manager import ModelManager
from foundation_model.services.monitor import LatencyStats, percentile
from foundation_model.services.paths import Home

QUESTION = {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 4, "temperature": 0}


def test_percentiles_and_latency_stats() -> None:
    assert percentile([5.0, 1.0, 3.0], 0.5) == 3.0 and percentile([4.0], 0.9) == 4.0
    assert percentile([float(n) for n in range(1, 11)], 0.9) == 9.0 and percentile([2.0, 1.0], 0.5) == 1.0
    with pytest.raises(ValueError):
        percentile([], 0.5)
    stats = LatencyStats(keep=3, max_groups=2)
    for total, first in ((1.0, 0.2), (2.0, 0.4), (3.0, 0.6), (4.0, None)):  # the first answer falls out
        stats.record("pro", "qwen2.5-1.5b", total, first)
    assert stats.report() == [{"profile": "pro", "model": "qwen2.5-1.5b", "answers": 3,
                               "total_seconds": {"median": 3.0, "p90": 4.0},
                               "first_token_seconds": {"median": 0.4, "p90": 0.6, "answers": 2}}]
    stats.record("light", "qwen3-0.6b", 0.5)
    assert stats.report()[0]["first_token_seconds"] is None  # raw completions: no first-token time
    stats.record("max", "qwen3-4b", 9.0, 2.0)  # a third pair: the one answered longest ago goes
    assert [row["profile"] for row in stats.report()] == ["light", "max"]
    stats.record("light", "qwen3-0.6b", -1.0, -1.0)  # a clock step back is not a negative time
    assert stats.report()[0]["total_seconds"]["median"] == 0.0


class _Runtime:
    max_seq_len = 2048


class _Model:
    def __init__(self) -> None:
        self.adapter, self.precision, self.weights_bytes, self.runtime = None, "bf16", 1000, _Runtime()


def test_the_manager_keeps_the_last_load_and_the_most_waiting(tiny_store: Any) -> None:
    manager = ModelManager(tiny_store, loader=lambda installed, **_: _Model())
    medium = tiny_store.get("qwen2.5-1.5b")
    assert manager.status()["last_load"] is None and manager.status()["peak_waiting"] == 0
    holding, release = threading.Event(), threading.Event()

    def hold() -> None:
        with manager.use(medium, adapter=False, context=1024):
            holding.set()
            release.wait(10)

    def wait_turn() -> None:
        with manager.use(medium, adapter=False, context=1024):
            pass

    threads = [threading.Thread(target=hold)]
    threads[0].start()
    assert holding.wait(10)
    threads += [threading.Thread(target=wait_turn) for _ in range(2)]
    for thread in threads[1:]:
        thread.start()
    deadline = time.monotonic() + 10
    while manager.status()["waiting"] < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    busy = manager.status()
    assert busy["waiting"] == 2 and busy["busy"] is True and busy["max_waiting"] == 16
    release.set()
    for thread in threads:
        thread.join(10)
    after = manager.status()
    assert after["waiting"] == 0 and after["peak_waiting"] == 2 and after["requests_served"] == 3
    last = after["last_load"]
    assert last["model"] == "qwen2.5-1.5b" and last["seconds"] == after["load_seconds"] and last["adapter"] is False
    assert manager.unload() is True
    unloaded = manager.status()
    assert unloaded["loaded"] is False and unloaded["last_load"] == last  # kept after the unload
    assert _load_text(unloaded) == f" (the last load: qwen2.5-1.5b, {last['seconds']} s)"
    assert _load_text({"model": "qwen3-0.6b", "load_seconds": 1.5}) == " · loaded in 1.5 s"


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


def _server(home: Home, **settings: Any) -> tuple[TestClient, ServerContext, dict[str, str]]:
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False, **settings))
    key = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    client = TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000", raise_server_exceptions=False)
    return client, ctx, {"authorization": f"Bearer {key}"}


def test_error_answers_are_counted_by_status(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    client, ctx, auth = _server(home, max_request_bytes=2000)
    assert client.get("/api/v1/server/metrics", headers=auth).json()["server"]["error_responses"] == {}
    assert client.get("/v1/models", headers={"host": "evil.example"}).status_code == 400  # refused by a middleware
    assert client.get("/ready").status_code == 503 and client.get("/health").status_code == 200  # probes: not counted
    assert client.get("/v1/models", headers={"authorization": "Bearer asb_" + "w" * 43}).status_code == 401
    assert client.get("/v1/nothing-here", headers=auth).status_code == 404
    huge = {"messages": [{"role": "user", "content": "x" * 5000}]}
    assert client.post("/v1/chat/completions", json=huge, headers=auth).status_code == 413
    monkeypatch.setattr(ctx.manager, "status", lambda: 1 / 0)  # an unexpected error: Starlette's own 500
    assert client.get("/api/v1/server/status", headers=auth).status_code == 500
    monkeypatch.undo()
    expected = {"400": 1, "401": 1, "404": 1, "413": 1, "500": 1}
    metrics = client.get("/api/v1/server/metrics", headers=auth).json()
    assert metrics["server"]["error_responses"] == expected
    assert client.get("/api/v1/server/status", headers=auth).json()["error_responses"] == expected
    text = _monitor_text({**metrics, "source": "test"})
    assert ("errors   400 Bad Request ×1 · 401 Unauthorized ×1 · 404 Not Found ×1 · 413 Content Too Large ×1 · "
            "500 Internal Server Error ×1") in text or "413 Request Entity Too Large ×1" in text


def test_latency_queue_and_load_time_in_the_metrics(home: Home) -> None:
    client, _ctx, auth = _server(home)
    started = time.monotonic()
    assert client.post("/v1/chat/completions", json=QUESTION, headers=auth).status_code == 200
    with client.stream("POST", "/v1/chat/completions", json={**QUESTION, "stream": True, "model": "asble-pro"},
                       headers=auth) as response:
        assert response.status_code == 200
        response.read()
    assert client.post("/v1/completions", json={"prompt": "Once upon", "max_tokens": 3, "temperature": 0},
                       headers=auth).status_code == 200
    elapsed = time.monotonic() - started
    server = client.get("/api/v1/server/metrics", headers=auth).json()["server"]
    [row] = server["latency"]
    assert row["profile"] == "pro" and row["model"] == "qwen2.5-1.5b" and row["answers"] == 3
    first, total = row["first_token_seconds"], row["total_seconds"]
    assert first["answers"] == 2  # the raw completion has no first-token time
    assert 0 <= first["median"] <= first["p90"] <= elapsed and 0 < total["median"] <= total["p90"] <= elapsed
    model = server["model"]
    assert model["last_load"]["model"] == "qwen2.5-1.5b" and model["last_load"]["seconds"] == model["load_seconds"]
    assert model["waiting"] == 0 and model["peak_waiting"] == 0 and model["busy"] is False
    text = _monitor_text({"source": "test", "server": server})
    assert f"loaded in {model['load_seconds']} s" in text and "queue    idle · 0 waiting (most at once 0" in text
    assert "latency  from each request's arrival" in text
    assert (f"  pro      qwen2.5-1.5b: first token {first['median']} s, whole answer {total['median']} s "
            f"(median of 3); 90% within {first['p90']} s and {total['p90']} s") in text


def test_the_monitor_reads_an_older_server() -> None:
    old = {"source": "test", "server": {"uptime_seconds": 5, "requests": 1, "errors": 0, "external_requests": 0,
                                        "model": {"model": "qwen3-0.6b", "precision": "bf16", "context": 4096}}}
    text = _monitor_text(old)
    assert "model    qwen3-0.6b · bf16 · context 4096" in text
    assert "errors   " not in text and "queue" not in text and "latency" not in text
    fresh = {"source": "test", "server": {**old["server"], "error_responses": {}}}
    assert "errors   none since the server started" in _monitor_text(fresh)
