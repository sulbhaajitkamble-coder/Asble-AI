"""GET /metrics in the Prometheus text format, and the read-only ``metrics`` key scope (MONITOR-007)."""

from __future__ import annotations

import re
from typing import Any

import pytest
from fastapi.testclient import TestClient

from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.audit import AuditLog
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.prometheus import CONTENT_TYPE, escape_label, render

QUESTION = {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 4, "temperature": 0}
_NAME = r"[a-zA-Z_:][a-zA-Z0-9_:]*"
_LABELS = r'\{[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\\n]|\\["\\n])*"(?:,[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\\n]|\\["\\n])*")*\}'
_SAMPLE = re.compile(rf"({_NAME})(?:{_LABELS})? (-?[0-9.]+(?:e[+-]?[0-9]+)?|NaN|[+-]Inf)")
_HELP = re.compile(rf"# HELP ({_NAME}) \S.*")
_TYPE = re.compile(rf"# TYPE ({_NAME}) (counter|gauge)")


def parse(text: str) -> dict[str, list[str]]:
    """Check every line against the text format, and that each metric's lines form one group."""
    assert text.endswith("\n")
    families: dict[str, list[str]] = {}
    order: list[str] = []
    for line in text.splitlines():
        for pattern in (_HELP, _TYPE, _SAMPLE):
            match = pattern.fullmatch(line)
            if match:
                break
        else:
            raise AssertionError(f"not in the Prometheus text format: {line!r}")
        name = match.group(1)
        if not order or order[-1] != name:
            assert name not in families, f"the lines of {name} are not together"
            order.append(name)
        families.setdefault(name, []).append(line)
    for name, lines in families.items():
        assert lines[0].startswith(f"# HELP {name} ") and lines[1].startswith(f"# TYPE {name} "), name
        assert all(not line.startswith("#") for line in lines[2:]), name
    return families


def test_render_groups_metrics_escapes_labels_and_leaves_unknowns_out() -> None:
    metrics = {"cpu": {"percent": None, "cores": 4}, "memory": {"total_bytes": 8 * 2**30, "available_bytes": None},
               "server": {"uptime_seconds": 12, "requests": 3, "errors": 1, "external_requests": 0,
                          "error_responses": {"401": 2, "503": 1},
                          "model": {"loaded": True, "model": 'odd"name\\x', "precision": "int8", "busy": False,
                                    "waiting": 0, "peak_waiting": 2, "max_waiting": 16, "requests_served": 3,
                                    "last_load": {"model": "qwen3-0.6b", "seconds": 3.5}},
                          "latency": [
                              {"profile": "light", "model": "qwen3-0.6b", "answers": 2,
                               "total_seconds": {"median": 1.5, "p90": 2.0},
                               "first_token_seconds": {"median": 0.25, "p90": 0.5, "answers": 2}},
                              {"profile": "pro", "model": "qwen2.5-1.5b", "answers": 1,
                               "total_seconds": {"median": 4.0, "p90": 4.0}, "first_token_seconds": None}]}}
    text = render(metrics, counters={"prompt_tokens": 40, "writing_seconds": 1.25})
    families = parse(text)
    assert "asble_cpu_percent" not in families and "asble_memory_available_bytes" not in families  # unknown here
    assert "asble_cpu_cores 4" in families["asble_cpu_cores"] and "asble_completion_tokens_total" not in families
    assert families["asble_error_responses_total"][2:] == ['asble_error_responses_total{code="401"} 2',
                                                           'asble_error_responses_total{code="503"} 1']
    assert families["asble_model_info"][2] == 'asble_model_info{model="odd\\"name\\\\x",precision="int8",adapter="false"} 1'
    assert "asble_model_loaded 1" in families["asble_model_loaded"] and "asble_model_busy 0" in families["asble_model_busy"]
    assert families["asble_answer_seconds"][2:] == [
        'asble_answer_seconds{profile="light",model="qwen3-0.6b",quantile="0.5"} 1.5',
        'asble_answer_seconds{profile="light",model="qwen3-0.6b",quantile="0.9"} 2.0',
        'asble_answer_seconds{profile="pro",model="qwen2.5-1.5b",quantile="0.5"} 4.0',
        'asble_answer_seconds{profile="pro",model="qwen2.5-1.5b",quantile="0.9"} 4.0']
    assert len(families["asble_first_token_seconds"]) == 4  # the raw-completion profile has none
    assert "asble_writing_seconds_total 1.25" in families["asble_writing_seconds_total"]
    assert escape_label("a\nb") == "a\\nb"
    empty = parse(render({}))  # an empty answer still says the server is up
    assert empty["asble_up"][2] == "asble_up 1" and empty["asble_model_loaded"][2] == "asble_model_loaded 0"


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


def test_metrics_need_a_key_and_a_metrics_key_can_only_read_metrics(home: Home) -> None:
    store = KeyStore(home.keys_path)
    chat = {"authorization": f"Bearer {store.create('laptop', ['chat'])[1]}"}
    watcher = {"authorization": f"Bearer {store.create('prometheus', ['metrics'])[1]}"}
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False))
    client = TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")
    assert client.get("/metrics").status_code == 401
    assert client.post("/v1/chat/completions", json=QUESTION, headers=chat).status_code == 200
    response = client.get("/metrics", headers=watcher)
    assert response.status_code == 200 and response.headers["content-type"] == CONTENT_TYPE
    families = parse(response.text)
    assert "asble_requests_total 1" in families["asble_requests_total"]
    assert 'asble_model_info{model="qwen2.5-1.5b",precision="bf16",adapter="false"} 1' in families["asble_model_info"]
    assert any(line.startswith('asble_first_token_seconds{profile="pro",model="qwen2.5-1.5b",quantile="0.9"} ')
               for line in families["asble_first_token_seconds"])
    assert any(line.startswith("asble_model_last_load_seconds") for line in families["asble_model_last_load_seconds"])
    assert client.get("/metrics", headers=chat).status_code == 200  # a chat key may read them too
    assert client.get("/api/v1/server/metrics", headers=watcher).json()["server"]["requests"] == 1
    refused = client.post("/v1/chat/completions", json=QUESTION, headers=watcher)
    assert refused.status_code == 403 and refused.json()["error"]["message"] == "this key does not have the chat scope"
    assert client.get("/v1/models", headers=watcher).status_code == 403
    assert client.get("/api/v1/server/audit", headers=watcher).status_code == 403
    denied = [e for e in AuditLog(home.audit_dir).tail(20) if e["event"] == "scope_denied"]
    assert [(e["path"], e["scope"], e["key_name"]) for e in denied] == [
        ("/v1/chat/completions", "chat", "prometheus"), ("/v1/models", "chat", "prometheus"),
        ("/api/v1/server/audit", "admin", "prometheus")]
    with pytest.raises(PlatformError, match="scopes must be among chat, admin, metrics"):
        store.create("wrong", ["metric"])
