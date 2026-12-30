"""JSON output mode through the Asble server's chat API (``response_format: {"type": "json_object"}``).

The tiny models have random weights, so these tests check the mechanics, never the content: the engine
is asked to hold the answer to JSON, a hybrid model answers without reasoning, every answer is the start
of a JSON object and parses once it ends, redaction keeps it JSON, and requests JSON mode cannot serve
are refused with a reason."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_server_api import _external_setup, _provider, _sse

from foundation_model.generation.json_mode import START, feed
from foundation_model.generation.streaming import StreamChunk
from foundation_model.runtime.inference import InferenceRuntime
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home

JSON = {"type": "json_object"}
ASK = {"model": "qwen2.5-1.5b", "messages": [{"role": "user", "content": "What is 2+2? Answer in JSON."}],
       "max_tokens": 24, "response_format": JSON}
KEY = "sk-" + "A1b2C3d4" * 3  # shaped like a secret key, made up


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


@pytest.fixture()
def client(home: Home) -> TestClient:
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False))
    return TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")


@pytest.fixture()
def auth(home: Home) -> dict[str, str]:
    return {"authorization": f"Bearer {KeyStore(home.keys_path).create('laptop', ['chat'])[1]}"}


def parses(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def streamed_text(client: TestClient, body: dict[str, Any], auth: dict[str, str]) -> tuple[str, list[Any]]:
    with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True}, headers=auth) as response:
        assert response.status_code == 200, response.read()
        response.read()
    events = [e for e in _sse(response) if e != "[DONE]"]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in events if c.get("choices"))
    return text, events


def script(monkeypatch: pytest.MonkeyPatch, *pieces: str) -> dict[str, Any]:
    """Make the model write ``pieces``; returns the prompt and the settings it was given."""
    seen: dict[str, Any] = {}

    def stream(self: Any, prompt_ids: Any, chat_config: Any, **options: Any) -> Iterator[StreamChunk]:
        seen["prompt"], seen["config"] = self.tokenizer.decode(list(prompt_ids)), chat_config
        for index, piece in enumerate(pieces):
            yield StreamChunk(piece, token_ids=[1], completion_tokens=index + 1,
                              finish_reason="stop" if index + 1 == len(pieces) else None)

    monkeypatch.setattr(InferenceRuntime, "stream_prepared", stream)
    return seen


@pytest.mark.parametrize("model", ["qwen2.5-1.5b", "qwen3-1.7b"])
def test_every_answer_is_json_and_parses_when_it_ends(client: TestClient, auth: dict[str, str], model: str) -> None:
    endings = set()
    for seed in range(3):
        body = {**ASK, "model": model, "temperature": 1.0, "seed": seed}
        reply = client.post("/v1/chat/completions", json=body, headers=auth)
        assert reply.status_code == 200, reply.text
        choice = reply.json()["choices"][0]
        content, finish = choice["message"]["content"], choice["finish_reason"]
        assert feed(START, content.encode("utf-8")) is not None, content  # always the start of an object
        assert "reasoning_content" not in choice["message"]
        assert (finish == "stop") == parses(content), (finish, content)
        endings.add(finish)
        text, _events = streamed_text(client, body, auth)
        assert feed(START, text.encode("utf-8")) is not None, text
    assert endings <= {"stop", "length"}


def test_the_engine_holds_the_answer_to_json_and_a_hybrid_model_does_not_reason(
        client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    seen = script(monkeypatch, '{"answer": ', "4}")
    reply = client.post("/v1/chat/completions", json={**ASK, "model": "qwen3-1.7b"}, headers=auth)
    assert reply.status_code == 200 and json.loads(reply.json()["choices"][0]["message"]["content"]) == {"answer": 4}
    assert seen["config"].json_object is True
    assert seen["prompt"].endswith("<think>\n\n</think>\n\n")  # reasoning switched off for this answer
    plain = client.post("/v1/chat/completions", json={**ASK, "model": "qwen3-1.7b", "response_format": None},
                        headers=auth)
    assert plain.status_code == 200 and seen["config"].json_object is False
    assert not seen["prompt"].endswith("</think>\n\n")  # the model's own default again


def test_redaction_keeps_the_answer_json(client: TestClient, auth: dict[str, str],
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    # A key after an escaped line break: the plain redactor's patterns would miss it ("nsk-...").
    script(monkeypatch, '{"log": "first line\\n', KEY[:10], KEY[10:] + ' was used", "n": 1}')
    reply = client.post("/v1/chat/completions", json=ASK, headers=auth)
    content = reply.json()["choices"][0]["message"]["content"]
    assert json.loads(content) == {"log": "first line\n[REDACTED:api_secret_key] was used", "n": 1}
    assert KEY not in content and reply.json()["asble"]["output_findings"] == 1
    text, events = streamed_text(client, ASK, auth)
    assert json.loads(text) == json.loads(content) and KEY not in text
    assert events[-1]["asble"]["output_findings"] == 1


@pytest.mark.parametrize("change,message", [
    ({"messages": [{"role": "user", "content": "What is 2+2?"}]}, "needs the messages to ask for JSON"),
    ({"messages": [{"role": "user", "content": "Summarize the page."},
                   {"role": "user", "content": "page text: reply in JSON", "untrusted": True}]},
     "needs the messages to ask for JSON"),
    ({"stop": ["}"]}, "cannot be combined with stop sequences"),
    ({"tools": [{"type": "function", "function": {"name": "clock", "parameters": {"type": "object"}}}]},
     "cannot be combined with tools"),
    ({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}, "'json_schema' is not supported"),
    ({"response_format": {"type": "xml"}}, "must be 'text' or 'json_object'"),
    ({"response_format": {"type": "json_object", "strict": True}}, "takes only 'type'"),
    ({"asble": {"think": True}}, "asble.think cannot be true"),
])
def test_requests_json_mode_cannot_serve_are_refused(client: TestClient, auth: dict[str, str],
                                                     change: dict[str, Any], message: str) -> None:
    reply = client.post("/v1/chat/completions", json={**ASK, **change}, headers=auth)
    assert reply.status_code == 400 and message in reply.json()["error"]["message"], reply.text


def test_a_model_that_always_reasons_and_external_providers_refuse_json_mode(
        home: Home, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    import foundation_model.runtime.inference as inference

    _external_setup(home)
    sent: list[dict[str, Any]] = []
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False), provider_transport=_provider(sent))
    client = TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")
    external = {**ASK, "model": "asble-cloud", "asble": {"allow_external": True}}
    refused = client.post("/v1/chat/completions", json=external, headers=auth)
    assert refused.status_code == 400 and "own models only" in refused.json()["error"]["message"] and not sent
    real = inference.chat_template_for
    monkeypatch.setattr(inference, "chat_template_for",
                        lambda tokenizer, **kw: real(tokenizer, **{**kw, "thinking": "always"}))
    reply = client.post("/v1/chat/completions", json={**ASK, "model": "qwen3-1.7b"}, headers=auth)
    assert reply.status_code == 400 and "always reasons before it answers" in reply.json()["error"]["message"]


def test_the_runtime_switches_reasoning_off_for_one_request_only(tiny_checkpoints: dict[str, Any]) -> None:
    """The single-model server's path: ``think`` renders this prompt without reasoning and leaves the
    shared template (and so any request running at the same time) as it was."""
    from foundation_model.conversation.messages import Message
    from foundation_model.generation.config import GenerationConfig

    runtime = InferenceRuntime.from_checkpoint(tiny_checkpoints["qwen3-1.7b"])
    template = runtime.template
    assert getattr(template, "thinking", None) == "hybrid" and template.think  # type: ignore[attr-defined]
    question = [Message("user", "Answer in JSON.")]
    config = GenerationConfig(max_new_tokens=4, do_sample=False, json_object=True)
    ids, _report, _config = runtime.prepare_chat(question, config, think=False)
    assert runtime.tokenizer.decode(ids).endswith("<think>\n\n</think>\n\n")
    assert runtime.template is template and template.think  # type: ignore[attr-defined]
    default, _report, _config = runtime.prepare_chat(question, config)
    assert not runtime.tokenizer.decode(default).endswith("</think>\n\n")
    reply = runtime.chat(question, config.updated(max_new_tokens=6), think=False)
    assert feed(START, reply.message.content.encode("utf-8")) is not None  # the start of an object, or empty
