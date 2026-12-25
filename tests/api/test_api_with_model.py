"""HTTP API with a loaded **random-weights** model (in-process TestClient, loopback only).

Every response must carry ``fm_metadata`` saying the weights are random.  Generated text is
meaningless; where specific output is needed the ``force_tokens`` fixture scripts it.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from fastapi.testclient import TestClient  # noqa: E402

from foundation_model.runtime.inference import InferenceRuntime  # noqa: E402
from foundation_model.serving import ServerSettings  # noqa: E402
from foundation_model.serving.app import create_app  # noqa: E402

LOCAL = "http://localhost"  # loopback Host header, as a local client sends

FAKE_KEY = "AKIA" + "Q" * 16  # synthetic, matches the AWS access-key-id pattern only


@pytest.fixture(scope="module")
def runtime() -> InferenceRuntime:
    return InferenceRuntime.random_init("debug", seed=0)


@pytest.fixture(scope="module")
def client(runtime: InferenceRuntime) -> TestClient:
    return TestClient(create_app(runtime, ServerSettings(max_new_tokens_limit=64, default_max_new_tokens=16)),
                      base_url=LOCAL)


def _events(response) -> list:  # type: ignore[no-untyped-def]
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    payloads = [line[len("data: "):] for line in response.text.splitlines() if line.startswith("data: ")]
    assert payloads[-1] == "[DONE]"
    return [json.loads(p) for p in payloads[:-1]]


def test_models_and_status_report_random_weights(client: TestClient) -> None:
    models = client.get("/v1/models").json()
    assert [m["id"] for m in models["data"]] == ["asble-debug"]
    assert models["data"][0]["fm_metadata"]["weights_status"] == "random_init"
    health = client.get("/health").json()
    assert health["model_loaded"] is True and health["weights_trained"] is False and health["warning"]


def test_completion_is_labelled_random_init(client: TestClient) -> None:
    response = client.post("/v1/completions", json={"prompt": "Hello", "max_tokens": 5, "temperature": 0})
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "text_completion" and body["model"] == "asble-debug"
    assert isinstance(body["choices"][0]["text"], str)
    assert 1 <= body["usage"]["completion_tokens"] <= 5
    meta = body["fm_metadata"]
    assert meta["weights_status"] == "random_init" and meta["weights_trained"] is False and meta["warning"]


def test_chat_completion_is_labelled_random_init(client: TestClient) -> None:
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        "max_tokens": 6, "temperature": 0.7, "seed": 3,
    })
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["fm_metadata"]["weights_status"] == "random_init"
    assert body["fm_metadata"]["context"]["dropped_messages"] == 0


def test_streaming_completion_events(client: TestClient) -> None:
    events = _events(client.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 8, "temperature": 0,
                                                          "stream": True}))
    assert events[0]["fm_metadata"]["weights_status"] == "random_init"
    assert events[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    assert events[-1]["usage"]["completion_tokens"] <= 8
    streamed = "".join(e["choices"][0]["text"] for e in events)
    plain = client.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 8, "temperature": 0}).json()
    assert streamed == plain["choices"][0]["text"]


def test_json_mode_answers_are_json_and_parse_when_they_end(client: TestClient) -> None:
    from foundation_model.generation.json_mode import START, feed

    ask = {"messages": [{"role": "user", "content": "Reply with a JSON object."}], "max_tokens": 24,
           "response_format": {"type": "json_object"}}
    for seed in range(3):
        body = {**ask, "temperature": 1.0, "seed": seed}
        reply = client.post("/v1/chat/completions", json=body)
        assert reply.status_code == 200, reply.text
        choice = reply.json()["choices"][0]
        content = choice["message"]["content"]
        assert feed(START, content.encode("utf-8")) is not None, content  # always the start of an object
        complete = True
        try:
            json.loads(content)
        except ValueError:
            complete = False
        assert (choice["finish_reason"] == "stop") == complete, (choice["finish_reason"], content)
        events = _events(client.post("/v1/chat/completions", json={**body, "stream": True}))
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
        assert text == content  # the same seed, streamed
    for change, message in [({"messages": [{"role": "user", "content": "Hi"}]}, "needs the messages to ask for JSON"),
                            ({"stop": ["}"]}, "cannot be combined with stop sequences")]:
        refused = client.post("/v1/chat/completions", json={**ask, **change})
        assert refused.status_code == 400 and message in refused.json()["error"]["message"]


def test_streaming_chat_events(client: TestClient) -> None:
    events = _events(client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5, "temperature": 0, "stream": True,
    }))
    assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert events[0]["fm_metadata"]["weights_status"] == "random_init"
    assert events[-1]["choices"][0]["finish_reason"] is not None and "usage" in events[-1]


def test_secret_like_output_is_redacted_in_plain_and_streamed_responses(client, runtime, force_tokens) -> None:
    text = f"the key is {FAKE_KEY} ok"
    script = runtime.tokenizer.encode(text, add_bos=False)
    body = {"prompt": "x", "max_tokens": len(script), "temperature": 0}
    with force_tokens(runtime.backend.model, script):
        plain = client.post("/v1/completions", json=body).json()
    with force_tokens(runtime.backend.model, script):
        events = _events(client.post("/v1/completions", json={**body, "stream": True}))
    streamed = "".join(e["choices"][0]["text"] for e in events)
    for output in (plain["choices"][0]["text"], streamed):
        assert FAKE_KEY not in output and "[REDACTED:" in output and output.startswith("the key is ")
    assert plain["fm_metadata"]["output_findings"] == 1
    assert events[-1]["fm_metadata"]["output_findings"] == 1


def test_request_errors_with_a_loaded_model(client: TestClient) -> None:
    wrong_model = client.post("/v1/completions", json={"model": "gpt-x", "prompt": "hi"})
    assert wrong_model.status_code == 404 and wrong_model.json()["error"]["code"] == "model_not_found"
    bare_profile = client.post("/v1/completions", json={"model": "debug", "prompt": "hi", "max_tokens": 1})
    assert bare_profile.status_code == 404  # the served id carries the family name
    for name in ("Asble", "asble", "asble-debug", "ASBLE-DEBUG"):
        named = client.post("/v1/completions", json={"model": name, "prompt": "hi", "max_tokens": 1})
        assert named.status_code == 200 and named.json()["model"] == "asble-debug", name
    too_many = client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 65})
    assert too_many.status_code == 400
    too_long = client.post("/v1/completions", json={"prompt": "x" * 600, "max_tokens": 1})
    assert too_long.status_code == 400 and too_long.json()["error"]["code"] == "context_length_exceeded"
    streamed_batch = client.post("/v1/completions", json={"prompt": ["a", "b"], "stream": True})
    assert streamed_batch.status_code == 400


COMPLETION = {"prompt": "hi", "max_tokens": 1}
CHAT = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
ENDPOINTS = [("/v1/completions", COMPLETION), ("/v1/chat/completions", CHAT)]


@pytest.mark.parametrize("path,base", ENDPOINTS)
@pytest.mark.parametrize("extra", [
    {"n": 2},
    {"logprobs": 5},
    {"logit_bias": {"65": 2.0}},
    {"tools": [{"type": "function", "function": {"name": "f"}}]},
    {"functions": [{"name": "f"}]},
    {"response_format": {"type": "json_schema", "json_schema": {"name": "answer"}}},
    {"stream_options": {"include_usage": True}},
    {"modalities": ["text", "audio"]},
    {"max_new_tokens": 5},  # a misspelt parameter must not be silently ignored
])
def test_unsupported_and_unknown_fields_are_rejected_not_ignored(client: TestClient, path: str, base: dict,
                                                                extra: dict) -> None:
    response = client.post(path, json={**base, **extra})
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["code"] == "unsupported_parameter"
    assert any(name in error["message"] for name in extra) or "not supported" in error["message"]


@pytest.mark.parametrize("path,extra", [
    ("/v1/completions", {"echo": True}),
    ("/v1/completions", {"best_of": 2}),
    ("/v1/completions", {"suffix": "end"}),
    ("/v1/chat/completions", {"tool_choice": "required"}),
    ("/v1/chat/completions", {"tool_choice": {"type": "function", "function": {"name": "f"}}}),
])
def test_endpoint_specific_unsupported_fields(client: TestClient, path: str, extra: dict) -> None:
    base = COMPLETION if path == "/v1/completions" else CHAT
    response = client.post(path, json={**base, **extra})
    assert response.status_code == 400 and response.json()["error"]["code"] == "unsupported_parameter"


@pytest.mark.parametrize("path,base", ENDPOINTS)
def test_fields_without_effect_here_and_null_fields_are_accepted(client: TestClient, path: str, base: dict) -> None:
    no_effect = {"user": "u-1", "metadata": {"k": "v"}, "store": False, "service_tier": "auto",
                 "parallel_tool_calls": False, "functions": None, "stream_options": None}
    response = client.post(path, json={**base, **no_effect})
    assert response.status_code == 200, response.text
    if path == "/v1/chat/completions":
        for choice in ("none", "auto"):
            assert client.post(path, json={**base, "tool_choice": choice}).status_code == 200


def test_image_content_parts_are_rejected_and_history_extras_are_ignored(client: TestClient) -> None:
    image = {"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                         {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}
    response = client.post("/v1/chat/completions", json={"messages": [image], "max_tokens": 1})
    assert response.status_code == 400 and "only text content parts" in response.json()["error"]["message"]
    history = [{"role": "assistant", "content": "earlier", "refusal": None, "annotations": []},
               {"role": "user", "content": "hi"}]
    assert client.post("/v1/chat/completions", json={"messages": history, "max_tokens": 1}).status_code == 200


def test_unknown_field_names_in_errors_are_bounded(client: TestClient) -> None:
    fields = {"a" * 100: 1} | {f"field_{i:02d}": i for i in range(20)}  # the long name sorts first
    message = client.post("/v1/completions", json={**COMPLETION, **fields}).json()["error"]["message"]
    assert "(and 13 more)" in message
    assert "a" * 61 + "..." in message and "a" * 62 not in message
