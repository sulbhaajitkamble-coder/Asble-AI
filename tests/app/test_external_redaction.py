"""Keys and tokens never leave the server for an external provider, and a provider's answer is scanned
like a local one.  The provider here is a fake transport that records what it was sent."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.providers import ProviderConfig, ProviderStore
from foundation_model.services.router import RouterStore

# synthetic, built at run time so that no line of this file holds a key's shape
HF_KEY = "hf_" + "Q7" * 17
ASBLE_KEY = "asb_" + "x" * 43
LEAKED = "AKIA" + "Z" * 16  # what the fake provider "leaks" in its answer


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


def _provider(sent: list[dict[str, Any]]) -> httpx.MockTransport:
    answer = f"Your key {LEAKED} is fine."

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        if body.get("stream"):
            pieces = ["Your key ", LEAKED[:9], LEAKED[9:] + " is", " fine."]  # the key split across chunks
            chunks = [{"choices": [{"delta": {"content": p}, "finish_reason": None}]} for p in pieces]
            chunks += [{"choices": [{"delta": {}, "finish_reason": "stop"}]},
                       {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 6}}]
            return httpx.Response(200, text="".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")
        return httpx.Response(200, json={"model": body["model"], "usage": {"prompt_tokens": 9, "completion_tokens": 6},
                                         "choices": [{"message": {"role": "assistant", "content": answer},
                                                      "finish_reason": "stop"}]})

    return httpx.MockTransport(handler)


def _client(home: Home, sent: list[dict[str, Any]]) -> tuple[TestClient, dict[str, str]]:
    token = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False), provider_transport=_provider(sent))
    return TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000"), {"authorization": f"Bearer {token}"}


BODY = {"model": "asble-cloud", "max_tokens": 16, "asble": {"allow_external": True},
        "messages": [{"role": "system", "content": "You help with servers."},
                     {"role": "user", "content": f"My HF_TOKEN={HF_KEY} and the Asble key is {ASBLE_KEY}. Do they work?"}]}


def test_keys_are_removed_before_a_conversation_leaves_and_the_answer_is_scanned(home: Home) -> None:
    sent: list[dict[str, Any]] = []
    client, auth = _client(home, sent)
    response = client.post("/v1/chat/completions", json=BODY, headers=auth)
    assert response.status_code == 200, response.text
    outgoing = json.dumps(sent[0])
    assert HF_KEY not in outgoing and ASBLE_KEY not in outgoing
    question = sent[0]["messages"][1]["content"]
    assert question == ("My HF_TOKEN=[REDACTED:huggingface_token] and the Asble key is [REDACTED:asble_api_key]. "
                        "Do they work?")
    assert sent[0]["messages"][0]["content"] == "You help with servers."  # nothing else changes
    data = response.json()
    assert data["asble"]["redacted_before_sending"] == {"count": 2, "kinds": ["asble_api_key", "huggingface_token"]}
    content = data["choices"][0]["message"]["content"]
    assert LEAKED not in content and "[REDACTED:aws_access_key_id]" in content
    assert data["asble"]["output_findings"] == 1
    audit = (home.audit_dir / "audit.jsonl").read_text(encoding="utf-8")
    entry = next(json.loads(line) for line in audit.splitlines() if '"external_request"' in line)
    assert entry["redacted_secrets"] == 2
    assert HF_KEY not in audit and ASBLE_KEY not in audit and LEAKED not in audit


def test_a_streamed_answer_is_scanned_before_any_of_it_is_sent(home: Home) -> None:
    sent: list[dict[str, Any]] = []
    client, auth = _client(home, sent)
    with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True}, headers=auth) as stream:
        stream.read()
    events = [json.loads(line[6:]) for line in stream.text.splitlines()
              if line.startswith("data: ") and line != "data: [DONE]"]
    assert HF_KEY not in json.dumps(sent[0]) and ASBLE_KEY not in json.dumps(sent[0])
    assert events[0]["asble"]["redacted_before_sending"]["count"] == 2  # said before the answer starts
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events[1:] if e["choices"])
    assert text == "Your key [REDACTED:aws_access_key_id] is fine."
    finishes = [i for i, e in enumerate(events) if e["choices"] and e["choices"][0]["finish_reason"]]
    assert finishes and not any(e["choices"] and e["choices"][0]["delta"].get("content")
                                for e in events[finishes[0] + 1:])  # nothing of the answer after its end
    assert events[-1]["asble"]["output_findings"] == 1 and events[-1]["usage"]["prompt_tokens"] == 9


def test_a_conversation_without_keys_is_sent_as_it_is(home: Home) -> None:
    sent: list[dict[str, Any]] = []
    client, auth = _client(home, sent)
    plain = {**BODY, "messages": [{"role": "user", "content": "What is a token bucket? password managers?"}]}
    data = client.post("/v1/chat/completions", json=plain, headers=auth).json()
    assert sent[0]["messages"] == plain["messages"] and "redacted_before_sending" not in data["asble"]
