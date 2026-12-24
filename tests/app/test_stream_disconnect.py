"""A client that closes a streamed answer stops the server's model within about one token.

This runs the real uvicorn server on a loopback socket, with a model whose writing is slowed to
one piece every 50 ms, so that an answer left to finish would take 20 s.  The pieces end in a space:
the server's output redactor holds back text without whitespace (it could be a key) until it is whole."""

from __future__ import annotations

import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from foundation_model.generation.streaming import StreamChunk
from foundation_model.runtime.inference import InferenceRuntime
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home
from foundation_model.services.remote import RemoteStore
from foundation_model.services.usage import UsageLedger

PIECE_SECONDS = 0.05


@contextlib.contextmanager
def _server(home: Home) -> Iterator[str]:
    import uvicorn

    from foundation_model.services.serverctl import uvicorn_config

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ctx = ServerContext(home, PlatformSettings(port=port, preload=False, location_label="vps"))
    server = uvicorn.Server(uvicorn_config(create_server_app(ctx), "127.0.0.1", port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=15)


def test_closing_a_stream_stops_the_model_and_frees_it(tiny_store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    home = Home(tiny_store.home, store=tiny_store)
    token = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    plan = {"pieces": 400}
    written: list[int] = [0]
    stopped = threading.Event()

    def slow_stream(self: Any, prompt_ids: Any, chat_config: Any, **options: Any) -> Iterator[StreamChunk]:
        try:
            for index in range(plan["pieces"]):
                time.sleep(PIECE_SECONDS)
                written[0] += 1
                yield StreamChunk("ok ", token_ids=[1], completion_tokens=index + 1,
                                  finish_reason="length" if index + 1 == plan["pieces"] else None)
        finally:
            stopped.set()

    monkeypatch.setattr(InferenceRuntime, "stream_prepared", slow_stream)
    auth = {"authorization": f"Bearer {token}"}
    body = {"model": "qwen2.5-1.5b", "messages": [{"role": "user", "content": "Write a long story."}],
            "max_tokens": 400, "stream": True}
    with _server(home) as url:
        with httpx.Client(timeout=30) as client, \
                client.stream("POST", f"{url}/v1/chat/completions", json=body, headers=auth) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.startswith("data: ") and '"content": "ok' in line:
                    break  # the first piece of the answer arrived: the client goes away
            at_close = written[0]
            left_at = time.monotonic()
        assert stopped.wait(10), "the model kept writing after the client went away"
        took = time.monotonic() - left_at
        extra = written[0] - at_close
        assert extra <= 2, f"{extra} pieces were written after the client went away"
        assert took < 1.0 and written[0] < 20  # left to finish, it would have written 400 pieces in 20 s
        plan["pieces"] = 2
        started = time.monotonic()
        answer = httpx.post(f"{url}/v1/chat/completions", json={**body, "stream": False}, headers=auth, timeout=30)
        assert answer.status_code == 200, answer.text  # the model was released for the next request
        assert answer.json()["choices"][0]["message"]["content"].strip() == "ok ok"
        assert time.monotonic() - started < 10
    records = UsageLedger(home.usage_dir).records()
    assert [r["status"] for r in records if r["endpoint"] == "chat-stream"] == [499]  # recorded as abandoned


def test_leaving_while_the_prompt_is_read_stops_the_reading(tiny_store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    home = Home(tiny_store.home, store=tiny_store)
    token = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    plan = {"chunks": 40}
    read: list[int] = [0]
    reading, stopped = threading.Event(), threading.Event()

    def slow_reading(self: Any, prompt_ids: Any, chat_config: Any, **options: Any) -> Iterator[StreamChunk]:
        on_prefill = options.get("on_prefill")  # the engine calls it after each 256-token chunk of the prompt
        total = 256 * plan["chunks"]
        try:
            reading.set()
            for done in range(256, total + 1, 256):
                time.sleep(PIECE_SECONDS)
                read[0] += 1
                if on_prefill is not None:
                    on_prefill(done, total)
            yield StreamChunk("ok ", token_ids=[1], completion_tokens=1, finish_reason="stop")
        finally:
            stopped.set()

    monkeypatch.setattr(InferenceRuntime, "stream_prepared", slow_reading)
    auth = {"authorization": f"Bearer {token}"}
    body = {"model": "qwen2.5-1.5b", "messages": [{"role": "user", "content": "Summarise this long text."}],
            "max_tokens": 8, "stream": True}
    with _server(home) as url:
        with httpx.Client(timeout=30) as client, \
                client.stream("POST", f"{url}/v1/chat/completions", json=body, headers=auth) as response:
            assert response.status_code == 200
            assert reading.wait(10)  # the server is reading the prompt: the client goes away
            at_close = read[0]
            left_at = time.monotonic()
        assert stopped.wait(10), "the server kept reading the prompt after the client went away"
        took = time.monotonic() - left_at
        assert read[0] - at_close <= 2, f"{read[0] - at_close} more chunks were read after the client went away"
        assert took < 1.0 and read[0] < plan["chunks"]  # reading all of it would take 2 s
        plan["chunks"] = 1
        answer = httpx.post(f"{url}/v1/chat/completions", json={**body, "stream": False}, headers=auth, timeout=30)
        assert answer.status_code == 200, answer.text  # the model was released
        assert answer.json()["choices"][0]["message"]["content"].strip() == "ok"
    records = UsageLedger(home.usage_dir).records()
    assert [r["status"] for r in records if r["endpoint"] == "chat-stream"] == [499]


def test_ctrl_c_in_the_remote_chat_stops_the_server(tiny_store: Any, tmp_path: Any,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """What ``asble remote chat`` does on Ctrl+C: it closes the client's stream iterator."""
    home = Home(tiny_store.home, store=tiny_store)
    token = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    written: list[int] = [0]
    stopped = threading.Event()

    def slow_stream(self: Any, prompt_ids: Any, chat_config: Any, **options: Any) -> Iterator[StreamChunk]:
        try:
            for index in range(400):
                time.sleep(PIECE_SECONDS)
                written[0] += 1
                yield StreamChunk("ok ", token_ids=[1], completion_tokens=index + 1)
        finally:
            stopped.set()

    monkeypatch.setattr(InferenceRuntime, "stream_prepared", slow_stream)
    with _server(home) as url:
        remotes = RemoteStore(Home(tmp_path / "laptop"))
        remotes.add("vps", url, key=token)
        stream = remotes.client().stream_chat([{"role": "user", "content": "Write a long story."}],
                                              model="qwen2.5-1.5b", max_tokens=400)
        for event in stream:
            if event.kind == "answer":
                break
        at_close = written[0]
        stream.close()  # the chat's KeyboardInterrupt handler
        assert stopped.wait(10), "the server kept writing after the chat stopped"
        assert written[0] - at_close <= 2 and written[0] < 20
