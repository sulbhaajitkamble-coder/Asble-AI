"""When the service stops (SIGTERM from systemd), open answers end with a clear error event instead of a
cut connection, requests waiting for the model are refused, and the process exits cleanly (SERVER-015).

The model's writing is slowed to one piece every 50 ms (an answer left to finish would take 20 s), as in
tests/app/test_stream_disconnect.py.  The pieces end in a space: the output redactor holds back text
without whitespace until it is whole."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

import foundation_model
from foundation_model.generation.streaming import StreamChunk
from foundation_model.runtime.inference import InferenceRuntime
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.audit import AuditLog
from foundation_model.services.keys import KeyStore
from foundation_model.services.manager import ModelManager, Stopping
from foundation_model.services.paths import Home
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.providers import ProviderConfig, ProviderStore
from foundation_model.services.router import RouterStore
from foundation_model.services.serverctl import asble_server, uvicorn_config
from foundation_model.services.usage import UsageLedger

PIECE_SECONDS = 0.05
BODY = {"model": "qwen2.5-1.5b", "messages": [{"role": "user", "content": "Write a long story."}], "max_tokens": 400}


def _slow_stream(written: list[int], stopped: threading.Event) -> Any:
    def stream(self: Any, prompt_ids: Any, chat_config: Any, **options: Any) -> Iterator[StreamChunk]:
        try:
            for index in range(400):
                time.sleep(PIECE_SECONDS)
                written[0] += 1
                yield StreamChunk("ok ", token_ids=[1], completion_tokens=index + 1,
                                  finish_reason="length" if index == 399 else None)
        finally:
            stopped.set()
    return stream


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@contextlib.contextmanager
def _server(home: Home, **context: Any) -> Iterator[tuple[str, ServerContext, Any, threading.Thread]]:
    port = _free_port()
    ctx = ServerContext(home, PlatformSettings(port=port, preload=False, location_label="vps"), **context)
    server = asble_server(uvicorn_config(create_server_app(ctx), "127.0.0.1", port, log_level="error"),
                          ctx.begin_shutdown)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}", ctx, server, thread
    finally:
        server.should_exit = True
        thread.join(timeout=15)


def _events(lines: list[str]) -> list[Any]:
    return [json.loads(line[6:]) for line in lines if line.startswith("data: ") and line != "data: [DONE]"]


def _last(lines: list[str]) -> str:
    return [line for line in lines if line][-1]  # each event ends with an empty line


# ---------------------------------------------------------------------------------- the model manager
class _Runtime:
    max_seq_len = 2048


class _Model:
    def __init__(self) -> None:
        self.adapter, self.precision, self.weights_bytes, self.runtime = None, "bf16", 1000, _Runtime()


def test_a_stopping_manager_refuses_waiting_requests_and_loads_nothing(tiny_store: Any) -> None:
    loads: list[str] = []
    manager = ModelManager(tiny_store, loader=lambda installed, **_: loads.append(installed.name) or _Model())
    medium = tiny_store.get("qwen2.5-1.5b")
    holding, release = threading.Event(), threading.Event()
    outcome: dict[str, Any] = {}

    def hold() -> None:
        with manager.use(medium, adapter=False, context=1024):
            holding.set()
            release.wait(10)

    def wait_turn() -> None:
        try:
            with manager.use(medium, adapter=False, context=1024):
                outcome["lent"] = True
        except Stopping as exc:
            outcome["refused_at"], outcome["message"] = time.monotonic(), str(exc)

    holder = threading.Thread(target=hold)
    holder.start()
    assert holding.wait(10)
    waiter = threading.Thread(target=wait_turn)
    waiter.start()
    deadline = time.monotonic() + 10
    while manager.status()["waiting"] < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    stopped_at = time.monotonic()
    manager.stopping.set()
    waiter.join(5)
    assert "lent" not in outcome and outcome["refused_at"] - stopped_at < 1.0  # it gave up within a poll or two
    assert "the server is stopping" in outcome["message"] and "send it again in a minute" in outcome["message"]
    assert manager.status()["waiting"] == 0
    release.set()
    holder.join(5)
    with pytest.raises(Stopping), manager.use(tiny_store.get("qwen3-0.6b"), adapter=False, context=1024):
        pass  # a new request is refused at once, and nothing is loaded for it
    assert loads == ["qwen2.5-1.5b"]
    assert manager.unload(timeout=1) is True  # the exit can still free the model


# ---------------------------------------------------------------------------------- the server, in this process
def test_stopping_ends_an_open_stream_with_an_error_event_and_refuses_the_waiting_request(
        tiny_store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    home = Home(tiny_store.home, store=tiny_store)
    auth = {"authorization": f"Bearer {KeyStore(home.keys_path).create('laptop', ['chat'])[1]}"}
    written, stopped = [0], threading.Event()
    monkeypatch.setattr(InferenceRuntime, "stream_prepared", _slow_stream(written, stopped))
    waiting: dict[str, Any] = {}
    with _server(home) as (url, ctx, server, thread):
        def second_request() -> None:  # waits for the model the stream holds
            waiting["response"] = httpx.post(f"{url}/v1/chat/completions", json=BODY, headers=auth, timeout=30)

        lines: list[str] = []
        with httpx.Client(timeout=30) as client, \
                client.stream("POST", f"{url}/v1/chat/completions", json={**BODY, "stream": True},
                              headers=auth) as response:
            assert response.status_code == 200
            lines_iter = response.iter_lines()
            for line in lines_iter:
                lines.append(line)
                if '"content": "ok' in line:
                    break  # the answer is being written
            other = threading.Thread(target=second_request)
            other.start()
            deadline = time.monotonic() + 10
            while ctx.manager.status()["waiting"] < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ctx.manager.status()["waiting"] == 1
            at_stop, stop_time = written[0], time.monotonic()
            server.handle_exit(signal.SIGTERM, None)  # what uvicorn's signal handler calls
            for line in lines_iter:
                lines.append(line)
            ended = time.monotonic() - stop_time
        other.join(10)
        thread.join(15)
        assert not thread.is_alive() and time.monotonic() - stop_time < 10  # far below uvicorn's 30-s wait
    error = _events(lines)[-1]["error"]
    assert error["code"] == "server_stopping" and error["type"] == "server_error"
    assert "the server is stopping" in error["message"] and _last(lines) == "data: [DONE]"
    assert ended < 2.0 and stopped.wait(5) and written[0] - at_stop <= 3  # the model stopped within a piece or two
    refused = waiting["response"]
    assert refused.status_code == 503 and refused.headers["retry-after"] == "30"
    assert refused.json()["error"]["code"] == "server_stopping"
    statuses = {r["endpoint"]: r["status"] for r in UsageLedger(home.usage_dir).records()}
    assert statuses == {"chat-stream": 503, "chat": 503}


def test_stopping_cuts_short_an_answer_being_written_without_streaming(
        tiny_store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    home = Home(tiny_store.home, store=tiny_store)
    auth = {"authorization": f"Bearer {KeyStore(home.keys_path).create('laptop', ['chat'])[1]}"}
    written, stopped = [0], threading.Event()
    monkeypatch.setattr(InferenceRuntime, "stream_prepared", _slow_stream(written, stopped))
    result: dict[str, Any] = {}
    with _server(home) as (url, _ctx, server, thread):
        def ask() -> None:
            result["response"] = httpx.post(f"{url}/v1/chat/completions", json=BODY, headers=auth, timeout=30)

        asking = threading.Thread(target=ask)
        asking.start()
        deadline = time.monotonic() + 30
        while written[0] < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert written[0] >= 3  # the answer is being written
        at_stop, stop_time = written[0], time.monotonic()
        server.handle_exit(signal.SIGTERM, None)
        asking.join(10)
        ended = time.monotonic() - stop_time
        thread.join(15)
        assert not thread.is_alive()
    refused = result["response"]
    assert refused.status_code == 503 and refused.headers["retry-after"] == "30"
    assert refused.json()["error"]["code"] == "server_stopping"
    assert ended < 2.0 and stopped.wait(5) and written[0] - at_stop <= 3  # not the 20 s the answer would take
    assert [r["status"] for r in UsageLedger(home.usage_dir).records()] == [503]


class _QuietProvider(httpx.SyncByteStream):
    """A provider that sends one piece of its answer, then goes quiet for up to 20 s."""

    def __init__(self, released: threading.Event) -> None:
        self.released = released

    def __iter__(self) -> Iterator[bytes]:
        yield f"data: {json.dumps({'choices': [{'delta': {'content': 'Hello '}, 'finish_reason': None}]})}\n\n".encode()
        self.released.wait(20)
        yield b"data: [DONE]\n\n"


def test_a_stream_from_a_provider_that_has_gone_quiet_ends_at_once(tiny_store: Any) -> None:
    home = Home(tiny_store.home, store=tiny_store)
    ProfileStore(home).create("cloud", "qwen3-8b", external=["endpoint:office/big-model"])
    providers = ProviderStore(home)
    providers.save(ProviderConfig(name="office", base_url="https://llm.example.org/v1", price_in_per_mtok=1.0,
                                  price_out_per_mtok=2.0))
    providers.set_token("office", "office-token")
    RouterStore(home).update(external_enabled=True, monthly_budget_usd=1.0, confirm_each_request=False)
    auth = {"authorization": f"Bearer {KeyStore(home.keys_path).create('laptop', ['chat'])[1]}"}
    released = threading.Event()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=_QuietProvider(released)))
    body = {"model": "asble-cloud", "max_tokens": 16, "stream": True, "asble": {"allow_external": True},
            "messages": [{"role": "user", "content": "Say hello."}]}
    try:
        with _server(home, provider_transport=transport) as (url, _ctx, server, thread):
            lines: list[str] = []
            with httpx.Client(timeout=30) as client, \
                    client.stream("POST", f"{url}/v1/chat/completions", json=body, headers=auth) as response:
                assert response.status_code == 200
                lines_iter = response.iter_lines()
                for line in lines_iter:
                    lines.append(line)
                    if '"content": "Hello' in line:
                        break
                stop_time = time.monotonic()
                server.handle_exit(signal.SIGTERM, None)
                for line in lines_iter:
                    lines.append(line)
                ended = time.monotonic() - stop_time
            thread.join(15)
            assert not thread.is_alive()
    finally:
        released.set()
    assert ended < 2.0  # the provider would have kept the stream open for 20 s more
    assert _events(lines)[-1]["error"]["code"] == "server_stopping" and _last(lines) == "data: [DONE]"
    assert [r["status"] for r in UsageLedger(home.usage_dir).records()] == [503]


# ---------------------------------------------------------------------------------- a real SIGTERM
SERVER_SCRIPT = """
import sys, time
from foundation_model.generation.streaming import StreamChunk
from foundation_model.runtime.inference import InferenceRuntime
from foundation_model.services.paths import Home
from foundation_model.services.serverctl import run_server

def slow_stream(self, prompt_ids, chat_config, **options):
    for index in range(400):
        time.sleep(0.05)
        yield StreamChunk("ok ", token_ids=[1], completion_tokens=index + 1, finish_reason=None)

InferenceRuntime.stream_prepared = slow_stream
sys.exit(run_server(Home(sys.argv[1]), overrides={"port": int(sys.argv[2]), "preload": False}, log_level="error"))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is a POSIX signal")
def test_sigterm_ends_open_streams_and_the_server_exits_cleanly(tiny_store: Any, tmp_path: Path) -> None:
    home = Home(tiny_store.home, store=tiny_store)
    auth = {"authorization": f"Bearer {KeyStore(home.keys_path).create('laptop', ['chat'])[1]}"}
    script = tmp_path / "serve_slowly.py"
    script.write_text(SERVER_SCRIPT, encoding="utf-8")
    port = _free_port()
    src = Path(foundation_model.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(src)}
    with (tmp_path / "server.err").open("w", encoding="utf-8") as err:
        proc = subprocess.Popen([sys.executable, str(script), str(home.root), str(port)], stdout=subprocess.DEVNULL,
                                stderr=err, env=env, cwd=tmp_path)
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 60
            while True:
                with contextlib.suppress(httpx.HTTPError):
                    if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                        break
                assert proc.poll() is None and time.monotonic() < deadline, (tmp_path / "server.err").read_text()
                time.sleep(0.2)
            lines: list[str] = []
            with httpx.Client(timeout=30) as client, \
                    client.stream("POST", f"{url}/v1/chat/completions", json={**BODY, "stream": True},
                                  headers=auth) as response:
                assert response.status_code == 200
                lines_iter = response.iter_lines()
                for line in lines_iter:
                    lines.append(line)
                    if '"content": "ok' in line:
                        break
                stop_time = time.monotonic()
                proc.send_signal(signal.SIGTERM)
                for line in lines_iter:
                    lines.append(line)
                ended = time.monotonic() - stop_time
            code = proc.wait(timeout=20)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(5)
    errors = (tmp_path / "server.err").read_text(encoding="utf-8")
    assert code == 0, errors  # a clean exit, not one ended by the signal
    assert ended < 2.0 and _events(lines)[-1]["error"]["code"] == "server_stopping" and _last(lines) == "data: [DONE]"
    events = [e["event"] for e in AuditLog(home.audit_dir).tail(50)]
    assert events.index("server_started") < events.index("server_stopped")  # the stop was recorded
    assert [r["status"] for r in UsageLedger(home.usage_dir).records() if r["endpoint"] == "chat-stream"] == [503]
