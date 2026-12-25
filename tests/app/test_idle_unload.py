"""Idle unload: a server model nobody has used for ``idle_unload_minutes`` gives its memory back.

The model is never unloaded while a request is using it or waiting for it, and the next request
loads it again.  Time is a fake clock here; the loader returns a stand-in model (no weights)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.manager import ModelManager
from foundation_model.services.paths import Home, PlatformError


class _Runtime:
    max_seq_len = 2048


class _Model:
    def __init__(self, name: str) -> None:
        self.name, self.adapter, self.precision, self.weights_bytes = name, None, "bf16", 1000
        self.runtime = _Runtime()


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def setup(tiny_store: Any) -> tuple[ModelManager, _Clock, list[str], list[tuple[str, dict[str, Any]]]]:
    clock, loads, events = _Clock(), [], []

    def loader(installed: Any, *, adapter: bool, context: int) -> _Model:
        loads.append(installed.name)
        return _Model(installed.name)

    manager = ModelManager(tiny_store, loader=loader, idle_unload_seconds=600, clock=clock,
                           on_event=lambda name, **fields: events.append((name, fields)))
    return manager, clock, loads, events


def test_an_idle_model_is_unloaded_and_the_next_request_loads_it_again(tiny_store: Any, setup: Any) -> None:
    manager, clock, loads, events = setup
    medium = tiny_store.get("qwen2.5-1.5b")
    with manager.use(medium, adapter=False, context=1024):
        clock.now += 500  # a long answer: idle time counts from when it ends
    clock.now += 599
    assert manager.unload_if_idle() is False and manager.status()["loaded"] is True
    assert manager.status()["idle_seconds"] == 599.0 and manager.status()["idle_unload_seconds"] == 600
    clock.now += 2
    assert manager.unload_if_idle() is True and manager.status()["loaded"] is False
    assert ("model_unloaded", {"model": "qwen2.5-1.5b", "reason": "idle", "idle_seconds": 601}) in events
    assert manager.unload_if_idle() is False  # nothing left to unload
    with manager.use(medium, adapter=False, context=1024) as model:
        assert model.name == "qwen2.5-1.5b"
    assert loads == ["qwen2.5-1.5b", "qwen2.5-1.5b"]


def test_a_model_in_use_or_waited_for_stays_loaded(tiny_store: Any, setup: Any) -> None:
    manager, clock, loads, _events = setup
    medium = tiny_store.get("qwen2.5-1.5b")
    in_use, finish, second_done = threading.Event(), threading.Event(), threading.Event()

    def first() -> None:
        with manager.use(medium, adapter=False, context=1024):
            in_use.set()
            finish.wait(5)

    def second() -> None:
        with manager.use(medium, adapter=False, context=1024):
            second_done.set()

    a = threading.Thread(target=first)
    a.start()
    assert in_use.wait(5)
    clock.now += 10_000
    assert manager.unload_if_idle() is False  # a request is using it
    b = threading.Thread(target=second)
    b.start()
    deadline = time.monotonic() + 5
    while manager.status()["waiting"] != 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert manager.status()["waiting"] == 1
    finish.set()
    a.join(5)
    assert second_done.wait(5)
    b.join(5)
    assert loads == ["qwen2.5-1.5b"]  # the waiting request got the same model, not a reload
    assert manager.status()["loaded"] is True and manager.unload_if_idle() is False  # just used


def test_zero_keeps_the_model_loaded(tiny_store: Any) -> None:
    clock = _Clock()
    manager = ModelManager(tiny_store, loader=lambda installed, **_: _Model(installed.name), clock=clock)
    with manager.use(tiny_store.get("qwen2.5-1.5b"), adapter=False, context=1024):
        pass
    clock.now += 10**9
    assert manager.unload_if_idle() is False and manager.status()["loaded"] is True
    stop = threading.Event()
    manager.watch_idle(stop, interval=0.01)  # returns at once: there is nothing to watch for


def test_the_watcher_thread_unloads_and_stops(tiny_store: Any, setup: Any) -> None:
    manager, clock, _loads, _events = setup
    with manager.use(tiny_store.get("qwen2.5-1.5b"), adapter=False, context=1024):
        pass
    stop = threading.Event()
    watcher = threading.Thread(target=manager.watch_idle, args=(stop,), kwargs={"interval": 0.01}, daemon=True)
    watcher.start()
    time.sleep(0.05)
    assert manager.status()["loaded"] is True  # not idle long enough yet
    clock.now += 601
    deadline = time.monotonic() + 5
    while manager.status()["loaded"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert manager.status()["loaded"] is False
    stop.set()
    watcher.join(5)
    assert not watcher.is_alive()


@pytest.mark.parametrize("value", [-1, 10081, True, "30", None])
def test_the_setting_takes_minutes_from_zero_to_a_week(value: Any) -> None:
    with pytest.raises(PlatformError, match="idle_unload_minutes"):
        PlatformSettings(idle_unload_minutes=value).validate()


def test_the_server_passes_the_setting_and_reports_it(tiny_store: Any) -> None:
    for minutes in (0, 2.5, 10080):
        assert PlatformSettings(idle_unload_minutes=minutes).validate().idle_unload_minutes == minutes
    home = Home(tiny_store.home, store=tiny_store)
    admin = KeyStore(home.keys_path).create("owner", ["admin"])[1]
    ctx = ServerContext(home, PlatformSettings(preload=False, idle_unload_minutes=30))
    assert ctx.manager.idle_unload_seconds == 1800
    client = TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")
    status = client.get("/api/v1/server/status", headers={"authorization": f"Bearer {admin}"}).json()
    assert status["limits"]["idle_unload_minutes"] == 30


def test_ready_is_open_and_says_only_whether_a_model_is_loaded(tiny_store: Any) -> None:
    started, release = threading.Event(), threading.Event()

    def loader(installed: Any, *, adapter: bool, context: int) -> _Model:
        started.set()
        assert release.wait(10)
        return _Model(installed.name)

    manager = ModelManager(tiny_store, loader=loader)
    ctx = ServerContext(Home(tiny_store.home, store=tiny_store), PlatformSettings(preload=False), manager=manager)
    client = TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")
    first = client.get("/ready")  # no key: like /health
    assert first.status_code == 503 and first.json() == {"ready": False} and "retry-after" not in first.headers
    medium = tiny_store.get("qwen2.5-1.5b")
    loading = threading.Thread(target=lambda: manager.preload(medium, adapter=False, context=1024))
    loading.start()
    assert started.wait(10)
    during = client.get("/ready")
    assert during.status_code == 503 and during.headers["retry-after"] == "5"
    assert manager.ready() == (False, True) and manager.status()["loading"] is True
    release.set()
    loading.join(10)
    after = client.get("/ready")
    assert after.status_code == 200 and after.json() == {"ready": True}  # names no model
    assert manager.ready() == (True, False) and manager.status()["loading"] is False
    manager.unload()
    assert client.get("/ready").status_code == 503

    def broken(installed: Any, *, adapter: bool, context: int) -> _Model:
        raise OSError("the weights could not be read")

    failing = ModelManager(tiny_store, loader=broken)
    with pytest.raises(OSError):
        failing.preload(medium, adapter=False, context=1024)
    assert failing.ready() == (False, False)  # a failed load is not "loading" forever
