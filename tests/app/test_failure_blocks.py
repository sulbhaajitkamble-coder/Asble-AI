"""Longer blocks for addresses that keep failing (backlog 262)."""

from __future__ import annotations

import calendar
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app, long_blocks_apply
from foundation_model.services.audit import AuditLog
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.ratelimit import FailureBlocker


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_failures_within_the_window_start_a_block() -> None:
    clock = Clock()
    blocker = FailureBlocker(3, 600, 3600, clock=clock)
    assert [blocker.failed("a"), blocker.failed("a")] == [0.0, 0.0] and blocker.blocked("a") == 0.0
    clock.now += 599
    assert blocker.failed("a") == 3600.0  # the third within ten minutes
    assert blocker.blocked("a") == 3600.0 and blocker.count() == 1 and blocker.blocked("b") == 0.0
    clock.now += 1800
    assert blocker.failed("a") == 0.0 and blocker.blocked("a") == 1800.0  # failures while blocked do not lengthen it
    clock.now += 1800
    assert blocker.blocked("a") == 0.0 and blocker.count() == 0
    assert blocker.failed("a") == 0.0  # a fresh start: the failures before the block are gone


def test_failures_spread_out_never_block() -> None:
    clock = Clock()
    blocker = FailureBlocker(3, 600, 3600, clock=clock)
    for _ in range(20):
        assert blocker.failed("a") == 0.0
        clock.now += 301  # two failures at most in any ten minutes
    assert blocker.blocked("a") == 0.0
    off = FailureBlocker(0, 600, 3600, clock=clock)
    assert all(off.failed("a") == 0.0 for _ in range(100)) and off.blocked("a") == 0.0
    with pytest.raises(ValueError):
        FailureBlocker(-1, 600, 3600)
    with pytest.raises(ValueError):
        FailureBlocker(3, 600, 0)


def test_memory_stays_bounded() -> None:
    clock = Clock()
    blocker = FailureBlocker(2, 600, 3600, clock=clock, max_keys=10)
    for n in range(100):
        blocker.failed(f"10.0.0.{n}")
        clock.now += 1
    assert len(blocker._failures) <= 10
    for n in range(100):
        blocker.failed(f"10.0.1.{n}")
        blocker.failed(f"10.0.1.{n}")
    assert len(blocker._until) <= 10 and blocker.count() == 10
    assert blocker.blocked("10.0.1.99") > 0  # the newest blocks are kept


def test_which_addresses_can_be_blocked_for_long() -> None:
    assert long_blocks_apply("203.0.113.7") and long_blocks_apply("2001:db8::1") and long_blocks_apply("testclient")
    assert not long_blocks_apply("127.0.0.1") and not long_blocks_apply("127.8.9.10")
    assert not long_blocks_apply("::1") and not long_blocks_apply("unknown")


def test_settings_are_checked() -> None:
    assert PlatformSettings().auth_block_failures == 30 and PlatformSettings().auth_block_minutes == 60
    PlatformSettings(auth_block_failures=0).validate()
    for bad in ({"auth_block_failures": -1}, {"auth_block_failures": 2.5}, {"auth_block_failures": True},
                {"auth_block_minutes": 0}, {"auth_block_minutes": 20000}, {"auth_block_minutes": "60"}):
        with pytest.raises(PlatformError, match="auth_block"):
            PlatformSettings(**bad).validate()


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


def _client(home: Home, **settings: Any) -> tuple[TestClient, ServerContext]:
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False, **settings))
    return TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000"), ctx


def test_the_server_blocks_an_address_that_keeps_failing(home: Home) -> None:
    store = KeyStore(home.keys_path)
    good = {"authorization": f"Bearer {store.create('laptop', ['chat'])[1]}"}
    admin = {"authorization": f"Bearer {store.create('owner', ['admin'])[1]}"}
    client, ctx = _client(home, auth_failures_per_minute=100, auth_block_failures=3, auth_block_minutes=60)
    clock = Clock()
    ctx.auth_blocks.clock = clock
    wrong = {"authorization": "Bearer asb_" + "w" * 43}
    assert [client.get("/v1/models", headers=wrong).status_code for _ in range(3)] == [401, 401, 401]
    blocked = client.get("/v1/models", headers=good)  # even a good key: a guess must not learn which keys work
    assert blocked.status_code == 429 and blocked.json()["error"]["type"] == "rate_limit_error"
    assert "this address is blocked until" in blocked.json()["error"]["message"]
    assert 3590 <= int(blocked.headers["retry-after"]) <= 3601
    until = blocked.json()["error"]["message"].split("until ")[1].split(" ")[0]
    assert abs(calendar.timegm(time.strptime(until, "%Y-%m-%dT%H:%M:%SZ")) - (time.time() + 3600)) < 5
    events = [e for e in AuditLog(home.audit_dir).tail(50) if e["event"] == "address_blocked"]
    assert len(events) == 1 and events[0]["client"] == "testclient" and events[0]["failures"] == 3
    assert events[0]["within_minutes"] == 10 and events[0]["minutes"] == 60 and events[0]["until"] == until
    assert ctx.auth_blocks.count() == 1
    clock.now += 3601
    assert client.get("/v1/models", headers=good).status_code == 200  # the hour is over
    status = client.get("/api/v1/server/status", headers=admin).json()
    assert status["blocked_addresses"] == 0 and status["limits"]["auth_block_failures"] == 3
    assert "blocked_addresses" not in client.get("/api/v1/server/status", headers=good).json()


def test_tunnel_and_proxy_addresses(home: Home) -> None:
    store = KeyStore(home.keys_path)
    good = {"authorization": f"Bearer {store.create('laptop', ['chat'])[1]}"}
    client, ctx = _client(home, auth_failures_per_minute=100, auth_block_failures=3, trust_forwarded_for=True)
    wrong = {"authorization": "Bearer asb_" + "w" * 43}
    for address in ("127.0.0.1", "::1"):  # the server itself: an SSH tunnel's clients all arrive from here
        headers = {**wrong, "x-forwarded-for": address}
        assert [client.get("/v1/models", headers=headers).status_code for _ in range(5)] == [401] * 5
        assert client.get("/v1/models", headers={**good, "x-forwarded-for": address}).status_code == 200
    assert ctx.auth_blocks.count() == 0
    outside = {**wrong, "x-forwarded-for": "198.51.100.1, 203.0.113.7"}  # the proxy appends the real address
    assert [client.get("/v1/models", headers=outside).status_code for _ in range(4)] == [401, 401, 401, 429]
    assert client.get("/v1/models", headers={**good, "x-forwarded-for": "203.0.113.7"}).status_code == 429
    assert client.get("/v1/models", headers={**good, "x-forwarded-for": "203.0.113.8"}).status_code == 200
    off, _ = _client(home, auth_failures_per_minute=100, auth_block_failures=0)
    assert [off.get("/v1/models", headers=wrong).status_code for _ in range(10)] == [401] * 10
