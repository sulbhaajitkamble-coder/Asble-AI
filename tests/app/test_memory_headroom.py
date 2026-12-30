"""The monitor sets each profile's model against the free memory, by the estimate the server loads by."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from foundation_model.app.cli import main
from foundation_model.app.system import Machine
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.manager import LOAD_LIMIT, ModelManager, model_memory_needed
from foundation_model.services.monitor import headroom_report
from foundation_model.services.paths import Home
from foundation_model.services.profiles import ProfileStore

GIB = 1024**3


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


def _host(free: int) -> Machine:
    return Machine(system="Linux test", cpu="test CPU", cores=2, memory_total=8 * GIB, memory_available=free)


def _rows(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["profile"]: row for row in report["profiles"]}


def test_each_profile_is_set_against_the_free_memory(home: Home) -> None:
    pro = home.store.get("qwen2.5-1.5b")
    assert pro is not None
    needed = model_memory_needed(pro, ProfileStore(home).get("pro").context)
    assert needed > pro.weights_bytes  # weights, the context's cache and the runtime
    for free, verdict in ((needed * 2, "fits"), (int(needed / 0.75), "tight"), (needed, "too big now"),
                          (0, "unknown")):
        report = headroom_report(home, host=_host(free))
        row = _rows(report)["pro"]
        assert row["verdict"] == verdict and row["needed_bytes"] == needed and row["installed"] is True
        assert row["model"] == "qwen2.5-1.5b" and row["precision"] == pro.precision
    rows = _rows(headroom_report(home, host=_host(8 * GIB)))
    assert rows["light"]["verdict"] == rows["max"]["verdict"] == "not installed"
    assert rows["max"]["next_step"] == "asble pull qwen3-4b" and rows["max"]["needed_bytes"] > 0
    assert set(rows) == {"light", "pro", "max"}


def test_the_server_counts_what_the_loaded_model_would_free(home: Home) -> None:
    manager = ModelManager(home.store, host=lambda: _host(1 * GIB))
    pro = home.store.get("qwen2.5-1.5b")
    assert pro is not None
    report = headroom_report(home, host=_host(1 * GIB), memory_check=manager.memory_check, loaded="qwen2.5-1.5b")
    assert _rows(report)["pro"]["verdict"] == "loaded" and report["load_limit"] == LOAD_LIMIT
    seen: list[tuple[str, int]] = []

    def check(installed: Any, context: int) -> tuple[int, int]:
        seen.append((installed.name, context))
        return 5 * GIB, 6 * GIB  # 83% of what would be free: it loads, with little to spare

    row = _rows(headroom_report(home, host=_host(1 * GIB), memory_check=check, loaded="qwen3-0.6b"))["pro"]
    assert row["verdict"] == "tight" and row["free_bytes"] == 6 * GIB and seen == [("qwen2.5-1.5b", 8192)]
    assert "90%" in headroom_report(home, host=_host(GIB))["note"]


def test_a_profile_run_by_a_provider_needs_no_memory_here(home: Home) -> None:
    ProfileStore(home).create("hosted", "hf:example-org/example-model")
    row = _rows(headroom_report(home, host=_host(GIB)))["hosted"]
    assert row["verdict"] == "external" and "needed_bytes" not in row


def test_the_server_metrics_and_the_monitor_show_headroom(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    token = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    client = TestClient(create_server_app(ServerContext(home, PlatformSettings(location_label="vps", preload=False))),
                        base_url="http://127.0.0.1:8000")
    metrics = client.get("/api/v1/server/metrics", headers={"authorization": f"Bearer {token}"}).json()
    pro = _rows(metrics["headroom"])["pro"]
    assert pro["installed"] is True and pro["verdict"] in ("fits", "tight", "too big now", "unknown")
    assert "path" not in pro and str(home.root) not in str(metrics["headroom"])
    assert main(["monitor", "--once", "--local", "--home", str(home.root)]) == 0
    out = capsys.readouterr().out
    assert "a model loads only if it needs at most 90% of the free memory" in out
    assert "qwen2.5-1.5b" in out and "not installed (asble pull qwen3-4b)" in out
