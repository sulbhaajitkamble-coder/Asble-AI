"""The ``asble`` command groups (server, profile, router, providers, storage, backup, memory, ...).

Each test runs the real command in a temporary ASBLE_HOME and checks what it printed and what it
wrote; nothing here starts training, downloads a model or reaches the network."""

from __future__ import annotations

import io
import json
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from foundation_model.app.cli import main
from foundation_model.app.groups import GROUPS, completion_script, dispatch
from foundation_model.services.hub import Favorites, HubClient, compatibility
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.router import RouterStore, kill_switch_active
from foundation_model.services.sessions import ConversationStore
from foundation_model.services.storage import backup_verify, storage_manifest, verify_models


@pytest.fixture()
def home(tmp_path: Path) -> Home:
    return Home(tmp_path / "home")


def run(home: Home, capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = dispatch([*argv, "--home", str(home.root)])
    out, err = capsys.readouterr()
    return code, out, err


def run_json(home: Home, capsys: pytest.CaptureFixture[str], *argv: str) -> Any:
    code, out, err = run(home, capsys, *argv, "--json")
    assert code == 0, err
    return json.loads(out)


# ---------------------------------------------------------------------------------- help and words
def test_help_lists_every_group_with_its_status(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["help", "--plain"]) == 0
    out = capsys.readouterr().out
    for group in GROUPS:
        assert f"{group.letter}  {group.title}" in out
    assert "[NOT IMPLEMENTED]" in out and "[EXPERIMENTAL]" in out and "[PARTIALLY IMPLEMENTED]" in out
    assert main(["help", "router", "--plain"]) == 0
    assert "asble router kill-switch" in capsys.readouterr().out


def test_help_takes_a_group_letter(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["help", "O", "--plain"]) == 0  # two groups share O
    out = capsys.readouterr().out
    assert "O STORAGE:" in out and "O BACKUPS:" in out and "asble backup restore" in out
    assert main(["help", "a", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "MAIN" in out and "asble chat" in out
    assert main(["help", "J", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "DATASETS" in out and "[NOT IMPLEMENTED]" in out and "(no commands)" in out
    assert main(["help", "Z", "--plain"]) == 2


def test_unknown_words_get_suggestions(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["serverr", "status"]) == 2
    assert "did you mean server" in capsys.readouterr().err
    assert dispatch(["profile", "lst"]) == 2
    assert "did you mean list" in capsys.readouterr().err


def test_completion_scripts_come_from_the_registry() -> None:
    for shell in ("bash", "zsh", "powershell"):
        script = completion_script(shell)
        assert "kill-switch" in script and "profile" in script and "remote" in script
    bash = shutil.which("bash")
    if bash:
        checked = subprocess.run([bash, "-n"], input=completion_script("bash"), text=True, capture_output=True,
                                 check=False)
        assert checked.returncode == 0, checked.stderr


# ---------------------------------------------------------------------------------- B server
def test_keys_are_shown_once_and_only_their_hash_is_kept(home: Home, tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(home, capsys, "server", "keys", "create", "laptop")
    token = next(word for word in out.split() if word.startswith("asb_"))
    assert code == 0 and token not in home.keys_path.read_text()
    listed = run_json(home, capsys, "server", "keys", "list")
    assert listed[0]["name"] == "laptop" and "sha256" not in listed[0] and token not in json.dumps(listed)
    secret = tmp_path / "owner.key"
    code, out, _ = run(home, capsys, "server", "keys", "create", "owner", "--scope", "admin", "--output", str(secret))
    assert code == 0 and stat.S_IMODE(secret.stat().st_mode) == 0o600 and secret.read_text().strip() not in out
    assert run(home, capsys, "server", "keys", "revoke", "laptop")[0] == 0
    assert [k["active"] for k in run_json(home, capsys, "server", "keys", "list")] == [False, True]


def test_server_status_without_a_running_server(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    data = run_json(home, capsys, "server", "status")
    assert data["running"].startswith("not answering") and data["external_routing"] == "off"


def test_server_config_refuses_unsafe_settings(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(home, capsys, "server", "config", "--set", "host=0.0.0.0")
    assert code == 1 and "expose" in err
    assert run(home, capsys, "server", "config", "--set", "port=8010")[0] == 0
    assert run_json(home, capsys, "server", "config")["port"] == 8010


# ---------------------------------------------------------------------------------- F profiles, G router
def test_profiles_select_configure_reset_and_custom(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(home, capsys, "profile", "use", "max")[0] == 0
    assert ProfileStore(home).selected_name() == "max"
    assert run(home, capsys, "profile", "configure", "light", "--think", "on")[0] == 0
    assert ProfileStore(home).get("light").think is True
    assert run(home, capsys, "profile", "configure", "light", "--think", "auto")[0] == 0
    assert ProfileStore(home).get("light").think is False  # back to the built-in profile's own value
    report = run_json(home, capsys, "profile", "show", "pro")
    assert "not by Asble" in report["training_status"] and report["installed"] is False
    assert run(home, capsys, "profile", "create", "mine", "--model", "qwen3-0.6b", "--think", "off")[0] == 0
    assert ProfileStore(home).get("mine").api_id == "asble-mine"
    code, _, err = run(home, capsys, "profile", "create", "bad", "--model", "not-a-model")
    assert code == 1 and "not a catalog model" in err
    assert run(home, capsys, "profile", "delete", "mine")[0] == 0


def test_router_policy_kill_switch_and_explain(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(home, capsys, "router", "external", "on")[0] == 0
    assert run(home, capsys, "router", "kill-switch", "on")[0] == 0
    assert kill_switch_active(home) and run_json(home, capsys, "router", "show")["kill_switch"] is True
    assert run(home, capsys, "router", "kill-switch", "off")[0] == 0 and not kill_switch_active(home)
    assert run(home, capsys, "router", "set", "monthly_budget_usd=3")[0] == 0
    assert RouterStore(home).policy().monthly_budget_usd == 3
    code, _, err = run(home, capsys, "router", "set", "budget=3")
    assert code == 1 and "budget" in err
    code, out, _ = run(home, capsys, "router", "explain", "write", "a", "python", "function")
    assert code == 1 and "not installed" in out and "nothing was generated or sent" in out


# ---------------------------------------------------------------------------------- H providers
def test_provider_tokens_are_stored_privately_and_never_printed(home: Home, capsys: pytest.CaptureFixture[str],
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(home, capsys, "providers", "add", "office", "--url", "https://llm.example.org/v1", "--model", "big",
               "--price-in", "0.5", "--price-out", "1.5")[0] == 0
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-test-not-real-123\n"))
    code, out, _ = run(home, capsys, "providers", "token", "office", "--stdin")
    assert code == 0 and "sk-test-not-real-123" not in out
    token_file = home.credential_path("provider-office")
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    listed = {p["name"]: p for p in run_json(home, capsys, "providers", "list")}
    assert listed["office"]["token"] == "set" and "sk-test" not in json.dumps(listed)
    code, _, err = run(home, capsys, "providers", "add", "plain", "--url", "http://llm.example.org/v1")
    assert code == 1 and "https" in err
    assert run(home, capsys, "providers", "remove", "office")[0] == 0 and not token_file.exists()


# ---------------------------------------------------------------------------------- O storage and backups
def test_backup_restores_state_and_keeps_what_it_replaced(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    ProfileStore(home).use("max")
    made = run_json(home, capsys, "backup", "create")
    assert made["credentials_included"] is False and made["files"] >= 1
    ProfileStore(home).use("light")
    code, _, _ = run(home, capsys, "backup", "restore", made["path"], "--yes")
    assert code == 0 and ProfileStore(home).selected_name() == "max"
    assert list(home.root.glob(".restore-previous-*/profiles.json"))  # the replaced file was moved aside
    assert run_json(home, capsys, "backup", "verify", made["path"])["sha256_matches"] is True
    archive = Path(made["path"])
    archive.write_bytes(archive.read_bytes() + b"tampered")
    code, _, err = run(home, capsys, "backup", "restore", str(archive), "--yes")
    assert code == 1 and "does not match" in err and "not opened" in err
    junk = home.root / "junk.tar.gz"
    junk.write_bytes(b"not a backup")
    code, _, err = run(home, capsys, "backup", "verify", str(junk))
    assert code == 1 and "cannot be read as a backup" in err


def test_backups_refuse_entries_outside_the_home(tmp_path: Path) -> None:
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as archive:
        payload = tmp_path / "payload"
        payload.write_text("x")
        archive.add(payload, arcname="../outside")
    with pytest.raises(PlatformError, match="unsafe entry"):
        backup_verify(evil)


def test_storage_manifest_and_weight_verification(tiny_store: Any) -> None:
    home = Home(tiny_store.home, store=tiny_store)
    manifest = storage_manifest(home, write=True)
    names = {m["name"] for m in manifest["models"]}
    assert names == {"qwen3-1.7b", "qwen2.5-1.5b"} and home.storage_manifest_path.is_file()
    assert all(m["weights_sha256"] and m["repo"] for m in manifest["models"])
    assert all(result["ok"] for result in verify_models(home))
    weights = next((tiny_store.models_dir / "qwen2.5-1.5b").glob("*.safetensors"))
    with open(weights, "r+b") as handle:
        handle.seek(-1, 2)
        last = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([last[0] ^ 1]))
    results = {r["name"]: r for r in verify_models(home)}
    assert results["qwen2.5-1.5b"]["ok"] is False and results["qwen3-1.7b"]["ok"] is True


# ---------------------------------------------------------------------------------- L, N: conversations, memory
def test_conversations_list_show_export_delete(home: Home, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = ConversationStore(home)
    conversation = store.new("vps")
    conversation.messages += [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}]
    conversation.routes.append({"model": "qwen2.5-1.5b", "location": "vps"})
    store.save(conversation)
    [listed] = run_json(home, capsys, "conversations", "list")
    assert listed["title"] == "What is 2+2?" and listed["messages"] == 2
    code, out, _ = run(home, capsys, "conversations", "show", conversation.id)
    assert code == 0 and "## qwen2.5-1.5b (vps)" in out
    target = tmp_path / "talk.md"
    assert run(home, capsys, "conversations", "export", conversation.id, "-o", str(target))[0] == 0
    assert "What is 2+2?" in target.read_text()
    assert run(home, capsys, "conversations", "delete", conversation.id)[0] == 0
    assert store.list() == []
    code, _, err = run(home, capsys, "conversations", "show", "../../etc/passwd")
    assert code == 1 and "not a conversation id" in err


def test_document_memory_add_search_forget(home: Home, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    notes = tmp_path / "notes.md"
    notes.write_text("The server listens on 127.0.0.1 port 8000 behind an SSH tunnel.\n\nBackups run weekly.\n")
    assert run(home, capsys, "memory", "add", str(notes))[0] == 0
    hits = run_json(home, capsys, "memory", "search", "ssh", "tunnel")
    assert hits and "SSH tunnel" in hits[0]["text"]
    assert run(home, capsys, "memory", "forget", "--all")[0] == 0
    assert run_json(home, capsys, "memory", "list") == []
    code, _, err = run(home, capsys, "memory", "add", str(tmp_path / "missing.md"))
    assert code == 1 and "does not exist" in err


# ---------------------------------------------------------------------------------- T plugins, Q security
def _trust(home: Home, capsys: pytest.CaptureFixture[str], name: str, *, sandboxed: bool = True) -> int:
    """Trust plugin NAME, to run in a sandbox where this machine can make one (test_plugin_sandbox.py tests it)."""
    from foundation_model.services import sandbox

    flags = [] if sandboxed and sandbox.support().available else ["--no-sandbox"]
    return run(home, capsys, "plugins", "trust", name, "--yes", *flags)[0]


def test_plugins_run_only_when_trusted_and_unchanged(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    marker = home.plugin_data_dir / "demo" / "ran"  # its data folder: the one place a sandboxed plugin can write
    folder = home.plugins_dir / "demo"
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text('{"name": "demo", "version": "1.0", "description": "test plugin"}')
    (folder / "plugin.py").write_text("def main(argv, context):\n"
                                      "    (context.data_dir / 'ran').write_text(' '.join(argv))\n    return 0\n")
    plugin_run = ["plugins", "run", "--home", str(home.root), "demo"]  # what follows the name goes to the plugin
    assert dispatch(plugin_run) == 1
    assert "not trusted" in capsys.readouterr().err and not marker.exists()
    assert _trust(home, capsys, "demo") == 0
    assert dispatch([*plugin_run, "a", "b"]) == 0
    assert marker.read_text() == "a b"
    marker.unlink()
    (folder / "plugin.py").write_text((folder / "plugin.py").read_text() + "# changed\n")
    assert dispatch(plugin_run) == 1
    assert "changed since you trusted it" in capsys.readouterr().err and not marker.exists()
    assert run_json(home, capsys, "plugins", "list")[0]["status"] == "changed since trusted"


@pytest.mark.parametrize("sandboxed", [True, False])
def test_a_failing_plugin_is_reported_as_the_plugins_error(home: Home, capsys: pytest.CaptureFixture[str],
                                                          monkeypatch: pytest.MonkeyPatch, sandboxed: bool) -> None:
    from foundation_model.services import sandbox

    if sandboxed and not sandbox.support().available:
        pytest.skip(f"no sandbox here: {sandbox.support().reason}")
    folder = home.plugins_dir / "broken"
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text('{"name": "broken", "version": "1.0", "description": "test plugin"}')
    (folder / "plugin.py").write_text("def main(argv, context):\n    open(argv[0])\n")
    assert _trust(home, capsys, "broken", sandboxed=sandboxed) == 0
    plugin_run = ["plugins", "run", "--home", str(home.root), "broken", "missing.txt"]
    monkeypatch.delenv("ASBLE_DEBUG", raising=False)
    assert dispatch(plugin_run) == 1
    err = capsys.readouterr().err
    assert "plugin broken failed: FileNotFoundError" in err and "Traceback" not in err
    monkeypatch.setenv("ASBLE_DEBUG", "1")  # its author can see where
    if sandboxed:  # the traceback comes from the plugin's own process
        assert dispatch(plugin_run) == 1
        err = capsys.readouterr().err
        assert "Traceback" in err and "FileNotFoundError: [Errno 2] No such file or directory: 'missing.txt'" in err
    else:
        with pytest.raises(FileNotFoundError):
            dispatch(plugin_run)


def test_a_plugin_for_a_newer_interface_is_refused_before_it_loads(home: Home,
                                                                   capsys: pytest.CaptureFixture[str]) -> None:
    from foundation_model.services.plugins import PLUGIN_API_VERSION

    marker = home.plugin_data_dir / "future" / "loaded"
    folder = home.plugins_dir / "future"
    folder.mkdir(parents=True)
    (folder / "plugin.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('x')\n\n\n"
                                      "def main(argv, context):\n    return context.api_version\n")
    for declared, refused in ((PLUGIN_API_VERSION + 1, "is written for plugin interface version"),
                              ("1", "must be a whole number"), (0, "must be a whole number")):
        (folder / "plugin.json").write_text(json.dumps({"name": "future", "version": "1.0", "description": "test",
                                                        "api_version": declared}))
        assert _trust(home, capsys, "future") == 0
        assert dispatch(["plugins", "run", "--home", str(home.root), "future"]) == 1
        assert refused in capsys.readouterr().err and not marker.exists()  # its code never ran
    (folder / "plugin.json").write_text(json.dumps({"name": "future", "version": "1.0", "description": "test",
                                                    "api_version": PLUGIN_API_VERSION}))
    assert _trust(home, capsys, "future") == 0
    assert dispatch(["plugins", "run", "--home", str(home.root), "future"]) == PLUGIN_API_VERSION and marker.exists()


def test_security_audit_reports_problems(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    checks = {c["check"]: c for c in run_json(home, capsys, "security", "audit")}
    assert checks["API keys"]["status"] == "warn" and checks["external routing"]["status"] == "ok"
    run(home, capsys, "server", "keys", "create", "owner", "--scope", "admin")
    home.keys_path.chmod(0o644)
    RouterStore(home).update(external_enabled=True, confirm_each_request=False)
    code, out, _ = run(home, capsys, "security", "audit", "--json")
    checks = {c["check"]: c for c in json.loads(out)}
    assert code == 1 and checks["key file"]["status"] == "fail"
    assert checks["external routing"]["status"] == "warn"


# ---------------------------------------------------------------------------------- I training (read-only)
def test_training_commands_are_read_only(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(home, capsys, "train", "start")
    assert code == 3 and "TRAINING LOCKED" in out
    status = run_json(home, capsys, "train", "status")
    assert status["lock"]["locked"] is True and "read-only" in status["note"]


# ---------------------------------------------------------------------------------- E hub (mocked Hub)
def _hub_transport(calls: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        path = request.url.path
        if path == "/api/models":
            nxt = '<https://huggingface.co/api/models?limit=2&cursor=abc>; rel="next"'
            return httpx.Response(200, json=[{"id": "Qwen/Qwen3-0.6B", "downloads": 10, "likes": 2},
                                             {"id": "someone/other", "downloads": 1}], headers={"link": nxt})
        if path == "/api/models/someone/other" and request.url.params.get("expand[]"):
            return httpx.Response(200, json={"inferenceProviderMapping": {
                "acme": {"status": "live", "providerId": "other", "task": "conversational"}}})
        if path == "/api/models/someone/other":
            return httpx.Response(200, json={"sha": "abc123", "config": {"model_type": "qwen2"},
                                             "cardData": {"license": "mit"},
                                             "siblings": [{"rfilename": "model.safetensors", "size": 1000,
                                                           "lfs": {"sha256": "f" * 64}}]})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_hub_pages_cache_and_compatibility(home: Home) -> None:
    calls: list[str] = []
    hub = HubClient(home, endpoint="https://huggingface.co", transport=_hub_transport(calls))
    page = hub.models(category="coding", limit=2)
    assert [m["id"] for m in page.items] == ["Qwen/Qwen3-0.6B", "someone/other"]
    assert page.items[0]["in_asble_catalog"] == "qwen3-0.6b" and page.items[1]["in_asble_catalog"] is None
    assert page.next_cursor and not page.cached
    assert hub.models(category="coding", limit=2).cached and len(calls) == 1  # the second answer is the cache
    with pytest.raises(PlatformError, match="not a Hub model-list cursor"):
        hub.models(cursor="https://evil.example.org/api/models?cursor=x")
    info = hub.inspect("someone/other")
    assert info["compatibility"]["status"] == "architecture supported, not reviewed"
    assert info["license"] == "mit" and info["total_bytes"] == 1000
    assert hub.providers("someone/other")["providers"][0]["provider"] == "acme"
    assert compatibility("x/y", {"config": {"model_type": "mamba"}})["status"] == "not supported"
    with pytest.raises(PlatformError):
        hub.inspect("not a model id")
    Favorites(home).add("someone/other", "try later")
    assert [f["id"] for f in Favorites(home).all()] == ["someone/other"]


# ---------------------------------------------------------------------------------- P api, A dashboard, R monitor
def test_api_dashboard_and_monitor(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    endpoints = {(e["method"], e["path"]): e["key"] for e in run_json(home, capsys, "api", "endpoints")}
    assert endpoints[("GET", "/health")] == "none" and endpoints[("POST", "/v1/chat/completions")] == "chat"
    assert endpoints[("GET", "/api/v1/server/audit")] == "admin"
    dashboard = run_json(home, capsys, "dashboard")
    assert list(dashboard["footer"]) == ["MODEL", "RUNTIME", "SPEED", "TOKENS", "CONTEXT", "SERVER"]
    snapshot = run_json(home, capsys, "monitor", "--once", "--local")
    assert snapshot["source"] == "this computer" and snapshot["memory"]["total_bytes"] > 0


def test_the_dashboard_labels_a_server_as_it_labels_itself(home: Home, capsys: pytest.CaptureFixture[str],
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from foundation_model.services.remote import RemoteStore

    status = {"location": "vps", "uptime_seconds": 5, "selected_profile": "pro",
              "model": {"model": "qwen2.5-1.5b", "precision": "bf16", "context": 8192},
              "external_routing": {"enabled": False}, "counters": {"prompt_tokens": 120, "completion_tokens": 30}}
    fake = SimpleNamespace(config=SimpleNamespace(name="vps", url="http://127.0.0.1:8000"),
                           status=lambda: status, metrics=lambda: {"server": {"writing_tokens_per_second": 5.4}})
    monkeypatch.setattr(RemoteStore, "selected_name", lambda self: "vps")
    monkeypatch.setattr(RemoteStore, "client", lambda self, name=None, **kw: fake)
    dashboard = run_json(home, capsys, "dashboard")
    assert dashboard["footer"]["RUNTIME"] == "Asble engine · vps" and dashboard["footer"]["TOKENS"] == "120→30"
    assert any("answers are written on that server (vps)" in line for line in dashboard["lines"])
    status["location"] = "server"  # a server that is not labelled a VPS is not called one
    dashboard = run_json(home, capsys, "dashboard")
    assert dashboard["footer"]["RUNTIME"] == "Asble engine · server"
    assert not any("vps" in line.lower() for line in dashboard["lines"] if not line.startswith("SERVER"))


def test_a_missing_optional_package_is_explained(home: Home, capsys: pytest.CaptureFixture[str],
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: Any, **kwargs: Any) -> Any:
        raise ModuleNotFoundError("No module named 'httpx'", name="httpx")

    monkeypatch.setattr(HubClient, "models", missing)
    code, _, err = run(home, capsys, "hub", "search", "coding")
    assert code == 1 and 'pip install "foundation-model[cli]"' in err and "Traceback" not in err


def test_piped_input_never_waits_for_an_open_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import time

    from foundation_model.app.groups import _piped_input

    read_end, write_end = os.pipe()
    with os.fdopen(read_end, "r") as stream:
        monkeypatch.setattr("sys.stdin", stream)
        started = time.monotonic()
        assert _piped_input(wait=0.2) == ""  # a script left standard input open: do not hang
        assert time.monotonic() - started < 5
        os.write(write_end, b"notes from a pipe\n")
        os.close(write_end)
        assert _piped_input(wait=0.2) == "notes from a pipe\n"


def test_an_external_answer_says_where_the_conversation_went(capsys: pytest.CaptureFixture[str]) -> None:
    from types import SimpleNamespace

    from foundation_model.app.groups import _stream_answer
    from foundation_model.services.remote import StreamEvent, privacy_note

    said = "this conversation was sent to office (llm.example.org), outside this server"
    info = {"route": {"location": "external", "provider": "office", "model": "big-model"}, "privacy": said}
    assert privacy_note(info) == said
    assert privacy_note({"route": {"location": "external", "provider": "office"}}) == \
        "this conversation was sent to office, outside this server"  # an older server that gave no line
    assert privacy_note({"route": {"location": "vps", "model": "qwen2.5-1.5b"}}) is None

    class FakeClient:  # a server's events, as the remote client turns them out
        config = SimpleNamespace(name="vps")

        def stream_chat(self, _messages: Any, **_options: Any) -> Any:
            yield StreamEvent("route", data=info)
            yield StreamEvent("answer", text="Hi")
            yield StreamEvent("done", data={"usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    args = SimpleNamespace(model=None, think=None, allow_external=True, max_tokens=None, private=False)
    answer, _route, _done = _stream_answer(FakeClient(), [{"role": "user", "content": "hello"}], args)
    out = capsys.readouterr()
    assert answer == "Hi" and out.out.strip() == "Hi"
    assert "EXTERNAL office: big-model" in out.err and f"\n  {said}" in out.err


def test_a_fallback_says_why() -> None:
    from foundation_model.services.remote import fallback_note, route_label

    info = {"route": {"fallback": True, "step": "fallback", "location": "vps", "model": "qwen2.5-1.5b",
                      "profile": "max", "reasons": [
                          "profile max (ASBLE AI MAX); the request named this profile (asble-max)",
                          "task rule: chat (no code or reasoning rule matched)",
                          "profile: qwen3-4b is not installed on this server (asble pull qwen3-4b)",
                          "fallback: qwen2.5-1.5b is installed (bf16) and fits in memory",
                          "this is not the first choice: the ones above could not be used"]}}
    assert fallback_note(info) == "fallback, because profile: qwen3-4b is not installed on this server " \
                                  "(asble pull qwen3-4b)"
    assert route_label(info, "vps") == "REMOTE vps · vps · qwen2.5-1.5b (max) · fallback"
    assert fallback_note({"route": {"fallback": False}}) is None
