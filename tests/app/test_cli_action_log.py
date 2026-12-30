"""Changes made with asble commands on the server are recorded in its audit log as ``admin_command``
events: what was changed, by name, and who ran the command; never a setting's value, a URL or a token.
A home that runs no server gets no log, and root does not write into the server account's log."""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.cli import main
from foundation_model.app.groups import dispatch
from foundation_model.services import audit
from foundation_model.services.audit import AuditLog
from foundation_model.services.paths import Home


@pytest.fixture()
def server_home(tmp_path: Path) -> Home:
    """A home that runs a server: it has a server/ folder."""
    home = Home(tmp_path / "server-home")
    home.server_dir.mkdir(parents=True)
    return home


@pytest.fixture(autouse=True)
def _no_login_or_sudo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Who ran a command depends on the machine: no terminal login and no sudo, unless a test sets them."""
    def no_terminal() -> str:
        raise OSError("no terminal")

    monkeypatch.setattr(audit.os, "getlogin", no_terminal)
    monkeypatch.delenv("SUDO_USER", raising=False)


def changes(home: Home) -> list[dict[str, Any]]:
    return AuditLog(home.audit_dir).search(kinds=["admin_command"], limit=100)


def run(home: Home, *argv: str) -> int:
    return dispatch([*argv, "--home", str(home.root)])


def without_time(event: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in event.items() if k != "ts"}, sort_keys=True)


def test_profile_use_on_the_server_writes_an_event(server_home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(server_home, "profile", "use", "pro") == 0
    [event] = changes(server_home)
    assert event["action"] == "profile use" and event["profile"] == "pro"
    assert event["user"] and "login" not in event and "sudo_user" not in event and event["ts"]
    assert "asble:" not in capsys.readouterr().err


@pytest.mark.parametrize("argv", [("profile", "list"), ("profile", "show", "pro"), ("router", "show"),
                                  ("server", "config"), ("providers", "list"), ("plugins", "list"),
                                  ("storage", "status"), ("plugins", "untrust", "nothing-trusted"),
                                  ("providers", "token", "nobody", "--clear")])
def test_commands_that_change_nothing_write_nothing(server_home: Home, capsys: pytest.CaptureFixture[str],
                                                    argv: tuple[str, ...]) -> None:
    assert run(server_home, *argv) == 0
    assert changes(server_home) == []


def test_a_refused_change_writes_nothing(server_home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(server_home, "profile", "use", "no-such-profile") == 1
    assert run(server_home, "providers", "remove", "no-such-provider") == 1
    assert run(server_home, "router", "set", "no_such_setting=1") == 1
    assert changes(server_home) == []


def test_settings_are_recorded_by_name_never_by_value(server_home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(server_home, "router", "set", "monthly_budget_usd=7.25") == 0
    assert run(server_home, "server", "config", "--set", "requests_per_minute=43") == 0
    assert run(server_home, "server", "config", "--unset", "requests_per_minute") == 0
    assert run(server_home, "providers", "add", "office", "--url", "https://llm.example.org/v1", "--price-in", "3.5",
               "--model", "big-model", "--enable") == 0
    assert run(server_home, "providers", "add", "office", "--price-out", "9.5") == 0  # a change to one that exists
    assert run(server_home, "router", "external", "on") == 0
    assert run(server_home, "router", "kill-switch", "on") == 0
    events = changes(server_home)
    assert [e["action"] for e in events] == ["router set", "server config", "server config", "providers add",
                                             "providers add", "router external", "router kill-switch"]
    assert events[0]["settings"] == ["monthly_budget_usd"]
    assert events[1]["settings"] == events[2]["settings"] == ["requests_per_minute"]
    assert (events[3]["provider"], events[3]["created"], events[3]["settings"]) == (
        "office", True, ["enable", "model", "price_in", "url"])
    assert (events[4]["created"], events[4]["settings"]) == (False, ["price_out"])
    assert events[5]["state"] == events[6]["state"] == "on"
    recorded = " ".join(without_time(e) for e in events)
    for value in ("7.25", "43", "3.5", "9.5", "llm.example.org", "big-model"):
        assert value not in recorded, value


def test_a_provider_token_is_recorded_as_saved_and_never_written(server_home: Home,
                                                                 capsys: pytest.CaptureFixture[str],
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(server_home, "providers", "add", "office", "--url", "https://llm.example.org/v1") == 0
    token = "tok-" + "7f3a9c2e5b8d1f4a6c0e"
    monkeypatch.setattr(sys, "stdin", io.StringIO(token + "\n"))
    assert run(server_home, "providers", "token", "office", "--stdin") == 0
    assert run(server_home, "providers", "token", "office", "--clear") == 0
    assert run(server_home, "providers", "token", "office", "--clear") == 0  # nothing left to remove: no event
    assert run(server_home, "providers", "remove", "office") == 0
    events = changes(server_home)
    assert [(e["action"], e.get("result")) for e in events] == [
        ("providers add", None), ("providers token", "saved"), ("providers token", "removed"),
        ("providers remove", None)]
    assert all(e["provider"] == "office" for e in events)
    assert token not in (server_home.audit_dir / "audit.jsonl").read_text(encoding="utf-8")


def test_profile_changes_name_the_profile_and_the_settings(server_home: Home,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    assert run(server_home, "profile", "create", "notes", "--model", "qwen3-0.6b", "--max-new-tokens", "300") == 0
    assert run(server_home, "profile", "configure", "notes", "--title", "Notes helper") == 0
    assert run(server_home, "profile", "delete", "notes") == 0
    assert run(server_home, "profile", "configure", "pro", "--max-new-tokens", "200") == 0
    assert run(server_home, "profile", "delete", "pro") == 0  # a built-in one goes back to its defaults
    events = changes(server_home)
    assert [(e["action"], e["profile"]) for e in events] == [
        ("profile create", "notes"), ("profile configure", "notes"), ("profile delete", "notes"),
        ("profile configure", "pro"), ("profile delete", "pro")]
    assert events[0]["model"] == "qwen3-0.6b" and events[1]["settings"] == ["title"]
    assert events[2]["builtin"] is False and events[4]["builtin"] is True
    assert "Notes helper" not in without_time(events[1])


def test_who_ran_the_command(server_home: Home, capsys: pytest.CaptureFixture[str],
                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUDO_USER", "owner")
    monkeypatch.setattr(audit.os, "getlogin", lambda: "someone-else")
    assert run(server_home, "router", "kill-switch", "off") == 0
    [event] = changes(server_home)
    assert (event["state"], event["sudo_user"], event["login"]) == ("off", "owner", "someone-else")
    assert event["user"] and event["user"] != "someone-else"


def test_a_home_that_runs_no_server_gets_no_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "laptop")
    assert run(home, "profile", "use", "pro") == 0
    assert not home.server_dir.exists()


def test_root_does_not_write_into_the_server_accounts_log(server_home: Home, capsys: pytest.CaptureFixture[str],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "_effective_uid", lambda: 0)
    monkeypatch.setattr(audit, "_owner", lambda path: 4321)
    monkeypatch.setattr(audit, "_account_name", lambda uid: {4321: "asble", 0: "root"}.get(uid))
    assert run(server_home, "profile", "use", "max") == 0  # the change itself stands
    err = capsys.readouterr().err
    assert "this change was not recorded in the audit log" in err and "belongs to asble" in err
    assert "run the command as asble" in err
    assert not server_home.audit_dir.exists()
    monkeypatch.setattr(audit, "_owner", lambda path: 0)  # root's own home: recorded
    assert run(server_home, "profile", "use", "pro") == 0
    assert [e["profile"] for e in changes(server_home)] == ["pro"]


def test_a_log_that_cannot_be_written_is_reported_and_the_change_stands(server_home: Home,
                                                                        capsys: pytest.CaptureFixture[str]) -> None:
    server_home.audit_dir.write_text("a file where the audit folder should be", encoding="utf-8")
    assert run(server_home, "profile", "use", "max") == 0
    assert "this change was not recorded in the audit log" in capsys.readouterr().err
    assert run(server_home, "profile", "show", "--json") == 0
    assert json.loads(capsys.readouterr().out)["api_id"] == "asble-max"


def test_storage_clean_records_what_it_removed(tiny_store: Any, capsys: pytest.CaptureFixture[str],
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    home = Home.of(tiny_store)
    home.server_dir.mkdir(parents=True)
    part = tiny_store.downloads_dir / "qwen3-4b" / "model.safetensors.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"x" * 3000)
    when = time.time() - 7200
    os.utime(part, (when, when))
    assert run(home, "storage", "clean") == 0  # no terminal and no --yes: nothing removed, nothing recorded
    assert part.exists() and changes(home) == []
    assert run(home, "storage", "clean", "--yes") == 0
    [event] = changes(home)
    assert (event["action"], event["removed"], event["freed_bytes"]) == ("storage clean", 1, 3000)


def test_backups_and_restores_are_recorded(server_home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(server_home, "backup", "create", "--json") == 0
    made = json.loads(capsys.readouterr().out)
    [event] = changes(server_home)
    assert event["action"] == "backup create" and event["file"] == made["path"]
    assert (event["encrypted"], event["credentials_included"], event["older_removed"]) == (False, False, 0)
    assert run(server_home, "backup", "restore", made["path"], "--dry-run") == 0
    assert len(changes(server_home)) == 1
    assert run(server_home, "backup", "restore", made["path"], "--yes") == 0
    last = changes(server_home)[-1]
    assert (last["action"], last["file"], last["restored"]) == ("backup restore", made["path"], made["files"])


def test_trusting_a_plugin_records_the_code_it_trusted(server_home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    folder = server_home.plugins_dir / "demo"
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text('{"name": "demo", "version": "1.0", "description": "test plugin"}')
    (folder / "plugin.py").write_text("def main(argv, context):\n    return 0\n")
    assert run(server_home, "plugins", "trust", "demo", "--yes") == 0
    assert run(server_home, "plugins", "untrust", "demo") == 0
    trusted, untrusted = changes(server_home)
    assert (trusted["action"], trusted["plugin"], len(trusted["sha256"])) == ("plugins trust", "demo", 64)
    assert trusted["sandbox"] is True  # trusted to run in its sandbox, not with all the owner's rights
    assert (untrusted["action"], untrusted["plugin"]) == ("plugins untrust", "demo")


def test_model_commands_are_recorded(tiny_store: Any, capsys: pytest.CaptureFixture[str],
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    home = Home.of(tiny_store)
    home.server_dir.mkdir(parents=True)
    root = str(tiny_store.home)
    assert main(["--home", root, "default", "think", "--plain"]) == 0
    assert main(["--home", root, "pull", "think", "--yes", "--no-adapter", "--plain"]) == 0  # already installed
    assert main(["--home", root, "rm", "think", "--yes", "--plain"]) == 0
    assert main(["--home", root, "rm", "think", "--yes", "--plain"]) == 2  # nothing left to remove
    events = changes(home)
    assert [(e["action"], e["model"]) for e in events] == [("default", "qwen3-1.7b"), ("rm", "qwen3-1.7b")]
    assert events[1]["precision"] == "bf16"
