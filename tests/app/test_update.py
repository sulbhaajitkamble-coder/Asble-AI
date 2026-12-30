"""``asble update``: an installation laid out as the Linux installer leaves it, updated from a local origin.

The origin is a git repository in a temporary directory, the installed code a shallow clone of it
(as install.sh makes one), and deploy/install_vps.sh a stand-in that records how it was run and
which version of the code ran it.  Nothing here reaches the network or runs the real installer."""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from foundation_model.app.cli import main
from foundation_model.app.groups import dispatch
from foundation_model.services import update as updates

REPO = Path(__file__).resolve().parents[2]
STAND_IN = """#!/usr/bin/env bash
# a stand-in for deploy/install_vps.sh: records how it was run, and by which version of the code
set -eu
here="$(cd "$(dirname "$0")/.." && pwd)"
prefix="$(dirname "$here")"
echo "version=$(cat "$here/VERSION") args=$*" >> "$prefix/installer-calls.txt"
if [ -f "$prefix/fail-installer" ]; then echo "pip could not reach pypi.org" >&2; exit 4; fi
"""


def git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.org",
           "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.org",
           "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    done = subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True, env=env)
    return done.stdout.strip()


def commit(repo: Path, files: dict[str, str], message: str) -> str:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def install(tmp_path: Path) -> SimpleNamespace:
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    commit(origin, {"deploy/install_vps.sh": STAND_IN, "VERSION": "1\n",
                    "pyproject.toml": "[project]\nname = 'asble'\ndependencies = []\n"}, "First version")
    prefix = tmp_path / "opt-asble"
    for directory in ("venv", "model"):
        (prefix / directory).mkdir(parents=True)
    (prefix / updates.MARKER).touch()
    (prefix / "model" / "metadata.json").write_text("{}", encoding="utf-8")
    git(tmp_path, "clone", "-q", "--depth", "1", "--branch", "main", f"file://{origin}", str(prefix / "src"))
    first = git(prefix / "src", "rev-parse", "HEAD")
    commit(origin, {"VERSION": "2\n", "README.md": "faster\n"}, "Make the chat faster")
    newest = commit(origin, {"VERSION": "3\n", "pyproject.toml": "[project]\nname = 'asble'\ndependencies = ['httpx']\n"},
                    "Add a dependency")
    return SimpleNamespace(origin=origin, prefix=prefix, src=prefix / "src", first=first, newest=newest,
                           bin=tmp_path / "bin", calls=prefix / "installer-calls.txt")


def update(inst: SimpleNamespace, capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = dispatch(["update", *argv, "--prefix", str(inst.prefix), "--bin-dir", str(inst.bin)])
    out, err = capsys.readouterr()
    return code, out, err


def head(inst: SimpleNamespace) -> str:
    return git(inst.src, "rev-parse", "HEAD")


def previous(inst: SimpleNamespace) -> str:
    return git(inst.src, "rev-parse", "--verify", "--quiet", updates.PREVIOUS_REF)


def calls(inst: SimpleNamespace) -> list[str]:
    return inst.calls.read_text(encoding="utf-8").splitlines() if inst.calls.exists() else []


# ---------------------------------------------------------------------------------- what changes
def test_check_shows_what_changes_and_changes_nothing(install: SimpleNamespace,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _err = update(install, capsys, "--check")
    assert code == 0, out
    assert f"version {install.first[:12]} (branch main, from file://{install.origin})" in out
    assert f"newest version: {install.newest[:12]}, 2 commit(s) newer:" in out
    assert out.index("Add a dependency") < out.index("Make the chat faster")  # newest first
    assert "files: 3 changed" in out and "the dependencies change (pyproject.toml)" in out
    assert head(install) == install.first and not calls(install)
    code, out, _err = update(install, capsys, "--check", "--json")
    plan = json.loads(out)
    assert code == 0 and plan["up_to_date"] is False and plan["direction"] == "forward"
    assert plan["total_commits"] == 2 and plan["dependencies_change"] is True
    assert [c["subject"] for c in plan["commits"]] == ["Add a dependency", "Make the chat faster"]
    assert plan["target"] == install.newest and head(install) == install.first
    assert main(["update", "--json", "--prefix", str(install.prefix)]) == 1  # --json only shows a plan
    assert "add --check" in capsys.readouterr().err
    assert plan["breaking"] == [] and "change what clients may rely on" not in update(install, capsys, "--check")[1]


def test_commits_that_say_they_break_clients_are_pointed_out(install: SimpleNamespace,
                                                             capsys: pytest.CaptureFixture[str],
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    breaking = commit(install.origin, {"VERSION": "4\n"}, "Breaking: rename the usage endpoint's fields")
    commit(install.origin, {"VERSION": "5\n"}, "breaking: the router's budget setting is now in cents")
    monkeypatch.setattr(updates, "SHOWN_COMMITS", 1)  # a breaking commit beyond the list shown is still named
    code, out, _err = update(install, capsys, "--check")
    assert code == 0 and "... and 3 older" in out
    assert "2 of these commit(s) change what clients may rely on (the API, the server's settings or a command), so " \
           "programs that use the server may need changes: see 'Versions and compatibility' in docs/API_GUIDE.md" in out
    assert f"  {breaking[:12]}  Breaking: rename the usage endpoint's fields" in out
    plan = json.loads(update(install, capsys, "--check", "--json")[1])
    assert [c["subject"] for c in plan["breaking"]] == ["breaking: the router's budget setting is now in cents",
                                                        "Breaking: rename the usage endpoint's fields"]
    assert updates.is_breaking("  Breaking: x") and not updates.is_breaking("Fix the breaking test")


def test_update_installs_the_newest_version_and_rollback_goes_back_and_forth(
        install: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _err = update(install, capsys, "--yes", "--skip-test")
    assert code == 0, out
    assert head(install) == install.newest and previous(install) == install.first
    # the new version's installer ran, as install.sh runs it
    assert calls(install) == [f"version=3 args=--prefix {install.prefix} --bin-dir {install.bin} --skip-test"]
    assert f"updated from {install.first[:12]} to {install.newest[:12]}" in out

    code, out, _err = update(install, capsys, "--yes")
    assert code == 0 and "this is the newest version" in out and len(calls(install)) == 1

    code, out, _err = update(install, capsys, "--rollback", "--yes")
    assert code == 0, out
    assert f"rolling back to {install.first[:12]}" in out and "takes away 2 commit(s)" in out
    assert head(install) == install.first and previous(install) == install.newest
    assert calls(install)[-1] == f"version=1 args=--prefix {install.prefix} --bin-dir {install.bin}"

    code, out, _err = update(install, capsys, "--rollback", "--yes")  # again: forward to where it was
    assert code == 0 and "going forward again" in out
    assert head(install) == install.newest and previous(install) == install.first


def test_install_sh_keeps_the_same_record_of_the_previous_version() -> None:
    script = (REPO / "install.sh").read_text(encoding="utf-8")
    assert f'update-ref {updates.PREVIOUS_REF} "$before"' in script
    assert f'"{updates.PREVIOUS_REF}^{{commit}}"' in script
    assert updates.MARKER in script


# ---------------------------------------------------------------------------------- asking first
def test_nothing_changes_without_a_yes(install: SimpleNamespace, capsys: pytest.CaptureFixture[str],
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # no terminal to ask in
    code, _out, err = update(install, capsys)
    assert code == 1 and "add --yes" in err and head(install) == install.first and not calls(install)

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    answers = iter(["n", "yes"])
    asked: list[str] = []

    def answer(prompt: str = "") -> str:
        asked.append(prompt)
        return next(answers)

    monkeypatch.setattr("sys.stdin", Terminal(""))
    monkeypatch.setattr("builtins.input", answer)
    code, out, _err = update(install, capsys)
    assert code == 1 and "nothing was changed" in out and head(install) == install.first
    code, out, _err = update(install, capsys, "--skip-test")
    assert code == 0 and head(install) == install.newest
    assert asked == [f"Update Asble from {install.first[:12]} to {install.newest[:12]}? [y/N] "] * 2


# ---------------------------------------------------------------------------------- when it stops
def test_a_failed_installer_is_reported_with_the_way_on(install: SimpleNamespace,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    (install.prefix / "fail-installer").touch()
    code, _out, err = update(install, capsys, "--yes")
    assert code == 4
    assert f"the code in {install.src} is now {install.newest[:12]}" in err
    assert "sudo asble update --reinstall" in err and "sudo asble update --rollback" in err
    (install.prefix / "fail-installer").unlink()
    code, out, _err = update(install, capsys, "--reinstall", "--yes")
    assert code == 0 and "the installer runs again for this version" in out
    assert [line.split()[0] for line in calls(install)] == ["version=3", "version=3"]


@pytest.mark.parametrize("damage,message", [
    ("changed_file", "were changed (VERSION)"),
    ("no_model", "no model is installed"),
    ("not_root", "needs root"),
    ("rewritten_history", "no longer contains the installed version"),
    ("unreachable_origin", "could not be downloaded"),
])
def test_an_update_that_cannot_be_made_changes_nothing(install: SimpleNamespace, capsys: pytest.CaptureFixture[str],
                                                       monkeypatch: pytest.MonkeyPatch, damage: str,
                                                       message: str) -> None:
    if damage == "changed_file":
        (install.src / "VERSION").write_text("edited by hand\n", encoding="utf-8")
    elif damage == "no_model":
        (install.prefix / "model" / "metadata.json").unlink()
    elif damage == "not_root":
        monkeypatch.setattr(updates, "_writable", lambda path: False)
    elif damage == "rewritten_history":  # the published branch replaced by unrelated history
        git(install.origin, "checkout", "-q", "--orphan", "other")
        commit(install.origin, {"VERSION": "9\n"}, "Unrelated history")
        git(install.origin, "branch", "-q", "-M", "main")
    else:
        git(install.src, "remote", "set-url", "origin", f"file://{install.prefix / 'gone'}")
    code, _out, err = update(install, capsys, "--yes")
    assert code == 1 and message in err, err
    assert head(install) == install.first and not calls(install)
    assert not git(install.src, "for-each-ref", updates.PREVIOUS_REF)


def test_only_an_installation_of_the_installer_is_updated(install: SimpleNamespace, tmp_path: Path,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    code, _out, err = update(install, capsys, "--rollback", "--yes")
    assert code == 1 and "no earlier version is recorded" in err
    (tmp_path / "elsewhere").mkdir()
    assert dispatch(["update", "--check", "--prefix", str(tmp_path / "elsewhere")]) == 1
    assert "was not set up by Asble's installer" in capsys.readouterr().err
    assert dispatch(["update", "--check"]) == 1  # these tests run from a development environment
    assert "was not installed by the Linux installer" in capsys.readouterr().err


def test_the_origin_is_shown_without_a_password(install: SimpleNamespace) -> None:
    git(install.src, "remote", "set-url", "origin", "https://someone:" + "tok" + "en123@example.org/asble.git")
    found = updates.find_installation(install.prefix, install.bin)
    assert found.origin == "https://example.org/asble.git" and found.branch == "main"


# ---------------------------------------------------------------------------------- the launcher
def _launcher(prefix: Path, bin_dir: Path) -> Path:
    """The ``asble`` command exactly as deploy/install_vps.sh writes it."""
    text = (REPO / "deploy" / "install_vps.sh").read_text(encoding="utf-8")
    start = text.index('cat > "$LAUNCHER.new" <<EOF\n')
    end = text.index("\nEOF\n", start) + len("\nEOF\n")
    setup = {"PREFIX": str(prefix), "BIN_DIR": str(bin_dir), "VENV": str(prefix / "venv"),
             "SERVER_MARKER": str(prefix / ".asble-server"), "SERVICE_USER": "asble", "REPO_DIR": str(prefix / "src"),
             "LAUNCHER_TAG": updates.LAUNCHER_TAG, "LAUNCHER": str(bin_dir / "asble")}
    script = "\n".join(f"{k}={shlex.quote(v)}" for k, v in setup.items()) + "\n" + text[start:end]
    bin_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["bash", "-c", script], check=True)
    launcher = bin_dir / "asble.new"
    launcher.chmod(0o755)
    return launcher


def test_the_launcher_keeps_update_as_roots(tmp_path: Path) -> None:
    if os.geteuid() != 0:
        pytest.skip("the launcher's server branch is for root")
    prefix = tmp_path / "opt-asble"
    (prefix / "venv" / "bin").mkdir(parents=True)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    for path, word in ((prefix / "venv" / "bin" / "asble", "direct"), (fake / "runuser", "as-the-server-user")):
        path.write_text(f'#!/bin/sh\necho "{word} $*"\n', encoding="utf-8")
        path.chmod(0o755)
    launcher = _launcher(prefix, tmp_path / "bin")
    assert updates.LAUNCHER_TAG in launcher.read_text(encoding="utf-8")
    env: dict[str, Any] = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}

    def run(*argv: str) -> str:
        return subprocess.run([str(launcher), *argv], env=env, capture_output=True, text=True, check=True).stdout

    assert run("status").startswith("direct status")  # no server installed: everything runs as root
    (prefix / ".asble-server").touch()
    assert run("status").startswith("as-the-server-user -u asble -- env")
    assert run("update", "--check") == "direct update --check\n"
