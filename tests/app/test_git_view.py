"""Coding mode's read-only Git view (/git status, /git diff): what it shows, what it never shows (the contents
of files that hold secrets), and that a repository's own settings cannot make it run a program."""

from __future__ import annotations

import io
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from test_workspace import coder  # noqa: F401 - the scripted model fixture, shared

from foundation_model.app import git_view
from foundation_model.app.chat import ChatApp, ChatOptions
from foundation_model.app.git_view import GitError, git_diff, git_status
from foundation_model.app.input import COMMANDS, SlashCompleter
from foundation_model.app.screen import PlainScreen
from foundation_model.app.workspace import Workspace, WorkspaceError

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest.fixture(autouse=True)
def plain_git(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Neither this computer's own Git settings nor a repository above the test folders take part."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)


def git(folder: Path, *args: str) -> str:
    """The test's own git, used only to build repositories (not the code under test)."""
    env = {**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
           "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.invalid"}
    return subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", f"core.hooksPath={os.devnull}", *args],
                          cwd=folder, env=env, check=True, capture_output=True, text=True).stdout


def new_repository(folder: Path, files: dict[str, str]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    git(folder, "init", "-q")
    git(folder, "symbolic-ref", "HEAD", "refs/heads/main")
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    if files:
        git(folder, "add", "-A")
        git(folder, "commit", "-q", "-m", "first")
    return folder


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """A repository with one commit, then one change of each kind."""
    folder = new_repository(tmp_path / "project", {
        "a.txt": "a\n", "b.txt": "b\n", "src/c.py": "c\n", ".env": "TOKEN=one\n", "old.txt": "the same text\n"})
    (folder / "a.txt").write_text("a2\n")  # changed, not staged
    (folder / "b.txt").write_text("b2\n")
    git(folder, "add", "b.txt")  # changed and staged
    (folder / "src" / "c.py").unlink()  # deleted
    git(folder, "mv", "old.txt", "new.txt")  # renamed, staged
    (folder / "fresh.txt").write_text("new\n")  # not tracked
    (folder / ".env").write_text("TOKEN=two\n")  # a file that holds secrets
    (tmp_path / "outside.txt").write_text("private notes\n")
    return folder


def executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# ------------------------------------------------------------------------------------------ what it shows
def test_status_names_each_change_and_marks_files_that_hold_secrets(repo: Path) -> None:
    status = git_status(Workspace.open(repo))
    assert status.branch == "On branch main." and status.total == 6 and not status.cut
    rows = {change.path: (change.staged, change.not_staged, change.old_path, change.secret)
            for change in status.changes}
    assert rows == {
        "a.txt": ("", "modified", None, False),
        "b.txt": ("modified", "", None, False),
        "src/c.py": ("", "deleted", None, False),
        "new.txt": ("renamed", "", "old.txt", False),
        "fresh.txt": ("", "new, not tracked", None, False),
        ".env": ("", "modified", None, True),
    }


def test_diff_shows_the_changes_since_the_last_commit_but_never_a_secret(repo: Path) -> None:
    workspace = Workspace.open(repo)
    diff = git_diff(workspace)
    assert diff.files == 5 and diff.secret == [".env"]  # fresh.txt is not tracked, so not compared
    assert "-a\n+a2" in diff.text and "-b\n+b2" in diff.text and "rename from old.txt" in diff.text
    assert "src/c.py" in diff.text and "TOKEN" not in diff.text and ".env" not in diff.text
    one = git_diff(workspace, "a.txt")
    assert one.files == 1 and "+a2" in one.text and "b2" not in one.text
    assert git_diff(workspace, "src").files == 1
    secret = git_diff(workspace, ".env")
    assert secret.text == "" and secret.files == 1 and secret.secret == [".env"]
    with pytest.raises(WorkspaceError, match="outside the workspace"):
        git_diff(workspace, "../outside.txt")


def test_a_subfolder_shows_only_its_own_files(tmp_path: Path) -> None:
    top = new_repository(tmp_path / "top", {"top.txt": "t\n", "sub/x.txt": "x\n"})
    (top / "top.txt").write_text("t2\n")
    (top / "sub" / "x.txt").write_text("x2\n")
    workspace = Workspace.open(top / "sub")
    status = git_status(workspace)
    assert status.total == 1 and [change.path for change in status.changes] == ["x.txt"]
    diff = git_diff(workspace)
    assert diff.files == 1 and "+x2" in diff.text and "top.txt" not in diff.text and "a/x.txt" in diff.text


def test_folders_without_a_repository_or_a_commit(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "notes.txt").write_text("n\n")
    with pytest.raises(GitError, match="is not in a Git repository"):
        git_status(Workspace.open(plain))
    fresh = new_repository(tmp_path / "fresh", {})
    (fresh / "first.py").write_text("print(1)\n")
    status = git_status(Workspace.open(fresh))
    assert status.branch == "On branch main, with no commits yet."
    assert [(c.path, c.not_staged) for c in status.changes] == [("first.py", "new, not tracked")]
    with pytest.raises(GitError, match="no commit yet"):
        git_diff(Workspace.open(fresh))


def test_names_with_control_characters_are_shown_safely(repo: Path) -> None:
    (repo / "red\x1b[31mtext.txt").write_text("x\n")
    paths = [change.path for change in git_status(Workspace.open(repo)).changes]
    assert "red?[31mtext.txt" in paths and not any("\x1b" in path for path in paths)


def test_rows_lines_bytes_and_time_are_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = new_repository(tmp_path / "big", {"long.txt": "".join(f"line {n}\n" for n in range(100)),
                                               "wide.txt": "short\n"})
    for n in range(30):
        (folder / f"new{n:02}.txt").write_text("x\n")
    status = git_status(Workspace.open(folder), limit=10)
    assert len(status.changes) == 10 and status.total == 30
    (folder / "long.txt").write_text("".join(f"changed {n}\n" for n in range(100)))
    (folder / "wide.txt").write_text("y" * 5000 + "\n")
    diff = git_diff(Workspace.open(folder), max_lines=20)
    assert len(diff.text.split("\n")) == 20 and diff.more_lines > 150
    assert "3001 more characters]" in git_diff(Workspace.open(folder), "wide.txt").text
    monkeypatch.setattr(git_view, "MAX_OUTPUT_BYTES", 600)
    cut = git_diff(Workspace.open(folder))
    assert cut.cut and len(cut.text.encode()) <= 600 and not cut.text.endswith("chang")

    slow = executable(tmp_path / "slow" / "git", "#!/bin/sh\nexec sleep 30\n")
    monkeypatch.setenv("PATH", f"{slow.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(git_view, "TIMEOUT_SECONDS", 0.5)
    started = time.monotonic()
    with pytest.raises(GitError, match=r"did not finish within 0\.5 s"):
        git_status(Workspace.open(folder))
    assert time.monotonic() - started < 10


FAKE_GIT = r"""#!/bin/sh
# Writes more than the test's limit, then keeps running: /git always stops it in the middle.
case " $* " in
  *" --show-prefix "*) echo ""; exit 0;;
  *" --verify "*) echo 0123456789abcdef0123456789abcdef01234567; exit 0;;
  *" config "*) exit 0;;
  *" --name-status "*)
    if [ "$FAKE_GIT_MANY" = 1 ]; then
      i=0; while [ $i -lt 400 ]; do printf 'M\0f%03d.txt\0' $i; i=$((i+1)); done; exec sleep 30
    fi
    printf 'M\0a.txt\0'; exit 0;;
  *" diff "*) i=0; while [ $i -lt 400 ]; do echo "+changed line $i"; i=$((i+1)); done; exec sleep 30;;
  *" status "*) printf '## main\0'; i=0; while [ $i -lt 400 ]; do printf '?? new%03d.txt\0' $i; i=$((i+1)); done
    exec sleep 30;;
esac
exit 1
"""


def test_output_cut_on_purpose_is_shown_whatever_git_exits_with(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """Cutting the output stops git, so its exit code says nothing then: what was read is shown.  But when
    the list of changed files is cut, a file past the cut was not checked for secrets: no diff then."""
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "a.txt").write_text("a\n")
    fake = executable(tmp_path / "fakebin" / "git", FAKE_GIT)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(git_view, "MAX_OUTPUT_BYTES", 600)
    started = time.monotonic()
    status = git_status(Workspace.open(folder))
    assert status.cut and status.branch == "On branch main." and 0 < len(status.changes) < 400
    assert all(change.not_staged == "new, not tracked" for change in status.changes)
    diff = git_diff(Workspace.open(folder))
    assert diff.cut and diff.files == 1 and diff.text.startswith("+changed line 0\n+changed line 1\n")
    assert len(diff.text.encode()) <= 600 and diff.text.endswith(tuple("0123456789"))  # whole lines only
    monkeypatch.setenv("FAKE_GIT_MANY", "1")
    with pytest.raises(GitError, match="more files changed than /git diff can check for files that hold secrets"):
        git_diff(Workspace.open(folder))
    assert time.monotonic() - started < 20  # each git was stopped, not waited for


# ----------------------------------------------------------------------------------- what it never does
def test_a_repository_cannot_make_git_run_a_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / "RAN"
    program = executable(tmp_path / "bin" / "planted", f'#!/bin/sh\necho "$0 $*" >> "{marker}"\ncat\n')
    monitor = executable(tmp_path / "bin" / "monitor", f'#!/bin/sh\necho "fsmonitor $*" >> "{marker}"\nexit 1\n')
    folder = new_repository(tmp_path / "hostile", {"a.txt": "a\n", ".gitattributes": "* filter=planted diff=planted\n"})
    hooks = tmp_path / "hooks"
    executable(hooks / "post-index-change", f'#!/bin/sh\necho "hook" >> "{marker}"\n')
    with (folder / ".git" / "config").open("a") as config:  # what a folder from elsewhere could bring with it
        config.write(f'[filter "planted"]\n\tclean = {program} clean\n\tsmudge = {program} smudge\n'
                     f'\tprocess = {program} process\n\trequired = true\n'
                     f'[diff "planted"]\n\ttextconv = {program} textconv\n\tcommand = {program} command\n'
                     f'[core]\n\tfsmonitor = {monitor}\n\thooksPath = {hooks}\n'
                     '[include]\n\tpath = more.cfg\n')
    (folder / ".git" / "more.cfg").write_text(f'[filter "in.cluded"]\n\tclean = {program} included\n'
                                              f'[diff]\n\texternal = {program} external\n')
    (folder / "a.txt").write_text("a2\n")

    # The control: plain git in this folder does run what it names, so the test below means something.
    subprocess.run(["git", "status"], cwd=folder, capture_output=True, check=False)
    subprocess.run(["git", "diff", "HEAD"], cwd=folder, capture_output=True, check=False)
    assert marker.exists()
    marker.unlink()

    workspace = Workspace.open(folder)
    status = git_status(workspace)
    diff = git_diff(workspace)
    assert not marker.exists(), marker.read_text() if marker.exists() else ""
    assert [(c.path, c.not_staged) for c in status.changes] == [("a.txt", "modified")]
    assert diff.files == 1 and "-a\n+a2" in diff.text


def test_only_a_git_from_outside_the_workspace_runs(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = repo.parent / "RAN"
    planted = executable(repo / "tools" / "git", f'#!/bin/sh\necho "planted git" >> "{marker}"\n')
    monkeypatch.setenv("PATH", f"{planted.parent}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(GitError, match="is inside this workspace; /git never runs a program from it"):
        git_status(Workspace.open(repo))
    assert not marker.exists()
    monkeypatch.setattr(git_view.shutil, "which", lambda name: None)
    with pytest.raises(GitError, match="Git is not installed"):
        git_diff(Workspace.open(repo))


# ------------------------------------------------------------------------------------------ in the chat
def _chat(store: Any, lines: list[str], workspace: Path | None = None) -> str:
    screen = PlainScreen(out=io.StringIO(), err=io.StringIO(), stdin=io.StringIO("\n".join(lines) + "\n"),
                         interactive=True)
    app = ChatApp(store, screen, ChatOptions(threads=1, workspace=str(workspace) if workspace else None))
    app.open(store.get("medium"))
    assert app.run() == 0
    return screen.out.getvalue() + screen.err.getvalue()  # type: ignore[attr-defined]


def test_the_chat_command(tiny_store: Any, coder: Any, repo: Path) -> None:  # noqa: F811 - the shared fixture
    out = _chat(tiny_store, ["/git", "/git diff", "/git diff a.txt", "/git diff ../outside.txt", "/git log",
                             "/git status now", "/help", "/exit"], repo)
    assert "Git status" in out and "On branch main. 6 changed files in this folder" in out
    assert "[holds secrets: contents never shown]" in out and "new.txt (from old.txt)" in out
    assert "+a2" in out and "TOKEN" not in out and "the contents of .env are not shown" in out
    assert "1 changed file in a.txt since the last commit" in out
    assert "outside the workspace" in out and out.count("Use /git status, or /git diff [PATH]") == 2
    assert "code is never run" in out and "/git shows the folder's Git status" in out
    assert coder.conversations == []  # nothing of it went to the model
    plain = _chat(tiny_store, ["/git", "/exit"])
    assert "start one with asble code FOLDER" in plain


def test_help_and_completion_name_it() -> None:
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    assert "/git" in COMMANDS and "read-only" in COMMANDS["/git"]
    completer = SlashCompleter(None)

    def words(text: str) -> list[str]:
        return [c.text for c in completer.get_completions(Document(text, len(text)), CompleteEvent())]

    assert words("/gi") == ["/git"] and words("/git ") == ["status", "diff"] and words("/git d") == ["diff"]
    assert words("/git status ") == []
