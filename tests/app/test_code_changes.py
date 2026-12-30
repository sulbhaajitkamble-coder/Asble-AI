"""Coding mode: several files in one change (/code all, /code 1 3, /code 2=PATH), one yes, one undo.

The files are real (a temporary project folder); the model is scripted, and nothing is ever run."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import pytest
from test_workspace import coder, project  # noqa: F401 - shared fixtures

from foundation_model.app.chat import CODING_PROMPT, ChatApp, ChatOptions, several_picks
from foundation_model.app.input import COMMANDS
from foundation_model.app.screen import PlainScreen
from foundation_model.app.session import code_blocks, looks_like_path
from foundation_model.app.workspace import Workspace, WorkspaceError, trust

ANSWER = """Here is the change.

**app.py**
```python
print('new')
```

### src/util.py

```python
def add(a, b):
    return a + b + 0
```

A helper with no file name:
```python
helper = 1
```

Create `src/extra.py`:
```python
EXTRA = True
```
"""
OLD_UTIL = "def add(a, b):\n    return a + b\n"
NEW_UTIL = "def add(a, b):\n    return a + b + 0\n"


def _start(store: Any, workspace: Path | None) -> tuple[ChatApp, PlainScreen]:
    screen = PlainScreen(out=io.StringIO(), err=io.StringIO(), stdin=io.StringIO(""), interactive=True)
    app = ChatApp(store, screen, ChatOptions(threads=1, workspace=str(workspace) if workspace else None))
    app.open(store.get("medium"))
    return app, screen


def _say(app: ChatApp, screen: PlainScreen, command: str, *answers: str) -> str:
    """Run one chat command with these answers to its questions; what it printed."""
    screen.out, screen.err = io.StringIO(), io.StringIO()  # type: ignore[attr-defined]
    screen.stdin = io.StringIO("".join(answer + "\n" for answer in answers))  # type: ignore[attr-defined]
    app.command(command)
    return screen.out.getvalue() + screen.err.getvalue()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------------- which file a block names
def test_code_blocks_name_their_files() -> None:
    sample = ANSWER + """
```python title="pkg/mod.py"
x = 1
```

```python:pkg/other.py
y = 2
```

```requirements.txt
rich
```

```python
# file: scripts/run.py
z = 3
```

**app.py**
```diff
-a
+b
```

Run it with `python app.py`:
```bash
python app.py
```

```dockerfile
FROM scratch
```

**Dockerfile**
```dockerfile
FROM scratch
```

**far.py**


```python
far = 1
```
"""
    assert [block.path for block in code_blocks(sample)] == [
        "app.py", "src/util.py", "", "src/extra.py", "pkg/mod.py", "pkg/other.py", "requirements.txt",
        "scripts/run.py", "", "", "", "Dockerfile", ""]
    assert code_blocks(sample)[6].language == ""  # a path as the info string is not a language
    # the info string comes first, then a comment on the block's first line, then the line before the fence
    assert code_blocks("**a.py**\n```python b.py\n# c.py\nx = 1\n```")[0].path == "b.py"
    assert code_blocks("**a.py**\n```python\n# c.py\nx = 1\n```")[0].path == "c.py"
    # the line before a block is never the closing fence of the block before it
    assert [b.path for b in code_blocks("**a.py**\n```python\nx\n```\n```python\ny\n```")] == ["a.py", ""]
    for word in ("src/app.py", ".gitignore", "Makefile", "__init__.py", "../up.py", "/abs/x.py"):
        assert looks_like_path(word), word
    for word in ("e.g.", "v1.2", "python", "c++", "https://example.org/a.py", "src/", "-rf", "two words.py", ""):
        assert not looks_like_path(word), word


def test_picks_for_several_blocks_and_the_one_file_form() -> None:
    assert several_picks("all") == (True, [])
    assert several_picks("1 3") == (False, [(1, ""), (3, "")])
    assert several_picks("all 2=src/x.py") == (True, [(2, "src/x.py")])
    assert several_picks("2='my file.py' 1") == (False, [(2, "my file.py"), (1, "")])
    for one_file in ("", "app.py", "1 app.py", "2 src/my file.py", "2='unclosed"):
        assert several_picks(one_file) is None, one_file


# ---------------------------------------------------------------------------------- one change, one yes
def test_code_all_shows_each_diff_writes_all_after_one_yes_and_undo_takes_back_all(
        tiny_store: Any, coder: Any, project: Path) -> None:  # noqa: F811 - the shared fixtures
    coder.replies = [ANSWER]
    app, screen = _start(tiny_store, project)
    app.send("Change it")
    out = _say(app, screen, "/code all", "n")
    assert "Code block 1 -> app.py (+1 -1 lines):" in out and "-print('old')" in out and "+print('new')" in out
    assert "Code block 2 -> src/util.py (+1 -1 lines):" in out and "Code block 3" not in out
    assert "Code block 4 -> src/extra.py (a new file, 1 line):" in out and "+EXTRA = True" in out
    assert "Save this change to 3 files (2 replaced, 1 new)?" in out and "Nothing was written." in out
    assert (project / "app.py").read_text() == "print('old')\n" and not (project / "src" / "extra.py").exists()
    out = _say(app, screen, "/code all", "y")
    assert out.count("Save this change to 3 files") == 1  # one question for the whole change
    assert "Saved the change to 3 files (2 replaced, 1 new): app.py, src/util.py and src/extra.py." in out
    assert (project / "app.py").read_text() == "print('new')\n" and (project / "src" / "util.py").read_text() == NEW_UTIL
    assert (project / "src" / "extra.py").read_text() == "EXTRA = True\n"
    assert not any("helper = 1" in path.read_text() for path in project.rglob("*.py") if path.is_file())
    out = _say(app, screen, "/undo-write", "y", "n")  # a delete asks twice: no to the second keeps everything
    assert "app.py: put back its content from before the change." in out and "-print('new')" in out
    assert "src/extra.py: remove it (the change created it)." in out
    assert "put back 2 files and remove 1 file?" in out
    assert "Delete src/extra.py for good? A deleted file cannot be brought back from the chat." in out
    assert "Nothing was changed." in out and (project / "src" / "extra.py").exists()
    out = _say(app, screen, "/undo-write", "y", "y")
    assert "app.py and src/util.py have their earlier content again, and src/extra.py was removed." in out
    assert (project / "app.py").read_text() == "print('old')\n" and (project / "src" / "util.py").read_text() == OLD_UTIL
    assert not (project / "src" / "extra.py").exists() and "Undid the change at" in out
    assert "nothing to undo" in _say(app, screen, "/undo-write")


def test_a_change_is_written_whole_or_not_at_all(tiny_store: Any, coder: Any, project: Path,  # noqa: F811
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    coder.replies = ["**app.py**\n```python\nprint(1)\n```\n**.env**\n```text\nTOKEN=x\n```",
                     "**app.py**\n```python\nprint(1)\n```\n**./app.py**\n```python\nprint(2)\n```",
                     "**app.py**\n```python\nprint(1)\n```\n**../escape.py**\n```python\nx = 1\n```",
                     "**app.py**\n```python\nprint(1)\n```\n**src/util.py**\n```python\nx = 1\n```"]
    app, screen = _start(tiny_store, project)
    app.send("One")
    out = _say(app, screen, "/code all", "y")
    assert "Code block 2 (.env):" in out and "usually holds secrets" in out
    assert "Nothing was written; to leave that block out: /code 1." in out and "Save this change" not in out
    app.send("Two")
    assert "Code blocks 1 and 2 both name app.py, so nothing was written" in _say(app, screen, "/code all", "y")
    app.send("Three")
    assert "outside the workspace" in _say(app, screen, "/code all", "y")
    assert (project / "app.py").read_text() == "print('old')\n" and not (project.parent / "escape.py").exists()
    app.send("Four")

    def edited_meanwhile(question: str, **_: Any) -> bool:  # the file changes while the owner reads the diff
        (project / "src" / "util.py").write_text("# edited\n")
        return True

    monkeypatch.setattr(screen, "confirm", edited_meanwhile)
    out = _say(app, screen, "/code all")
    assert "src/util.py changed while the change was shown, so nothing was written" in out
    assert (project / "app.py").read_text() == "print('old')\n"
    (project / "src" / "util.py").write_text(OLD_UTIL)
    monkeypatch.setattr(screen, "confirm", lambda question, **_: True)
    real_write = Path.write_text

    def failing_write(self: Path, *args: Any, **kwargs: Any) -> int:
        if self.name == "util.py":
            self.write_bytes(b"half")  # written in part, then the disk fails
            raise OSError("No space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing_write)
    out = _say(app, screen, "/code all")
    assert "Could not save src/util.py: No space left on device." in out
    assert "The files saved before it were put back as they were, so nothing changed." in out
    assert (project / "app.py").read_text() == "print('old')\n" and (project / "src" / "util.py").read_text() == OLD_UTIL
    assert "nothing to undo" in _say(app, screen, "/undo-write")


def test_blocks_picked_by_number_or_given_a_file(tiny_store: Any, coder: Any, project: Path) -> None:  # noqa: F811
    coder.replies = [ANSWER]
    app, screen = _start(tiny_store, project)
    app.send("Change it")
    out = _say(app, screen, "/diff all")
    assert "Code block 1 -> app.py (+1 -1 lines):" in out and "The change touches 3 files (2 replaced, 1 new)." in out
    assert "Nothing was written: /code all saves it, after one yes." in out
    assert (project / "app.py").read_text() == "print('old')\n"
    assert "Code block 3 names no file: say which file, as in /code 3=PATH." in _say(app, screen, "/code 1 3")
    assert "Code block 3 names no file: say which file, as in /code 3 PATH." in _say(app, screen, "/code 3")
    assert "Code block 3 names no file: say which file, as in /diff 3 PATH." in _say(app, screen, "/diff 3")
    assert "Pick blocks from 1 to 4." in _say(app, screen, "/code 9")
    assert "Code block 1 was given two files, a.py and b.py." in _say(app, screen, "/code 1=a.py 1=b.py")
    out = _say(app, screen, "/code 2", "n")  # one block goes the usual one-file way
    assert "Code block 2 names src/util.py." in out and "Replace src/util.py with code block 2 (+1 -1 lines)?" in out
    out = _say(app, screen, "/code 3=src/helper.py 1", "y")
    assert "Save this change to 2 files (1 replaced, 1 new)?" in out and "app.py and src/helper.py" in out
    assert (project / "src" / "helper.py").read_text() == "helper = 1\n"
    out = _say(app, screen, "/code all", "y")
    assert "app.py already holds exactly code block 1; it stays as it is." in out
    assert "Save this change to 2 files (1 replaced, 1 new)?" in out


def test_a_file_the_answer_names_is_never_created_without_a_question(
        tiny_store: Any, coder: Any, project: Path) -> None:  # noqa: F811 - the shared fixtures
    trust(tiny_store.home, project)  # a trusted folder: a new file the owner names is written without asking
    coder.replies = ["**conftest.py**\n```python\nimport os\n```", "**a.py**\n```python\na = 1\n```\n"
                     "**b.py**\n```python\nb = 2\n```", "```python\nx = 1\n```"]
    app, screen = _start(tiny_store, project)
    app.send("One")
    out = _say(app, screen, "/code all", "n")
    assert "Code block 1 names conftest.py." in out and "to the new file conftest.py?" in out
    assert "Not written." in out and not (project / "conftest.py").exists()
    assert "Saved code block 1" in _say(app, screen, "/code 1 conftest.py")  # typed by the owner: no question
    app.send("Two")
    out = _say(app, screen, "/code all", "y")
    assert "Save this change to 2 new files?" in out and (project / "b.py").read_text() == "b = 2\n"
    app.send("Three")
    assert "The last answer's code block names no file: say where it goes, as in /code 1 PATH." in \
        _say(app, screen, "/code all")


def test_a_short_block_for_a_long_file_is_flagged(tiny_store: Any, coder: Any, project: Path) -> None:  # noqa: F811
    (project / "big.py").write_text("".join(f"line_{n} = {n}\n" for n in range(40)))
    coder.replies = ["**big.py**\n```python\nline_0 = 1\n```\n**app.py**\n```python\nprint(2)\n```"]
    app, screen = _start(tiny_store, project)
    app.send("Fix it")
    out = _say(app, screen, "/diff all")
    assert "big.py has 40 lines and code block 1 has 1: if the block is only part of the file, saving it loses the " \
           "rest." in out and "Nothing was written" in out


def test_undo_of_a_change_warns_about_later_edits(tiny_store: Any, coder: Any, project: Path) -> None:  # noqa: F811
    coder.replies = ["**app.py**\n```python\nprint('new')\n```\n**src/util.py**\n```python\n" + NEW_UTIL + "```"] * 2
    app, screen = _start(tiny_store, project)
    app.send("Change it")
    _say(app, screen, "/code all", "y")
    (project / "app.py").write_text("print('edited by hand')\n")
    out = _say(app, screen, "/undo-write", "y", "n")
    assert "app.py changed after the change at" in out and "undoing it also loses those changes" in out
    assert "Lose the changes made to app.py after the change at" in out and "They are not kept anywhere." in out
    assert "Nothing was changed." in out
    assert (project / "app.py").read_text() == "print('edited by hand')\n"
    out = _say(app, screen, "/undo-write", "y", "y")
    assert (project / "app.py").read_text() == "print('old')\n" and (project / "src" / "util.py").read_text() == OLD_UTIL
    app.send("Again")
    _say(app, screen, "/code all", "y")
    (project / "app.py").write_text("print('old')\n")  # both put back by hand: nothing is left to undo
    (project / "src" / "util.py").write_text(OLD_UTIL)
    assert "have their earlier content again, or are gone: nothing to undo." in _say(app, screen, "/undo-write")


def test_outside_coding_mode_only_one_block_and_a_path_given(tiny_store: Any, coder: Any, tmp_path: Path,  # noqa: F811
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    coder.replies = [ANSWER]
    app, screen = _start(tiny_store, None)
    app.send("Change it")
    assert "Several files in one change work in coding mode" in _say(app, screen, "/code all")
    assert "Code block 1 names app.py. Outside coding mode, say where it goes: /code 1 PATH." in \
        _say(app, screen, "/code 1")
    assert "Saved code block 1" in _say(app, screen, "/code 1=out.py")
    assert (tmp_path / "out.py").read_text() == "print('new')\n" and not (tmp_path / "app.py").exists()


def test_a_named_pipe_is_never_written(project: Path) -> None:  # noqa: F811
    if not hasattr(os, "mkfifo"):
        pytest.skip("named pipes are POSIX")
    os.mkfifo(project / "pipe.py")
    with pytest.raises(WorkspaceError, match="not a regular file"):
        Workspace.open(project).writable("pipe.py")


def test_help_completion_and_the_coding_prompt_describe_it(project: Path,  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from foundation_model.app.input import SlashCompleter

    completer = SlashCompleter(None)

    def words(text: str) -> list[str]:
        return [c.text for c in completer.get_completions(Document(text, len(text)), CompleteEvent())]

    monkeypatch.chdir(project)
    # a path completes with the rest of its name, as for /file
    assert words("/code a")[0] == "all" and "pp.py" in words("/code a") and "all" in words("/diff A")
    assert "til.py" in words("/code 1 2=src/u") and "til.py" in words("/code 2 src/u")
    assert "all" not in words("/code 1 a")
    assert "/code all" in COMMANDS["/code"] and "/diff all" in COMMANDS["/diff"]
    assert "every file of that change" in COMMANDS["/undo-write"]
    assert "one such block per file" in CODING_PROMPT and "**src/app.py**" in CODING_PROMPT
