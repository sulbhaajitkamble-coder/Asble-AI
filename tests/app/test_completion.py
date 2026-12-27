"""Shell completion: the bash script is run as bash runs it on Tab (``COMP_WORDS``, ``COMP_CWORD``), and the
PowerShell and zsh scripts are checked for the same words (neither shell is installed here)."""

from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from foundation_model.app.catalog import CATALOG
from foundation_model.app.groups import completion_script, completion_tables

BASH = shutil.which("bash")
needs_bash = pytest.mark.skipif(BASH is None, reason="bash is not installed")
MODELS = sorted({word for model in CATALOG for word in (model.name, *model.aliases)})


def complete(*words: str, cwd: Path | None = None) -> list[str]:
    """What Tab offers for the last of ``words`` (the word being typed; "" for a new one)."""
    assert BASH is not None
    probe = (completion_script("bash")
             + f"COMP_WORDS=({' '.join(shlex.quote(w) for w in words)}); COMP_CWORD={len(words) - 1}\n"
             + '_asble_complete\nprintf "%s\\n" "${COMPREPLY[@]}"\n')
    done = subprocess.run([BASH, "--norc", "--noprofile", "-c", probe], text=True, capture_output=True, check=False,
                          cwd=cwd, timeout=30)
    assert done.returncode == 0, done.stderr
    return [line for line in done.stdout.splitlines() if line]


@needs_bash
def test_model_commands_complete_catalog_names_and_aliases() -> None:
    for command in ("pull", "rm", "info", "default", "bench", "chat", "run"):
        assert complete("asble", command, "") == MODELS, command
    assert complete("asble", "pull", "smo") == ["smol", "smollm2-1.7b", "smollm2-135m", "smollm2-360m"]
    assert complete("asble", "run", "--model", "thi") == ["think", "think-big"]
    assert complete("asble", "chat", "--model", "") == MODELS


@needs_bash
def test_model_flags_and_first_words() -> None:
    assert complete("asble", "-cod") == ["-coder", "-coder-big", "-coder-small"]
    assert complete("asble", "run", "-med") == ["-medium"]
    first = complete("asble", "")
    assert {"pull", "chat", "server", "profile", "router", "completion"} <= set(first)
    assert not any(word.startswith("-") for word in first)  # the model flags only after a "-"
    assert complete("asble", "pu") == ["pull"]


@needs_bash
def test_group_commands_then_what_follows_them() -> None:
    assert complete("asble", "router", "") == ["show", "explain", "set", "external", "kill-switch"]
    assert complete("asble", "router", "external", "") == ["on", "off"]
    assert complete("asble", "router", "kill-switch", "o") == ["on", "off"]
    assert complete("asble", "server", "keys", "") == ["create", "list", "rotate", "revoke"]
    assert complete("asble", "profile", "use", "") == ["light", "pro", "max"]
    assert complete("asble", "profiles", "show", "m") == ["max"]  # a group's alias
    assert complete("asble", "profile", "create", "") == []  # a new name: nothing to offer
    assert complete("asble", "remote", "load", "asble-") == ["asble-light", "asble-pro", "asble-max"]
    assert complete("asble", "storage", "verify", "qwen3-4") == ["qwen3-4b", "qwen3-4b-thinking"]
    assert complete("asble", "tools", "run", "") == ["calculator", "current_time", "text_statistics"]
    assert complete("asble", "completion", "") == ["bash", "zsh", "powershell"]
    assert complete("asble", "profile", "list", "") == []  # no argument: nothing (it used to repeat the commands)
    assert complete("asble", "router", "external", "on", "") == []


@needs_bash
def test_file_names_where_no_word_fits() -> None:
    assert BASH is not None
    done = subprocess.run([BASH, "--norc", "--noprofile", "-c", completion_script("bash") + "complete -p asble\n"],
                          text=True, capture_output=True, check=False, timeout=30)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "complete -o default -F _asble_complete asble"  # bash falls back to file names
    assert complete("asble", "conversations", "import", "") == []  # no word of its own: the files come from bash


@needs_bash
def test_code_completes_folders(tmp_path: Path) -> None:
    (tmp_path / "project").mkdir()
    (tmp_path / "notes.txt").write_text("not a folder")
    assert complete("asble", "code", "", cwd=tmp_path) == ["project"]


def test_the_tables_come_from_the_registry_and_the_catalog() -> None:
    tables = completion_tables()
    assert tables["models"] == MODELS
    assert tables["second"]["profile"] == ["list", "show", "use", "configure", "create", "delete"]
    assert tables["third"]["server keys"] == ["create", "list", "rotate", "revoke"]
    assert tables["third"]["dev completion"] == ["bash", "zsh", "powershell"]


def test_powershell_and_zsh_offer_the_same_words() -> None:
    script = completion_script("powershell")
    assert "$asbleModels = @(" + ", ".join(repr(w) for w in MODELS) + ")" in script
    assert "'profile use' = @('light', 'pro', 'max')" in script and "'router external' = @('on', 'off')" in script
    assert "$asbleFlags = @('-big'," in script and "'--model'" in script
    assert script.count("{") == script.count("}")
    zsh = completion_script("zsh")
    assert "bashcompinit" in zsh and "'profile use') words='light pro max' ;;" in zsh
