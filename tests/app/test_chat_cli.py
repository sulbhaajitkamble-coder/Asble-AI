"""The chat's slash commands and the `asble` commands, driven through the plain-text screen."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from test_session_render import FakeRuntime

from foundation_model.app import chat as chat_module
from foundation_model.app.catalog import CatalogError, hf_endpoint, resolve
from foundation_model.app.chat import ChatApp, ChatOptions, LoadedModel, generation_config, pick_adapter
from foundation_model.app.cli import main, rewrite_model_flags, split_command
from foundation_model.app.screen import PlainScreen


def _screen(text: str = "") -> PlainScreen:
    return PlainScreen(out=io.StringIO(), err=io.StringIO(), stdin=io.StringIO(text), interactive=False)


def _output(screen: PlainScreen) -> str:
    return screen.out.getvalue() + screen.err.getvalue()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------------- argument handling
def test_dash_model_names_become_model_options_and_nothing_else_does() -> None:
    assert rewrite_model_flags(["-big"]) == ["--model", "big"]
    assert rewrite_model_flags(["run", "-coder", "hi"]) == ["run", "--model", "coder", "hi"]
    assert rewrite_model_flags(["-qwen3-4b", "--greedy"]) == ["--model", "qwen3-4b", "--greedy"]
    assert rewrite_model_flags(["-y", "-m", "x", "-nothing-like-this"]) == ["-y", "-m", "x", "-nothing-like-this"]
    assert rewrite_model_flags(["run", "--", "-big"]) == ["run", "--", "-big"]
    assert split_command([]) == ("chat", [])
    assert split_command(["--home", "h", "pull", "small"]) == ("pull", ["--home", "h", "small"])
    assert split_command(["--model", "models"]) == ("chat", ["--model", "models"])
    assert split_command(["--greedy", "models"]) == ("models", ["--greedy"])


def test_generation_settings_follow_the_publisher_then_the_user() -> None:
    runtime = FakeRuntime([], thinking="hybrid")
    runtime.chat_settings = resolve("think").chat_settings()
    model = LoadedModel(name="qwen3-1.7b", label="think", path=Path("."), entry=resolve("think"), runtime=runtime,
                        precision="bf16", weights_bytes=1, load_seconds=0.0, training={})
    thinking = generation_config(model, ChatOptions(), thinking=True)
    direct = generation_config(model, ChatOptions(), thinking=False)
    assert (thinking.temperature, thinking.top_p, thinking.max_new_tokens) == (0.6, 0.95, 4096)
    assert (direct.temperature, direct.top_p) == (0.7, 0.8)
    mine = generation_config(model, ChatOptions(temperature=0.2, greedy=True), thinking=True, max_new_tokens=99)
    assert mine.temperature == 0.2 and not mine.do_sample and mine.max_new_tokens == 99


def test_hf_endpoint_allows_https_mirrors_only(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hf_endpoint() == "https://huggingface.co"
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example/")
    assert resolve("small").file_url("config.json").startswith("https://mirror.example/Qwen/Qwen2.5-0.5B-Instruct/resolve/")
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:8080")
    assert hf_endpoint() == "http://127.0.0.1:8080"
    for bad in ("http://mirror.example", "ftp://x", "mirror.example"):
        monkeypatch.setenv("HF_ENDPOINT", bad)
        with pytest.raises(CatalogError, match="https://"):
            hf_endpoint()


# ---------------------------------------------------------------------------------- the chat
@pytest.fixture()
def fake_models(monkeypatch: pytest.MonkeyPatch) -> dict[str, FakeRuntime]:
    """Each model the chat loads answers with scripted text (no weights are read)."""
    runtimes = {"qwen3-1.7b": FakeRuntime([], thinking="hybrid"), "qwen2.5-1.5b": FakeRuntime([])}
    for name, runtime in runtimes.items():
        runtime.chat_settings = resolve(name).chat_settings()

    def load(store: Any, installed: Any, options: Any, screen: Any) -> LoadedModel:
        entry = installed.catalog
        return LoadedModel(name=installed.name, label=entry.aliases[0], path=installed.path, entry=entry,
                           runtime=runtimes[installed.name], precision="bf16", weights_bytes=10**6, load_seconds=0.1,
                           training={})

    monkeypatch.setattr(chat_module, "load_model", load)
    return runtimes


def test_chat_commands_end_to_end(tiny_store: Any, fake_models: dict[str, FakeRuntime], tmp_path: Path) -> None:
    think, medium = fake_models["qwen3-1.7b"], fake_models["qwen2.5-1.5b"]
    think.replies = ["<think>Small sum.</think>\n\nHere:\n\n```python\nprint(4)\n```\n\nand\n\n```bash\necho hi\n```",
                     "<think>again</think>Second.", "Plain answer."]
    medium.replies = ["From medium."]
    notes = tmp_path / "notes.txt"
    notes.write_text("remember the milk\n")
    script = "\n".join([
        "/help", "/bogus", "What is 2+2?", "/code 1 " + str(tmp_path / "four.py"), "/code " + str(tmp_path / "echo.sh"),
        "/code 9 x.py", "/copy", "/think off", "/think show", "/temp 0.25", "/temp 7", "/max 64", "/max lots",
        "/retry", "/undo", "/system Answer in French.", "/file " + str(notes), "/file", "Summarise the file",
        "/stats", "/info", "/save " + str(tmp_path / "chat.md"), "/model medium", "/model nope", "Hello?",
        "//think is not a command", "/new", "/exit",
    ]) + "\n"
    screen = _screen(script)
    medium.replies.append("Literal slash.")
    app = ChatApp(tiny_store, screen, ChatOptions(threads=1))
    app.open(tiny_store.get("think"))
    assert app.run() == 0
    out = _output(screen)
    assert "Unknown command /bogus" in out and "/think on|off|show" in out
    assert (tmp_path / "four.py").read_text() == "print(4)\n" and (tmp_path / "echo.sh").read_text() == "echo hi\n"
    assert "It was not run; read it before you run it." in out and "Pick a block from 1 to 2" in out
    assert "Cannot copy here" in out and "Thinking off." in out and "Small sum." in out
    assert "Temperature 0.25." in out and "between 0 and 2" in out and "up to 64 tokens" in out
    assert "Forgot the last exchange" in out
    assert "Attached notes.txt" in out
    sent = think.conversations[-1]
    assert sent[0].content == "Answer in French." and "remember the milk" in sent[-1].content
    assert "```" in sent[-1].content and sent[-1].content.endswith("Summarise the file")
    assert "Statistics" in out and "temperature 0.25" in out and "system prompt" in out
    saved = (tmp_path / "chat.md").read_text()
    assert "Summarise the file" in saved and "remember the milk" not in saved  # the transcript shows what was typed
    assert "Now chatting with medium" in out and "nope" in out
    assert medium.conversations[-1][-1].content == "/think is not a command"  # // sends a slash as text
    assert [m.role for m in medium.conversations[0]][:2] == ["system", "user"]  # the conversation moved over
    assert "New conversation." in out and screen.out.getvalue().rstrip().endswith("Bye.")  # type: ignore[attr-defined]


def test_switching_to_a_model_that_fails_to_load_goes_back(tiny_store: Any, fake_models: dict[str, FakeRuntime],
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    screen = _screen()
    app = ChatApp(tiny_store, screen, ChatOptions())
    app.open(tiny_store.get("think"))
    fake_models["qwen3-1.7b"].replies = ["<think>.</think>Hi."]
    app.send("hello")
    real = chat_module.load_model

    def fail_for_medium(store: Any, installed: Any, options: Any, scr: Any) -> LoadedModel:
        if installed.name == "qwen2.5-1.5b":
            raise OSError("disk on fire")
        return real(store, installed, options, scr)

    monkeypatch.setattr(chat_module, "load_model", fail_for_medium)
    app.command("/model medium")
    assert "Could not load medium: disk on fire" in _output(screen) and app.model.label == "think"
    assert [turn.answer for turn in app.session.exchanges] == ["Hi."]  # the conversation survived


def test_custom_system_prompt_is_kept_and_deepseek_gets_none(tiny_store: Any, fake_models: dict[str, FakeRuntime]) -> None:
    app = ChatApp(tiny_store, _screen(), ChatOptions(system="Only haiku."))
    app.open(tiny_store.get("think"))
    assert app.session.system == "Only haiku."
    app.command("/model medium")
    assert app.session.system == "Only haiku."
    default = ChatApp(tiny_store, _screen(), ChatOptions())
    default.open(tiny_store.get("medium"))
    assert default.session.system.startswith("You are Asble") and "Qwen2.5-1.5B-Instruct" in default.session.system
    fake_models["qwen2.5-1.5b"].chat_settings = dict(resolve("r1").chat_settings())  # system_prompt False
    default.open(tiny_store.get("medium"))
    assert default.session.system is None


def test_adapter_applies_only_to_the_weights_it_was_trained_on(tiny_store: Any, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.adapters.lora import ADAPTER_CONFIG_FILE

    model = tiny_store.get("medium")
    adapter = tiny_store.adapter_dir
    adapter.mkdir(parents=True)
    (adapter / ADAPTER_CONFIG_FILE).write_text(json.dumps({"base": {"weights_sha256": "0" * 64}}))
    assert pick_adapter(tiny_store, model, ChatOptions()) is None
    (adapter / ADAPTER_CONFIG_FILE).write_text(json.dumps({"base": {"weights_sha256": model.weights_sha256}}))
    assert pick_adapter(tiny_store, model, ChatOptions()) == adapter
    assert pick_adapter(tiny_store, model, ChatOptions(no_adapter=True)) is None
    assert pick_adapter(tiny_store, model, ChatOptions(adapter=str(tmp_path))) == tmp_path


# ---------------------------------------------------------------------------------- the commands
@pytest.fixture()
def no_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))


def test_models_info_and_default_without_anything_installed(capsys: pytest.CaptureFixture[str], no_stdin: None) -> None:
    assert main(["models", "--plain"]) == 0
    out = capsys.readouterr().out
    from foundation_model.app.catalog import CATALOG

    assert all(model.name in out for model in CATALOG) and "Coding" in out and "Reasoning" in out
    assert main(["info", "coder", "--plain"]) == 0
    out = capsys.readouterr().out
    coder = resolve("coder")
    assert coder.revision[:12] in out and "sha256" in out and coder.license in out and "asble pull coder" in out
    assert main(["info", "codr", "--plain"]) == 2 and "Did you mean" in capsys.readouterr().err
    assert main(["default", "--plain"]) == 0 and "(none installed)" in capsys.readouterr().out
    assert main(["rm", "small", "--plain"]) == 2 and "not installed" in capsys.readouterr().err
    assert main(["pull", "--plain"]) == 2 and "Which model?" in capsys.readouterr().err


def test_pull_asks_first_and_never_downloads_without_a_yes(capsys: pytest.CaptureFixture[str], no_stdin: None,
                                                           monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from foundation_model.app import commands

    calls: list[dict[str, Any]] = []

    def fake_pull(plan: Any, *, approved: bool, keep_download: bool, on_event: Any) -> Any:
        calls.append({"approved": approved, "precision": plan.precision, "keep": keep_download})
        on_event("download", {"file": "model.safetensors", "done": plan.download_bytes, "total": plan.download_bytes})
        from foundation_model.app.store import InstalledModel

        return InstalledModel(name=plan.model.name, path=plan.out_dir, catalog=plan.model, precision=plan.precision,
                              weights_bytes=1000)

    monkeypatch.setattr(commands, "pull", fake_pull)
    home = tmp_path / "home"
    assert main(["--home", str(home), "pull", "small", "--plain"]) == 1
    captured = capsys.readouterr()
    assert "Not downloading without a yes" in captured.err and calls == []
    assert "Apache-2.0" in captured.out and "Qwen2.5-0.5B-Instruct" in captured.out and "SHA-256" in captured.out
    assert main(["--home", str(home), "pull", "small", "--plain", "--yes", "--precision", "int8"]) == 0
    assert calls == [{"approved": True, "precision": "int8", "keep": False}]
    out = capsys.readouterr().out
    assert "Installed qwen2.5-0.5b" in out and "asble -small" in out
    monkeypatch.setenv("HF_ENDPOINT", "http://mirror.example")
    assert main(["--home", str(home), "pull", "tiny", "--plain", "--yes"]) == 1 and len(calls) == 1
    assert "https://" in capsys.readouterr().err
    monkeypatch.delenv("HF_ENDPOINT")
    from foundation_model.app.catalog import resolve
    from foundation_model.app.system import Machine, memory_needed

    need = memory_needed(resolve("big"), "bf16")  # free memory where bf16 fits only with little to spare
    monkeypatch.setattr("foundation_model.app.system.machine",
                        lambda: Machine("Linux", "test CPU", 4, 2 * need, int(need / 0.8)))
    assert main(["--home", str(home), "pull", "big", "--plain"]) == 1
    err = capsys.readouterr().err
    assert "close other programs" in err and "--precision int8" in err and len(calls) == 1


def test_installed_model_commands(tiny_store: Any, capsys: pytest.CaptureFixture[str], no_stdin: None,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    home = str(tiny_store.home)
    assert main(["--home", home, "default", "think", "--plain"]) == 0 and tiny_store.default_model() == "qwen3-1.7b"
    assert main(["--home", home, "doctor", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "qwen3-1.7b" in out and "qwen2.5-1.5b" in out and "memory" in out and "bf16 math" in out
    for choice, shown in (("fp32", "float32 blocks"), ("native", "PyTorch's own bf16"), ("fp23", "FM_BF16_MATH must")):
        monkeypatch.setenv("FM_BF16_MATH", choice)
        assert main(["--home", home, "doctor", "--plain"]) == 0
        out = capsys.readouterr().out
        assert shown in out and ("asble bench shows" in out) is (choice == "fp32"), choice
    monkeypatch.delenv("FM_BF16_MATH")
    assert main(["--home", home, "run", "-think", "--plain", "--greedy", "--max-new-tokens", "3", "--threads", "1",
                 "say", "hi"]) in (0, 1)
    captured = capsys.readouterr()
    assert "Loading" not in captured.out and "Loading think" in captured.err  # stdout carries only the answer
    assert main(["--home", home, "bench", "think", "--plain", "--prompt-tokens", "16", "--new-tokens", "4",
                 "--threads", "1"]) == 0
    out = capsys.readouterr().out
    assert "tokens/s" in out and "reading" in out and "writing" in out
    assert main(["--home", home, "rm", "think", "--plain"]) == 1 and tiny_store.get("think") is not None
    assert main(["--home", home, "rm", "think", "--plain", "--yes"]) == 0 and tiny_store.get("think") is None
    assert tiny_store.default_model() == "qwen2.5-1.5b"


def test_run_reads_piped_text_and_treats_the_first_word_as_a_model_only_if_it_is_one(
        tiny_store: Any, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
        fake_models: dict[str, FakeRuntime]) -> None:
    fake_models["qwen2.5-1.5b"].replies = ["Looks fine."]
    fake_models["qwen3-1.7b"].replies = ["<think>x</think>Medium is a word."]
    monkeypatch.setattr(sys, "stdin", io.StringIO("def f(): pass\n"))
    assert main(["--home", str(tiny_store.home), "run", "medium", "review", "this", "--plain"]) == 0
    assert capsys.readouterr().out.strip() == "Looks fine."
    sent = fake_models["qwen2.5-1.5b"].conversations[-1][-1].content
    assert sent.startswith("review this") and "def f(): pass" in sent
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    tiny_store.set_default("think")
    assert main(["--home", str(tiny_store.home), "run", "medium", "--plain"]) == 0  # one word: the question
    assert fake_models["qwen3-1.7b"].conversations[-1][-1].content == "medium"
    assert capsys.readouterr().out.strip() == "Medium is a word."
    fake_models["qwen3-1.7b"].replies = ["<think>y</think>Hi."]
    assert main(["--home", str(tiny_store.home), "run", "--stats", "--plain", "Say hi"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "Hi." and "wrote" in captured.err  # the speed goes to stderr
    fake_models["qwen2.5-1.5b"].replies = ["I am Asble."]
    assert main(["--home", str(tiny_store.home), "run", "medium", "--plain", "--greedy", "Who", "are", "you?"]) == 0
    assert capsys.readouterr().out.strip() == "I am Asble."  # options may come between the words
    assert fake_models["qwen2.5-1.5b"].conversations[-1][-1].content == "Who are you?"


def test_models_installed_for_everyone_are_usable_but_not_removable(
        tiny_checkpoints: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str], no_stdin: None) -> None:
    import shutil

    from foundation_model.adapters.lora import ADAPTER_CONFIG_FILE
    from foundation_model.app.store import Store

    shared = tmp_path / "opt-asble"
    shutil.copytree(tiny_checkpoints["qwen2.5-1.5b"], shared / "model")  # the installers' layout
    monkeypatch.setattr("foundation_model.app.store.installer_home", lambda: shared)
    store = Store(tmp_path / "user-home")
    [model] = store.installed()
    assert model.shared and model.legacy and model.name == "qwen2.5-1.5b" and store.default_model() == "qwen2.5-1.5b"
    with pytest.raises(PermissionError):
        store.remove(model)
    assert main(["--home", str(store.home), "rm", "medium", "--plain", "--yes"]) == 2
    assert "installed for everyone" in capsys.readouterr().err and (shared / "model" / "metadata.json").is_file()
    (shared / "adapter").mkdir()
    (shared / "adapter" / ADAPTER_CONFIG_FILE).write_text(json.dumps({"base": {"weights_sha256": model.weights_sha256}}))
    assert pick_adapter(store, model, ChatOptions()) == shared / "adapter"
    assert Store(shared).installed()[0].shared is False  # the owner's own store


def test_speeds_and_the_time_limit_note_read_well() -> None:
    from foundation_model.app.chat import speed

    assert [speed(x) for x in (0.0, 0.043, 0.85, 1.0, 12.34)] == ["0.0", "0.043", "0.85", "1.0", "12.3"]
    assert ChatOptions().max_seconds == 1800.0  # long enough for a reasoning answer on a slow CPU

    from types import SimpleNamespace

    from foundation_model.app.chat import footer_text
    from foundation_model.app.session import Turn, TurnStats

    def note(reason: str) -> str:
        turn = Turn(user="hi", kept=True, stats=TurnStats(completion_tokens=8, writing_seconds=2.0, finish_reason=reason))
        session = SimpleNamespace(config=SimpleNamespace(max_new_tokens=8, max_time_seconds=1800.0), context=8192)
        return footer_text(turn, session)  # type: ignore[arg-type]

    assert "(stopped at the 8-token limit; /max 16 allows longer answers)" in note("length")
    assert "(stopped at the 30-minute limit for one answer; asble --max-seconds 3600 allows longer)" in note("time_limit")
    assert ("(the conversation filled the context; /compact replaces its earlier messages with a summary, /new "
            "starts a fresh one)") in note("context_length")
    assert not any("((" in note(r) or "))" in note(r) for r in ("length", "time_limit", "context_length"))


def test_a_client_only_computer_is_sent_to_its_server(capsys: pytest.CaptureFixture[str], no_stdin: None,
                                                       tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app import cli as cli_module
    from foundation_model.app.groups import missing_package_message

    monkeypatch.setattr(cli_module, "_engine_installed", lambda: False)  # as with ASBLE_MODE=client: no PyTorch
    home = tmp_path / "client"
    for argv in (["run", "hi"], [], ["pull", "small", "--yes"]):
        code = main(["--home", str(home), *argv, "--plain"])
        err = capsys.readouterr().err
        assert code != 0 and "client-only" in err and "asble remote chat" in err, argv
    assert not (home / "models").exists() and not (home / "downloads").exists()  # nothing was downloaded
    message = missing_package_message(ModuleNotFoundError("No module named 'torch'", name="torch"), "asble")
    assert message is not None and 'pip install "foundation-model[torch]"' in message and "remote chat" in message
    assert missing_package_message(ModuleNotFoundError("x", name="no_such_module"), "asble") is None


def test_piped_text_is_read_only_when_it_arrives(monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    import os
    import threading
    import time

    from foundation_model.app.commands import stdin_text

    read_end, write_end = os.pipe()
    with os.fdopen(read_end, "r") as stream:
        monkeypatch.setattr("sys.stdin", stream)
        started = time.monotonic()
        assert stdin_text(wait=0.2) is None  # open, nothing written (ssh, a script): no waiting for ever
        assert time.monotonic() - started < 5 and "--stdin waits" in capsys.readouterr().err

        def late_writer() -> None:
            time.sleep(0.5)
            os.write(write_end, b"late text\n")
            os.close(write_end)

        threading.Thread(target=late_writer).start()
        assert stdin_text(wait=None) == "late text\n"  # --stdin: however long it takes
    monkeypatch.setattr("sys.stdin", io.StringIO("from a file\n"))  # not a real pipe: read at once
    assert stdin_text() == "from a file\n"
