"""The remote chat says when another model answers than the conversation's previous answer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.paths import Home
from foundation_model.services.remote import RemoteClient, RemoteStore, StreamEvent, model_change_note
from foundation_model.services.sessions import ConversationStore

PRO = {"model": "qwen2.5-1.5b", "profile": "pro", "step": "profile", "location": "vps", "fallback": False,
       "reasons": ["profile pro (ASBLE AI PRO); the request named no model", "profile: qwen2.5-1.5b is installed"]}
CODER = {**PRO, "model": "qwen2.5-coder-1.5b", "step": "task",
         "reasons": [PRO["reasons"][0], "task rule: code (the question has code in it)", "task: installed"]}
FALLBACK = {**PRO, "model": "qwen3-0.6b", "step": "fallback", "fallback": True,
            "reasons": [PRO["reasons"][0], "profile: qwen2.5-1.5b does not fit in free memory", "fallback: installed",
                        "this is not the first choice: the ones above could not be used"]}


def test_the_notice_names_both_models_and_the_server_reason() -> None:
    assert model_change_note({"route": PRO}, None) is None  # the first answer
    assert model_change_note({"route": PRO}, PRO) is None  # the same model
    assert model_change_note({"route": CODER}, PRO) == ("model changed: qwen2.5-coder-1.5b answers this time, not "
                                                        "qwen2.5-1.5b (task rule: code (the question has code in it))")
    assert "matched no task rule" in model_change_note({"route": PRO}, CODER)
    assert "(the first choice could not be used)" in model_change_note({"route": FALLBACK}, PRO)
    assert "(the first choice can be used again)" in model_change_note({"route": PRO}, FALLBACK)
    light = {**PRO, "model": "qwen3-0.6b", "profile": "light"}
    assert "(the server now uses the light profile)" in model_change_note({"route": light}, PRO)


def test_the_chat_prints_it_and_not_after_the_users_own_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    laptop = Home(tmp_path / "laptop")
    routes = iter([PRO, CODER, CODER, {**PRO, "model": "qwen3-4b", "profile": "max"}])

    def fake_stream(self: Any, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return iter([StreamEvent("route", data={"route": next(routes)}), StreamEvent("answer", "Fine."),
                     StreamEvent("done", data={"usage": {}})])

    monkeypatch.setattr(RemoteClient, "stream_chat", fake_stream)
    monkeypatch.setattr(RemoteClient, "status", lambda self: {"location": "vps", "selected_profile": "pro"})
    RemoteStore(laptop).add("vps", "http://127.0.0.1:9", key="asb_test")
    answers = iter(["Hello.", "def f(): pass  # what does it do?", "And this?", "/model asble-max", "Hi.", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert dispatch(["remote", "chat", "--home", str(laptop.root)]) == 0
    err = capsys.readouterr().err
    assert err.count("model changed:") == 1  # only the coder's turn; the user's /model is no surprise
    assert "model changed: qwen2.5-coder-1.5b answers this time, not qwen2.5-1.5b (task rule: code" in err
    [saved] = ConversationStore(laptop).list()
    routes = iter([CODER])  # resumed: compared with the last answer the conversation saved
    answers = iter(["Next.", "/exit"])
    assert dispatch(["remote", "chat", "--home", str(laptop.root), "--resume", saved["id"]]) == 0
    assert "not qwen3-4b" in capsys.readouterr().err
