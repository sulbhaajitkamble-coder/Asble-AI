"""asble remote chat --resume without an id: choose a saved conversation from a list (backlog:
conversation picker).  The conversations here are fictional; opening one against a running server
is tested in test_remote_client.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from foundation_model.app import groups
from foundation_model.app.groups import _LeftPicker, _pick_conversation, dispatch
from foundation_model.services.paths import Home, read_json, write_json
from foundation_model.services.sessions import ConversationStore


def _saved(store: ConversationStore, title: str, updated_at: str, *, private: bool = False) -> str:
    conversation = store.new("office", title)
    conversation.messages = [{"role": "user", "content": title}]
    conversation.private = private
    path = store.save(conversation)
    data = read_json(path, {})
    data["updated_at"] = updated_at
    write_json(path, data, private=True)
    return conversation.id


def _answers(monkeypatch: pytest.MonkeyPatch, *lines: str) -> list[str]:
    asked: list[str] = []
    replies = iter(lines)

    def answer(prompt: str = "") -> str:
        asked.append(prompt)
        try:
            return next(replies)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", answer)
    return asked


def test_the_list_shows_the_most_recently_saved_first_and_opens_the_chosen_one(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    store = ConversationStore(Home(tmp_path / "home"))
    older = _saved(store, "Trip plan", "2026-12-01T09:00:00Z")
    newer = _saved(store, "Soup recipe", "2026-12-20T18:30:00Z", private=True)
    asked = _answers(monkeypatch, "", "7", "two", "2")
    assert _pick_conversation(store) is None  # Enter: a new conversation
    assert _pick_conversation(store) == older  # 7 and "two" are asked again, then 2 is the older one
    out = capsys.readouterr().out
    first, second = out.index("Soup recipe"), out.index("Trip plan")
    assert first < second and "2026-12-20 18:30:00" in out and "private" in out
    assert out.count("type a number from 1 to 2, or press Enter for a new conversation") == 2
    assert asked[0] == "Open which one? Its number (1-2), or Enter for a new conversation: "
    _answers(monkeypatch)  # Ctrl-D
    with pytest.raises(_LeftPicker):
        _pick_conversation(store)
    assert newer != older


def test_long_lists_show_the_newest_and_empty_ones_start_a_new_conversation(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    store = ConversationStore(Home(tmp_path / "home"))
    assert _pick_conversation(store) is None
    assert "no saved conversation yet, so a new one starts" in capsys.readouterr().out
    ids = [_saved(store, f"Question {n}", f"2026-12-{n:02d}T10:00:00Z") for n in range(1, 6)]
    _answers(monkeypatch, "1")
    assert _pick_conversation(store, limit=3) == ids[-1]
    out = capsys.readouterr().out
    assert "(the newest 3 of 5; asble conversations list shows them all)" in out
    assert "Question 5" in out and "Question 3" in out and "Question 2" not in out


def test_leaving_the_list_starts_no_chat_and_the_list_command_points_to_it(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    home = Home(tmp_path / "home")
    _saved(ConversationStore(home), "Trip plan", "2026-12-01T09:00:00Z")
    _answers(monkeypatch)  # Ctrl-D at the question

    def no_server(*args: object, **kwargs: object) -> None:
        raise AssertionError("no server is contacted when no conversation was chosen")

    monkeypatch.setattr(groups, "_remote_store", no_server)
    assert dispatch(["remote", "chat", "--resume", "--home", str(home.root)]) == 0
    assert "Trip plan" in capsys.readouterr().out
    assert dispatch(["conversations", "list", "--home", str(home.root)]) == 0
    assert "asble remote chat --resume lists them by number" in capsys.readouterr().out
