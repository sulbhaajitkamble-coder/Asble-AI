"""Saved conversations: search by their words, titles given by hand, and tags."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.remote import RemoteClient, RemoteStore, StreamEvent
from foundation_model.services.sessions import MAX_TAGS, MAX_TITLE, Conversation, ConversationStore

ROUTE = {"model": "qwen2.5-1.5b", "profile": "pro", "step": "profile", "location": "vps", "fallback": False,
         "reasons": ["profile pro (ASBLE AI PRO); the request named no model"]}


@pytest.fixture()
def home(tmp_path: Path) -> Home:
    return Home(tmp_path / "laptop")


def _saved(store: ConversationStore, *turns: str, age: int = 0) -> Conversation:
    """A saved conversation of alternating questions and answers, last saved ``age`` seconds ago."""
    conversation = store.new("vps")
    for number, text in enumerate(turns):
        conversation.messages.append({"role": "user" if number % 2 == 0 else "assistant", "content": text})
        if number % 2:
            conversation.routes.append(ROUTE)
    path = store.save(conversation)
    if age:
        stamp = path.stat().st_mtime_ns - age * 1_000_000_000
        os.utime(path, ns=(stamp, stamp))
    return conversation


@pytest.fixture()
def store(home: Home) -> ConversationStore:
    return ConversationStore(home)


def test_search_needs_every_word_ignores_case_and_spacing_and_keeps_phrases(store: ConversationStore) -> None:
    keys = _saved(store, "Where is the house key?", "The house key is under the BLUE\n pot by the door.", age=30)
    garden = _saved(store, "What grows by the blue shed?", "Tomatoes grow by the shed; the pot is red.", age=20)
    trip = _saved(store, "Plan the trip", "Take the train at nine.", age=10)
    assert [r["id"] for r in store.search(["blue pot"])] == [keys.id]  # a phrase, across a line break
    # Both words, anywhere in the conversation; as many matches each, so the one saved last comes first.
    assert [r["id"] for r in store.search(["blue", "pot"])] == [garden.id, keys.id]
    assert store.search(["key", "train"]) == []  # no conversation holds both
    row = store.search(["blue pot"])[0]
    assert row["where"] == "answer" and row["message"] == 2 and row["title"] == "Where is the house key?"
    assert "BLUE pot" in row["snippet"]  # as written, with its spacing tidied
    assert store.search(["trip"])[0]["where"] == "you"  # the title is the question's: it is not counted twice
    store.set_title(trip.id, "Holiday in Kerala")
    title_hit = store.search(["kerala"])[0]
    assert title_hit["where"] == "title" and title_hit["message"] is None and title_hit["id"] == trip.id
    with pytest.raises(PlatformError, match="search for what"):
        store.search([" "])


def test_the_conversation_with_most_matches_comes_first_then_the_most_recent(store: ConversationStore) -> None:
    once = _saved(store, "Tell me about the shed", "It is wooden.", age=30)
    newer_once = _saved(store, "Paint the shed", "Use green paint.", age=10)
    thrice = _saved(store, "The shed, the shed", "A shed needs a roof.", age=40)
    assert [r["id"] for r in store.search(["shed"])] == [thrice.id, newer_once.id, once.id]
    assert store.search(["shed"])[0]["matches"] == 3
    assert len(store.search(["shed"], limit=2)) == 2


def test_a_long_message_gives_a_snippet_around_the_match(store: ConversationStore) -> None:
    filler = "word " * 200
    _saved(store, "A long one", filler + "the needle is here " + filler)
    snippet = store.search(["needle"])[0]["snippet"]
    assert "the needle is here" in snippet and snippet.startswith("…") and snippet.endswith("…")
    assert len(snippet) <= 162


def test_titles_by_hand_stay_and_are_checked(store: ConversationStore, home: Home,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    conversation = _saved(store, "where is the key?", "Under the pot.")
    assert conversation.title == "where is the key?"  # given by the first question
    assert dispatch(["conversations", "title", "--home", str(home.root), conversation.id, "Keys", "and", "pots"]) == 0
    assert "is now titled: Keys and pots" in capsys.readouterr().out
    again = store.get(conversation.id)
    again.messages.append({"role": "user", "content": "and the car key?"})
    store.save(again)
    assert store.get(conversation.id).title == "Keys and pots"  # a later save keeps the title given by hand
    assert dispatch(["conversations", "title", "--home", str(home.root), conversation.id]) == 0
    assert capsys.readouterr().out.strip() == "Keys and pots"
    with pytest.raises(PlatformError, match=f"at most {MAX_TITLE} characters"):
        store.set_title(conversation.id, "x" * (MAX_TITLE + 1))
    with pytest.raises(PlatformError, match="control characters"):
        store.set_title(conversation.id, "bad\x1b[31m title")
    with pytest.raises(PlatformError, match="give the new title"):
        store.set_title(conversation.id, "  \n ")
    assert store.set_title(conversation.id, "  Two\n lines  ").title == "Two lines"


def test_tags_are_kept_tidy_and_filter_list_and_search(store: ConversationStore, home: Home,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    garden = _saved(store, "When do tomatoes go out?", "After the last frost.")
    work = _saved(store, "Draft the tomato order", "Ten crates.")
    assert dispatch(["conversations", "tag", "--home", str(home.root), garden.id, "Garden", "2027", "garden"]) == 0
    assert capsys.readouterr().out.strip() == f"tags of {garden.id}: 2027, garden"
    store.tag(work.id, ["work", "बगीचा"])  # letters of any script
    assert store.get(work.id).tags == ["work", "बगीचा"]
    assert [r["id"] for r in store.list(tag="GARDEN")] == [garden.id]
    assert [r["id"] for r in store.search(["tomato"], tag="work")] == [work.id]
    assert dispatch(["conversations", "list", "--home", str(home.root)]) == 0
    listing = capsys.readouterr().out
    assert "tags" in listing and "2027, garden" in listing
    assert "Tags: 2027, garden." in store.get(garden.id).markdown()
    assert dispatch(["conversations", "untag", "--home", str(home.root), garden.id, "2027", "never-had"]) == 0
    assert store.get(garden.id).tags == ["garden"]
    for bad in ("two words", "-dash", "semi;colon", "x" * 41):
        with pytest.raises(PlatformError, match="is not a tag"):
            store.tag(garden.id, [bad])
    with pytest.raises(PlatformError, match=f"at most {MAX_TAGS} tags"):
        store.tag(garden.id, [f"t{n}" for n in range(MAX_TAGS)])
    assert dispatch(["conversations", "list", "--home", str(home.root), "--tag", "boats"]) == 0
    assert "no saved conversation has the tag boats" in capsys.readouterr().out


def test_a_title_or_tag_is_not_a_save(store: ConversationStore) -> None:
    older = _saved(store, "older question", "older answer", age=60)
    newer = _saved(store, "newer question", "newer answer", age=5)
    path = store.directory / f"{older.id}.json"
    before = (path.stat().st_mtime_ns, store.get(older.id).updated_at)
    store.set_title(older.id, "Renamed")
    store.tag(older.id, ["kept"])
    assert (path.stat().st_mtime_ns, store.get(older.id).updated_at) == before
    assert store.latest().id == newer.id  # --resume last still continues the conversation saved last


def test_saved_tags_this_version_did_not_write_are_left_out(store: ConversationStore) -> None:
    conversation = _saved(store, "question", "answer")
    path = store.directory / f"{conversation.id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tags"] = ["Fine", 7, "two words", "fine", None]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert store.get(conversation.id).tags == ["fine"]
    data["tags"] = "garden"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert store.get(conversation.id).tags == []
    assert store.search(["question"])[0]["tags"] == []


def test_search_skips_files_it_cannot_read(store: ConversationStore, home: Home,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    kept = _saved(store, "the blue pot", "yes")
    (store.directory / "20270101-000000-abcdef.json").write_text("{not json", encoding="utf-8")
    assert dispatch(["conversations", "search", "--home", str(home.root), "--json", "pot"]) == 0
    assert [row["id"] for row in json.loads(capsys.readouterr().out)] == [kept.id]
    assert dispatch(["conversations", "search", "--home", str(home.root), "boat"]) == 0
    assert "no saved conversation holds all of that" in capsys.readouterr().out


def test_title_in_the_chat_names_the_conversation_before_its_first_question(
        home: Home, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def fake_stream(self: Any, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return iter([StreamEvent("route", data={"route": ROUTE}), StreamEvent("answer", "Under the pot."),
                     StreamEvent("done", data={"usage": {}})])

    monkeypatch.setattr(RemoteClient, "stream_chat", fake_stream)
    monkeypatch.setattr(RemoteClient, "status", lambda self: {"location": "vps", "selected_profile": "pro"})
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    RemoteStore(home).add("vps", "http://127.0.0.1:9", key="asb_test")
    typed = iter(["/title", "/title Keys\tand pots", "where is the key?", "/title \x07", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))
    assert dispatch(["remote", "chat", "--home", str(home.root)]) == 0
    out = capsys.readouterr().out
    assert "(no title yet: the first question gives one, or /title TEXT)" in out
    assert "(title: Keys and pots)" in out and "(the title was not changed: a title cannot hold control" in out
    assert ConversationStore(home).latest().title == "Keys and pots"
