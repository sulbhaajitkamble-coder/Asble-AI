"""A conversation uses only the documents of the memory it chose (``--memory-doc``, ``/memory``)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.memory import DocumentMemory
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.remote import RemoteClient, RemoteStore, StreamEvent
from foundation_model.services.sessions import ConversationStore

ROUTE = {"model": "qwen2.5-1.5b", "profile": "pro", "step": "profile", "location": "vps", "fallback": False,
         "reasons": ["profile pro (ASBLE AI PRO); the request named no model"]}
GARDEN = "The garden key hangs on the hook in the shed, next to the green watering can."
HOUSE = "The house key is under the blue pot by the front door, not in the shed."


@pytest.fixture()
def notes(tmp_path: Path) -> dict[str, Path]:
    folder = tmp_path / "notes"
    (folder / "work").mkdir(parents=True)
    files = {"garden": folder / "garden.md", "house": folder / "house.md", "work": folder / "work" / "house.md",
             "records": folder / "records.jsonl"}
    files["garden"].write_text(GARDEN + "\n", encoding="utf-8")
    files["house"].write_text(HOUSE + "\n", encoding="utf-8")
    files["work"].write_text("The office key is at the front desk.\n", encoding="utf-8")
    files["records"].write_text(json.dumps({"id": "bike-lock", "text": "The bike lock code is written in the shed."})
                                + "\n" + json.dumps({"id": "car", "text": "The car key is in the kitchen drawer."})
                                + "\n", encoding="utf-8")
    return files


@pytest.fixture()
def memory(tmp_path: Path, notes: dict[str, Path]) -> DocumentMemory:
    memory = DocumentMemory(Home(tmp_path / "laptop"))
    memory.add([str(path) for path in notes.values()])
    return memory


def _sources(hits: list[dict[str, Any]]) -> set[str]:
    return {Path(hit["source"].split("#")[0]).name for hit in hits}


def test_a_choice_names_files_by_name_or_path_and_single_records_by_id(memory: DocumentMemory,
                                                                         notes: dict[str, Path]) -> None:
    assert memory.choose(["garden.md"]) == [str(notes["garden"])]
    assert memory.choose([str(notes["garden"]), "garden.md"]) == [str(notes["garden"])]  # the same file once
    assert memory.choose(["bike-lock"]) == ["bike-lock"]  # one record of a JSONL file
    assert memory.choose([str(notes["records"])]) == [str(notes["records"])]  # or the whole file
    garden_id = next(d["doc_id"] for d in memory.documents() if d["source"] == str(notes["garden"]))
    assert memory.choose([garden_id[:8]]) == [str(notes["garden"])]  # a text file's id names the file
    with pytest.raises(PlatformError, match="names more than one"):
        memory.choose(["house.md"])  # two files have that name: give the path
    assert memory.choose([str(notes["work"])]) == [str(notes["work"])]
    with pytest.raises(PlatformError, match=r"no document or file 'boat\.md'"):
        memory.choose(["boat.md"])
    with pytest.raises(PlatformError, match="no document or file"):
        memory.choose([garden_id[:4]])  # too short to be safe
    with pytest.raises(PlatformError, match="at least one"):
        memory.choose([" "])


def test_a_search_with_a_choice_never_returns_other_documents(memory: DocumentMemory, notes: dict[str, Path]) -> None:
    question = "where is the house key, under the blue pot?"
    assert "house.md" in _sources(memory.search(question))
    only_garden = memory.search(question, documents=memory.choose(["garden.md"]))
    assert _sources(only_garden) == {"garden.md"}
    context = memory.context(question, documents=memory.choose(["bike-lock"]))
    assert context is not None and "bike lock" in context.text and "blue pot" not in context.text
    assert memory.search(question, documents=["gone"]) == []


def test_adding_a_file_again_replaces_its_old_text(memory: DocumentMemory, notes: dict[str, Path]) -> None:
    before = len(memory.documents())
    notes["garden"].write_text("The garden key now hangs inside the back door.\n", encoding="utf-8")
    memory.add([str(notes["garden"])])
    assert len(memory.documents()) == before
    found = memory.search("garden key", documents=memory.choose(["garden.md"]))
    assert found and all("back door" in hit["text"] for hit in found)
    assert not any("watering can" in hit["text"] for hit in memory.search("watering can shed"))


def test_forget_takes_a_file_name_and_records_one_at_a_time(memory: DocumentMemory) -> None:
    assert memory.forget("garden.md") == 1
    assert memory.forget("car") == 1
    assert not any("kitchen drawer" in hit["text"] for hit in memory.search("car key kitchen drawer"))
    assert {Path(d["source"].split("#")[0]).name for d in memory.documents()} == {"house.md", "records.jsonl"}
    with pytest.raises(PlatformError, match="names more than one"):
        memory.forget("house.md")


@pytest.fixture()
def laptop(tmp_path: Path, memory: DocumentMemory, monkeypatch: pytest.MonkeyPatch) -> tuple[Home, list[Any]]:
    home = Home(tmp_path / "laptop")
    sent: list[list[dict[str, Any]]] = []

    def fake_stream(self: Any, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        sent.append(messages)
        return iter([StreamEvent("route", data={"route": ROUTE}), StreamEvent("answer", "Noted."),
                     StreamEvent("done", data={"usage": {}})])

    monkeypatch.setattr(RemoteClient, "stream_chat", fake_stream)
    monkeypatch.setattr(RemoteClient, "status", lambda self: {"location": "vps", "selected_profile": "pro"})
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    RemoteStore(home).add("vps", "http://127.0.0.1:9", key="asb_test")
    return home, sent


def _passages(messages: list[dict[str, Any]]) -> str:
    return "\n".join(m["content"] for m in messages if m.get("untrusted"))


def _chat(home: Home, monkeypatch: pytest.MonkeyPatch, typed: list[str], *options: str) -> int:
    answers = iter([*typed, "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    return dispatch(["remote", "chat", "--home", str(home.root), *options])


def test_a_remote_conversation_uses_only_its_documents_and_keeps_them(
        laptop: tuple[Home, list[Any]], notes: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    home, sent = laptop
    question = "Where is the house key? Under the blue pot?"
    assert _chat(home, monkeypatch, [question], "--memory-doc", "garden.md") == 0
    assert "watering can" in _passages(sent[-1]) and "blue pot" not in _passages(sent[-1])
    out = capsys.readouterr().out
    assert f"only from: {notes['garden']}" in out
    [saved] = ConversationStore(home).list()
    assert ConversationStore(home).get(saved["id"]).memory == [str(notes["garden"])]

    # Resumed without options, it keeps its documents; /memory changes them, and the change is saved.
    assert _chat(home, monkeypatch, [question, f'/memory "{notes["house"]}" bike-lock', question,
                                     "/memory off", question], "--resume", "last") == 0
    first, second, third = sent[-3:]
    assert "watering can" in _passages(first) and "blue pot" not in _passages(first)
    assert "blue pot" in _passages(second) and "watering can" not in _passages(second)
    assert _passages(third) == ""
    assert ConversationStore(home).get(saved["id"]).memory is None

    # /memory all uses every document; a name that is not in memory changes nothing.
    assert _chat(home, monkeypatch, ["/memory all", question, "/memory boat.md", question], "--resume", "last") == 0
    assert "blue pot" in _passages(sent[-1]) and "blue pot" in _passages(sent[-2])
    assert "the documents were not changed: no document or file 'boat.md'" in capsys.readouterr().out
    assert ConversationStore(home).get(saved["id"]).memory == "all"


def test_a_new_conversation_starts_from_the_command_lines_choice(
        laptop: tuple[Home, list[Any]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    home, sent = laptop
    question = "Where is the house key? Under the blue pot?"
    assert _chat(home, monkeypatch, ["/memory all", question, "/new", question], "--memory-doc", "garden.md") == 0
    assert "blue pot" in _passages(sent[-2])
    assert "watering can" in _passages(sent[-1]) and "blue pot" not in _passages(sent[-1])
    assert _chat(home, monkeypatch, [question]) == 0
    assert _passages(sent[-1]) == ""  # no option, no passages, as before
    capsys.readouterr()
    code = dispatch(["remote", "chat", "--home", str(home.root), "--memory-doc", "boat.md"])
    assert code == 1 and "no document or file 'boat.md'" in capsys.readouterr().err


def test_remote_ask_with_memory_doc(laptop: tuple[Home, list[Any]], capsys: pytest.CaptureFixture[str]) -> None:
    home, sent = laptop
    question = "Where is the house key? Under the blue pot?"
    assert dispatch(["remote", "ask", "--home", str(home.root), "--memory-doc", "garden.md", question]) == 0
    assert "watering can" in _passages(sent[-1]) and "blue pot" not in _passages(sent[-1])
    assert dispatch(["remote", "ask", "--home", str(home.root), "--memory", question]) == 0
    assert "blue pot" in _passages(sent[-1])
    capsys.readouterr()


def test_memory_search_keeps_to_the_documents_named(laptop: tuple[Home, list[Any]],
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    home, _sent = laptop
    assert dispatch(["memory", "search", "--home", str(home.root), "--json", "--doc", "garden.md",
                     "house", "key", "blue", "pot"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert hits and _sources(hits) == {"garden.md"}


def test_a_saved_choice_that_this_version_did_not_write_means_no_passages(tmp_path: Path) -> None:
    store = ConversationStore(Home(tmp_path / "laptop"))
    conversation = store.new("vps")
    conversation.messages = [{"role": "user", "content": "hi"}]
    path = store.save(conversation)
    data = json.loads(path.read_text(encoding="utf-8"))
    for odd in (["notes.md", 3], [], "some", 7):
        data["memory"] = odd
        path.write_text(json.dumps(data), encoding="utf-8")
        assert store.get(conversation.id).memory is None
    data["memory"] = ["/home/me/notes.md"]
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = store.get(conversation.id)
    assert loaded.memory == ["/home/me/notes.md"]
    assert "Passages from these documents in memory went with the questions: /home/me/notes.md." in loaded.markdown()
