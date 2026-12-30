"""Document memory reads a file whole or not at all, and reads again the files that changed."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.memory import MAX_DOCUMENT_BYTES, DocumentMemory
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.remote import RemoteClient, RemoteStore, StreamEvent

ROUTE = {"model": "qwen2.5-1.5b", "profile": "pro", "step": "profile", "location": "vps", "fallback": False,
         "reasons": ["profile pro (ASBLE AI PRO); the request named no model"]}


def _edit(path: Path, text: str) -> None:
    """Write ``text`` and move the modification time on, as a later save would (file systems with a coarse clock
    could otherwise give the edit the time of the first write)."""
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(text, encoding="utf-8")
    os.utime(path, ns=(before + 5_000_000_000, before + 5_000_000_000))


def _texts(memory: DocumentMemory, query: str) -> str:
    return "\n".join(hit["text"] for hit in memory.search(query))


@pytest.fixture()
def home(tmp_path: Path) -> Home:
    return Home(tmp_path / "laptop")


def _add(home: Home, *paths: Path) -> int:
    return dispatch(["memory", "add", "--home", str(home.root), *map(str, paths)])


def test_an_over_large_file_is_refused_with_the_limit_and_nothing_is_added(
        home: Home, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    small = tmp_path / "small.md"
    small.write_text("The shed key is under the red pot.\n", encoding="utf-8")
    big = tmp_path / "big.txt"
    with big.open("wb") as handle:
        handle.truncate(MAX_DOCUMENT_BYTES + 1024 * 1024)  # sparse: no disk used
    assert _add(home, small, big) == 1
    err = capsys.readouterr().err
    assert "big.txt is 21 MB, more than the 20 MB memory reads from one file" in err
    assert "nothing was added" in err and "Traceback" not in err
    assert DocumentMemory(home).documents() == []  # the small file was not added either


@pytest.mark.parametrize(("line", "reason"), [
    ("not json", "bad.jsonl:2: invalid JSON"),
    ("[1, 2]", "bad.jsonl:2: not a JSON object"),
    (json.dumps({"id": "y", "body": "no text field"}), "bad.jsonl:2: missing string field 'text'"),
])
def test_a_broken_jsonl_line_is_refused_with_its_line_number(home: Home, tmp_path: Path, line: str, reason: str,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x", "text": "The first line is fine."}) + "\n" + line + "\n",
                   encoding="utf-8")
    assert _add(home, bad) == 1
    err = capsys.readouterr().err
    assert reason in err and "nothing was added" in err and "Traceback" not in err
    assert DocumentMemory(home).documents() == []


def test_web_addresses_and_missing_files_are_refused(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    assert _add(home, Path("nowhere.md")) == 1
    assert "nowhere.md does not exist" in capsys.readouterr().err
    assert dispatch(["memory", "add", "--home", str(home.root), "https://example.com/notes.md"]) == 1
    assert "https://example.com/notes.md is a web address" in capsys.readouterr().err


def test_refresh_reads_an_edited_file_again_and_keeps_its_first_date(home: Home, tmp_path: Path) -> None:
    notes = tmp_path / "notes.md"
    _edit(notes, "The shed key is under the red pot.\n")
    other = tmp_path / "other.md"
    _edit(other, "The bike is in the hall.\n")
    memory = DocumentMemory(home)
    memory.add([str(notes), str(other)])
    added_at = memory.documents()[0]["added_at"]
    assert memory.refresh() == {"updated": [], "unchanged": 2, "missing": [], "failed": [], "forgotten": 0}
    _edit(notes, "The shed key is now on the blue hook by the door.\n")
    report = memory.refresh()
    assert report["updated"] == [str(notes)] and report["unchanged"] == 1
    found = _texts(memory, "where is the shed key")
    assert "blue hook" in found and "red pot" not in found  # the edited file's new text, not its old one
    entry = next(d for d in memory.documents() if d["source"] == str(notes))
    assert entry["added_at"] == added_at and entry["file_size"] == notes.stat().st_size
    assert memory.refresh()["updated"] == []  # noted again, so not read a third time


def test_a_file_that_is_gone_keeps_its_text_until_forget_missing(home: Home, tmp_path: Path,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    notes = tmp_path / "notes.md"
    _edit(notes, "The shed key is under the red pot.\n")
    assert _add(home, notes) == 0
    notes.unlink()
    assert dispatch(["memory", "refresh", "--home", str(home.root)]) == 0
    assert f"not found, so its text stays in memory as it was: {notes}" in capsys.readouterr().out
    assert "red pot" in _texts(DocumentMemory(home), "shed key")
    assert dispatch(["memory", "refresh", "--home", str(home.root), "--forget-missing", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["missing"] == [str(notes)] and report["forgotten"] == 1
    assert DocumentMemory(home).documents() == []


def test_a_file_that_cannot_be_read_again_keeps_the_text_read_before(home: Home, tmp_path: Path,
                                                                   capsys: pytest.CaptureFixture[str]) -> None:
    records = tmp_path / "records.jsonl"
    _edit(records, json.dumps({"id": "car", "text": "The car key is in the kitchen drawer."}) + "\n")
    memory = DocumentMemory(home)
    memory.add([str(records)])
    _edit(records, json.dumps({"id": "car", "text": "The car key moved to the hall."}) + "\nbroken\n")
    assert dispatch(["memory", "refresh", "--home", str(home.root)]) == 1
    err = capsys.readouterr().err
    assert "not read again, it keeps the text read before" in err and "records.jsonl:2: invalid JSON" in err
    assert "kitchen drawer" in _texts(memory, "car key")
    _edit(records, "")  # every record removed: the file is read again and its records leave memory
    assert memory.refresh()["updated"] == [str(records)]
    assert memory.documents() == []


def test_memory_written_before_sizes_were_noted_is_read_once_more(home: Home, tmp_path: Path) -> None:
    notes = tmp_path / "notes.md"
    _edit(notes, "The shed key is under the red pot.\n")
    memory = DocumentMemory(home)
    memory.add([str(notes)])
    index = json.loads(memory.index_path.read_text(encoding="utf-8"))
    for entry in index["documents"]:
        del entry["file_size"], entry["file_mtime_ns"], entry["read_at"]
    memory.index_path.write_text(json.dumps(index), encoding="utf-8")
    assert memory.refresh()["updated"] == [str(notes)]
    assert memory.refresh()["unchanged"] == 1
    assert "red pot" in _texts(memory, "shed key")


def test_a_question_with_memory_uses_the_current_text_of_an_edited_file(
        home: Home, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    sent: list[list[dict[str, Any]]] = []

    def fake_stream(self: Any, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        sent.append(messages)
        return iter([StreamEvent("route", data={"route": ROUTE}), StreamEvent("answer", "Noted."),
                     StreamEvent("done", data={"usage": {}})])

    monkeypatch.setattr(RemoteClient, "stream_chat", fake_stream)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    RemoteStore(home).add("vps", "http://127.0.0.1:9", key="asb_test")
    notes = tmp_path / "notes.md"
    _edit(notes, "The shed key is under the red pot.\n")
    DocumentMemory(home).add([str(notes)])
    _edit(notes, "The shed key is now on the blue hook by the door.\n")
    assert dispatch(["remote", "ask", "--home", str(home.root), "--memory", "where is the shed key?"]) == 0
    passages = "\n".join(m["content"] for m in sent[-1] if m.get("untrusted"))
    assert "blue hook" in passages and "red pot" not in passages
    captured = capsys.readouterr()
    assert "(memory: notes.md changed, so its new text is used)" in captured.err
    assert "memory:" not in captured.out  # the answer alone goes to standard output


def test_refresh_never_grows_memory_past_its_limit(home: Home, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    notes = tmp_path / "notes.md"
    _edit(notes, "The shed key is under the red pot.\n")
    memory = DocumentMemory(home)
    memory.add([str(notes)])
    monkeypatch.setattr("foundation_model.services.memory.MAX_CHUNKS", 1)
    _edit(notes, "The shed key is on the blue hook.\n\n" + "More words about the shed. " * 80)
    with pytest.raises(PlatformError, match="memory holds at most 1 passages"):
        memory.refresh()
    assert "red pot" in _texts(memory, "shed key")  # nothing was written
