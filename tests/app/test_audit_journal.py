"""Audit events copied to the system journal (``audit_journal``), in journald's native protocol.

There is no journald here, so the tests stand in for it: a datagram socket of their own receives what
would go to ``/run/systemd/journal/socket``, and they read it back as journald would.
"""

from __future__ import annotations

import json
import socket
import struct
from collections.abc import Iterator
from pathlib import Path

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.api import PlatformSettings, ServerContext, load_settings
from foundation_model.services.audit import AuditLog, journal_datagram, line_hash
from foundation_model.services.paths import Home, PlatformError

SECRET = "asb_" + "x" * 40  # secret-scan: allow


def parse(datagram: bytes) -> dict[str, str]:
    """Read journald's native protocol: ``NAME=value`` lines, or ``NAME``, a little-endian length and the value."""
    fields: dict[str, str] = {}
    at = 0
    while at < len(datagram):
        end = datagram.index(b"\n", at)
        line = datagram[at:end]
        if b"=" in line:
            name, _, value = line.partition(b"=")
            fields[name.decode("ascii")] = value.decode("utf-8")
            at = end + 1
        else:
            (size,) = struct.unpack("<Q", datagram[end + 1:end + 9])
            fields[line.decode("ascii")] = datagram[end + 9:end + 9 + size].decode("utf-8")
            assert datagram[end + 9 + size:end + 10 + size] == b"\n"
            at = end + 10 + size
    for name in fields:
        assert name.replace("_", "").isalnum() and name.isupper() and not name.startswith("_") and len(name) <= 64
    return fields


@pytest.fixture()
def journald(tmp_path: Path) -> Iterator[tuple[str, socket.socket]]:
    path = str(tmp_path / "journal.sock")
    receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    receiver.bind(path)
    receiver.settimeout(2)
    yield path, receiver
    receiver.close()


def _received(receiver: socket.socket) -> dict[str, str]:
    return parse(receiver.recv(65536))


def _nothing_received(receiver: socket.socket) -> bool:
    receiver.settimeout(0.2)
    try:
        receiver.recv(65536)
    except TimeoutError:
        return True
    return False


def test_each_event_reaches_the_journal_with_its_fields_and_no_secret(
        tmp_path: Path, journald: tuple[str, socket.socket]) -> None:
    path, receiver = journald
    audit = AuditLog(tmp_path / "server" / "audit", journal=True, journal_socket=path)
    audit.event("key_created", key_name="laptop", key=SECRET, scopes=["chat"], request_id="req-1")
    fields = _received(receiver)
    assert fields["SYSLOG_IDENTIFIER"] == "asble" and fields["PRIORITY"] == "5"
    assert fields["ASBLE_EVENT"] == "key_created" and fields["ASBLE_KEY_NAME"] == "laptop"
    assert fields["ASBLE_SCOPES"] == '["chat"]' and fields["ASBLE_REQUEST_ID"] == "req-1"
    assert fields["MESSAGE"] == 'asble audit: key_created key_name=laptop request_id=req-1 scopes=["chat"]'
    assert fields["ASBLE_TS"] == json.loads(audit.path.read_text(encoding="utf-8"))["ts"]
    assert "ASBLE_KEY" not in fields and SECRET not in str(fields)  # dropped, as in the file
    first_line = audit.path.read_bytes().splitlines()[0]
    assert fields["ASBLE_PREV"] == "null"  # the chain's field is copied too: the log's first line follows none
    audit.event("auth_failed", client="203.0.113.9", reason="unknown key")
    fields = _received(receiver)
    assert fields["PRIORITY"] == "4" and fields["ASBLE_CLIENT"] == "203.0.113.9"
    assert fields["ASBLE_PREV"] == line_hash(first_line) and "prev=" not in fields["MESSAGE"]
    assert len(audit.path.read_text(encoding="utf-8").splitlines()) == 2  # the file stays the record
    assert audit.journal_skipped == 0


def test_a_value_with_a_line_break_is_sent_with_its_length(tmp_path: Path, journald: tuple[str, socket.socket]) -> None:
    path, receiver = journald
    audit = AuditLog(tmp_path / "server" / "audit", journal=True, journal_socket=path)
    audit.event("preload_failed", model="qwen3-4b", error="out of memory\nwhile loading\n")
    fields = _received(receiver)
    assert fields["ASBLE_ERROR"] == "out of memory\nwhile loading\n"
    assert "\n" not in fields["MESSAGE"] and fields["MESSAGE"].endswith("error=out of memory while loading model=qwen3-4b")
    odd = parse(journal_datagram({"ts": "t", "event": "x", "path-to/file.md": 3, "ünïcode": "é"}))
    assert odd["ASBLE_PATH_TO_FILE_MD"] == "3" and odd["ASBLE__N_CODE"] == "é"


def test_without_the_setting_nothing_is_sent_and_a_missing_journal_is_no_error(
        tmp_path: Path, journald: tuple[str, socket.socket]) -> None:
    path, receiver = journald
    server = tmp_path / "server"
    AuditLog(server / "audit", journal_socket=path).event("server_started")
    assert _nothing_received(receiver)  # off by default
    (server / "server.json").write_text(json.dumps({"audit_journal": True}), encoding="utf-8")
    AuditLog(server / "audit", journal_socket=path).event("server_started")  # read from the server's settings
    receiver.settimeout(2)
    assert _received(receiver)["ASBLE_EVENT"] == "server_started"
    nowhere = AuditLog(server / "audit", journal=True, journal_socket=str(tmp_path / "no-journald.sock"))
    nowhere.event("server_stopped")
    assert nowhere.journal_skipped == 1
    assert len(nowhere.path.read_text(encoding="utf-8").splitlines()) == 3


def test_the_setting_is_checked_saved_and_used_by_the_server(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    with pytest.raises(PlatformError, match="audit_journal is true or false"):
        PlatformSettings(audit_journal="yes").validate()  # type: ignore[arg-type]
    assert dispatch(["server", "config", "--home", str(home.root), "--set", "audit_journal=true"]) == 0
    assert load_settings(home).audit_journal is True
    assert AuditLog(home.audit_dir).journal is True  # the key commands read it too
    assert ServerContext(home, load_settings(home, preload=False)).audit.journal is True
    assert ServerContext(home, PlatformSettings(preload=False)).audit.journal is False
    capsys.readouterr()
