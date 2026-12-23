"""Pinned base-model download and import: resume, hash checks, refusals, byte-identical result.

Everything is served from a loopback HTTP server (the test harness blocks any other address).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
from collections.abc import Iterator
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from foundation_model.interop import base_model
from foundation_model.interop.base_model import FetchError, PinnedFile, download_pinned, fetch_and_import


class _Server:
    """A tiny file server with HTTP Range support, a request log and two ways to misbehave."""

    def __init__(self) -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                name = self.path.rsplit("/", 1)[-1]
                wanted = self.headers.get("Range")
                server.log.append((name, wanted))
                data = server.files.get(name)
                if data is None:
                    self.send_error(404)
                    return
                start = 0
                if wanted and not server.ignore_range:
                    start = int(wanted.removeprefix("bytes=").split("-")[0])
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    self.send_response(200)
                body = data[start:]
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if server.cut_after is not None:  # send part of the body, then drop the connection
                    self.wfile.write(body[:server.cut_after])
                    server.cut_after = None
                    self.close_connection = True
                    return
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self.files: dict[str, bytes] = {}
        self.log: list[tuple[str, str | None]] = []
        self.ignore_range = False
        self.cut_after: int | None = None
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/files/{name}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def server() -> Iterator[_Server]:
    srv = _Server()
    yield srv
    srv.close()


def _pin(name: str, data: bytes) -> PinnedFile:
    return PinnedFile(name, len(data), hashlib.sha256(data).hexdigest())


def _no_sleep(_seconds: float) -> None:
    pass


BLOB = os.urandom(1000)


def test_an_interrupted_download_resumes_with_a_range_request(server: _Server, tmp_path: Path) -> None:
    server.files["blob.bin"] = BLOB
    server.cut_after = 100
    dest = download_pinned(server.url("blob.bin"), tmp_path / "blob.bin", _pin("blob.bin", BLOB),
                           chunk_size=64, sleep=_no_sleep)
    assert dest.read_bytes() == BLOB
    assert not (tmp_path / "blob.bin.part").exists()
    assert server.log == [("blob.bin", None), ("blob.bin", "bytes=100-")]


def test_a_server_that_ignores_the_range_makes_the_download_start_again(server: _Server, tmp_path: Path) -> None:
    server.files["blob.bin"] = BLOB
    server.ignore_range = True
    (tmp_path / "blob.bin.part").write_bytes(BLOB[:300])
    dest = download_pinned(server.url("blob.bin"), tmp_path / "blob.bin", _pin("blob.bin", BLOB), sleep=_no_sleep)
    assert dest.read_bytes() == BLOB
    assert server.log == [("blob.bin", "bytes=300-")]


def test_data_that_does_not_match_the_pin_is_removed_and_refused(server: _Server, tmp_path: Path) -> None:
    server.files["blob.bin"] = BLOB
    wrong = PinnedFile("blob.bin", len(BLOB), "0" * 64)
    with pytest.raises(FetchError, match="does not match the pinned"):
        download_pinned(server.url("blob.bin"), tmp_path / "blob.bin", wrong, sleep=_no_sleep)
    assert not (tmp_path / "blob.bin").exists() and not (tmp_path / "blob.bin.part").exists()


def test_more_bytes_than_pinned_is_refused(server: _Server, tmp_path: Path) -> None:
    server.files["blob.bin"] = BLOB + b"extra"
    with pytest.raises(FetchError, match="more than the pinned"):
        download_pinned(server.url("blob.bin"), tmp_path / "blob.bin", _pin("blob.bin", BLOB), chunk_size=64,
                        sleep=_no_sleep)
    assert not (tmp_path / "blob.bin.part").exists()


def test_existing_files_are_kept_when_they_match_and_never_overwritten(server: _Server, tmp_path: Path) -> None:
    server.files["blob.bin"] = BLOB
    good = tmp_path / "good" / "blob.bin"
    good.parent.mkdir()
    good.write_bytes(BLOB)
    assert download_pinned(server.url("blob.bin"), good, _pin("blob.bin", BLOB), sleep=_no_sleep) == good
    other = tmp_path / "other" / "blob.bin"
    other.parent.mkdir()
    other.write_bytes(b"something else")
    with pytest.raises(FetchError, match="exists but does not match"):
        download_pinned(server.url("blob.bin"), other, _pin("blob.bin", BLOB), sleep=_no_sleep)
    assert other.read_bytes() == b"something else"
    assert server.log == []  # neither case needed the network


def test_a_missing_file_fails_at_once_without_retries(server: _Server, tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="HTTP 404"):
        download_pinned(server.url("absent.bin"), tmp_path / "absent.bin", _pin("absent.bin", BLOB), sleep=_no_sleep)
    assert len(server.log) == 1


def test_nothing_is_fetched_without_approval_or_into_a_non_empty_directory(server: _Server, tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="--i-approve-download"):
        fetch_and_import(tmp_path / "dl", tmp_path / "out", approve=False, url_for=server.url)
    full = tmp_path / "full"
    full.mkdir()
    (full / "keep.txt").write_text("mine")
    with pytest.raises(FetchError, match="not empty"):
        fetch_and_import(tmp_path / "dl", full, approve=True, url_for=server.url)
    with pytest.raises(FetchError, match="separate"):
        fetch_and_import(tmp_path / "out" / "dl", tmp_path / "out", approve=True, url_for=server.url)
    assert server.log == [] and (full / "keep.txt").read_text() == "mine"


def test_too_little_disk_space_is_refused_before_downloading(server: _Server, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base_model.shutil, "disk_usage", lambda _path: type("U", (), {"free": 10})())
    with pytest.raises(FetchError, match="not enough free disk space"):
        fetch_and_import(tmp_path / "dl", tmp_path / "out", approve=True, url_for=server.url)
    assert server.log == []


def test_the_cli_shows_the_plan_and_downloads_nothing_without_approval(tmp_path: Path) -> None:
    from foundation_model.cli import main

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(["model", "fetch-base", "--out", str(tmp_path / "out"), "--download-dir", str(tmp_path / "dl")])
    report = json.loads(buf.getvalue())
    assert code == 2 and report["downloaded"] is False
    assert [f["name"] for f in report["plan"]["files"]] == ["config.json", "tokenizer.json", "LICENSE", "model.safetensors"]
    assert report["plan"]["download_bytes"] == sum(f.size for f in base_model.PINNED_FILES)
    assert all(f["url"].startswith("https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa79")
               for f in report["plan"]["files"])
    assert not (tmp_path / "out").exists() and not (tmp_path / "dl").exists()


def test_fetch_and_import_reproduces_a_direct_import_byte_for_byte(
        server: _Server, tmp_path: Path, tokenizer_json: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from qwen_testkit import natural_vocab_size, write_hf_dir

    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    hf = write_hf_dir(tmp_path / "hf", tokenizer_json, natural_vocab_size(tokenizer_json) + 3)
    names = ("config.json", "tokenizer.json", "LICENSE", "model.safetensors")
    server.files = {n: (hf / n).read_bytes() for n in names}
    monkeypatch.setattr(base_model, "PINNED_FILES", tuple(_pin(n, server.files[n]) for n in names))
    base_model._import(hf, tmp_path / "reference")  # what a direct import of the same files produces
    _config, ref = read_checkpoint_metadata(tmp_path / "reference")
    expected = {"weights_sha256": ref.weights_sha256, "model_config_sha256": ref.model_config_sha256,
                "tokenizer_fingerprint": ref.tokenizer_fingerprint}
    monkeypatch.setattr(base_model, "EXPECTED_IMPORT", expected)

    server.cut_after = 50  # the first file's transfer breaks once and resumes
    messages: list[str] = []
    report = fetch_and_import(tmp_path / "dl", tmp_path / "out", approve=True, url_for=server.url,
                              remove_download=True, progress=messages.append, sleep=_no_sleep)
    assert report["verified"] is True and report["removed_download"] is True
    assert not (tmp_path / "dl").exists()
    assert ("config.json", "bytes=50-") in server.log
    assert base_model.verify_base_model(tmp_path / "out") == []
    assert (tmp_path / "out" / "model.safetensors").read_bytes() == (tmp_path / "reference" / "model.safetensors").read_bytes()
    _config, meta = read_checkpoint_metadata(tmp_path / "out")
    assert meta.training["source_sha256"] == {f.name: f.sha256 for f in base_model.PINNED_FILES}
    assert any("downloaded and verified" in m for m in messages)

    # The real pins do not describe this tiny model, so it is reported as not the base model.
    monkeypatch.undo()
    problems = base_model.verify_base_model(tmp_path / "out")
    assert len(problems) == 3 and all("is not the expected" in p for p in problems)
    assert "not a readable checkpoint" in base_model.verify_base_model(tmp_path / "hf")[0]


class _PowerCut(Exception):
    pass


def test_an_interrupted_import_leaves_no_half_written_model_and_the_next_run_completes(
        server: _Server, tmp_path: Path, tokenizer_json: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from qwen_testkit import natural_vocab_size, write_hf_dir

    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    hf = write_hf_dir(tmp_path / "hf", tokenizer_json, natural_vocab_size(tokenizer_json) + 3)
    names = ("config.json", "tokenizer.json", "LICENSE", "model.safetensors")
    server.files = {n: (hf / n).read_bytes() for n in names}
    monkeypatch.setattr(base_model, "PINNED_FILES", tuple(_pin(n, server.files[n]) for n in names))
    real_import = base_model._import
    real_import(hf, tmp_path / "reference")
    _config, ref = read_checkpoint_metadata(tmp_path / "reference")
    monkeypatch.setattr(base_model, "EXPECTED_IMPORT", {
        "weights_sha256": ref.weights_sha256, "model_config_sha256": ref.model_config_sha256,
        "tokenizer_fingerprint": ref.tokenizer_fingerprint})

    def cut_after_writing(downloads: Path, out: Path) -> None:
        real_import(downloads, out)
        raise _PowerCut  # the files are written but the import has not finished
    monkeypatch.setattr(base_model, "_import", cut_after_writing)
    with pytest.raises(_PowerCut):
        fetch_and_import(tmp_path / "dl", tmp_path / "out", approve=True, url_for=server.url, sleep=_no_sleep)
    assert not (tmp_path / "out").exists() and (tmp_path / "out.partial").is_dir()

    monkeypatch.setattr(base_model, "_import", real_import)
    requests_before = len(server.log)
    (tmp_path / "out").mkdir()  # an empty output directory is accepted too
    report = fetch_and_import(tmp_path / "dl", tmp_path / "out", approve=True, url_for=server.url, sleep=_no_sleep)
    assert report["verified"] is True
    assert len(server.log) == requests_before  # the verified downloads were kept and reused
    assert not (tmp_path / "out.partial").exists()
    assert base_model.verify_base_model(tmp_path / "out") == []
