"""The locked dataset downloader (backlog: locked downloader): it downloads a file only when every
lock holds, and each lock that does not is named in the refusal.  The network is a fake here: no
request leaves the machine.  The test-harness lock is lifted for these tests only, by replacing the
check itself; under the test harness the downloader always refuses (tests/data/test_data_pipeline.py)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import pytest

from foundation_model.core.errors import UnsafeOperationError
from foundation_model.data import download

BODY = b'{"text": "a fictional record"}\n' * 100
SHA = hashlib.sha256(BODY).hexdigest()
URL = "https://data.example.org/files/records.jsonl"


class _FakeNetwork:
    """Stands in for urllib.request.urlopen and remembers every URL it was asked for."""

    def __init__(self, body: bytes = BODY) -> None:
        self.body = body
        self.opened: list[str] = []

    def __call__(self, url: str, timeout: float | None = None) -> Any:
        self.opened.append(url)
        return io.BytesIO(self.body)


@pytest.fixture()
def unlocked(monkeypatch: pytest.MonkeyPatch) -> _FakeNetwork:
    """Every lock but the call's own arguments lifted: the flag set, the harness check off, a fake network."""
    network = _FakeNetwork()
    monkeypatch.setenv("DATASET_DOWNLOAD_ENABLED", "true")
    monkeypatch.setattr(download, "running_under_test_harness", lambda: False)
    monkeypatch.setattr(download.urllib.request, "urlopen", network)
    return network


def _get(tmp_path: Path, *, url: str = URL, **changes: Any) -> Path:
    """The download with every lock of the call's own arguments satisfied, but for ``changes``."""
    options: dict[str, Any] = {"expected_sha256": SHA, "allowed_hosts": {"data.example.org"},
                               "license_acknowledged": True, **changes}
    return download.download_dataset_file(url, tmp_path / "out" / "records.jsonl", **options)


def test_with_every_lock_satisfied_the_file_is_downloaded_and_checked(tmp_path: Path, unlocked: _FakeNetwork) -> None:
    path = _get(tmp_path)
    assert path.read_bytes() == BODY and unlocked.opened == [URL]
    assert sorted(p.name for p in path.parent.iterdir()) == ["records.jsonl"]  # no temporary file left behind


@pytest.mark.parametrize(("changes", "problem"), [
    ({"license_acknowledged": False}, "license_acknowledged must be True"),
    ({"expected_sha256": ""}, "expected_sha256 must be a 64-character hex digest"),
    ({"url": "http://data.example.org/files/records.jsonl"}, "only https:// URLs are allowed"),
    ({"allowed_hosts": {"elsewhere.example.org"}}, "host 'data.example.org' is not in allowed_hosts"),
])
def test_each_missing_lock_is_named_and_nothing_is_fetched(tmp_path: Path, unlocked: _FakeNetwork,
                                                         changes: dict[str, Any], problem: str) -> None:
    with pytest.raises(UnsafeOperationError) as info:
        _get(tmp_path, **changes)
    assert str(info.value).startswith(download.DOWNLOAD_LOCKED_MESSAGE) and problem in str(info.value)
    assert unlocked.opened == [] and not (tmp_path / "out").exists()


def test_the_flag_and_the_harness_are_locks_too(tmp_path: Path, unlocked: _FakeNetwork,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    for value in ("", "false", "0", "yes please"):
        monkeypatch.setenv("DATASET_DOWNLOAD_ENABLED", value)
        with pytest.raises(UnsafeOperationError, match="DATASET_DOWNLOAD_ENABLED is not true"):
            _get(tmp_path)
    monkeypatch.setenv("DATASET_DOWNLOAD_ENABLED", "true")
    monkeypatch.setattr(download, "running_under_test_harness", lambda: True)
    with pytest.raises(UnsafeOperationError, match="always locked under the test harness"):
        _get(tmp_path)
    assert unlocked.opened == []


def test_a_wrong_hash_or_a_file_too_large_leaves_nothing(tmp_path: Path, unlocked: _FakeNetwork) -> None:
    with pytest.raises(UnsafeOperationError, match="does not match expected_sha256; it was discarded"):
        _get(tmp_path, expected_sha256="0" * 64)
    assert list((tmp_path / "out").iterdir()) == []  # neither the file nor its temporary copy
    with pytest.raises(UnsafeOperationError, match="exceeds max_bytes"):
        _get(tmp_path, max_bytes=len(BODY) - 1)
    assert list((tmp_path / "out").iterdir()) == []
    assert unlocked.opened == [URL, URL]
