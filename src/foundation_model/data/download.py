"""Explicitly authorized dataset download (LOCKED by default).

Nothing in this project downloads data on its own.  :func:`download_dataset_file` refuses
unless **all** of the following hold:

1. ``DATASET_DOWNLOAD_ENABLED=true`` in the process environment;
2. not running under the test harness;
3. the caller passes ``license_acknowledged=True`` (the owner confirms they have checked
   the license allows their intended use) and the expected SHA-256 of the file;
4. the URL is HTTPS and its host is on the caller-supplied allowlist;
5. the file is within ``max_bytes``.

Downloaded data is *not* automatically considered usable for training: the manifest's
``license.reviewed`` / ``authorized_for_training`` fields still gate that.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from foundation_model.core.errors import UnsafeOperationError
from foundation_model.core.flags import DATASET_DOWNLOAD_ENABLED, SafetyFlags
from foundation_model.training.approval import running_under_test_harness

DOWNLOAD_LOCKED_MESSAGE = (
    "DATASET DOWNLOAD LOCKED: set DATASET_DOWNLOAD_ENABLED=true, acknowledge the license and give the expected "
    "sha256 and an allowed host. No data has been downloaded."
)


def download_dataset_file(
    url: str,
    destination: str | Path,
    *,
    expected_sha256: str,
    allowed_hosts: frozenset[str] | set[str],
    license_acknowledged: bool,
    max_bytes: int = 10 * 1024**3,
    timeout_seconds: float = 60.0,
) -> Path:
    problems = []
    if not SafetyFlags.from_env().is_enabled(DATASET_DOWNLOAD_ENABLED):
        problems.append("DATASET_DOWNLOAD_ENABLED is not true")
    if running_under_test_harness():
        problems.append("downloads are always locked under the test harness")
    if not license_acknowledged:
        problems.append("license_acknowledged must be True")
    if len(expected_sha256 or "") != 64:
        problems.append("expected_sha256 must be a 64-character hex digest")
    parsed = urlparse(url)
    if parsed.scheme != "https":
        problems.append("only https:// URLs are allowed")
    if parsed.hostname not in allowed_hosts:
        problems.append(f"host {parsed.hostname!r} is not in allowed_hosts")
    if problems:
        raise UnsafeOperationError(DOWNLOAD_LOCKED_MESSAGE + " Problems: " + "; ".join(problems))

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    received = 0
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        try:
            with urllib.request.urlopen(url, timeout=timeout_seconds) as response:
                while chunk := response.read(1 << 20):
                    received += len(chunk)
                    if received > max_bytes:
                        raise UnsafeOperationError(f"download exceeds max_bytes={max_bytes}")
                    digest.update(chunk)
                    tmp.write(chunk)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
    if digest.hexdigest() != expected_sha256.lower():
        Path(tmp.name).unlink(missing_ok=True)
        raise UnsafeOperationError("downloaded file does not match expected_sha256; it was discarded")
    shutil.move(tmp.name, destination)
    return destination
