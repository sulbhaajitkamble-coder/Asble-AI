"""Download and import the base model Asble runs on, pinned to one reviewed revision.

The ``asble`` chat runs on Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0 licence, trained by the Qwen
team at Alibaba Cloud), imported once into this engine's checkpoint format.  This module repeats
that set-up on another machine, such as the owner's server, so it runs the very same model:

* nothing is downloaded unless the caller passes ``approve=True`` (``--i-approve-download`` on
  the command line, ``fm model fetch-base``);
* only the four files the importer reads are fetched, from one pinned revision, and each must
  match the size and SHA-256 pinned here.  The pins come from this project's first import
  (which recorded the weights file's SHA-256 and kept verbatim copies of ``tokenizer.json`` and
  ``LICENSE``) and from the publisher's file list for that revision;
* the imported checkpoint must then be byte-identical to that first import: the same weights,
  configuration and tokenizer SHA-256.  ``verify_base_model`` checks an existing directory in
  the same way;
* an interrupted download resumes where it stopped, and nothing is ever overwritten.
"""

from __future__ import annotations

import contextlib
import http.client
import os
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from foundation_model.core.config import sha256_file
from foundation_model.core.errors import CheckpointError

REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODEL_NAME = "qwen2.5-1.5b-instruct"
LICENSE = "Apache-2.0"
TRAINED_BY = "the Qwen team (Alibaba Cloud)"
SOURCE_URL = f"https://huggingface.co/{REPO_ID}"
USER_AGENT = "asble-fetch/1.0"


@dataclass(frozen=True)
class PinnedFile:
    name: str
    size: int
    sha256: str


PINNED_FILES: tuple[PinnedFile, ...] = (
    PinnedFile("config.json", 660, "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670"),
    PinnedFile("tokenizer.json", 7_031_645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
    PinnedFile("LICENSE", 11_343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
    PinnedFile("model.safetensors", 3_087_467_144,
               "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"),
)

# What this project's first import produced (artifacts/models/qwen2.5-1.5b-instruct/metadata.json).
EXPECTED_IMPORT: dict[str, str] = {
    "weights_sha256": "2f632b7c4e04e072ec67c914080bf9dc3232147368465cd3e0406b9f012faa14",
    "model_config_sha256": "bfe220e368315dde4cb1f4573f7b41c043fe4bd28eed9110d70579708223e445",
    "tokenizer_fingerprint": "1556b2128cc178dd163c92475c3d1c64156346a069779daffac77fb66f2e1cf3",
}

_MARGIN_BYTES = 512 * 1024 * 1024  # free space kept in reserve beyond what the files need


class FetchError(CheckpointError):
    """A pinned file could not be fetched, did not match its pin, or would overwrite something."""


def file_url(name: str) -> str:
    """The publisher's download address of one file at the pinned revision."""
    return f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{name}"


def download_plan(download_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """What ``fetch_and_import`` would download and write (no network access)."""
    return {
        "model": f"{REPO_ID} (revision {REVISION})",
        "licence": LICENSE,
        "trained_by": TRAINED_BY,
        "files": [{"name": f.name, "bytes": f.size, "sha256": f.sha256, "url": file_url(f.name)} for f in PINNED_FILES],
        "download_bytes": sum(f.size for f in PINNED_FILES),
        "download_dir": str(download_dir),
        "out": str(out_dir),
        "expected_import": dict(EXPECTED_IMPORT),
    }


def _matches(path: Path, pinned: PinnedFile) -> bool:
    return path.stat().st_size == pinned.size and sha256_file(path) == pinned.sha256


def download_pinned(url: str, dest: str | Path, pinned: PinnedFile, *, attempts: int = 6, timeout: float = 60.0,
                    chunk_size: int = 1 << 20, progress: Callable[[str], None] | None = None,
                    sleep: Callable[[float], None] = time.sleep,
                    on_bytes: Callable[[int, int], None] | None = None) -> Path:
    """Fetch ``url`` into ``dest``, check its size and SHA-256, and resume a partial download.

    Bytes arrive in ``dest.part``, which becomes ``dest`` only once it matches the pin; a part
    that turns out not to match is removed.  An existing ``dest`` that matches is kept as it
    is; one that does not match is an error, because nothing is overwritten.  ``on_bytes``
    receives ``(bytes so far, pinned size)`` as data arrives (for a progress bar).
    """
    target = Path(dest)
    say = progress or (lambda _message: None)
    if target.exists():
        if _matches(target, pinned):
            say(f"{pinned.name}: already present and verified")
            return target
        raise FetchError(f"{target} exists but does not match the pinned {pinned.name}; move it away and run again")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    last_error = "no attempt made"
    for attempt in range(1, attempts + 1):
        offset = part.stat().st_size if part.exists() else 0
        if offset > pinned.size:  # cannot be a prefix of the pinned file
            part.unlink()
            offset = 0
        if offset == pinned.size:
            break
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
                if offset and response.status != 206:  # the server ignored the range: start again
                    offset = 0
                received, reported = offset, offset
                if on_bytes is not None:
                    on_bytes(received, pinned.size)
                with open(part, "ab" if offset else "wb") as handle:
                    while block := response.read(chunk_size):
                        received += len(block)
                        if received > pinned.size:
                            break
                        handle.write(block)
                        if on_bytes is not None:
                            on_bytes(received, pinned.size)
                        if received - reported >= 256 * 1024 * 1024:
                            say(f"{pinned.name}: {received / 1e9:.2f} of {pinned.size / 1e9:.2f} GB")
                            reported = received
            if received > pinned.size:
                part.unlink()
                raise FetchError(f"{url}: the server sent more than the pinned {pinned.size} bytes")
            if received == pinned.size:
                break
            last_error = f"connection closed after {received} of {pinned.size} bytes"
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404, 410):
                raise FetchError(f"{url}: HTTP {exc.code} {exc.reason}") from exc
            last_error = f"HTTP {exc.code} {exc.reason}"
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            wait = min(60.0, 2.0 ** attempt)
            say(f"{pinned.name}: {last_error}; retrying in {wait:.0f} s ({attempt} of {attempts - 1} retries)")
            sleep(wait)
    if not part.exists() or part.stat().st_size != pinned.size:
        raise FetchError(f"{url}: download incomplete after {attempts} attempts ({last_error}); "
                         "run the same command again to resume")
    actual = sha256_file(part)
    if actual != pinned.sha256:
        part.unlink()
        raise FetchError(f"{pinned.name}: SHA-256 {actual} does not match the pinned {pinned.sha256}; "
                         "the downloaded data was removed")
    part.replace(target)
    say(f"{pinned.name}: downloaded and verified ({pinned.size} bytes)")
    return target


def _existing_parent(path: Path) -> Path:
    probe = path.resolve()
    while not probe.exists():
        probe = probe.parent
    return probe


def _require_space(download_dir: Path, out_dir: Path, files: Sequence[PinnedFile]) -> None:
    """Fail early when the files to download plus the imported copy cannot fit."""
    to_download = 0
    for pinned in files:
        done = download_dir / pinned.name
        part = download_dir / (pinned.name + ".part")
        if done.exists():
            continue
        to_download += pinned.size - (part.stat().st_size if part.exists() else 0)
    needs: dict[int, tuple[Path, int]] = {}
    for path, amount in ((download_dir, to_download), (out_dir, sum(f.size for f in files))):
        anchor = _existing_parent(path)
        device = os.stat(anchor).st_dev
        previous = needs.get(device, (anchor, 0))
        needs[device] = (previous[0], previous[1] + amount)
    for anchor, amount in needs.values():
        free = shutil.disk_usage(anchor).free
        if free < amount + _MARGIN_BYTES:
            raise FetchError(f"not enough free disk space under {anchor}: {free / 1e9:.1f} GB free, "
                             f"{(amount + _MARGIN_BYTES) / 1e9:.1f} GB needed")


def _import(download_dir: Path, out_dir: Path) -> Any:
    from foundation_model.interop.qwen2 import ImportSource, import_qwen2

    source = ImportSource(repo_id=REPO_ID, revision=REVISION, license=LICENSE, trained_by=TRAINED_BY,
                          url=SOURCE_URL, expected_sha256={f.name: f.sha256 for f in PINNED_FILES})
    return import_qwen2(download_dir, out_dir, name=MODEL_NAME, source=source)


def verify_base_model(directory: str | Path, *, hash_weights: bool = True) -> list[str]:
    """Problems that keep ``directory`` from being exactly the pinned base model (empty: it is)."""
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    root = Path(directory)
    try:
        _config, meta = read_checkpoint_metadata(root)
    except (CheckpointError, OSError, ValueError, KeyError, TypeError) as exc:
        return [f"{root}: not a readable checkpoint ({exc})"]
    found = {"weights_sha256": meta.weights_sha256, "model_config_sha256": meta.model_config_sha256,
             "tokenizer_fingerprint": meta.tokenizer_fingerprint}
    problems = [f"{key}: {found[key]} is not the expected {expected}"
                for key, expected in EXPECTED_IMPORT.items() if found[key] != expected]
    if hash_weights and not problems:
        weights = root / meta.weights_file
        actual = sha256_file(weights) if weights.is_file() else "(missing)"
        if actual != EXPECTED_IMPORT["weights_sha256"]:
            problems.append(f"{weights}: SHA-256 {actual} on disk is not the expected {EXPECTED_IMPORT['weights_sha256']}")
    return problems


def fetch_and_import(download_dir: str | Path, out_dir: str | Path, *, approve: bool, remove_download: bool = False,
                     progress: Callable[[str], None] | None = None, url_for: Callable[[str], str] = file_url,
                     attempts: int = 6, timeout: float = 60.0,
                     sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Download the pinned files (only when ``approve``), import them into ``out_dir`` and verify.

    ``out_dir`` must not exist yet, or be empty.  Raises ``FetchError`` on any mismatch; the
    downloaded files are then kept (and left untouched) for inspection.  The import is written
    to ``<out_dir>.partial`` and renamed to ``out_dir`` only once it is complete and verified, so
    ``out_dir`` never holds a half-written model; a ``.partial`` directory left by an interrupted
    or failed import is replaced by the next call.
    """
    downloads, out = Path(download_dir), Path(out_dir)
    say = progress or (lambda _message: None)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FetchError(f"{out} already exists and is not empty; nothing is overwritten "
                         f"(check it with `fm model verify-base {out}`)")
    if not approve:
        total = sum(f.size for f in PINNED_FILES) / 1e9
        raise FetchError(f"not downloading without explicit approval: this fetches about {total:.1f} GB from "
                         f"huggingface.co ({REPO_ID}, revision {REVISION[:7]}); pass --i-approve-download")
    if out.resolve().is_relative_to(downloads.resolve()) or downloads.resolve().is_relative_to(out.resolve()):
        raise FetchError("the download directory and the output directory must be separate (neither inside the other)")
    _require_space(downloads, out, PINNED_FILES)
    started = time.monotonic()
    for pinned in PINNED_FILES:
        download_pinned(url_for(pinned.name), downloads / pinned.name, pinned, attempts=attempts, timeout=timeout,
                        progress=say, sleep=sleep)
    say(f"importing into {out} ...")
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)  # left by an interrupted or failed import; this name is reserved for it
    meta = _import(downloads, partial)
    problems = verify_base_model(partial, hash_weights=False)  # weights_sha256 was just computed from the written file
    if problems:
        raise FetchError("the imported model is not identical to the pinned import: " + "; ".join(problems))
    if out.exists():
        out.rmdir()  # empty (checked above); Windows cannot rename onto an existing directory
    partial.rename(out)
    removed = False
    if remove_download:
        for pinned in PINNED_FILES:
            (downloads / pinned.name).unlink(missing_ok=True)
        with contextlib.suppress(OSError):  # other files are in it: keep the directory
            downloads.rmdir()
        removed = True
    return {
        "out": str(out),
        "verified": True,
        "identical_to_pinned_import": dict(EXPECTED_IMPORT),
        "num_parameters": meta.num_parameters,
        "source": f"{REPO_ID}@{REVISION}",
        "download_dir": str(downloads),
        "removed_download": removed,
        "seconds": round(time.monotonic() - started, 1),
    }
