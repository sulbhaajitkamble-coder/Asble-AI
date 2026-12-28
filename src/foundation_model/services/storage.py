"""Storage: what is kept under ASBLE_HOME, the storage manifest, verification, backups and restore.

Models are the big part and are never moved, renamed or deleted here; only what an interrupted
``asble pull`` left (:func:`unfinished_files`, removed by :func:`clean_unfinished` after a yes) is.
The storage manifest lists
every installed model with its source, revision, files, sizes and SHA-256 (from the model's own
records, written when it was verified at download).  ``verify`` re-hashes the weights.

A backup holds the server's *state*: settings, profiles, router policy, provider settings, API key
hashes, usage, audit log, favorites, memory and saved conversations, plus the storage manifest.
Model weights are not copied (they are large, and ``asble pull`` fetches the same verified files
again); credentials (provider tokens, remote keys) are left out unless asked for.  Restore puts
the files back and first moves whatever it replaces aside, so it can be undone.

A backup made with a passphrase is the same archive encrypted by gpg (``encryption.py``):
``asble-state-TIME.tar.gz.gpg``.  Its plain archive is written, and read back, only in a private
folder inside ASBLE_HOME, where the state it holds already lives, never in the backup folder,
which may be a disk that leaves the machine.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

from foundation_model.app.store import Store
from foundation_model.services.encryption import (
    ENCRYPTED_SUFFIX,
    decrypt_file,
    encrypt_file,
    gpg_command,
    looks_encrypted,
)
from foundation_model.services.paths import Home, PlatformError, private_dir, write_json
from foundation_model.services.registry import model_records, verify_weights

__all__ = [
    "BACKUP_FORMAT",
    "backup_create",
    "backup_list",
    "backup_prune",
    "backup_restore",
    "backup_restore_preview",
    "backup_verify",
    "clean_unfinished",
    "file_sha256",
    "is_encrypted_backup",
    "storage_manifest",
    "unfinished_files",
    "verify_models",
]

BACKUP_FORMAT = 1
BUSY_SECONDS = 15 * 60  # an unfinished file changed this recently may still be written by a pull: it is left alone
STATE_FILES = ("profiles.json", "router.json", "router.disabled", "providers.json", "remotes.json", "settings.json",
               "storage.json", "history")
# server/ holds keys, usage and the audit log; plugin-data/ each plugin's own data, without its tmp/
STATE_DIRS = ("server", "hub", "memory", "sessions", "plugins", "plugin-data")
SKIP_DIRS = {"models", "model", "adapter", "adapters", "downloads", "venv", "cache", "backups", "credentials"}


def storage_manifest(home: Home, *, write: bool = False) -> dict[str, Any]:
    store: Store = home.store
    records = model_records(store)
    manifest = {"format": 1, "home": str(home.root), "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "models": [{"name": r.name, "repo": r.repo, "revision": r.revision, "publisher": r.publisher,
                            "license": r.license, "precision": r.precision, "weights_bytes": r.weights_bytes,
                            "weights_sha256": r.weights_sha256, "source_files": r.source_files,
                            "installed_at": r.installed_at, "path": r.path, "adapter": r.adapter}
                           for r in records]}
    if write:
        write_json(home.storage_manifest_path, manifest)
    return manifest


def verify_models(home: Home, name: str | None = None) -> list[dict[str, Any]]:
    records = [r for r in model_records(home.store) if name is None or r.name == name]
    if name is not None and not records:
        raise PlatformError(f"{name} is not installed")
    results = []
    for record in records:
        try:
            results.append({"name": record.name, **verify_weights(record)})
        except OSError as exc:
            results.append({"name": record.name, "ok": False, "error": f"cannot read the weights: {exc}"})
    return results



def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return _stream_sha256(handle)


def _stream_sha256(handle: IO[bytes]) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def _state_paths(home: Home, include_credentials: bool) -> list[Path]:
    root = home.root
    paths = [root / name for name in STATE_FILES if (root / name).is_file()]
    for directory in STATE_DIRS + (("credentials",) if include_credentials else ()):
        base = root / directory
        if base.is_dir():
            paths += sorted(p for p in base.rglob("*") if p.is_file() and not p.is_symlink()
                            and not (directory == "plugin-data" and p.relative_to(base).parts[1:2] == ("tmp",)))
    return paths


def is_encrypted_backup(path: Path) -> bool:
    """True for a backup encrypted with a passphrase: named ``.gpg``, or starting as OpenPGP data."""
    return looks_encrypted(path)


def _write_archive(raw: IO[bytes], home: Home, files: list[Path], info: dict[str, Any]) -> None:
    with tarfile.open(fileobj=raw, mode="w:gz") as archive:
        payload = json.dumps(info, indent=2).encode()
        entry = tarfile.TarInfo("asble-backup.json")
        entry.size, entry.mtime, entry.mode = len(payload), int(time.time()), 0o600
        archive.addfile(entry, io.BytesIO(payload))
        for path in files:
            archive.add(path, arcname=str(path.relative_to(home.root)), recursive=False)


def _new_private_file(path: Path) -> IO[bytes]:
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def backup_create(home: Home, *, include_credentials: bool = False, destination: Path | None = None,
                  passphrase: bytes | None = None) -> dict[str, Any]:
    """Write a state backup.  With ``passphrase`` it is encrypted (``.tar.gz.gpg``), and the plain
    archive exists only for a moment in a private folder inside ASBLE_HOME."""
    if passphrase is not None:
        gpg_command()  # without gpg, stop before anything is written
    storage_manifest(home, write=True)
    out_dir = private_dir(destination or home.backups_dir)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    name = f"asble-state-{stamp}.tar.gz"
    encrypted = passphrase is not None
    target = out_dir / (name + ENCRYPTED_SUFFIX if encrypted else name)
    files = _state_paths(home, include_credentials)
    info = {"format": BACKUP_FORMAT, "created_at": stamp, "home": str(home.root), "files": len(files),
            "credentials_included": include_credentials, "encrypted": encrypted,
            "not_included": "model weights (reinstall with asble pull; the storage manifest lists them)"
                            + ("" if include_credentials else "; credentials (provider tokens, remote keys)")}
    if passphrase is None:
        with _new_private_file(target) as raw:
            _write_archive(raw, home, files, info)
    else:
        if target.exists():
            raise PlatformError(f"{target} exists; nothing was written")
        work = Path(tempfile.mkdtemp(prefix=".backup-", dir=home.root))
        try:
            plain = work / name
            with _new_private_file(plain) as raw:
                _write_archive(raw, home, files, info)
            encrypt_file(plain, target, passphrase, work_dir=work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    digest = file_sha256(target)
    (target.parent / (target.name + ".sha256")).write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    return {"path": str(target), "sha256": digest, "bytes": target.stat().st_size, **info}


def _safe_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = []
    for member in archive.getmembers():
        name = member.name
        parts = Path(name).parts
        if name.startswith(("/", "\\")) or ".." in parts or not (member.isfile() or member.isdir()):
            raise PlatformError(f"the backup holds an unsafe entry ({name!r}); it was not made by Asble")
        if parts and parts[0] in SKIP_DIRS - {"credentials"}:
            raise PlatformError(f"the backup holds {name!r}, which a state backup never contains")
        members.append(member)
    return members


def _check_sha256(path: Path) -> tuple[str, str | None]:
    """The file's SHA-256 and the one recorded next to it (None without a ``.sha256`` file); a mismatch
    is refused before the file is opened at all."""
    if not path.is_file():
        raise PlatformError(f"{path} does not exist")
    sidecar = path.parent / (path.name + ".sha256")
    digest = file_sha256(path)
    expected = (sidecar.read_text(encoding="utf-8").split() or [""])[0] if sidecar.exists() else None
    if expected is not None and expected != digest:
        raise PlatformError(f"the SHA-256 of {path.name} does not match {sidecar.name}: the backup may be damaged, "
                            "so it was not opened")
    return digest, expected


@contextlib.contextmanager
def _plain_archive(path: Path, passphrase: bytes | None, work_dir: Path | None) -> Iterator[Path]:
    """The backup's tar.gz: the file itself, or for an encrypted backup a decrypted copy in a private
    folder inside ``work_dir``, removed afterwards."""
    if not is_encrypted_backup(path):
        yield path
        return
    if passphrase is None:
        raise PlatformError(f"{path.name} is encrypted; its passphrase is needed to open it")
    work = Path(tempfile.mkdtemp(prefix=".backup-", dir=work_dir))
    try:
        plain = work / "backup.tar.gz"
        decrypt_file(path, plain, passphrase, work_dir=work)
        yield plain
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _archive_info(archive_path: Path, shown: Path) -> tuple[dict[str, Any], int]:
    """The backup's own record and its number of state files; refuses a foreign or unsafe archive."""
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            members = _safe_members(archive)
            names = archive.getnames()
            info_member = archive.extractfile("asble-backup.json") if "asble-backup.json" in names else None
            info = json.loads(info_member.read()) if info_member else None
    except (tarfile.TarError, OSError, EOFError, ValueError) as exc:
        raise PlatformError(f"{shown} cannot be read as a backup ({exc})") from exc
    if not isinstance(info, dict) or info.get("format") != BACKUP_FORMAT:
        raise PlatformError(f"{shown} is not an Asble state backup")
    return info, len(members) - 1


def backup_verify(path: Path, *, passphrase: bytes | None = None, work_dir: Path | None = None) -> dict[str, Any]:
    """Check a backup's SHA-256, then its contents.  The contents of an encrypted backup are checked
    only with its passphrase (decrypted inside ``work_dir``); without it ``contents_checked`` is False."""
    digest, expected = _check_sha256(path)
    encrypted = is_encrypted_backup(path)
    result: dict[str, Any] = {"path": str(path), "sha256": digest, "encrypted": encrypted,
                              "sha256_matches": None if expected is None else expected == digest}
    if encrypted and passphrase is None:
        return {**result, "contents_checked": False, "files": None, "info": None}
    with _plain_archive(path, passphrase, work_dir) as plain:
        info, count = _archive_info(plain, path)
    return {**result, "contents_checked": True, "files": count, "info": info}


def backup_restore(home: Home, path: Path, *, passphrase: bytes | None = None) -> dict[str, Any]:
    _check_sha256(path)
    root = home.root
    if not root.is_dir():
        private_dir(root)  # a new home; an existing one keeps its permissions
    aside = root / f".restore-previous-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    restored = []
    with _plain_archive(path, passphrase, root) as plain:
        info, _ = _archive_info(plain, path)  # refuses a foreign or unsafe archive before anything is moved
        with tarfile.open(plain, "r:gz") as archive:
            for member in _safe_members(archive):
                if member.name == "asble-backup.json" or member.isdir():
                    continue
                target = root / member.name
                if target.exists():
                    keep = aside / member.name
                    keep.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(target), str(keep))
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    continue
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "wb") as handle:
                    shutil.copyfileobj(source, handle)
                restored.append(member.name)
    return {"restored": len(restored), "previous_files_moved_to": str(aside) if aside.exists() else None,
            "backup": info}


def backup_restore_preview(home: Home, path: Path, *, passphrase: bytes | None = None,
                           work_dir: Path | None = None) -> dict[str, Any]:
    """What :func:`backup_restore` would do, changing nothing in the home.

    Each file the backup holds is marked ``new`` (the home has no such file), ``replace`` (the home has
    it with other contents, or something that is not a plain file: the restore moves it aside first) or
    ``same`` (identical contents).  Files of the home that the backup does not hold are left alone by a
    restore and are not listed.  An encrypted backup is decrypted into a private temporary folder in
    ``work_dir``, removed afterwards."""
    _check_sha256(path)
    root = home.root
    files: list[dict[str, Any]] = []
    with _plain_archive(path, passphrase, work_dir) as plain:
        info, _ = _archive_info(plain, path)  # the same checks as a restore, before anything is compared
        with tarfile.open(plain, "r:gz") as archive:
            for member in _safe_members(archive):
                if member.name == "asble-backup.json" or member.isdir():
                    continue
                source = archive.extractfile(member)
                if source is None:
                    continue
                target = root / member.name
                if target.is_symlink() or (target.exists() and not target.is_file()):
                    change = "replace"
                elif not target.exists():
                    change = "new"
                else:
                    change = "same" if file_sha256(target) == _stream_sha256(source) else "replace"
                files.append({"path": member.name, "change": change, "bytes": member.size})
    counts = {kind: sum(1 for f in files if f["change"] == kind) for kind in ("new", "replace", "same")}
    return {"home": str(root), "files": files, **counts, "backup": info}


_BACKUP_NAME = re.compile(r"asble-state-\d{8}-\d{6}\.tar\.gz(?:\.gpg)?")


def backup_prune(directory: Path, keep: int) -> list[str]:
    """Remove all but the newest ``keep`` backups in ``directory``, each with its ``.sha256`` file.

    Only files named exactly as ``backup_create`` names them are considered, so nothing else in the
    folder is ever touched.  Returns the removed paths."""
    if keep < 1:
        raise PlatformError("--keep must be at least 1")
    backups = sorted((p for p in directory.iterdir() if _BACKUP_NAME.fullmatch(p.name) and p.is_file()
                      and not p.is_symlink()), key=lambda p: p.name, reverse=True) if directory.is_dir() else []
    removed = []
    for path in backups[keep:]:
        for victim in (path, path.parent / (path.name + ".sha256")):
            if victim.is_file() and not victim.is_symlink():
                victim.unlink()
                removed.append(str(victim))
    return removed


def backup_list(home: Home) -> list[dict[str, Any]]:
    directory = home.backups_dir
    if not directory.is_dir():
        return []
    backups = (p for p in directory.glob("asble-state-*") if p.name.endswith((".tar.gz", ".tar.gz" + ENCRYPTED_SUFFIX))
               and p.is_file())
    return [{"path": str(p), "bytes": p.stat().st_size, "has_sha256": (p.parent / (p.name + ".sha256")).exists(),
             "encrypted": is_encrypted_backup(p)} for p in sorted(backups, key=lambda p: p.name, reverse=True)]


# ---------------------------------------------------------------------------------- unfinished pulls
def _tree(path: Path) -> tuple[int, float]:
    """Bytes of the regular files under ``path`` and the newest change in it (symbolic links are not
    followed)."""
    total, newest = 0, path.lstat().st_mtime
    for root, dirs, files in os.walk(path, followlinks=False):
        for name in dirs + files:
            with contextlib.suppress(OSError):
                info = os.lstat(os.path.join(root, name))
                newest = max(newest, info.st_mtime)
                if name in files and not os.path.islink(os.path.join(root, name)):
                    total += info.st_size
    return total, newest


def unfinished_files(home: Home, *, now: float | None = None) -> dict[str, Any]:
    """What interrupted pulls left: ``.part`` files under ``downloads/`` (a download's bytes so far,
    which the next ``asble pull`` resumes) and ``.partial`` folders under ``models/`` (a conversion,
    which the next pull starts again).  Each has its size, when it last changed, and ``busy`` when that
    was less than 15 minutes ago (a pull may still be writing it).  Finished downloads are listed
    apart, by model folder: they are never removed here (``asble pull`` converts them without fetching
    them again).  Symbolic links are skipped."""
    current = time.time() if now is None else now
    store = home.store
    found: list[dict[str, Any]] = []
    finished: dict[str, int] = {}
    downloads = store.downloads_dir
    if downloads.is_dir() and not downloads.is_symlink():
        for root, _dirs, files in os.walk(downloads, followlinks=False):
            for name in sorted(files):
                path = Path(root) / name
                try:
                    info = path.lstat()
                except OSError:
                    continue
                if path.is_symlink() or not path.is_file():
                    continue
                if name.endswith(".part"):
                    found.append({"kind": "download", "path": str(path), "bytes": info.st_size,
                                  "changed": info.st_mtime})
                else:
                    folder = str(path.parent.relative_to(downloads))
                    finished[folder] = finished.get(folder, 0) + info.st_size
    models = store.models_dir
    if models.is_dir() and not models.is_symlink():
        for child in sorted(models.iterdir()):
            if child.name.endswith(".partial") and child.is_dir() and not child.is_symlink():
                try:
                    size, newest = _tree(child)
                except OSError:
                    continue
                found.append({"kind": "conversion", "path": str(child), "bytes": size, "changed": newest})
    for item in found:
        item["busy"] = current - item["changed"] < BUSY_SECONDS
        item["changed"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(item["changed"]))
    return {"home": str(home.root), "unfinished": found,
            "removable_bytes": sum(item["bytes"] for item in found if not item["busy"]),
            "finished_downloads": [{"folder": str(downloads / folder), "bytes": size}
                                   for folder, size in sorted(finished.items())]}


def clean_unfinished(home: Home, *, now: float | None = None) -> dict[str, Any]:
    """Remove what :func:`unfinished_files` lists, except what is busy; installed models, finished
    downloads and anything else are never touched."""
    report = unfinished_files(home, now=now)
    roots = {"download": home.store.downloads_dir.resolve(), "conversion": home.store.models_dir.resolve()}
    removed: list[dict[str, Any]] = []
    for item in report["unfinished"]:
        path = Path(item["path"])
        if item["busy"] or path.is_symlink() or not path.resolve().is_relative_to(roots[item["kind"]]):
            continue
        if item["kind"] == "download":
            if not path.name.endswith(".part") or not path.is_file():
                continue
            path.unlink(missing_ok=True)
        else:
            if not path.name.endswith(".partial") or not path.is_dir():
                continue
            shutil.rmtree(path)
        removed.append(item)
    report["removed"] = removed
    report["freed_bytes"] = sum(item["bytes"] for item in removed)
    return report
