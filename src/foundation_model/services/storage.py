"""Storage: what is kept under ASBLE_HOME, the storage manifest, verification, backups and restore.

Models are the big part and are never moved, renamed or deleted here.  The storage manifest lists
every installed model with its source, revision, files, sizes and SHA-256 (from the model's own
records, written when it was verified at download).  ``verify`` re-hashes the weights.

A backup holds the server's *state*: settings, profiles, router policy, provider settings, API key
hashes, usage, audit log, favorites, memory and saved conversations, plus the storage manifest.
Model weights are not copied (they are large, and ``asble pull`` fetches the same verified files
again); credentials (provider tokens, remote keys) are left out unless asked for.  Restore puts
the files back and first moves whatever it replaces aside, so it can be undone.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any

from foundation_model.app.store import Store
from foundation_model.services.paths import Home, PlatformError, private_dir, write_json
from foundation_model.services.registry import model_records, verify_weights

__all__ = [
    "BACKUP_FORMAT",
    "backup_create",
    "backup_list",
    "backup_prune",
    "backup_restore",
    "backup_verify",
    "file_sha256",
    "storage_manifest",
    "verify_models",
]

BACKUP_FORMAT = 1
STATE_FILES = ("profiles.json", "router.json", "router.disabled", "providers.json", "remotes.json", "settings.json",
               "storage.json", "history")
STATE_DIRS = ("server", "hub", "memory", "sessions", "plugins")  # server/ holds keys, usage and the audit log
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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_paths(home: Home, include_credentials: bool) -> list[Path]:
    root = home.root
    paths = [root / name for name in STATE_FILES if (root / name).is_file()]
    for directory in STATE_DIRS + (("credentials",) if include_credentials else ()):
        base = root / directory
        if base.is_dir():
            paths += sorted(p for p in base.rglob("*") if p.is_file() and not p.is_symlink())
    return paths


def backup_create(home: Home, *, include_credentials: bool = False, destination: Path | None = None) -> dict[str, Any]:
    storage_manifest(home, write=True)
    out_dir = private_dir(destination or home.backups_dir)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    target = out_dir / f"asble-state-{stamp}.tar.gz"
    files = _state_paths(home, include_credentials)
    info = {"format": BACKUP_FORMAT, "created_at": stamp, "home": str(home.root), "files": len(files),
            "credentials_included": include_credentials,
            "not_included": "model weights (reinstall with asble pull; the storage manifest lists them)"
                            + ("" if include_credentials else "; credentials (provider tokens, remote keys)")}
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as raw, tarfile.open(fileobj=raw, mode="w:gz") as archive:
        payload = json.dumps(info, indent=2).encode()
        entry = tarfile.TarInfo("asble-backup.json")
        entry.size, entry.mtime, entry.mode = len(payload), int(time.time()), 0o600
        archive.addfile(entry, io.BytesIO(payload))
        for path in files:
            archive.add(path, arcname=str(path.relative_to(home.root)), recursive=False)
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


def backup_verify(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PlatformError(f"{path} does not exist")
    sidecar = path.parent / (path.name + ".sha256")
    digest = file_sha256(path)
    expected = (sidecar.read_text(encoding="utf-8").split() or [""])[0] if sidecar.exists() else None
    if expected is not None and expected != digest:  # checked before the archive is opened at all
        raise PlatformError(f"the SHA-256 of {path.name} does not match {sidecar.name}: the backup may be damaged, "
                            "so it was not opened")
    try:
        with tarfile.open(path, "r:gz") as archive:
            members = _safe_members(archive)
            names = archive.getnames()
            info_member = archive.extractfile("asble-backup.json") if "asble-backup.json" in names else None
            info = json.loads(info_member.read()) if info_member else None
    except (tarfile.TarError, OSError, EOFError, ValueError) as exc:
        raise PlatformError(f"{path} cannot be read as a backup ({exc})") from exc
    if not isinstance(info, dict) or info.get("format") != BACKUP_FORMAT:
        raise PlatformError(f"{path} is not an Asble state backup")
    return {"path": str(path), "sha256": digest, "sha256_matches": None if expected is None else expected == digest,
            "files": len(members) - 1, "info": info}


def backup_restore(home: Home, path: Path) -> dict[str, Any]:
    check = backup_verify(path)  # refuses a damaged, foreign or unsafe archive
    root = home.root
    aside = root / f".restore-previous-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    restored = []
    with tarfile.open(path, "r:gz") as archive:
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
            "backup": check["info"]}


_BACKUP_NAME = re.compile(r"asble-state-\d{8}-\d{6}\.tar\.gz")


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
    return [{"path": str(p), "bytes": p.stat().st_size, "has_sha256": (p.parent / (p.name + ".sha256")).exists()}
            for p in sorted(directory.glob("asble-state-*.tar.gz"), reverse=True)]
