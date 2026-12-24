"""Named API keys for the server, stored only as SHA-256 hashes.

A key is ``asb_`` followed by 32 random bytes (256 bits), base64url-encoded.  The server shows it
once, when it is created, and stores only its SHA-256 and a short hint (its first characters) to
recognise it in lists.  With 256 random bits a fast hash is enough: there is nothing to guess, so
a slow password hash would add nothing.  Checking compares the hash with every active key in
constant time.

Scopes: ``chat`` (generation, model lists, own usage) and ``admin`` (server status details,
loading models, switching profiles, everyone's usage).  ``admin`` includes ``chat``.

``keys.json`` is 0600, written atomically, and re-read when it changes, so ``asble server keys
create`` on the server takes effect without a restart.  Given an ``audit`` callback (the server's
:class:`~foundation_model.services.audit.AuditLog` ``event``), creating and revoking a key are
recorded as ``key_created`` and ``key_revoked``, with the key's name, id and scopes, never the key.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.services.paths import PlatformError, read_json, write_json

__all__ = ["KEY_PREFIX", "SCOPES", "KeyRecord", "KeyStore", "hash_key", "looks_like_key"]

KEY_PREFIX = "asb_"
SCOPES = ("chat", "admin")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")
_KEY = re.compile(r"^asb_[A-Za-z0-9_-]{43}$")


def hash_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def looks_like_key(token: str) -> bool:
    return bool(_KEY.match(token))


@dataclass
class KeyRecord:
    id: str
    name: str
    scopes: list[str]
    sha256: str
    hint: str  # the first characters of the key, e.g. "asb_Xy3k", to recognise it
    created_at: str
    revoked_at: str | None = None
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.revoked_at is None

    def allows(self, scope: str) -> bool:
        return self.active and (scope in self.scopes or "admin" in self.scopes)

    def public(self) -> dict[str, Any]:
        """What may be shown or returned by the API: never the hash."""
        return {"id": self.id, "name": self.name, "scopes": list(self.scopes), "hint": self.hint + "…",
                "created_at": self.created_at, "revoked_at": self.revoked_at, "active": self.active,
                "note": self.note}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Serialise read-modify-write of ``keys.json`` between processes (POSIX; elsewhere the
    in-process lock alone applies)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # Windows: the server runs on Linux; key management there is local only
        yield
        return
    with open(path.with_suffix(".lock"), "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class KeyStore:
    def __init__(self, path: Path, *, audit: Callable[..., None] | None = None) -> None:
        self.path = path
        self.audit = audit
        self._lock = threading.Lock()
        self._cache: list[KeyRecord] | None = None
        self._signature: tuple[int, int, int] | None = None

    # ------------------------------------------------------------------ reading
    def _read(self) -> list[KeyRecord]:
        data = read_json(self.path, {"keys": []})
        if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
            raise PlatformError(f"{self.path} is not a key file")
        records = []
        for item in data["keys"]:
            if not isinstance(item, dict):
                continue
            known = {k: item[k] for k in KeyRecord.__dataclass_fields__ if k in item}
            records.append(KeyRecord(**known))
        return records

    def records(self) -> list[KeyRecord]:
        """All keys, re-read whenever the file changed."""
        with self._lock:
            try:
                info = self.path.stat()
                signature: tuple[int, int, int] | None = (info.st_mtime_ns, info.st_size, info.st_ino)
            except FileNotFoundError:
                signature = None
            if self._cache is None or signature != self._signature:
                self._cache = self._read() if signature is not None else []
                self._signature = signature
            return list(self._cache)

    def active(self) -> list[KeyRecord]:
        return [r for r in self.records() if r.active]

    def find(self, name_or_id: str) -> KeyRecord | None:
        for record in self.records():
            if name_or_id in (record.name, record.id) and record.active:
                return record
        for record in self.records():
            if name_or_id in (record.name, record.id):
                return record
        return None

    def verify(self, token: str) -> KeyRecord | None:
        """The active key ``token`` belongs to, or None.  Compares against every active hash."""
        if not token or len(token) > 200:
            return None
        digest = hash_key(token).encode()
        found = None
        for record in self.active():
            if hmac.compare_digest(digest, record.sha256.encode()):
                found = record
        return found

    # ------------------------------------------------------------------ changing
    def _write(self, records: list[KeyRecord]) -> None:
        write_json(self.path, {"format": 1, "keys": [asdict(r) for r in records]}, private=True)
        with self._lock:
            self._cache = None

    def create(self, name: str, scopes: list[str] | tuple[str, ...] = ("chat",), *, note: str = "") -> tuple[KeyRecord, str]:
        """Create a key; returns ``(record, the key itself)``.  The key is not stored anywhere."""
        if not _NAME.match(name):
            raise PlatformError("a key name is 1-40 letters, digits, '.', '_' or '-', starting with a letter or digit")
        wanted = sorted(set(scopes))
        bad = [s for s in wanted if s not in SCOPES]
        if bad or not wanted:
            raise PlatformError(f"scopes must be among {', '.join(SCOPES)}")
        with _file_lock(self.path):
            records = self._read() if self.path.exists() else []
            if any(r.name == name and r.active for r in records):
                raise PlatformError(f"an active key named {name!r} exists; revoke it first or pick another name")
            token = KEY_PREFIX + secrets.token_urlsafe(32)
            ids = {r.id for r in records}
            key_id = secrets.token_hex(4)
            while key_id in ids:
                key_id = secrets.token_hex(4)
            record = KeyRecord(id=key_id, name=name, scopes=wanted, sha256=hash_key(token), hint=token[:8],
                               created_at=_now(), note=note[:200])
            self._write([*records, record])
        if self.audit is not None:
            self.audit("key_created", key_name=record.name, key_id=record.id, scopes=list(record.scopes))
        return record, token

    def revoke(self, name_or_id: str) -> KeyRecord:
        with _file_lock(self.path):
            records = self._read()
            for record in records:
                if name_or_id in (record.name, record.id) and record.active:
                    record.revoked_at = _now()
                    self._write(records)
                    break
            else:
                raise PlatformError(f"no active key named {name_or_id!r}")
        if self.audit is not None:
            self.audit("key_revoked", key_name=record.name, key_id=record.id)
        return record
