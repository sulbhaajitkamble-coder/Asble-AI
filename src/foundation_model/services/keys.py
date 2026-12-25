"""Named API keys for the server, stored only as SHA-256 hashes.

A key is ``asb_`` followed by 32 random bytes (256 bits), base64url-encoded.  The server shows it
once, when it is created, and stores only its SHA-256 and a short hint (its first characters) to
recognise it in lists.  With 256 random bits a fast hash is enough: there is nothing to guess, so
a slow password hash would add nothing.  Checking compares the hash with every active key in
constant time.

Scopes: ``chat`` (generation, model lists, own usage), ``admin`` (server status details,
loading models, switching profiles, everyone's usage) and ``metrics`` (reading the server's
metrics only, for a monitoring system such as Prometheus: it cannot generate).  ``admin``
includes the others.

``keys.json`` is 0600, written atomically, and re-read when it changes, so ``asble server keys
create`` on the server takes effect without a restart.  Given an ``audit`` callback (the server's
:class:`~foundation_model.services.audit.AuditLog` ``event``), creating and revoking a key are
recorded as ``key_created`` and ``key_revoked``, with the key's name, id and scopes, never the key.

A key may have an end date (``expires_at``, UTC); from then on it is refused like a revoked key.
Rotating a key creates its replacement (same name, scopes, note and end date) and revokes the old
key in one write, so there is no moment with neither or both.
"""

from __future__ import annotations

import calendar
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

__all__ = ["KEY_PREFIX", "SCOPES", "KeyRecord", "KeyStore", "hash_key", "looks_like_key", "parse_expiry",
           "utc_seconds"]

KEY_PREFIX = "asb_"
SCOPES = ("chat", "admin", "metrics")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")
_KEY = re.compile(r"^asb_[A-Za-z0-9_-]{43}$")
_UTC = "%Y-%m-%dT%H:%M:%SZ"
_UTC_TEXT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_DURATION = re.compile(r"(\d{1,5})([hdw])")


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
    expires_at: str | None = None  # UTC; refused from then on

    @property
    def expired(self) -> bool:
        """True from the end date on.  An end date that cannot be read counts as passed."""
        if self.expires_at is None:
            return False
        return not _UTC_TEXT.fullmatch(self.expires_at) or self.expires_at <= _now()

    @property
    def active(self) -> bool:
        return self.revoked_at is None and not self.expired

    @property
    def state(self) -> str:
        return "revoked" if self.revoked_at is not None else "expired" if self.expired else "active"

    def allows(self, scope: str) -> bool:
        return self.active and (scope in self.scopes or "admin" in self.scopes)

    def public(self) -> dict[str, Any]:
        """What may be shown or returned by the API: never the hash."""
        return {"id": self.id, "name": self.name, "scopes": list(self.scopes), "hint": self.hint + "…",
                "created_at": self.created_at, "revoked_at": self.revoked_at, "expires_at": self.expires_at,
                "active": self.active, "state": self.state, "note": self.note}


def _now() -> str:
    return time.strftime(_UTC, time.gmtime())


def utc_seconds(text: str) -> float:
    """Seconds since 1970 for a stored UTC time such as ``2027-01-31T18:00:00Z``."""
    return float(calendar.timegm(time.strptime(text, _UTC)))


def parse_expiry(text: str, *, now: float | None = None) -> str:
    """An end date for a key: ``12h``, ``30d`` or ``2w`` from now, a UTC date (``2027-01-31``: the start
    of that day) or a UTC time (``2027-01-31T18:00:00Z``).  Returns it as stored; a past time is refused."""
    current = time.time() if now is None else now
    value = text.strip()
    duration = _DURATION.fullmatch(value)
    if duration:
        when = current + int(duration.group(1)) * {"h": 3600, "d": 86400, "w": 7 * 86400}[duration.group(2)]
    else:
        for pattern in ("%Y-%m-%d", _UTC):
            try:
                when = float(calendar.timegm(time.strptime(value, pattern)))
                break
            except ValueError:
                continue
        else:
            raise PlatformError(f"end date {text!r}: use 12h, 30d or 2w from now, a UTC date such as 2027-01-31, "
                                "or a UTC time such as 2027-01-31T18:00:00Z")
    if when <= current:
        raise PlatformError(f"end date {text!r} has passed; give a later one")
    return time.strftime(_UTC, time.gmtime(when))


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
        return self._match(token, self.active())

    def identify(self, token: str) -> KeyRecord | None:
        """The key ``token`` belongs to in any state (active, expired or revoked), or None.  For telling a
        stale key from an unknown one after :meth:`verify` refused it; never for letting a request in."""
        return self._match(token, self.records())

    @staticmethod
    def _match(token: str, records: list[KeyRecord]) -> KeyRecord | None:
        if not token or len(token) > 200:
            return None
        digest = hash_key(token).encode()
        found = None
        for record in records:  # every hash is compared, so the time taken says nothing about which matched
            if hmac.compare_digest(digest, record.sha256.encode()):
                found = record
        return found

    # ------------------------------------------------------------------ changing
    def _write(self, records: list[KeyRecord]) -> None:
        write_json(self.path, {"format": 1, "keys": [asdict(r) for r in records]}, private=True)
        with self._lock:
            self._cache = None

    @staticmethod
    def _new_key(records: list[KeyRecord]) -> tuple[str, str]:
        """A new key and an id no record has."""
        ids = {r.id for r in records}
        key_id = secrets.token_hex(4)
        while key_id in ids:
            key_id = secrets.token_hex(4)
        return KEY_PREFIX + secrets.token_urlsafe(32), key_id

    @staticmethod
    def _check_expiry(expires_at: str | None) -> None:
        if expires_at is not None and (not _UTC_TEXT.fullmatch(expires_at) or expires_at <= _now()):
            raise PlatformError(f"end date {expires_at!r} is not a later UTC time (use parse_expiry)")

    def create(self, name: str, scopes: list[str] | tuple[str, ...] = ("chat",), *, note: str = "",
               expires_at: str | None = None) -> tuple[KeyRecord, str]:
        """Create a key; returns ``(record, the key itself)``.  The key is not stored anywhere."""
        if not _NAME.match(name):
            raise PlatformError("a key name is 1-40 letters, digits, '.', '_' or '-', starting with a letter or digit")
        wanted = sorted(set(scopes))
        bad = [s for s in wanted if s not in SCOPES]
        if bad or not wanted:
            raise PlatformError(f"scopes must be among {', '.join(SCOPES)}")
        self._check_expiry(expires_at)
        with _file_lock(self.path):
            records = self._read() if self.path.exists() else []
            if any(r.name == name and r.active for r in records):
                raise PlatformError(f"an active key named {name!r} exists; revoke it first or pick another name")
            token, key_id = self._new_key(records)
            record = KeyRecord(id=key_id, name=name, scopes=wanted, sha256=hash_key(token), hint=token[:8],
                               created_at=_now(), note=note[:200], expires_at=expires_at)
            self._write([*records, record])
        if self.audit is not None:
            self.audit("key_created", key_name=record.name, key_id=record.id, scopes=list(record.scopes),
                       **({"expires_at": expires_at} if expires_at else {}))
        return record, token

    def rotate(self, name_or_id: str, *, expires_at: str | None = None) -> tuple[KeyRecord, str, KeyRecord]:
        """Replace an active key: returns ``(new record, the new key, old record)``.  The new key keeps the
        old one's name, scopes, note and end date (``expires_at`` gives another), and the old key is
        revoked in the same write."""
        self._check_expiry(expires_at)
        with _file_lock(self.path):
            records = self._read()
            old = next((r for r in records if r.active and r.id == name_or_id), None) or \
                next((r for r in records if r.active and r.name == name_or_id), None)
            if old is None:
                ended = next((r for r in records if r.revoked_at is None and name_or_id in (r.id, r.name)), None)
                if ended is not None:  # an expired key: its end date would carry over, so make a new one instead
                    raise PlatformError(f"key {ended.name!r} expired at {ended.expires_at}; make a new one: "
                                        f"asble server keys create {ended.name} --expires WHEN")
                raise PlatformError(f"no active key named {name_or_id!r}")
            token, key_id = self._new_key(records)
            stamp = _now()
            new = KeyRecord(id=key_id, name=old.name, scopes=list(old.scopes), sha256=hash_key(token),
                            hint=token[:8], created_at=stamp, note=old.note, expires_at=expires_at or old.expires_at,
                            extra={"rotated_from": old.id})
            old.revoked_at = stamp
            old.extra = {**old.extra, "rotated_to": new.id}
            self._write([*records, new])
        if self.audit is not None:
            self.audit("key_created", key_name=new.name, key_id=new.id, scopes=list(new.scopes), rotated_from=old.id)
            self.audit("key_revoked", key_name=old.name, key_id=old.id, rotated_to=new.id)
        return new, token, old

    def revoke(self, name_or_id: str) -> KeyRecord:
        """Revoke a key by id, or every key not yet revoked with that name (the active one and any whose end
        date passed).  Returns the one that was in use, if any."""
        with _file_lock(self.path):
            records = self._read()
            matches = [r for r in records if r.revoked_at is None and r.id == name_or_id] or \
                [r for r in records if r.revoked_at is None and r.name == name_or_id]
            if not matches:
                raise PlatformError(f"no active key named {name_or_id!r}")
            in_use = next((r for r in matches if r.active), matches[0])
            stamp = _now()
            for record in matches:
                record.revoked_at = stamp
            self._write(records)
        if self.audit is not None:
            for record in matches:
                self.audit("key_revoked", key_name=record.name, key_id=record.id)
        return in_use
