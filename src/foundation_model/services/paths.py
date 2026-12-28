"""Where the platform keeps its state: inside ``ASBLE_HOME``, beside the models.

    ASBLE_HOME/
      models/ adapter/ downloads/ settings.json history     the model store (app/store.py)
      storage.json        storage manifest: layout version, when it was last checked
      profiles.json       user-defined profiles and the selected one
      router.json         routing policy (external routing is off by default)
      providers.json      external providers, without secrets
      remotes.json        servers this computer connects to (client side)
      credentials/        0700: one 0600 file per secret (API keys, provider tokens)
      server/             server.json, keys.json (SHA-256 hashes only), usage/, audit/
      cache/hub/          Hugging Face API answers, each with an expiry time
      hub/favorites.json  models marked as favourites
      backups/            backup archives and their manifests
      plugins/            plugins, loaded only once trusted

Nothing here deletes anything: updates replace the program, never this directory.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from foundation_model.app.store import Store

__all__ = [
    "LAYOUT_VERSION",
    "Home",
    "PlatformError",
    "append_private_line",
    "as_dict",
    "file_lock",
    "private_dir",
    "read_json",
    "read_secret",
    "write_json",
    "write_private_text",
    "write_secret",
]

LAYOUT_VERSION = 1


class PlatformError(Exception):
    """A platform operation failed for a reason the user can act on (the message says how)."""


def private_dir(path: Path) -> Path:
    """Create ``path`` (and parents) readable by this user only, and return it."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        with contextlib.suppress(OSError):
            os.chmod(path, 0o700)
    return path


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``path`` with ``.lock`` as its suffix, to serialise a
    read-modify-write of ``path`` between processes (POSIX; elsewhere the caller's in-process lock
    alone applies)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # Windows: the server runs on Linux
        yield
        return
    with open(path.with_suffix(".lock"), "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _atomic_write(path: Path, data: bytes, *, private: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        if os.name != "nt":
            os.fchmod(fd, 0o600 if private else 0o644)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def write_json(path: Path, data: Any, *, private: bool = False) -> None:
    """Write ``data`` as JSON atomically (a crash never leaves half a file); ``private``: mode 0600."""
    _atomic_write(path, (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"),
                  private=private)


def read_json(path: Path, default: Any = None) -> Any:
    """The JSON in ``path``; ``default`` if the file does not exist.  A file that exists but
    cannot be parsed is an error, because silently ignoring a broken configuration could, for
    example, switch external routing back on."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return default
    except OSError as exc:
        raise PlatformError(f"cannot read {path}: {exc}") from exc
    try:
        return json.loads(text)
    except ValueError as exc:
        raise PlatformError(f"{path} is not valid JSON ({exc}); fix or remove it") from exc


def as_dict(value: Any) -> dict[str, Any]:
    """``value`` if it is a dict, else an empty one (for JSON read from files and other servers)."""
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    """``value`` if it is a list, else an empty one."""
    return value if isinstance(value, list) else []


def append_private_line(path: Path, line: str) -> None:
    """Append ``line`` (ending with a line break) to ``path``, created with mode 0600.  When the file
    does not end with a line break, because a write was cut short by a crash, one is written first, so
    that the new line is not glued to the broken one and lost with it."""
    data = line.encode("utf-8")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)  # bytes as given
    try:
        size = os.fstat(fd).st_size
        if size:
            os.lseek(fd, size - 1, os.SEEK_SET)
            if os.read(fd, 1) != b"\n":
                data = b"\n" + data
        view = memoryview(data)
        while view:  # O_APPEND: every write goes to the end, whatever the read position
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)


def write_private_text(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` atomically, readable by this user only (mode 0600)."""
    _atomic_write(path, text.encode("utf-8"), private=True)


def write_secret(path: Path, value: str) -> None:
    """Store one secret in its own file, readable by this user only."""
    private_dir(path.parent)
    _atomic_write(path, (value.strip() + "\n").encode("utf-8"), private=True)


def read_secret(path: Path) -> str:
    """Read a secret file.  On POSIX systems a file that other users can read is refused, as
    ssh refuses such a private key: the secret may already have leaked."""
    try:
        info = path.stat()
    except FileNotFoundError as exc:
        raise PlatformError(f"secret file {path} does not exist") from exc
    if os.name != "nt" and info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise PlatformError(f"{path} can be read by other users; run: chmod 600 {path}")
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise PlatformError(f"secret file {path} is empty")
    return value


class Home:
    """The platform's directories inside one ``ASBLE_HOME``."""

    def __init__(self, root: str | Path | None = None, store: Store | None = None) -> None:
        if store is not None:
            self.store = store
        else:
            self.store = Store(root) if root is not None else Store()
        self.root = self.store.home

    @classmethod
    def of(cls, store: Store) -> Home:
        return cls(store=store)

    # -- files
    @property
    def storage_manifest_path(self) -> Path:
        return self.root / "storage.json"

    @property
    def profiles_path(self) -> Path:
        return self.root / "profiles.json"

    @property
    def router_path(self) -> Path:
        return self.root / "router.json"

    @property
    def kill_switch_path(self) -> Path:
        """While this file exists, no request is sent to an external provider."""
        return self.root / "router.disabled"

    @property
    def providers_path(self) -> Path:
        return self.root / "providers.json"

    @property
    def remotes_path(self) -> Path:
        return self.root / "remotes.json"

    # -- directories
    @property
    def credentials_dir(self) -> Path:
        return self.root / "credentials"

    @property
    def server_dir(self) -> Path:
        return self.root / "server"

    @property
    def server_settings_path(self) -> Path:
        return self.server_dir / "server.json"

    @property
    def keys_path(self) -> Path:
        return self.server_dir / "keys.json"

    @property
    def usage_dir(self) -> Path:
        return self.server_dir / "usage"

    @property
    def audit_dir(self) -> Path:
        return self.server_dir / "audit"

    @property
    def hub_cache_dir(self) -> Path:
        return self.root / "cache" / "hub"

    @property
    def favorites_path(self) -> Path:
        return self.root / "hub" / "favorites.json"

    @property
    def backups_dir(self) -> Path:
        return self.root / "backups"

    @property
    def plugins_dir(self) -> Path:
        return self.root / "plugins"

    @property
    def plugin_data_dir(self) -> Path:
        """Where each plugin keeps its data, in plugin-data/NAME: the one folder its sandbox lets it change
        unless it asks for more."""
        return self.root / "plugin-data"

    @property
    def sessions_dir(self) -> Path:
        return self.root / "sessions"

    def credential_path(self, name: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        return self.credentials_dir / f"{safe}.secret"

    def iter_state_files(self) -> Iterator[Path]:
        """Every file of the platform's own state (not the model weights), for backups."""
        from foundation_model.app.benchmarks import history_path

        singles = [self.store.settings_path, self.storage_manifest_path, self.profiles_path, self.router_path,
                   self.providers_path, self.remotes_path, self.favorites_path, self.store.history_path,
                   history_path(self.root)]
        for path in singles:
            if path.is_file():
                yield path
        for directory in (self.credentials_dir, self.server_dir, self.sessions_dir):
            if directory.is_dir():
                yield from sorted(p for p in directory.rglob("*") if p.is_file())
