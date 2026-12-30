"""Passphrase encryption of backup archives, done by GnuPG (the ``gpg`` command).

An encrypted backup is standard OpenPGP symmetric data (RFC 4880): AES-256, with the key made from
the passphrase by salted and iterated SHA-512 at the largest count OpenPGP can record, and the
integrity check that makes gpg refuse a file that was changed.  Any gpg reads it, with or without
Asble (``gpg --decrypt FILE > backup.tar.gz``).

Each gpg call gets an empty home folder of its own, made for that call and removed after it, so the
user's keys and settings are never read and no gpg-agent is started.  The passphrase reaches gpg on
its standard input, never on a command line or in the environment.  When gpg fails, whatever it had
written is deleted, since a file that fails the integrity check may already hold changed text.
"""

from __future__ import annotations

import contextlib
import os
import re
import secrets
import shutil
import subprocess
import tempfile
from pathlib import Path

from foundation_model.services.paths import PlatformError

__all__ = [
    "ENCRYPTED_SUFFIX",
    "MIN_PASSPHRASE_CHARS",
    "check_new_passphrase",
    "credential_passphrase",
    "decrypt_file",
    "encrypt_file",
    "gpg_command",
    "looks_encrypted",
    "new_passphrase_file",
    "read_passphrase_file",
]

ENCRYPTED_SUFFIX = ".gpg"
MIN_PASSPHRASE_CHARS = 12
S2K_COUNT = 65011712  # the largest iteration count an OpenPGP key derivation can record
GPG_TIMEOUT_SECONDS = 1800
# The first byte of an OpenPGP file that starts with a passphrase-encrypted session key (packet tag 3),
# in the old and the new packet format.  A gzip archive starts with 0x1f.
_SYMMETRIC_FIRST_BYTES = frozenset({0x8C, 0x8D, 0x8E, 0x8F, 0xC3})
_CREDENTIAL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def gpg_command() -> str:
    found = shutil.which("gpg")
    if not found:
        raise PlatformError("encrypted backups need GnuPG (the gpg command); install it first, "
                            "for example with: sudo apt install gnupg")
    return found


def looks_encrypted(path: Path) -> bool:
    """True for a file named like an encrypted backup, or one that starts as OpenPGP encrypted data."""
    if path.name.endswith(ENCRYPTED_SUFFIX):
        return True
    try:
        with open(path, "rb") as handle:
            first = handle.read(1)
    except OSError:
        return False
    return bool(first) and first[0] in _SYMMETRIC_FIRST_BYTES


def _gpg_message(done: subprocess.CompletedProcess[bytes]) -> str:
    lines = [line.strip() for line in done.stderr.decode("utf-8", "replace").splitlines() if line.strip()]
    return (lines[-1] if lines else f"gpg exited with code {done.returncode}")[:300]


def _run_gpg(arguments: list[str], passphrase: bytes, work_dir: Path | None) -> subprocess.CompletedProcess[bytes]:
    command = gpg_command()
    if b"\n" in passphrase or b"\r" in passphrase or b"\0" in passphrase:
        raise PlatformError("a passphrase is one line of text")
    gpg_home = tempfile.mkdtemp(prefix=".gnupg-", dir=work_dir)  # readable by this user only
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("GNUPG", "GPG_"))}
    environment.update(LC_ALL="C", LANGUAGE="C")  # gpg's own messages in English, so they can be matched
    umask = 0o077 if os.name == "posix" else -1  # what gpg writes is this user's only (-1: Windows' default)
    try:
        return subprocess.run([command, "--batch", "--no-tty", "--quiet", "--no-options", "--no-autostart",
                               "--homedir", gpg_home, "--pinentry-mode", "loopback", "--passphrase-fd", "0",
                               *arguments], input=passphrase + b"\n", capture_output=True, env=environment,
                              timeout=GPG_TIMEOUT_SECONDS, check=False, umask=umask)
    except subprocess.TimeoutExpired as exc:
        raise PlatformError(f"gpg did not finish within {GPG_TIMEOUT_SECONDS} s") from exc
    finally:
        shutil.rmtree(gpg_home, ignore_errors=True)


def encrypt_file(source: Path, target: Path, passphrase: bytes, *, work_dir: Path | None = None) -> None:
    """Encrypt ``source`` into the new file ``target`` (which must not exist), readable by this user only."""
    if target.exists():
        raise PlatformError(f"{target} exists; nothing was written")
    done = _run_gpg(["--rfc4880", "--symmetric", "--cipher-algo", "AES256", "--s2k-cipher-algo", "AES256",
                     "--s2k-mode", "3", "--s2k-digest-algo", "SHA512", "--s2k-count", str(S2K_COUNT),
                     "--compress-algo", "none", "--output", str(target), str(source)], passphrase, work_dir)
    if done.returncode != 0 or not target.is_file():
        with contextlib.suppress(FileNotFoundError):
            target.unlink()
        raise PlatformError(f"gpg could not encrypt the backup: {_gpg_message(done)}")
    if os.name != "nt":
        os.chmod(target, 0o600)


def decrypt_file(source: Path, target: Path, passphrase: bytes, *, work_dir: Path | None = None,
                 max_bytes: int | None = None) -> None:
    """Decrypt ``source`` into ``target``.  A wrong passphrase, a changed file or more than ``max_bytes``
    of output is refused, and ``target`` is then removed with whatever gpg wrote."""
    limit = max_bytes if max_bytes is not None else 2 * source.stat().st_size + (64 << 20)
    done = _run_gpg(["--max-output", str(limit), "--output", str(target), "--decrypt", str(source)],
                    passphrase, work_dir)
    if done.returncode == 0 and target.is_file():
        return
    with contextlib.suppress(FileNotFoundError):
        target.unlink()
    message = _gpg_message(done)
    stderr = done.stderr.decode("utf-8", "replace").lower()
    if "bad session key" in stderr or "bad passphrase" in stderr:
        raise PlatformError(f"the passphrase is wrong for {source.name}; nothing was read from it")
    if "manipulated" in stderr:
        raise PlatformError(f"{source.name} was changed after it was encrypted; nothing was read from it")
    raise PlatformError(f"{source.name} could not be decrypted ({message}); nothing was read from it")


def _passphrase_text(data: bytes, origin: str) -> bytes:
    line = data.split(b"\n", 1)[0].rstrip(b"\r")
    if not line:
        raise PlatformError(f"{origin} holds no passphrase on its first line")
    if b"\0" in line:
        raise PlatformError(f"{origin} does not hold a passphrase (it has a NUL byte)")
    return line


def read_passphrase_file(path: Path) -> bytes:
    """The passphrase on the first line of ``path``.  On Linux and macOS a file that other users can read
    is refused, as ssh refuses such a key."""
    try:
        mode = path.stat().st_mode
        if os.name == "posix" and mode & 0o077:
            raise PlatformError(f"{path} can be read by other users; make it private first: chmod 600 {path}")
        data = path.read_bytes()
    except OSError as exc:
        raise PlatformError(f"the passphrase file {path} cannot be read ({exc.strerror or exc})") from exc
    return _passphrase_text(data, str(path))


def credential_passphrase(name: str) -> bytes:
    """The passphrase that systemd passed to this service as the credential ``name`` (LoadCredential=)."""
    if not _CREDENTIAL_NAME.fullmatch(name):
        raise PlatformError(f"{name!r} is not a credential name")
    directory = os.environ.get("CREDENTIALS_DIRECTORY")
    if not directory:
        raise PlatformError("--passphrase-credential works in a systemd service that loads the credential "
                            "(LoadCredential=); CREDENTIALS_DIRECTORY is not set")
    return read_passphrase_file(Path(directory) / name)


def check_new_passphrase(passphrase: bytes) -> None:
    if len(passphrase.decode("utf-8", "replace")) < MIN_PASSPHRASE_CHARS:
        raise PlatformError(f"use a passphrase of at least {MIN_PASSPHRASE_CHARS} characters "
                            "(asble backup new-passphrase FILE makes a strong one)")


def new_passphrase_file(path: Path) -> str:
    """Write a new random passphrase (192 bits) to the new file ``path``, readable by this user only."""
    if path.exists() or path.is_symlink():
        raise PlatformError(f"{path} exists; it was not changed (a new passphrase would not open the backups "
                            "made with the old one)")
    if not path.parent.is_dir():
        path.parent.mkdir(parents=True, mode=0o700)
    value = secrets.token_urlsafe(24)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(value + "\n")
    return value
