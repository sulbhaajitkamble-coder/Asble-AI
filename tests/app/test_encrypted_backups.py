"""Encrypted backups: made with a passphrase, opened only with it, and readable by any gpg."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services import encryption
from foundation_model.services.encryption import credential_passphrase, decrypt_file, encrypt_file, looks_encrypted
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.serverctl import backup_timer_units
from foundation_model.services.storage import backup_create, backup_list, backup_prune, backup_restore, backup_verify

needs_gpg = pytest.mark.skipif(shutil.which("gpg") is None, reason="GnuPG (gpg) is not installed")
PASSPHRASE = b"correct horse battery staple"
SENTINEL = "qx7-fixture note: the tunnel listens on port 8000"


@pytest.fixture(autouse=True)
def quick_key_derivation(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real count takes about a quarter of a second for each gpg call; one test keeps it."""
    monkeypatch.setattr(encryption, "S2K_COUNT", 65536)


@pytest.fixture()
def home(tmp_path: Path) -> Home:
    home = Home(tmp_path / "home")
    ProfileStore(home).use("max")
    notes = home.root / "memory" / "notes.txt"
    notes.parent.mkdir(parents=True)
    notes.write_text(SENTINEL, encoding="utf-8")
    return home


def _private_file(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


def _leftovers(home: Home) -> list[str]:
    return sorted(p.name for p in home.root.iterdir() if p.name.startswith((".backup-", ".gnupg-")))


def _run(home: Home, capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = dispatch([*argv, "--home", str(home.root)])
    out, err = capsys.readouterr()
    return code, out, err


@needs_gpg
def test_an_encrypted_backup_opens_only_with_its_passphrase(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(encryption, "S2K_COUNT", 65011712)  # the count backups really use
    made = backup_create(home, passphrase=PASSPHRASE)
    archive = Path(made["path"])
    assert archive.name.endswith(".tar.gz.gpg") and made["encrypted"] is True and made["files"] >= 2
    assert stat.S_IMODE(archive.stat().st_mode) == 0o600 and archive.read_bytes()[0] == 0x8C
    data = archive.read_bytes()
    assert SENTINEL.encode() not in data and b"profiles.json" not in data
    with pytest.raises(tarfile.TarError):
        tarfile.open(archive, "r:gz").close()
    assert _leftovers(home) == []  # the plain archive did not stay behind

    closed = backup_verify(archive)
    assert closed["encrypted"] and closed["contents_checked"] is False and closed["sha256_matches"] is True
    opened = backup_verify(archive, passphrase=PASSPHRASE, work_dir=home.root)
    assert opened["contents_checked"] and opened["files"] == made["files"] and opened["info"]["encrypted"] is True
    with pytest.raises(PlatformError, match="passphrase is wrong"):
        backup_verify(archive, passphrase=b"not the passphrase at all", work_dir=home.root)

    ProfileStore(home).use("light")
    (home.root / "memory" / "notes.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(PlatformError, match="passphrase is wrong"):
        backup_restore(home, archive, passphrase=b"not the passphrase at all")
    with pytest.raises(PlatformError, match="is encrypted"):
        backup_restore(home, archive)
    assert ProfileStore(home).selected_name() == "light" and not list(home.root.glob(".restore-previous-*"))
    restored = backup_restore(home, archive, passphrase=PASSPHRASE)
    assert restored["restored"] == made["files"] and ProfileStore(home).selected_name() == "max"
    assert (home.root / "memory" / "notes.txt").read_text(encoding="utf-8") == SENTINEL
    assert _leftovers(home) == []


@needs_gpg
def test_any_gpg_reads_the_backup_without_asble(home: Home, tmp_path: Path) -> None:
    archive = Path(backup_create(home, passphrase=PASSPHRASE)["path"])
    gpg_home = tmp_path / "gnupg"
    gpg_home.mkdir(mode=0o700)
    plain = tmp_path / "backup.tar.gz"
    done = subprocess.run(["gpg", "--batch", "--quiet", "--no-autostart", "--homedir", str(gpg_home), "--pinentry-mode",
                           "loopback", "--passphrase-fd", "0", "--output", str(plain), "--decrypt", str(archive)],
                          input=PASSPHRASE + b"\n", capture_output=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    with tarfile.open(plain, "r:gz") as opened:
        names = opened.getnames()
        notes = opened.extractfile("memory/notes.txt")
        assert notes is not None and notes.read().decode() == SENTINEL
    assert "asble-backup.json" in names and "profiles.json" in names


@needs_gpg
def test_a_changed_backup_is_refused_and_nothing_is_restored(home: Home) -> None:
    archive = Path(backup_create(home, passphrase=PASSPHRASE)["path"])
    damaged = bytearray(archive.read_bytes())
    damaged[len(damaged) // 2] ^= 0x01
    archive.write_bytes(bytes(damaged))
    ProfileStore(home).use("light")
    with pytest.raises(PlatformError, match="does not match"):  # the SHA-256 next to it catches it first
        backup_restore(home, archive, passphrase=PASSPHRASE)
    (archive.parent / (archive.name + ".sha256")).unlink()
    with pytest.raises(PlatformError, match="nothing was read"):  # then gpg's own integrity check
        backup_restore(home, archive, passphrase=PASSPHRASE)
    assert ProfileStore(home).selected_name() == "light" and _leftovers(home) == []
    assert not list(home.root.glob(".restore-previous-*"))


@needs_gpg
def test_decrypting_stops_at_its_size_limit_and_keeps_nothing(tmp_path: Path) -> None:
    source = tmp_path / "plain.bin"
    source.write_bytes(os.urandom(20000))
    encrypted = tmp_path / "plain.bin.gpg"
    encrypt_file(source, encrypted, PASSPHRASE, work_dir=tmp_path)
    assert looks_encrypted(encrypted) and looks_encrypted(encrypted.rename(tmp_path / "renamed"))
    target = tmp_path / "out.bin"
    with pytest.raises(PlatformError, match="nothing was read"):
        decrypt_file(tmp_path / "renamed", target, PASSPHRASE, work_dir=tmp_path, max_bytes=1000)
    assert not target.exists()
    decrypt_file(tmp_path / "renamed", target, PASSPHRASE, work_dir=tmp_path)
    assert target.read_bytes() == source.read_bytes() and not looks_encrypted(source)
    with pytest.raises(PlatformError, match="exists"):
        encrypt_file(source, target, PASSPHRASE)


def test_without_gpg_an_encrypted_backup_is_refused_before_anything_is_written(
        home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(encryption.shutil, "which", lambda name: None)
    with pytest.raises(PlatformError, match="need GnuPG"):
        backup_create(home, passphrase=PASSPHRASE)
    assert not home.backups_dir.exists() and _leftovers(home) == []


@needs_gpg
def test_the_backup_commands_take_a_passphrase_file(home: Home, tmp_path: Path,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    secret = tmp_path / "secret" / "backup-passphrase"
    code, out, _ = _run(home, capsys, "backup", "new-passphrase", str(secret))
    value = secret.read_text(encoding="utf-8").strip()
    assert code == 0 and len(value) == 32 and f"\n    {value}\n" in out and "password manager" in out
    assert stat.S_IMODE(secret.stat().st_mode) == 0o600 and stat.S_IMODE(secret.parent.stat().st_mode) == 0o700
    code, _, err = _run(home, capsys, "backup", "new-passphrase", str(secret))
    assert code == 1 and "was not changed" in err and secret.read_text(encoding="utf-8").strip() == value

    code, out, err = _run(home, capsys, "backup", "create", "--encrypt", "--passphrase-file", str(secret), "--json")
    assert code == 0, err
    made = json.loads(out)
    assert made["encrypted"] is True and made["path"].endswith(".tar.gz.gpg")
    code, out, _ = _run(home, capsys, "backup", "list", "--json")
    assert [row["encrypted"] for row in json.loads(out)] == [True]
    code, out, _ = _run(home, capsys, "backup", "verify", made["path"])
    assert code == 0 and "encrypted, sha256 matches; its contents were not checked" in out
    code, out, _ = _run(home, capsys, "backup", "verify", made["path"], "--passphrase-file", str(secret))
    assert code == 0 and f"{made['files']} files, encrypted, sha256 matches" in out

    ProfileStore(home).use("light")
    code, _, err = _run(home, capsys, "backup", "restore", made["path"], "--yes")
    assert code == 1 and "no terminal to type the passphrase in" in err
    code, out, err = _run(home, capsys, "backup", "restore", made["path"], "--yes", "--passphrase-file", str(secret))
    assert code == 0, err
    assert f"restored {made['files']} files" in out and ProfileStore(home).selected_name() == "max"


def test_the_backup_commands_refuse_a_weak_or_exposed_passphrase(home: Home, tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(home, capsys, "backup", "create", "--encrypt")
    assert code == 1 and "no terminal to type the passphrase in" in err
    short = _private_file(tmp_path / "short", "too short\n")
    code, _, err = _run(home, capsys, "backup", "create", "--encrypt", "--passphrase-file", str(short))
    assert code == 1 and "at least 12 characters" in err
    exposed = tmp_path / "exposed"
    exposed.write_text("long enough to be a passphrase\n", encoding="utf-8")
    exposed.chmod(0o644)
    code, _, err = _run(home, capsys, "backup", "create", "--encrypt", "--passphrase-file", str(exposed))
    assert code == 1 and "can be read by other users" in err and f"chmod 600 {exposed}" in err
    code, _, err = _run(home, capsys, "backup", "create", "--passphrase-file", str(short))
    assert code == 1 and "goes with --encrypt" in err
    empty = _private_file(tmp_path / "empty", "\nsecond line\n")
    code, _, err = _run(home, capsys, "backup", "create", "--encrypt", "--passphrase-file", str(empty))
    assert code == 1 and "no passphrase on its first line" in err
    assert not home.backups_dir.exists() or not any(home.backups_dir.iterdir())  # nothing was made


def test_the_passphrase_can_come_from_a_systemd_credential(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "credentials"
    folder.mkdir()
    credential = folder / "backup-passphrase"
    credential.write_bytes(PASSPHRASE + b"\n")
    credential.chmod(0o400)  # as systemd leaves it
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(folder))
    assert credential_passphrase("backup-passphrase") == PASSPHRASE
    with pytest.raises(PlatformError, match="not a credential name"):
        credential_passphrase("../backup-passphrase")
    monkeypatch.delenv("CREDENTIALS_DIRECTORY")
    with pytest.raises(PlatformError, match="CREDENTIALS_DIRECTORY is not set"):
        credential_passphrase("backup-passphrase")


@needs_gpg
def test_a_backup_run_by_systemd_reads_its_credential(home: Home, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "credentials"
    folder.mkdir()
    (folder / "backup-passphrase").write_bytes(PASSPHRASE + b"\n")
    (folder / "backup-passphrase").chmod(0o400)
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(folder))
    code, out, err = _run(home, capsys, "backup", "create", "--keep", "3", "--encrypt", "--passphrase-credential",
                          "backup-passphrase", "--json")
    assert code == 0, err
    archive = Path(json.loads(out)["path"])
    assert backup_verify(archive, passphrase=PASSPHRASE, work_dir=home.root)["contents_checked"] is True


def test_the_nightly_units_can_encrypt_with_a_credential(tmp_path: Path) -> None:
    units = backup_timer_units(launcher="/usr/local/bin/asble", home=Path("/opt/asble"),
                               passphrase_file="/etc/asble/backup-passphrase")
    service = units["asble-backup.service"]
    assert "LoadCredential=backup-passphrase:/etc/asble/backup-passphrase\n" in service
    assert ("ExecStart=/usr/local/bin/asble backup create --keep 14 --encrypt --passphrase-credential "
            "backup-passphrase\n") in service
    plain = backup_timer_units(launcher="/usr/local/bin/asble", home=Path("/opt/asble"))["asble-backup.service"]
    assert "LoadCredential" not in plain and "--encrypt" not in plain
    for bad in ("etc/asble/pass", "/etc/asble/my pass", "/etc/asble/pass\nExecStartPre=/bin/sh"):
        with pytest.raises(PlatformError, match="absolute path"):
            backup_timer_units(launcher="/usr/local/bin/asble", home=Path("/opt/asble"), passphrase_file=bad)


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze is not installed")
def test_systemd_accepts_the_encrypting_unit(tmp_path: Path) -> None:
    secret = _private_file(tmp_path / "backup-passphrase", "long enough to be a passphrase\n")
    for name, text in backup_timer_units(launcher="/bin/true", home=tmp_path, passphrase_file=str(secret)).items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    checked = subprocess.run(["systemd-analyze", "verify", str(tmp_path / "asble-backup.service"),
                              str(tmp_path / "asble-backup.timer")], capture_output=True, text=True, timeout=60)
    assert checked.returncode == 0, checked.stderr


def test_the_timer_command_explains_a_missing_passphrase_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = ["--home", str(tmp_path / "home")]
    missing = tmp_path / "backup-passphrase"
    folder = tmp_path / "units"
    folder.mkdir()
    assert dispatch(["backup", "timer", "--encrypt", "--passphrase-file", str(missing), "--write", str(folder),
                     *home]) == 0
    out = capsys.readouterr().out
    assert f"make it with sudo asble backup new-passphrase {missing}" in out
    assert f"LoadCredential=backup-passphrase:{missing}" in (folder / "asble-backup.service").read_text(encoding="utf-8")
    assert dispatch(["backup", "timer", "--passphrase-file", str(missing), *home]) != 0
    assert "goes with --encrypt" in capsys.readouterr().err


def test_pruning_and_listing_count_encrypted_and_plain_backups_together(tmp_path: Path) -> None:
    home = Home(tmp_path / "home")
    folder = home.backups_dir
    folder.mkdir(parents=True)
    for name in ("asble-state-20261201-033000.tar.gz", "asble-state-20261202-033000.tar.gz.gpg",
                 "asble-state-20261203-033000.tar.gz.gpg"):
        (folder / name).write_bytes(b"\x8c backup" if name.endswith(".gpg") else b"\x1f\x8b backup")
        (folder / (name + ".sha256")).write_text("x  " + name + "\n", encoding="utf-8")
    listed = backup_list(home)
    assert [(Path(row["path"]).name, row["encrypted"]) for row in listed] == [
        ("asble-state-20261203-033000.tar.gz.gpg", True), ("asble-state-20261202-033000.tar.gz.gpg", True),
        ("asble-state-20261201-033000.tar.gz", False)]
    removed = backup_prune(folder, 2)
    assert sorted(Path(p).name for p in removed) == ["asble-state-20261201-033000.tar.gz",
                                                     "asble-state-20261201-033000.tar.gz.sha256"]
