"""`asble backup restore FILE --dry-run`: what a restore would write, with nothing changed (backlog 453)."""

from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services import encryption
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.profiles import ProfileStore
from foundation_model.services.storage import backup_create, backup_restore, backup_restore_preview

needs_gpg = pytest.mark.skipif(shutil.which("gpg") is None, reason="GnuPG (gpg) is not installed")
PASSPHRASE = b"correct horse battery staple"


@pytest.fixture()
def home(tmp_path: Path) -> Home:
    home = Home(tmp_path / "home")
    ProfileStore(home).use("max")
    memory = home.root / "memory"
    memory.mkdir(parents=True)
    (memory / "notes.txt").write_text("written before the backup", encoding="utf-8")
    (memory / "other.txt").write_text("never changed", encoding="utf-8")
    return home


def _everything(root: Path) -> dict[str, tuple[int, int, bytes]]:
    """Every file and folder under ``root`` with its change time, mode and contents."""
    out = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        out[str(path.relative_to(root))] = (info.st_mtime_ns, info.st_mode,
                                            path.read_bytes() if path.is_file() and not path.is_symlink() else b"")
    return out


def _change_after_backup(home: Home) -> None:
    (home.root / "memory" / "notes.txt").write_text("edited after the backup", encoding="utf-8")
    (home.root / "profiles.json").unlink()
    (home.root / "memory" / "later.txt").write_text("made after the backup", encoding="utf-8")


def test_a_preview_says_what_a_restore_would_do_and_changes_nothing(home: Home) -> None:
    archive = Path(backup_create(home)["path"])
    _change_after_backup(home)
    before = _everything(home.root)
    preview = backup_restore_preview(home, archive)
    assert _everything(home.root) == before  # not a file or a folder changed, appeared or went
    changes = {f["path"]: f["change"] for f in preview["files"]}
    assert changes["memory/notes.txt"] == "replace" and changes["memory/other.txt"] == "same"
    assert changes["profiles.json"] == "new" and "memory/later.txt" not in changes  # a restore leaves it alone
    assert (preview["new"], preview["replace"], preview["same"]) == (1, 1, len(changes) - 2)
    assert preview["home"] == str(home.root) and preview["backup"]["format"] >= 1
    sizes = {f["path"]: f["bytes"] for f in preview["files"]}
    assert sizes["memory/notes.txt"] == len("written before the backup")

    restored = backup_restore(home, archive)  # the restore then does what the preview said
    assert restored["restored"] == len(changes)
    assert (home.root / "memory" / "notes.txt").read_text(encoding="utf-8") == "written before the backup"
    assert (home.root / "profiles.json").exists() and (home.root / "memory" / "later.txt").exists()
    again = backup_restore_preview(home, archive)
    assert again["new"] == again["replace"] == 0 and again["same"] == len(changes)


def test_a_preview_refuses_what_a_restore_refuses(home: Home, tmp_path: Path) -> None:
    archive = Path(backup_create(home)["path"])
    sidecar = archive.parent / (archive.name + ".sha256")
    sidecar.write_text("0" * 64 + "  " + archive.name + "\n", encoding="utf-8")
    with pytest.raises(PlatformError, match="does not match"):
        backup_restore_preview(home, archive)
    foreign = tmp_path / "foreign.tar.gz"
    with tarfile.open(foreign, "w:gz") as tar:
        tar.add(home.root / "memory" / "notes.txt", arcname="memory/notes.txt")
    with pytest.raises(PlatformError):
        backup_restore_preview(home, foreign)
    with pytest.raises(PlatformError, match="does not exist"):
        backup_restore_preview(home, tmp_path / "missing.tar.gz")


def test_dry_run_on_the_command_line(home: Home, capsys: pytest.CaptureFixture[str],
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    archive = Path(backup_create(home)["path"])
    _change_after_backup(home)
    before = _everything(home.root)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)  # no terminal, and no --yes: a dry run needs neither
    assert dispatch(["backup", "restore", str(archive), "--dry-run", "--home", str(home.root)]) == 0
    out = capsys.readouterr().out
    assert "replace  memory/notes.txt" in out and "new      profiles.json" in out
    assert "memory/other.txt" not in out  # unchanged files are counted, not listed
    assert "would add 1 file and replace 1 file (each moved aside first)" in out
    assert out.rstrip().endswith("Nothing was changed.")
    assert dispatch(["backup", "restore", str(archive), "--dry-run", "--json", "--home", str(home.root)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert {f["path"]: f["change"] for f in data["files"]}["profiles.json"] == "new"
    assert _everything(home.root) == before
    assert dispatch(["backup", "restore", str(archive), "--home", str(home.root)]) == 1  # a real restore still asks
    assert "add --yes to confirm" in capsys.readouterr().err
    assert _everything(home.root) == before


@needs_gpg
def test_a_preview_of_an_encrypted_backup(home: Home, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(encryption, "S2K_COUNT", 65536)  # quick key derivation for tests
    archive = Path(backup_create(home, passphrase=PASSPHRASE)["path"])
    _change_after_backup(home)
    before = _everything(home.root)
    with pytest.raises(PlatformError, match="passphrase is needed"):
        backup_restore_preview(home, archive)
    with pytest.raises(PlatformError, match="passphrase is wrong"):
        backup_restore_preview(home, archive, passphrase=b"not the passphrase at all", work_dir=home.root)
    preview = backup_restore_preview(home, archive, passphrase=PASSPHRASE, work_dir=home.root)
    assert {f["path"]: f["change"] for f in preview["files"]}["memory/notes.txt"] == "replace"
    assert _everything(home.root) == before  # the decrypted copy was removed again
    secret = tmp_path / "passphrase"
    secret.write_bytes(PASSPHRASE + b"\n")
    secret.chmod(0o600)
    assert dispatch(["backup", "restore", str(archive), "--dry-run", "--passphrase-file", str(secret),
                     "--home", str(home.root)]) == 0
    assert "Nothing was changed." in capsys.readouterr().out
    assert _everything(home.root) == before
