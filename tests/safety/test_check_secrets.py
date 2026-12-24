"""scripts/check_secrets.py and the pre-commit hook: commits that hold credentials are refused.

The credentials here are synthetic and built at run time, so this file itself holds none."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("check_secrets", ROOT / "scripts" / "check_secrets.py")
assert spec is not None and spec.loader is not None
check_secrets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_secrets)

FAKE = {
    "Asble API key": "asb_" + "A1b2C3d4" * 5 + "xyz",
    "Hugging Face token": "hf_" + "a" * 34,
    "Anthropic API key": "sk-" + "ant-" + "x" * 30,
    "OpenAI-style API key": "sk-" + "proj-" + "Y" * 40,
    "GitHub token": "ghp_" + "z" * 36,
    "AWS access key id": "AKIA" + "ABCDEFGHIJKLMNOP",
    "private key": "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
}


@pytest.mark.parametrize("kind", sorted(FAKE))
def test_each_kind_of_credential_is_found(kind: str) -> None:
    text = f"line one\nexport TOKEN={FAKE[kind]}\nline three"
    assert list(check_secrets.find_secrets(text)) == [(2, kind)]
    assert list(check_secrets.find_secrets(text + f"\nexample {FAKE[kind]}  # {check_secrets.ALLOW}")) == [(2, kind)]


def test_things_that_only_look_alike_are_not_found() -> None:
    harmless = "asb_not-a-real-key\nsk-short\nhf_xyz\nthe sk-learn library\nAKIA\n-----BEGIN PUBLIC KEY-----"
    assert list(check_secrets.find_secrets(harmless)) == []


def test_a_finding_never_shows_the_credential(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    secret = tmp_path / "settings.env"
    secret.write_text(f"HF_TOKEN={FAKE['Hugging Face token']}\n", encoding="utf-8")
    (tmp_path / "picture.bin").write_bytes(b"\0" + FAKE["Asble API key"].encode())
    assert check_secrets.main([str(secret), str(tmp_path / "picture.bin")]) == 1
    err = capsys.readouterr().err
    assert f"{secret}:1: looks like a Hugging Face token" in err and FAKE["Hugging Face token"] not in err
    assert "picture.bin" not in err  # binary files are skipped


def test_the_tracked_files_hold_no_credentials() -> None:
    if not (ROOT / ".git").exists() or shutil.which("git") is None:
        pytest.skip("not a git checkout")
    result = subprocess.run(["python3", str(ROOT / "scripts" / "check_secrets.py"), "--all"], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_the_hook_refuses_the_commit(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "check_secrets.py", repo / "scripts")
    shutil.copytree(ROOT / ".githooks", repo / ".githooks")

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                               "-c", "core.hooksPath=.githooks", "-c", "commit.gpgsign=false", *args],
                              cwd=repo, capture_output=True, text=True, check=False)

    assert git("init", "-q").returncode == 0
    (repo / "notes.txt").write_text("first line\nsecond line\n", encoding="utf-8")
    assert git("add", ".").returncode == 0
    assert git("commit", "-q", "-m", "clean").returncode == 0  # nothing to find
    (repo / "notes.txt").write_text(f"first line\nsecond line\nkey {FAKE['Asble API key']}\n", encoding="utf-8")
    git("add", "notes.txt")
    refused = git("commit", "-q", "-m", "with a key")
    assert refused.returncode != 0
    assert "notes.txt:3: looks like an Asble API key" in refused.stderr and FAKE["Asble API key"] not in refused.stderr
    assert git("log", "--oneline").stdout.count("\n") == 1  # the commit was not made
