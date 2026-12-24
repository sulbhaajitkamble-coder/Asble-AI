#!/usr/bin/env python3
"""Refuse to commit API keys, tokens and private keys.

    python scripts/check_secrets.py            # the lines added in the staged changes (the pre-commit hook)
    python scripts/check_secrets.py --all      # every file git tracks
    python scripts/check_secrets.py FILE ...   # these files

It looks for the shapes of real credentials: Asble API keys, Hugging Face, OpenAI, Anthropic and
GitHub tokens, AWS access key ids and private key blocks.  A finding names the file, the line and
the kind of credential, never the credential itself.  Exit status 1 when something is found.

To turn the hook on in a copy of the repository:  git config core.hooksPath .githooks

A line that must hold such a string on purpose (a documented example that is not a real key) can
end with the marker ``secret-scan: allow``.  Never use it for a real key: revoke the key instead.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

ALLOW = "secret-scan: allow"
PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Asble API key", re.compile(r"\basb_[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("OpenAI-style API key", re.compile(r"\bsk-(?!ant-)(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY(?: BLOCK)?-----")),
)
MAX_FILE_BYTES = 5 * 1024 * 1024


def find_secrets(text: str) -> Iterator[tuple[int, str]]:
    """``(line number, kind)`` for every line of ``text`` that holds a credential."""
    for number, line in enumerate(text.splitlines(), 1):
        if ALLOW in line:
            continue
        for kind, pattern in PATTERNS:
            if pattern.search(line):
                yield number, kind
                break


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True, encoding="utf-8",
                          errors="replace").stdout


def staged_additions() -> Iterator[tuple[str, int, str]]:
    """``(file, line number, line)`` for every line the staged changes add."""
    diff = _git("diff", "--cached", "--no-color", "--unified=0", "--diff-filter=ACMR", "--no-ext-diff")
    path, number = "", 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else line[4:]
        elif line.startswith("@@"):
            match = re.search(r"\+(\d+)", line)
            number = int(match.group(1)) if match else 0
        elif line.startswith("+") and not line.startswith("+++"):
            yield path, number, line[1:]
            number += 1


def _read(path: Path) -> str | None:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None  # binary
    return data.decode("utf-8", errors="replace")


def scan_files(paths: Iterable[Path]) -> list[tuple[str, int, str]]:
    found = []
    for path in paths:
        text = _read(path)
        if text is not None:
            found += [(str(path), number, kind) for number, kind in find_secrets(text)]
    return found


def scan_staged() -> list[tuple[str, int, str]]:
    found = []
    for path, number, line in staged_additions():
        for _n, kind in find_secrets(line):
            found.append((path, number, kind))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--all", action="store_true", help="every file git tracks")
    args = parser.parse_args(argv)
    if args.all:
        root = Path(_git("rev-parse", "--show-toplevel").strip())
        found = scan_files(root / name for name in _git("ls-files", "-z").split("\0") if name)
    elif args.paths:
        found = scan_files(args.paths)
    else:
        found = scan_staged()
    for path, number, kind in found:
        print(f"{path}:{number}: looks like {'an' if kind[0] in 'AEIOU' else 'a'} {kind}", file=sys.stderr)
    if found:
        print(f"\n{len(found)} line{'' if len(found) == 1 else 's'} with what looks like a credential; nothing was "
              "committed. Take the credential out (and revoke it if it was real). A documented example that is not "
              f"a real key can end with '{ALLOW}'.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
