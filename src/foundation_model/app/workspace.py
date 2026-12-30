"""Coding mode: one folder that bounds what the chat reads and writes (``asble code FOLDER``).

* **Reading is controlled.**  The model sees only the files you attach with ``/file``, and in coding
  mode only files inside the workspace: no ``..``, no absolute path and no link that leads out of it.
  Files that usually hold secrets (``.env``, private keys, credential files, ``.ssh``, ``.aws``, ...)
  are never attached.  ``/ls`` lists the workspace, and ``/map`` attaches a short map of it: its files,
  line counts and each Python module's classes and functions, read without running anything
  (:mod:`foundation_model.app.project_map`).
* **Writing needs your confirmation.**  ``/code`` names the file and asks before it writes.  In a
  workspace you trusted (``asble workspace trust FOLDER``) a *new* file is written without asking;
  replacing an existing file always shows the change and asks, every time.  Nothing is written
  inside ``.git``.
* **Code is never run by itself.**  The chat has no shell command, and code the model writes is only
  shown, compared (``/diff``) or saved after you say yes: generated code is never executed.  Coding
  mode starts ``git``, for the read-only ``/git status`` and ``/git diff``
  (:mod:`foundation_model.app.git_view`), with the repository's own hooks, filters and diff programs
  switched off; and ``/run NAME`` runs a command that you allowed for the folder in a terminal
  (``asble workspace allow``), word for word, after your yes
  (:mod:`foundation_model.app.workspace_commands`).  Neither the model nor the chat can allow one.
* **Asble's own folder stays out of reach.**  When ASBLE_HOME (settings, keys, conversations and the
  allowed commands) is inside the workspace, nothing in it is listed as readable, attached or written;
  a workspace inside ASBLE_HOME is refused.
* **The model has no access to this computer.**  It sees only what you attach and answers in text.
  With tools on, it can also ask to list, read and search the files inside the workspace
  (:mod:`foundation_model.app.workspace_tools`), within the same limits; each call runs only after
  you say yes.

A workspace must be a project folder: the root of the file system and your home folder are refused,
because they would put everything you own in reach of one attachment.
"""

from __future__ import annotations

import difflib
import fnmatch
import os
import time
from dataclasses import dataclass
from pathlib import Path

__all__ = ["SECRET_DIRS", "SECRET_NAMES", "SKIPPED_DIRS", "Workspace", "WorkspaceError", "file_diff", "trust",
           "trusted_folders", "untrust"]

WORKSPACES_FILE = "workspaces.json"

# Folders /ls does not walk into: version-control data, dependencies and build output.
SKIPPED_DIRS = frozenset({".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".tox", ".nox",
                          ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", "target", ".gradle",
                          ".idea", ".vs"})
# Folders whose files are never read or written in coding mode: they hold keys and logins.
SECRET_DIRS = frozenset({".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".password-store", ".gcloud"})
# File names (lower case, shell patterns) that usually hold secrets.
SECRET_NAMES = (".env", ".env.*", "*.env", ".envrc", ".netrc", "_netrc", ".npmrc", ".pypirc", ".git-credentials",
                ".pgpass", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore", "*.kdbx", "*.ovpn",
                "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "id_rsa_*", "id_ed25519_*", "credentials",
                "credentials.json", "*.tfvars", "*.tfstate", "secrets.json", "secrets.yaml", "secrets.yml",
                "service-account*.json")
# Templates that only show which settings exist.
NOT_SECRET = frozenset({".env.example", ".env.sample", ".env.template", ".env.dist", "example.env", "sample.env"})


class WorkspaceError(ValueError):
    """A path coding mode does not allow; the message says why."""


@dataclass(frozen=True)
class Workspace:
    root: Path
    trusted: bool = False
    home_inside: tuple[str, ...] = ()  # where ASBLE_HOME is inside the workspace (its parts), if it is

    @classmethod
    def open(cls, folder: str | Path, *, home: Path | None = None) -> Workspace:
        """The workspace ``folder`` (resolved); ``home`` is ASBLE_HOME, where trusted folders are kept."""
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise WorkspaceError(f"{root} is not a folder")
        if root == Path(root.anchor) or root == Path.home().resolve():
            raise WorkspaceError(f"{root} is too wide for a workspace (it holds everything else too); "
                                 "choose a project folder")
        home_inside: tuple[str, ...] = ()
        if home is not None:
            own = Path(home).expanduser().resolve()
            if root == own or own in root.parents:
                raise WorkspaceError(f"{root} is Asble's own folder (ASBLE_HOME: settings, keys, conversations) "
                                     "or inside it; choose a project folder")
            if root in own.parents:
                home_inside = own.relative_to(root).parts
        trusted = home is not None and str(root) in trusted_folders(home)
        return cls(root=root, trusted=trusted, home_inside=home_inside)

    # ------------------------------------------------------------------ paths
    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix() or "."

    def resolve(self, given: str | Path) -> Path:
        """``given`` (relative to the workspace, or absolute) as a path inside it, links followed."""
        text = str(given).strip().strip("\"'")
        if not text:
            raise WorkspaceError("give a path inside the workspace")
        candidate = Path(text).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()  # follows links, so one that leads outside is caught here
        if resolved != self.root and self.root not in resolved.parents:
            raise WorkspaceError(f"{text} is outside the workspace {self.root}; coding mode reads and writes only "
                                 "inside it")
        return resolved

    def in_asble_home(self, path: Path) -> bool:
        """True for a path in ASBLE_HOME, when it is inside the workspace."""
        return bool(self.home_inside) and path.relative_to(self.root).parts[:len(self.home_inside)] == self.home_inside

    def is_secret(self, path: Path) -> bool:
        if self.in_asble_home(path):
            return True
        parts = [part.lower() for part in path.relative_to(self.root).parts]
        if any(part in SECRET_DIRS for part in parts[:-1]):
            return True
        name = parts[-1] if parts else ""
        if name in NOT_SECRET or name.endswith(".pub"):  # a public key is meant to be shared
            return False
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in SECRET_NAMES)

    def _refuse_secret(self, path: Path) -> None:
        if self.in_asble_home(path):
            raise WorkspaceError(f"{self.relative(path)} is in Asble's own folder (ASBLE_HOME: settings, keys, "
                                 "conversations and the allowed commands), so coding mode neither reads nor writes it")
        if self.is_secret(path):
            raise WorkspaceError(f"{self.relative(path)} usually holds secrets (keys, tokens, passwords), so coding "
                                 "mode neither reads nor writes it")

    def readable(self, given: str | Path) -> Path:
        """A file that ``/file`` may attach."""
        path = self.resolve(given)
        self._refuse_secret(path)
        if not path.is_file():
            raise WorkspaceError(f"{given} is not a file in the workspace")
        return path

    def writable(self, given: str | Path) -> Path:
        """A file that ``/code`` or ``/save`` may write (after asking)."""
        path = self.resolve(given)
        if path == self.root or path.is_dir():
            raise WorkspaceError(f"{given} is a folder; give a file name")
        if path.exists() and not path.is_file():  # a named pipe or a device: reading what it held would hang
            raise WorkspaceError(f"{given} is not a regular file, so coding mode does not write it")
        if ".git" in path.relative_to(self.root).parts:
            raise WorkspaceError("coding mode does not write inside .git")
        self._refuse_secret(path)
        if not path.parent.is_dir():
            raise WorkspaceError(f"the folder {self.relative(path.parent)} does not exist")
        return path

    # ------------------------------------------------------------------ listing and changes
    def listing(self, given: str = ".", *, limit: int = 200) -> tuple[list[tuple[str, int, bool]], int]:
        """``([(relative path, size, secret), ...] up to limit, how many files there are)``.

        Links to folders are not followed, and dependency, build and version-control folders are
        skipped."""
        start = self.resolve(given or ".")
        if not start.is_dir():
            raise WorkspaceError(f"{given} is not a folder in the workspace")
        rows: list[tuple[str, int, bool]] = []
        total = 0
        for folder, dirs, files in os.walk(start):
            dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS and d.lower() not in SECRET_DIRS)
            for name in sorted(files):
                path = Path(folder) / name
                total += 1
                if len(rows) >= limit:
                    continue
                try:
                    size = path.lstat().st_size
                except OSError:
                    continue
                rows.append((self.relative(path), size, self.is_secret(path)))
        return rows, total

    def diff(self, path: Path, new_text: str, *, limit: int = 400) -> tuple[str, int, int]:
        """``(unified diff, lines added, lines removed)`` from the file as it is to ``new_text``."""
        return file_diff(path, new_text, label=self.relative(path), limit=limit)


def file_diff(path: Path, new_text: str, *, label: str, limit: int = 400) -> tuple[str, int, int]:
    """``(unified diff, lines added, lines removed)`` from ``path`` as it is (or nothing) to ``new_text``."""
    old = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    lines = list(difflib.unified_diff(old.splitlines(keepends=True), new_text.splitlines(keepends=True),
                                      fromfile=f"a/{label}" if path.is_file() else "/dev/null", tofile=f"b/{label}"))
    added = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    shown = "".join(line if line.endswith("\n") else line + "\n" for line in lines[:limit])
    if len(lines) > limit:
        shown += f"... and {len(lines) - limit} more lines of changes\n"
    return shown.rstrip("\n"), added, removed


# ---------------------------------------------------------------------------------- trusted folders
def _trust_file(home: Path) -> Path:
    return Path(home) / WORKSPACES_FILE


def trusted_folders(home: Path) -> dict[str, str]:
    """``{folder: when it was trusted}``."""
    from foundation_model.services.paths import as_dict, read_json

    trusted = as_dict(as_dict(read_json(_trust_file(home), {})).get("trusted"))
    return {str(folder): str(as_dict(record).get("trusted_at", "")) for folder, record in trusted.items()}


def trust(home: Path, folder: str | Path) -> Path:
    """Trust ``folder``: coding mode then writes new files there without asking (replacing still asks)."""
    from foundation_model.services.paths import as_dict, read_json, write_json

    root = Workspace.open(folder).root
    data = as_dict(read_json(_trust_file(home), {}))
    trusted = as_dict(data.get("trusted"))
    trusted[str(root)] = {"trusted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    data["trusted"] = trusted
    Path(home).mkdir(parents=True, exist_ok=True)
    write_json(_trust_file(home), data, private=True)
    return root


def untrust(home: Path, folder: str | Path) -> bool:
    from foundation_model.services.paths import as_dict, read_json, write_json

    data = as_dict(read_json(_trust_file(home), {}))
    trusted = as_dict(data.get("trusted"))
    key = str(Path(folder).expanduser().resolve())
    removed = trusted.pop(key, None) is not None
    if removed:
        data["trusted"] = trusted
        write_json(_trust_file(home), data, private=True)
    return removed
