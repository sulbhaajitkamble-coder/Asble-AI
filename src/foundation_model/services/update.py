"""``asble update``: update the code of an Asble that the Linux installer installed, after showing what changes.

The installer (install.sh, which runs deploy/install_vps.sh) keeps a git checkout of Asble's code in
PREFIX/src and installs it into PREFIX/venv.  An update:

1. downloads the newest version from the checkout's origin (``git fetch``), changing nothing else;
2. shows what changes: the commits, how many files and lines, and whether the dependencies change;
3. once the owner agrees, moves the checkout forward (fast-forward only), records the version it
   replaced in ``refs/asble/previous`` and runs the new version's installer.  The installer installs
   the code, keeps every model, adapter, setting, API key and conversation, and restarts the
   server when one is installed.

A rollback checks the recorded version out again, swaps the record (so a second rollback goes
forward again) and runs the installer.  install.sh ``--rollback`` uses the same record, so the
two ways can be mixed.

An update runs the new version's installer as root, as the one-command installer does: the code
comes from the origin it was installed from, and nothing is installed before the owner has seen
what changes and agreed (or passed ``--yes``)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from foundation_model.services.paths import PlatformError

__all__ = ["BREAKING_PREFIX", "INSTALL_COMMAND", "MARKER", "PREVIOUS_REF", "Commit", "Installation", "Plan",
           "UpdateError", "apply", "describe", "find_installation", "is_breaking", "plan_reinstall", "plan_rollback",
           "plan_update", "require_model", "require_write_access", "run_installer"]

MARKER = ".installed-by-asble-install-vps"  # written by install.sh and deploy/install_vps.sh into PREFIX
PREVIOUS_REF = "refs/asble/previous"  # the version the last update (or rollback) replaced, as install.sh keeps it
LAUNCHER_TAG = "installed by deploy/install_vps.sh"
INSTALL_COMMAND = "curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash"
SHOWN_COMMITS = 30
BREAKING_PREFIX = "Breaking:"  # how a commit says that it changes what clients may rely on


class UpdateError(PlatformError):
    """An update that cannot be made.  Nothing was changed unless the message says otherwise."""


@dataclass(frozen=True)
class Installation:
    """Where the installer put Asble."""

    prefix: Path
    src: Path
    bin_dir: Path
    branch: str
    origin: str  # where the code comes from, without any user name or password

    @property
    def venv(self) -> Path:
        return self.prefix / "venv"

    @property
    def installer(self) -> Path:
        return self.src / "deploy" / "install_vps.sh"


@dataclass(frozen=True)
class Commit:
    commit: str
    subject: str


@dataclass
class Plan:
    """What an update, a rollback or a reinstall would change, worked out without changing anything."""

    installation: Installation
    action: str  # "update", "rollback" or "reinstall"
    current: str
    target: str
    direction: str = "none"  # "forward" (target is newer), "back" (older) or "none"
    commits: list[Commit] = field(default_factory=list)  # the commits it adds or takes away, newest first
    breaking: list[Commit] = field(default_factory=list)  # of all of them, those that say they break clients
    total_commits: int = 0
    files: int = 0
    insertions: int = 0
    deletions: int = 0
    dependencies_change: bool = False

    @property
    def up_to_date(self) -> bool:
        return self.action == "update" and self.current == self.target

    def to_dict(self) -> dict[str, Any]:
        inst = self.installation
        return {"action": self.action, "prefix": str(inst.prefix), "src": str(inst.src), "branch": inst.branch,
                "origin": inst.origin, "current": self.current, "target": self.target,
                "up_to_date": self.up_to_date, "direction": self.direction,
                "commits": [{"commit": c.commit, "subject": c.subject} for c in self.commits],
                "breaking": [{"commit": c.commit, "subject": c.subject} for c in self.breaking],
                "total_commits": self.total_commits, "files": self.files, "insertions": self.insertions,
                "deletions": self.deletions, "dependencies_change": self.dependencies_change}


# ---------------------------------------------------------------------------------- git
def _git(src: Path, *args: str, timeout: float = 60.0, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run git in the checkout: no prompt for a password (a private origin fails instead), messages
    in English (to read them), and no hooks."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
    command = ["git", "-C", str(src), "-c", "core.hooksPath=/dev/null", *args]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env,
                                stdin=subprocess.DEVNULL, check=False)
    except FileNotFoundError as exc:
        raise UpdateError("git is not installed, and the installer's copy of the code needs it; nothing was "
                          "changed") from exc
    except subprocess.TimeoutExpired as exc:
        raise UpdateError(f"git {args[0]} took longer than {timeout:.0f} s; nothing was changed") from exc
    if check and result.returncode != 0:
        detail = (result.stderr.strip() or result.stdout.strip()).splitlines()
        raise UpdateError(f"git {args[0]} failed in {src}: {detail[-1] if detail else f'exit {result.returncode}'}")
    return result


def _commit(src: Path, ref: str) -> str | None:
    result = _git(src, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False)
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _is_ancestor(src: Path, older: str, newer: str) -> bool:
    result = _git(src, "merge-base", "--is-ancestor", older, newer, check=False)
    if result.returncode not in (0, 1):
        raise UpdateError(f"git could not compare {older[:12]} with {newer[:12]} in {src}")
    return result.returncode == 0


def _without_password(url: str) -> str:
    """The origin's URL without a user name or password in it (an https URL can carry a token)."""
    parts = urlsplit(url)
    if parts.scheme and "@" in parts.netloc:
        return urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[1]))
    return url


def _launcher_dir(prefix: Path, bin_dir: str | Path | None) -> Path:
    """The directory of the installer's ``asble`` command (the installer writes it again)."""
    if bin_dir is not None:
        return Path(bin_dir).expanduser()
    venv = str(prefix / "venv")
    for directory in [*os.environ.get("PATH", "").split(os.pathsep), "/usr/local/bin"]:
        launcher = Path(directory or ".") / "asble"
        try:
            text = launcher.read_text(encoding="utf-8", errors="replace")[:4096]
        except OSError:
            continue
        if LAUNCHER_TAG in text and venv in text:
            return launcher.parent
    return Path("/usr/local/bin")


# ---------------------------------------------------------------------------------- finding the installation
def find_installation(prefix: str | Path | None = None, bin_dir: str | Path | None = None) -> Installation:
    """The installation this program runs from (PREFIX/venv), or the one in ``prefix``."""
    if not sys.platform.startswith("linux"):
        raise UpdateError("asble update works with the Linux installer; on Windows, run the install command again "
                          "(after set ASBLE_ACTION=rollback it goes back instead)")
    if prefix is None:
        running = Path(sys.prefix).resolve()
        if running.name != "venv" or not (running.parent / MARKER).is_file():
            raise UpdateError(f"this copy of Asble was not installed by the Linux installer (it runs from {sys.prefix}): "
                              "update it the way you installed it (for a checkout: git pull, then pip install), "
                              "or name the installation with --prefix")
        root = running.parent
    else:
        root = Path(prefix).expanduser().resolve()
        if not (root / MARKER).is_file():
            raise UpdateError(f"{root} was not set up by Asble's installer (it has no {MARKER}); nothing was changed")
    src = root / "src"
    if (src / ".asble-uploaded").is_file():
        raise UpdateError(f"the code in {src} was sent from another computer by asble vps setup: update it from there, "
                          "by running asble vps setup again on that computer (it sends the code it has); nothing was changed")
    if not (src / ".git").exists() or not (src / "deploy" / "install_vps.sh").is_file():
        raise UpdateError(f"{src} is not the installer's copy of Asble's code; install it with: {INSTALL_COMMAND}")
    branch = _git(src, "symbolic-ref", "--quiet", "--short", "HEAD", check=False).stdout.strip() or "main"
    origin = _git(src, "remote", "get-url", "origin", check=False).stdout.strip()
    if not origin:
        raise UpdateError(f"{src} has no origin to download the newest version from; nothing was changed")
    return Installation(prefix=root, src=src, bin_dir=_launcher_dir(root, bin_dir), branch=branch,
                        origin=_without_password(origin))


def _writable(path: Path) -> bool:
    return os.access(path, os.W_OK | os.X_OK)


def require_write_access(inst: Installation) -> None:
    """The code and the Python environment belong to root: so does updating them."""
    for path in (inst.src / ".git", inst.venv):
        if path.exists() and not _writable(path):
            raise UpdateError(f"{path} belongs to root, so asble update needs root, as the installer did: run it "
                              "with sudo (sudo asble update); nothing was changed")


def _require_clean(inst: Installation) -> None:
    # each line is "XY PATH": two status letters (the first may be a space), a space, the path
    changed = [line for line in _git(inst.src, "status", "--porcelain", "--untracked-files=no").stdout.splitlines()
               if line.strip()]
    if changed:
        files = ", ".join(line[3:] for line in changed[:5])
        raise UpdateError(f"files in {inst.src} were changed ({files}); an update would overwrite them, so nothing "
                          "was changed.  Undo the changes (git -C SRC checkout -- .) or keep a copy, then try again"
                          .replace("SRC", str(inst.src)))


def require_model(inst: Installation) -> None:
    """The installer stops before it installs the command or restarts the server when no model is
    installed (it downloads one only when asked to), so an update needs one."""
    if not (inst.prefix / "model" / "metadata.json").is_file():
        raise UpdateError(f"no model is installed in {inst.prefix / 'model'}, and the installer needs one: run the "
                          f"one-command installer, which downloads it (about 3.1 GB): {INSTALL_COMMAND}")


# ---------------------------------------------------------------------------------- plans
def _compare(plan: Plan) -> Plan:
    """Fill in the commits and files between ``plan.current`` and ``plan.target``."""
    src, current, target = plan.installation.src, plan.current, plan.target
    if current == target:
        return plan
    if _is_ancestor(src, current, target):
        plan.direction, span = "forward", f"{current}..{target}"
    elif _is_ancestor(src, target, current):
        plan.direction, span = "back", f"{target}..{current}"
    else:
        plan.direction, span = "none", ""
    if span:
        plan.total_commits = int(_git(src, "rev-list", "--count", span).stdout.strip() or 0)
        log = _git(src, "log", "--format=%H%x1f%s", span).stdout
        every = [Commit(*line.split("\x1f", 1)) for line in log.splitlines() if "\x1f" in line]
        plan.commits = every[:SHOWN_COMMITS]
        plan.breaking = [c for c in every if is_breaking(c.subject)]
    stat = _git(src, "diff", "--shortstat", current, target).stdout
    for name, pattern in (("files", r"(\d+) files? changed"), ("insertions", r"(\d+) insertions?"),
                          ("deletions", r"(\d+) deletions?")):
        found = re.search(pattern, stat)
        setattr(plan, name, int(found.group(1)) if found else 0)
    names = _git(src, "diff", "--name-only", current, target).stdout.split()
    plan.dependencies_change = "pyproject.toml" in names
    return plan


def is_breaking(subject: str) -> bool:
    """A commit whose subject starts with ``Breaking:`` changes something clients may rely on (the
    versioning policy in docs/API_GUIDE.md)."""
    return subject.strip().lower().startswith(BREAKING_PREFIX.lower())


def plan_update(inst: Installation, *, timeout: float = 120.0) -> Plan:
    """Download the newest version (``git fetch``) and work out what an update changes."""
    _require_clean(inst)
    current = _commit(inst.src, "HEAD")
    if current is None:
        raise UpdateError(f"{inst.src} has no installed version (no commit is checked out)")
    try:
        _git(inst.src, "fetch", "--quiet", "--no-tags", "origin", inst.branch, timeout=timeout)
    except UpdateError as exc:
        raise UpdateError(f"the newest version could not be downloaded from {inst.origin} ({exc}); nothing was "
                          "changed") from exc
    target = _commit(inst.src, "FETCH_HEAD")
    if target is None:
        raise UpdateError(f"{inst.origin} sent no version of the branch {inst.branch}; nothing was changed")
    plan = _compare(Plan(installation=inst, action="update", current=current, target=target))
    if plan.direction == "back":  # the published branch is older than what is installed: nothing to update
        plan.target, plan.direction, plan.commits, plan.total_commits = current, "none", [], 0
        plan.files = plan.insertions = plan.deletions = 0
        plan.dependencies_change = False
    elif plan.direction == "none" and current != target:
        raise UpdateError(f"the published history of {inst.branch} no longer contains the installed version "
                          f"{current[:12]} (it was rewritten), so it cannot be updated step by step; nothing was "
                          f"changed.  Reinstall with: {INSTALL_COMMAND}")
    return plan


def plan_rollback(inst: Installation) -> Plan:
    """Going back to the version the last update replaced (refs/asble/previous)."""
    _require_clean(inst)
    current = _commit(inst.src, "HEAD")
    previous = _commit(inst.src, PREVIOUS_REF)
    if current is None or previous is None:
        raise UpdateError(f"no earlier version is recorded in {inst.src} (one is recorded at each update that changes "
                          "the code); nothing was changed")
    if previous == current:
        raise UpdateError(f"the recorded earlier version is the installed one ({current[:12]}); nothing was changed")
    return _compare(Plan(installation=inst, action="rollback", current=current, target=previous))


def plan_reinstall(inst: Installation) -> Plan:
    """Running the installer again for the installed version (after an update whose installer stopped)."""
    current = _commit(inst.src, "HEAD")
    if current is None:
        raise UpdateError(f"{inst.src} has no installed version (no commit is checked out)")
    return Plan(installation=inst, action="reinstall", current=current, target=current)


def describe(plan: Plan) -> str:
    """What the plan changes, in words for the owner."""
    inst = plan.installation
    lines = [f"Asble installed in {inst.prefix}: version {plan.current[:12]} (branch {inst.branch}, from {inst.origin})"]
    if plan.action == "reinstall":
        lines.append("the installer runs again for this version; the code does not change")
    elif plan.up_to_date:
        lines.append("this is the newest version")
        return "\n".join(lines)
    else:
        if plan.action == "update":
            head = f"newest version: {plan.target[:12]}, {plan.total_commits} commit(s) newer:"
        elif plan.direction == "back":
            head = (f"rolling back to {plan.target[:12]}, the version before the last update; this takes away "
                    f"{plan.total_commits} commit(s):")
        elif plan.direction == "forward":
            head = (f"going forward again to {plan.target[:12]}, the version before the last rollback: "
                    f"{plan.total_commits} commit(s) newer:")
        else:
            head = f"going to the recorded version {plan.target[:12]}, which is on another line of history:"
        lines.append(head)
        lines += [f"  {c.commit[:12]}  {c.subject}" for c in plan.commits]
        if plan.total_commits > len(plan.commits):
            lines.append(f"  ... and {plan.total_commits - len(plan.commits)} older")
        lines.append(f"files: {plan.files} changed, {plan.insertions} line(s) added, {plan.deletions} removed")
        if plan.dependencies_change:
            lines.append("the dependencies change (pyproject.toml): the installer installs them from pypi.org")
        if plan.breaking:
            undone = plan.action == "rollback" and plan.direction == "back"
            lines.append(f"{len(plan.breaking)} of these commit(s) change what clients may rely on (the API, the "
                         "server's settings or a command), so "
                         + ("going back undoes them" if undone else "programs that use the server may need changes")
                         + ": see 'Versions and compatibility' in docs/API_GUIDE.md")
            lines += [f"  {c.commit[:12]}  {c.subject}" for c in plan.breaking]
    lines.append("Every model, adapter, setting, API key and conversation is kept.  The installer checks the installed "
                 "model (it reads it whole) and restarts the server if one is installed.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------- applying a plan
def run_installer(inst: Installation, *, skip_test: bool = False) -> int:
    """The installer of the version now in PREFIX/src, as install.sh runs it (its output is shown)."""
    command = ["bash", str(inst.installer), "--prefix", str(inst.prefix), "--bin-dir", str(inst.bin_dir)]
    if skip_test:
        command.append("--skip-test")
    sys.stdout.flush()
    sys.stderr.flush()
    return subprocess.run(command, stdin=subprocess.DEVNULL, check=False).returncode


def apply(plan: Plan, *, skip_test: bool = False) -> int:
    """Move the checkout to ``plan.target`` (recording what it replaced) and run the installer; the
    installer's exit code.  The caller has shown :func:`describe` and the owner has agreed."""
    inst = plan.installation
    require_model(inst)
    if plan.action != "reinstall":
        _require_clean(inst)
        if _commit(inst.src, "HEAD") != plan.current:
            raise UpdateError(f"the code in {inst.src} changed since the plan was made; nothing was changed")
        if plan.action == "update":
            if plan.up_to_date:
                return 0
            _git(inst.src, "merge", "--ff-only", "--quiet", plan.target)
        else:  # rollback, as install.sh --rollback does it
            _git(inst.src, "checkout", "--quiet", "-B", inst.branch, plan.target)
        _git(inst.src, "update-ref", PREVIOUS_REF, plan.current)
    return run_installer(inst, skip_test=skip_test)
