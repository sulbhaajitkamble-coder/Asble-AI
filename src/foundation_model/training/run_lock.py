"""One training run at a time.

While it trains, a trainer holds ``run.lock`` in its run directory: a small JSON record of its
process (its id and, on Linux, its start time, so that a reused id is not mistaken for it), the
host, the run id and the configuration's SHA-256.  The file is created exclusively, so two
trainers can never hold the same run.  Before it takes the lock, a trainer looks for any other
active run and refuses to start while there is one.  When it stops, however it stops, it writes
``run.ended`` and removes the lock.

A run counts as *active* when:

* its ``run.lock`` names a live process on this host, or one that cannot be checked from here
  (another host, Windows, or a lock that cannot be read).  A lock whose process has exited is
  stale and does not count;
* or, for a run started before run locks existed (it has neither ``run.lock`` nor
  ``run.ended``), when it has no ``training_summary.json`` yet and its ``metrics.jsonl``
  changed in the last ten minutes.

Nothing here starts, resumes or changes training.
:meth:`foundation_model.training.trainer.Trainer.run` checks for active runs before the approval
gate counts a run, and takes the lock once the gate has granted it; ``fm train status`` and
``asble train status`` only read it.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import socket
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from foundation_model.core.errors import TrainingLockedError

__all__ = ["ACTIVE_SECONDS", "ENDED_FILE", "LOCK_FILE", "RunActiveError", "active_runs", "find_run_dirs",
           "hold_run_lock", "holder_alive", "refuse_if_active", "run_activity"]

LOCK_FILE = "run.lock"
ENDED_FILE = "run.ended"
ACTIVE_SECONDS = 600  # a run without a lock counts as active while its metrics changed this recently
NOT_STARTED = "No training has been started."


class RunActiveError(TrainingLockedError):
    """This run, or another one, is already training: nothing was started."""


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def find_run_dirs(extra: Iterable[Path] = ()) -> list[Path]:
    """Run directories under ``extra``, ``$ASBLE_RUNS_DIR``, ``./artifacts/runs`` and the
    repository's own ``artifacts/runs``: those holding metrics, a summary or a lock."""
    roots = [Path(p) for p in extra]
    if os.environ.get("ASBLE_RUNS_DIR"):
        roots.append(Path(os.environ["ASBLE_RUNS_DIR"]).expanduser())
    roots.append(Path.cwd() / "artifacts" / "runs")
    roots.append(Path(__file__).resolve().parents[3] / "artifacts" / "runs")
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        try:
            children = sorted(resolved.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_dir() and any((child / name).exists()
                                      for name in ("metrics.jsonl", "training_summary.json", LOCK_FILE)):
                found.append(child)
    return found


# ------------------------------------------------------------------------------ the holder's process
def _process_start(pid: int) -> str | None:
    """When the process started, in clock ticks since boot (Linux only; None elsewhere)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    fields = stat.rsplit(")", 1)[-1].split()  # the fields after the command name, from field 3 on
    return fields[19] if len(fields) > 19 else None  # field 22: starttime


def _pid_alive(pid: int) -> bool | None:
    """True if a process with this id exists, False if none does, None if it cannot be told."""
    if pid <= 0:
        return False
    if os.name == "nt":  # os.kill(pid, 0) would end the process there
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # it exists, and belongs to another user
    except OSError:
        return None
    return True


def holder_alive(lock: dict[str, Any]) -> bool | None:
    """Whether the process that wrote ``lock`` still runs: True; False (the lock is stale); or
    None, when it cannot be told from here (another host, Windows, an unreadable process id)."""
    if lock.get("host") != socket.gethostname():
        return None
    try:
        pid = int(lock.get("pid"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    alive = _pid_alive(pid)
    if alive and lock.get("process_start"):
        started = _process_start(pid)
        if started is not None and started != str(lock["process_start"]):
            return False  # the id now belongs to another process
    return alive


# ------------------------------------------------------------------------------ is a run active?
def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def run_activity(run_dir: Path, *, now: float | None = None) -> dict[str, Any] | None:
    """Why the run in ``run_dir`` counts as active (``run_id``, ``path``, ``lock``, ``pid``,
    ``because``), or None if it does not."""
    run_dir = Path(run_dir)
    lock_path = run_dir / LOCK_FILE
    if lock_path.exists():
        lock = _read_json(lock_path)
        if lock is None:
            return {"run_id": run_dir.name, "path": str(run_dir), "lock": str(lock_path), "pid": None,
                    "because": f"{lock_path} exists and cannot be read"}
        alive = holder_alive(lock)
        if alive is False:
            return None  # stale: the process that held it has exited
        holder = f"process {lock.get('pid')} on {lock.get('host')} has held its lock since {lock.get('acquired_at')}"
        return {"run_id": str(lock.get("run_id") or run_dir.name), "path": str(run_dir), "lock": str(lock_path),
                "pid": lock.get("pid"), "because": holder if alive else holder + " (that cannot be checked from here)"}
    if (run_dir / ENDED_FILE).exists() or (run_dir / "training_summary.json").exists():
        return None
    try:
        changed = (run_dir / "metrics.jsonl").stat().st_mtime
    except OSError:
        return None
    age = (time.time() if now is None else now) - changed
    if age >= ACTIVE_SECONDS:
        return None
    return {"run_id": run_dir.name, "path": str(run_dir), "lock": None, "pid": None,
            "because": f"it has no summary yet and its metrics changed {max(age, 0.0):.0f} s ago "
                       "(it was started before run locks existed)"}


def active_runs(run_dirs: Iterable[Path]) -> list[dict[str, Any]]:
    """The active runs among ``run_dirs`` (each directory once)."""
    found: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for run_dir in run_dirs:
        key = Path(run_dir).resolve()
        if key in seen:
            continue
        seen.add(key)
        activity = run_activity(Path(run_dir))
        if activity is not None:
            found.append(activity)
    return found


def _refusal(headline: str, activity: dict[str, Any]) -> str:
    if activity.get("lock"):
        hint = (f"If that trainer has stopped and `fm train status` still shows the run as active, its lock is "
                f"stale: check that no trainer runs, then delete {activity['lock']}.")
    else:
        hint = ("It counts as active until it writes training_summary.json, or until its metrics have not changed "
                f"for {ACTIVE_SECONDS // 60} minutes.")
    return "\n".join((f"TRAINING REFUSED: {headline} One training run at a time.", hint, NOT_STARTED))


def refuse_if_active(run_dir: Path, *, search: Iterable[Path] = ()) -> None:
    """Raise :class:`RunActiveError` if the run in ``run_dir``, or any other run that can be found
    (next to it, in ``search`` and in the usual places), is active.  Reads only."""
    run_dir = Path(run_dir)
    own = run_activity(run_dir)
    if own is not None:
        raise RunActiveError(_refusal(f"run {own['run_id']} is already training ({own['because']}).", own))
    here = run_dir.resolve()
    others = [a for a in active_runs(find_run_dirs([run_dir.parent, *search])) if Path(a["path"]).resolve() != here]
    if others:
        names = ", ".join(a["run_id"] for a in others)
        raise RunActiveError(_refusal(f"another training run is active: {names} ({others[0]['because']}).", others[0]))


@contextlib.contextmanager
def hold_run_lock(run_dir: Path, *, run_id: str, config_sha256: str,
                  search: Iterable[Path] = ()) -> Iterator[dict[str, Any]]:
    """Hold ``run_dir``'s lock while the block runs.

    Refuses with :class:`RunActiveError`, creating nothing, while this run or another one is
    active.  On leaving the block, whether it returns or raises, writes ``run.ended`` and removes
    the lock (only if it is still this process's).
    """
    run_dir = Path(run_dir)
    refuse_if_active(run_dir, search=search)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / LOCK_FILE
    stale = _read_json(lock_path) if lock_path.exists() else None
    if stale is not None and holder_alive(stale) is False and _read_json(lock_path) == stale:
        lock_path.unlink(missing_ok=True)  # its process has exited (refuse_if_active saw it too)
    pid = os.getpid()
    record = {"run_id": run_id, "config_sha256": config_sha256, "pid": pid, "process_start": _process_start(pid),
              "host": socket.gethostname(), "acquired_at": _now_iso()}
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        activity = run_activity(run_dir) or {"lock": str(lock_path)}
        raise RunActiveError(_refusal(f"run {run_id} was started by another process at the same time.",
                                      activity)) from None
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(record, indent=2) + "\n")
    try:
        yield record
    finally:
        try:
            (run_dir / ENDED_FILE).write_text(json.dumps({**record, "ended_at": _now_iso()}, indent=2) + "\n",
                                              encoding="utf-8")
        except OSError:
            pass  # the lock is still removed below
        current = _read_json(lock_path)
        if current is not None and current.get("pid") == pid and current.get("acquired_at") == record["acquired_at"]:
            lock_path.unlink(missing_ok=True)
