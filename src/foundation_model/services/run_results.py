"""Measured results of training runs, read from the evaluation reports that name them.

Read-only: nothing here measures, estimates or changes anything.  The evaluation tools write one
JSON report per measurement (``fm eval tasks``, ``fm eval replies``, ``scripts/eval_chat_checks.py``),
and each records the model it measured: the base checkpoint and, for an adapter, the adapter's
checkpoint inside its run (``artifacts/runs/<run>/checkpoints/<checkpoint>``).  So a report
belongs to a run when that path names one of the run's checkpoints.

A run's figures are shown beside the same measurement of the model it started from: for an
adapter, the base model measured with no adapter; for a model trained from scratch, its own
step-0 checkpoint.  Two reports count as the same measurement only when they used the same test
or records file (by SHA-256), the same number of questions, the same decoding settings (system
prompt and instruction included), the same thinking setting and the same precision.  A model
measured on an int8 or int4 copy (``model.quantization``) is its own measurement, shown on a line
of its own and paired with the same copy measured without the adapter.  When no such report
exists, no "before" figure is shown: nothing is filled in.

Reports also record how bf16 products were computed (``environment.bf16_math``: ``native`` or
``fp32``), which depends on the CPU, and a machine can move to another CPU between two
measurements.  A "before" computed the same way is preferred.  When only one computed the other
way exists, it is shown with a note, since part of the change can come from the math.  A report
that did not record it (made before 26 December 2026) matches either.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

__all__ = ["load_measurements", "report_dirs", "run_results"]

_ORDER = {"direct answers": 0, "step by step": 1, "task questions": 2, "plain-worded arithmetic": 3}
_MATH = {"native": "native bf16 products", "fp32": "float32 blocks"}


def report_dirs(run_dirs: Iterable[Path], extra: Iterable[Path] = ()) -> list[Path]:
    """The ``reports`` folders beside the runs' ``runs`` folders (``artifacts/reports``), then ``extra``."""
    found: list[Path] = []
    for path in [Path(d).parent.parent / "reports" for d in run_dirs] + [Path(p) for p in extra]:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in found:
            found.append(resolved)
    return found


def _parts(path: Any) -> tuple[str, ...]:
    return tuple(p for p in re.split(r"[\\/]+", str(path)) if p not in ("", ".")) if path else ()


def _path_key(path: Any) -> tuple[str, ...]:
    """A recorded path, compared from its ``artifacts`` folder on (reports record relative paths)."""
    parts = _parts(path)
    if "artifacts" in parts:
        parts = parts[len(parts) - 1 - parts[::-1].index("artifacts"):]
    return parts


def _run_checkpoint(path: Any) -> tuple[str, str] | None:
    parts = _parts(path)
    for i in range(len(parts) - 2):
        if parts[i + 1] == "checkpoints":
            return parts[i], parts[i + 2]
    return None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _thinking(value: Any) -> str:
    # Reports of models without a thinking mode record None or "none"; both mean the same.
    text = "" if value is None else str(value).strip().lower()
    return "" if text in ("", "none") else text


def _math(data: dict[str, Any]) -> str | None:
    value = _dict(data.get("environment")).get("bf16_math")
    return value if value in _MATH else None


def _accuracy(block: Any) -> dict[str, Any] | None:
    if not isinstance(block, dict):
        return None
    n, correct = block.get("n"), block.get("correct")
    if isinstance(n, bool) or isinstance(correct, bool) or not isinstance(n, int) or not isinstance(correct, int) or n <= 0:
        return None
    figure: dict[str, Any] = {"n": n, "correct": correct, "accuracy": correct / n}
    if isinstance(block.get("ci95"), list):
        figure["ci95"] = block["ci95"]
    return figure


def _measurement(path: Path, data: dict[str, Any], name: str | None = None) -> dict[str, Any] | None:
    model = _dict(data.get("model"))
    adapter = _dict(model.get("adapter"))
    kind = str(data.get("report") or "")
    entry: dict[str, Any] = {"file": name or path.name, "path": str(path), "created_at": str(data.get("created_at") or ""),
                             "checkpoint": model.get("checkpoint"), "weights_sha256": model.get("weights_sha256"),
                             "adapter": adapter.get("path"), "bf16_math": _math(data)}
    named = _run_checkpoint(adapter.get("path")) if adapter.get("path") else _run_checkpoint(model.get("checkpoint"))
    entry["run"], entry["run_checkpoint"] = named if named else (None, None)
    dtype = str(model.get("dtype") or "")
    if kind.startswith("verified-answer evaluation"):
        test = _dict(data.get("test_file"))
        decoding = _dict(data.get("decoding"))
        figure = _accuracy(data.get("overall"))
        if figure is None or not test.get("sha256"):
            return None
        mode = decoding.get("mode")
        entry["label"] = {"direct": "direct answers", "reasoning": "step by step"}.get(str(mode), "task questions")
        entry["kind"] = "accuracy"
        entry["key"] = _digest(["tasks", decoding, test.get("sha256"), test.get("records_used"),
                                _thinking(data.get("thinking")), dtype])
    elif kind.startswith("likelihood of recorded assistant replies"):
        records = _dict(data.get("records_file"))
        nll = data.get("nll_per_token")
        if not records.get("sha256") or isinstance(nll, bool) or not isinstance(nll, (int, float)):
            return None
        entry["label"] = f"drift, {Path(str(records.get('path') or 'replies')).parent.name or 'replies'}"
        entry["kind"] = "nll"
        figure = {"nll_per_token": float(nll), "records": data.get("records"), "reply_tokens": data.get("reply_tokens")}
        entry["key"] = _digest(["replies", records.get("sha256"), dtype])
    elif kind.startswith("chat checks"):
        plain = _dict(data.get("plain_arithmetic_test"))
        test = _dict(plain.get("test_file"))
        figure = _accuracy(plain.get("overall"))
        if figure is None or not test.get("sha256"):
            return None  # the other chat checks are read by a person, not scored
        entry["label"] = "plain-worded arithmetic"
        entry["kind"] = "accuracy"
        entry["key"] = _digest(["plain", test.get("sha256"), plain.get("per_task"), plain.get("scoring"),
                                data.get("system_prompt"), _thinking(data.get("thinking")), dtype])
    else:
        return None
    quantization = _dict(model.get("quantization"))
    entry["measure"] = entry["label"]
    entry["precision"] = str(quantization.get("method") or "") or None
    if entry["precision"]:  # an int8 or int4 copy: never the same measurement as the model at its own precision
        entry["key"] = _digest([entry["key"], quantization])
        entry["label"] = f"{entry['label']}, {entry['precision']} copy"
    entry["figure"] = figure
    return entry


def load_measurements(dirs: Iterable[Path]) -> list[dict[str, Any]]:
    """Every readable evaluation report in ``dirs`` and in their folders one level down (a run's
    reports are often kept together, as ``artifacts/reports/run5/``), reduced to what it measured;
    other files are skipped.  A report's ``file`` is its path from the folder it was found in."""
    found: list[dict[str, Any]] = []
    for folder in dirs:
        try:
            files = sorted(Path(folder).glob("*.json")) + sorted(Path(folder).glob("*/*.json"))
        except OSError:
            continue
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            name = path.relative_to(folder).as_posix()
            entry = _measurement(path, data, name) if isinstance(data, dict) else None
            if entry is not None:
                found.append(entry)
    return found


def _newest(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    return max(entries, key=lambda e: (e["created_at"], e["file"])) if entries else None


def _closest(m: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest of ``candidates`` computed with the same bf16 math as ``m``, else the newest of them."""
    same = [b for b in candidates if not (b["bf16_math"] and m["bf16_math"]) or b["bf16_math"] == m["bf16_math"]]
    return _newest(same) or _newest(candidates)


def _before(m: dict[str, Any], measurements: list[dict[str, Any]], run: dict[str, Any]) -> dict[str, Any] | None:
    if m["adapter"]:
        def same_base(b: dict[str, Any]) -> bool:
            if b["adapter"] or b["run"] or not b["checkpoint"] or _path_key(b["checkpoint"]) != _path_key(m["checkpoint"]):
                return False
            return not (b["weights_sha256"] and m["weights_sha256"]) or b["weights_sha256"] == m["weights_sha256"]
        return _closest(m, [b for b in measurements if b["key"] == m["key"] and same_base(b)])
    original = run.get("original_checkpoint")
    if not original or original == m["run_checkpoint"]:
        return None
    return _closest(m, [b for b in measurements if b["key"] == m["key"] and b["run"] == m["run"]
                        and b["run_checkpoint"] == original and not b["adapter"]])


def run_results(run: dict[str, Any], measurements: list[dict[str, Any]]) -> dict[str, Any]:
    """The measured results of one run (a :func:`run_report` dict), at its best checkpoint if
    that was measured, else at its most recently measured one."""
    own = [m for m in measurements if m["run"] == run["run_id"]]
    if not own:
        return {"checkpoint": None, "measurements": [],
                "note": "no evaluation report names a checkpoint of this run"}
    measured = {m["run_checkpoint"] for m in own}
    best = run.get("best_checkpoint")
    checkpoint = best if best in measured else (_newest(own) or own[0])["run_checkpoint"]
    latest: dict[str, dict[str, Any]] = {}
    for m in own:
        if m["run_checkpoint"] == checkpoint and (m["key"] not in latest or
                                                  (m["created_at"], m["file"]) > (latest[m["key"]]["created_at"],
                                                                                 latest[m["key"]]["file"])):
            latest[m["key"]] = m
    rows = []
    for m in sorted(latest.values(), key=lambda e: (_ORDER.get(e["measure"], 9), e["measure"], e["precision"] or "")):
        before = _before(m, measurements, run)
        row: dict[str, Any] = {"measurement": m["label"], "precision": m["precision"], "kind": m["kind"],
                               "result": m["figure"], "file": m["file"],
                               "before": before["figure"] if before else None,
                               "before_file": before["file"] if before else None,
                               "before_model": (Path(str(before["checkpoint"])).name if m["adapter"] else
                                                before["run_checkpoint"]) if before else None,
                               "bf16_math": m["bf16_math"], "before_bf16_math": before["bf16_math"] if before else None}
        if before and before["bf16_math"] and m["bf16_math"] and before["bf16_math"] != m["bf16_math"]:
            row["note"] = (f"measured with {_MATH[m['bf16_math']]}, the model before with "
                           f"{_MATH[before['bf16_math']]}: part of the change can come from that")
        if before and m["kind"] == "accuracy":
            row["change_points"] = round(100 * (m["figure"]["accuracy"] - before["figure"]["accuracy"]), 2)
        elif before and m["kind"] == "nll" and before["figure"]["nll_per_token"] > 0:
            base = before["figure"]["nll_per_token"]
            row["change_relative"] = round((m["figure"]["nll_per_token"] - base) / base, 4)
        rows.append(row)
    return {"checkpoint": checkpoint, "measurements": rows}
