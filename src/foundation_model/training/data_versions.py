"""The data a training run used: ``datasets.json`` in the run directory.

Before an approved run loads a model, the trainer checks that every data file matches the sha256
its reviewed manifest records, then writes here each manifest's name and version, the manifest's
own sha256 and each file's hash and size (:meth:`DatasetManifest.version_record`).  When the run is
resumed, the data must be the same as when it started: the run fast-forwards its fixed order of
examples to where it stopped, and a changed file would put other examples there.  Only the files'
contents and the mixture weights count; a moved directory or an edited licence note is the same
data.  This module only reads and writes JSON, so the status commands can use it without torch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from foundation_model.core.errors import DatasetError
from foundation_model.core.metadata import utc_now_iso

__all__ = ["DATASETS_FILE", "data_changes", "dataset_labels", "read_datasets", "record_datasets"]

DATASETS_FILE = "datasets.json"


def _content(record: dict[str, Any] | None) -> list[tuple[str, str]]:
    return sorted((str(f.get("path")), str(f.get("sha256"))) for f in (record or {}).get("files", []))


def data_changes(recorded: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """How the data of ``current`` differs from that of ``recorded`` (both as ``Trainer._dataset_versions``
    gives them).  Only the files' contents and the mixture weights count: a moved directory or an edited
    licence note is the same data."""
    changes = []
    old, new = recorded.get("train") or [], current.get("train") or []
    if len(old) != len(new):
        changes.append(f"{len(old)} training dataset(s) then, {len(new)} now")
    for before, now in zip(old, new, strict=False):  # a different count is reported just above
        if _content(before) != _content(now):
            changes.append(f"the files of training dataset {now.get('name')!r} differ from those recorded")
        if float(before.get("weight", 1.0)) != float(now.get("weight", 1.0)):
            changes.append(f"the weight of training dataset {now.get('name')!r} changed")
    if _content(recorded.get("validation")) != _content(current.get("validation")):
        changes.append("the validation data differs from that recorded")
    return changes


def record_datasets(out_dir: Path, versions: dict[str, Any], *, resuming: bool) -> None:
    """Write the run's ``datasets.json``; when the run resumes, refuse data that changed since it started.

    A run resumed without the file (one from before this record existed) gets one written now."""
    path = out_dir / DATASETS_FILE
    if resuming and path.is_file():
        try:
            recorded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DatasetError(f"{path} cannot be read ({exc}); it records the data this run started with") from exc
        changes = data_changes(recorded if isinstance(recorded, dict) else {}, versions)
        if changes:
            raise DatasetError("the data changed since this run started, so it cannot be resumed on it: "
                               + "; ".join(changes) + ". To train on the new data, start a new run (a new output_dir)")
        return
    payload = {"note": "the data this run trained and evaluated on; resuming the run is refused if it changes",
               "recorded_at": utc_now_iso(), **versions}
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    part.replace(path)


def dataset_labels(versions: dict[str, Any]) -> list[str]:
    """``["train: NAME VERSION", ..., "validation: NAME VERSION"]`` for summaries and status lines."""
    def label(record: dict[str, Any]) -> str:
        return " ".join(part for part in (str(record.get("name") or "?"), str(record.get("version") or "")) if part)

    labels = [f"train: {label(r)}" for r in versions.get("train") or []]
    if versions.get("validation"):
        labels.append(f"validation: {label(versions['validation'])}")
    return labels


def read_datasets(run_dir: Path) -> dict[str, Any] | None:
    """The run's ``datasets.json``, or None when it has none or it cannot be read."""
    try:
        data = json.loads((run_dir / DATASETS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
