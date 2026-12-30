"""datasets.json: what a run records about its data, and when a resume is refused (no torch needed)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from foundation_model.core.errors import DatasetError
from foundation_model.training.data_versions import (
    DATASETS_FILE,
    data_changes,
    dataset_labels,
    read_datasets,
    record_datasets,
)


def _versions() -> dict:
    def record(name: str, path: str, digest: str) -> dict:
        return {"manifest": f"/data/{name}.manifest.yaml", "manifest_sha256": "m" * 64, "name": name, "version": "v1",
                "files": [{"path": path, "sha256": digest, "bytes": 10, "num_records": 2}]}

    return {"train": [{"weight": 1.0, **record("chat-train", "train.jsonl", "a" * 64)}],
            "validation": record("chat-validation", "validation.jsonl", "b" * 64)}


def test_a_fresh_run_writes_its_data_and_a_resume_on_the_same_data_passes(tmp_path: Path):
    versions = _versions()
    record_datasets(tmp_path, versions, resuming=False)
    written = json.loads((tmp_path / DATASETS_FILE).read_text(encoding="utf-8"))
    assert written["train"] == versions["train"] and written["validation"] == versions["validation"]
    assert written["recorded_at"] and not (tmp_path / (DATASETS_FILE + ".part")).exists()
    # The same data moved to another folder, with an edited manifest and version label: still the same data.
    moved = copy.deepcopy(versions)
    moved["train"][0].update(manifest="/elsewhere/chat-train.manifest.yaml", manifest_sha256="n" * 64, version="v1b")
    record_datasets(tmp_path, moved, resuming=True)
    assert json.loads((tmp_path / DATASETS_FILE).read_text(encoding="utf-8")) == written  # left as recorded


@pytest.mark.parametrize("change, reason", [
    (lambda v: v["train"][0]["files"][0].update(sha256="c" * 64), "files of training dataset 'chat-train' differ"),
    (lambda v: v["train"][0].update(weight=2.0), "weight of training dataset 'chat-train' changed"),
    (lambda v: v["validation"]["files"][0].update(sha256="d" * 64), "validation data differs"),
    (lambda v: v["train"].append(copy.deepcopy(v["train"][0])), "1 training dataset(s) then, 2 now"),
    (lambda v: v.update(validation=None), "validation data differs"),
])
def test_a_resume_on_changed_data_is_refused_and_says_what_changed(tmp_path: Path, change, reason):
    record_datasets(tmp_path, _versions(), resuming=False)
    changed = _versions()
    change(changed)
    assert reason in "; ".join(data_changes(_versions(), changed))
    with pytest.raises(DatasetError, match="the data changed since this run started") as excinfo:
        record_datasets(tmp_path, changed, resuming=True)
    assert reason in str(excinfo.value) and "start a new run" in str(excinfo.value)
    # A fresh start (no checkpoint to resume) records the new data instead.
    record_datasets(tmp_path, changed, resuming=False)
    assert (read_datasets(tmp_path) or {})["train"] == changed["train"]


def test_a_resumed_run_without_a_record_gets_one_and_an_unreadable_record_is_refused(tmp_path: Path):
    record_datasets(tmp_path, _versions(), resuming=True)  # a run from before datasets.json existed
    assert (read_datasets(tmp_path) or {})["validation"]["name"] == "chat-validation"
    (tmp_path / DATASETS_FILE).write_text("{not json", encoding="utf-8")
    assert read_datasets(tmp_path) is None
    with pytest.raises(DatasetError, match="cannot be read"):
        record_datasets(tmp_path, _versions(), resuming=True)
    (tmp_path / DATASETS_FILE).write_text("[1, 2]", encoding="utf-8")
    assert read_datasets(tmp_path) is None and read_datasets(tmp_path / "missing") is None


def test_labels_name_each_dataset_and_its_version():
    assert dataset_labels(_versions()) == ["train: chat-train v1", "validation: chat-validation v1"]
    unnamed = {"train": [{"files": []}], "validation": None}
    assert dataset_labels(unnamed) == ["train: ?"] and dataset_labels({}) == []
