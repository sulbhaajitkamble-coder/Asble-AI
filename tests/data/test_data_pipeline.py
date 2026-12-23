"""Data-pipeline tests.  All data here is synthetic text written by the tests; nothing is downloaded."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from foundation_model.core.errors import DatasetError, UnsafeOperationError
from foundation_model.data import (
    ContaminationIndex,
    DatasetManifest,
    QualityFilter,
    TokenShard,
    assign_split,
    create_manifest,
    deduplicate,
    pack_documents,
    read_file,
    validate_conversation_record,
    validate_preference_record,
    write_token_shard,
)
from foundation_model.data.download import DOWNLOAD_LOCKED_MESSAGE, download_dataset_file
from foundation_model.data.pipeline import PipelineConfig, prepare_dataset
from foundation_model.tokenizer import ByteLevelTokenizer

LONG_A = ("The monsoon arrives in Kerala in early June and moves north across the subcontinent, "
          "bringing heavy rain to the Western Ghats, filling reservoirs and supporting the kharif crop season "
          "for millions of farmers who depend on timely rainfall for rice, cotton and soybean. "
          "Meteorologists track sea surface temperatures, wind patterns over the Arabian Sea and the position "
          "of the monsoon trough to issue forecasts, while state governments prepare for both droughts and "
          "floods, since a delayed or weak monsoon can reduce harvests and raise food prices across the country.")
LONG_A_EDIT = LONG_A.replace("millions", "crores")  # one-word change in a long text


# ------------------------------------------------------------------ deduplication / filtering / splits


def test_exact_and_near_deduplication() -> None:
    texts = [LONG_A, "  " + LONG_A.upper() + "  ", LONG_A_EDIT, "A completely different sentence about Rust ownership."]
    report = deduplicate(texts, near=True, threshold=0.8)
    assert report.kept == [0, 3]
    assert report.exact_duplicates == {1: 0}
    assert report.near_duplicates[2][0] == 0
    assert report.removed == 2


def test_quality_filter() -> None:
    quality = QualityFilter()
    assert quality.check(LONG_A).keep
    assert quality.check("भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं और लोग मिलजुल कर रहते हैं।").keep
    assert not quality.check("short").keep
    assert not quality.check("buy now " * 60).keep
    assert not quality.check("#$%^&*()!@ " * 30).keep


def test_splits_are_deterministic_and_order_independent() -> None:
    fractions = {"train": 0.9, "validation": 0.1}
    keys = [f"doc-{i}" for i in range(2000)]
    first = {k: assign_split(k, fractions) for k in keys}
    second = {k: assign_split(k, fractions) for k in reversed(keys)}
    assert first == second
    share = sum(v == "validation" for v in first.values()) / len(keys)
    assert 0.07 < share < 0.13


def test_contamination_detection() -> None:
    index = ContaminationIndex([LONG_A], n=13)
    assert index.check("Intro text. " + LONG_A[:200]).contaminated
    assert not index.check("Unrelated text about compilers and type systems in modern programming languages today.").contaminated


def test_packing_and_token_shards(tmp_path: Path) -> None:
    windows = list(pack_documents([[1, 2, 3], [4, 5]], seq_len=3, eos_id=2))
    assert windows == [[1, 2, 3, 2], [2, 4, 5, 2]]
    path = write_token_shard(tmp_path / "s.bin", np.arange(100), vocab_size=320)
    shard = TokenShard(path)
    assert shard.num_windows(9) == 11
    assert shard.window(1, 9).tolist() == list(range(9, 19))
    with pytest.raises(DatasetError, match="vocab"):
        write_token_shard(tmp_path / "bad.bin", [1, 999], vocab_size=320)


def test_record_validators() -> None:
    good = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    assert validate_conversation_record(good) == []
    assert validate_conversation_record({"messages": [{"role": "user", "content": "hi"}]})
    assert validate_preference_record({"prompt": [{"role": "user", "content": "q"}], "chosen": "a", "rejected": "b"}) == []
    assert validate_preference_record({"prompt": [{"role": "user", "content": "q"}], "chosen": "a", "rejected": "a"})


# ------------------------------------------------------------------ manifests & licensing


def test_new_manifest_is_never_authorized(tmp_path: Path) -> None:
    data = tmp_path / "d.jsonl"
    data.write_text('{"text": "hello"}\n', encoding="utf-8")
    manifest = create_manifest("synthetic", [data], root=tmp_path)
    assert manifest.problems() == []
    assert manifest.training_problems()  # licence not reviewed, not authorized
    manifest.save(tmp_path / "m.yaml")
    again = DatasetManifest.load(tmp_path / "m.yaml")
    assert again.files[0].sha256 == manifest.files[0].sha256
    assert [r.text for r in read_file(again.resolve(again.files[0]), "jsonl")] == ["hello"]


def test_remote_manifests_and_entries_rejected(tmp_path: Path) -> None:
    with pytest.raises(UnsafeOperationError):
        DatasetManifest.load("https://example.com/manifest.yaml")
    from foundation_model.core.config import from_dict

    manifest = from_dict(DatasetManifest, {"name": "x", "files": [{"path": "https://example.com/a.jsonl"}]})
    assert any("local paths" in p for p in manifest.problems())


def test_prepare_dataset_refusals(tmp_path: Path) -> None:
    data = tmp_path / "d.jsonl"
    data.write_text('{"text": "hello"}\n', encoding="utf-8")
    manifest = create_manifest("synthetic", [data], root=tmp_path)
    with pytest.raises(UnsafeOperationError):
        prepare_dataset(manifest, ByteLevelTokenizer(), tmp_path / "out")
    with pytest.raises(DatasetError):
        prepare_dataset(manifest, ByteLevelTokenizer(), tmp_path / "out", confirm=True)  # not authorized
    assert not (tmp_path / "out").exists()


def test_prepare_dataset_on_synthetic_fixture(tmp_path: Path) -> None:
    """Exercises the pipeline on six synthetic lines written by this test (not a training dataset)."""
    lines = [LONG_A, LONG_A, LONG_A_EDIT, "tiny", "Rust ownership rules prevent data races at compile time in safe code, "
             "which makes concurrent programs easier to reason about for many developers.", "evaluation item " * 2 + LONG_A[:120]]
    data = tmp_path / "fixture.jsonl"
    data.write_text("".join(json.dumps({"text": t}) + "\n" for t in lines), encoding="utf-8")
    manifest = create_manifest("synthetic-fixture", [data], root=tmp_path)
    manifest.license.spdx, manifest.license.reviewed, manifest.license.reviewed_by = "CC0-1.0", True, "test suite"
    manifest.provenance.source, manifest.provenance.authorized_for_training = "written by the test suite", True
    config = PipelineConfig(split_fractions={"train": 0.5, "validation": 0.5}, contamination_texts=[LONG_A[:150]])
    report = prepare_dataset(manifest, ByteLevelTokenizer(), tmp_path / "out", config, confirm=True)
    assert report.records_read == 6
    assert report.filtered["too_short"] >= 1
    assert report.exact_duplicates + report.near_duplicates + report.contaminated >= 2
    assert sum(report.kept_per_split.values()) >= 1
    saved = json.loads((tmp_path / "out" / "pipeline_report.json").read_text())
    assert saved["records_read"] == 6 and saved["pipeline_config"]["near_threshold"] == 0.8
    for shard in report.shards:
        assert TokenShard(shard).tokens.size > 0


def test_download_is_locked(tmp_path: Path) -> None:
    with pytest.raises(UnsafeOperationError) as info:
        download_dataset_file("https://example.com/data.jsonl", tmp_path / "x.jsonl", expected_sha256="0" * 64,
                              allowed_hosts={"example.com"}, license_acknowledged=True)
    assert str(info.value).startswith(DOWNLOAD_LOCKED_MESSAGE)
    assert not (tmp_path / "x.jsonl").exists()
