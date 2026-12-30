"""Likely personal data is found before training, reported without being copied, and the owner decides."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foundation_model.cli import main
from foundation_model.core.errors import DatasetError
from foundation_model.data.manifests import DatasetManifest, create_manifest
from foundation_model.data.personal_data import find_personal_data, record_texts, scan_records
from foundation_model.data.pipeline import prepare_dataset
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

EMAIL = "anna.kowalska@qx7-fixture-mail.de"


@pytest.mark.parametrize(("text", "kinds"), [
    (f"write to {EMAIL} today", {"email": 1}),
    ("mail someone@example.com or x@test.example or y@mail.example.org", {}),  # RFC 2606 example domains
    ("call +44 20 7946 0958 or 999-867-5309, not (212) 555-0147 or +1 212 555 0147", {"phone": 2}),  # 555: fiction
    ("the server at 8.8.8.8 talks to 192.168.1.10 and 127.0.0.1", {"ip_address": 1}),  # only public ones
    ("card 4111 1111 1111 1111, not 1234 5678 9012 3456", {"card_number": 1}),  # Luhn
    ("IBAN DE89 3704 0044 0532 0130 00 and GB82WEST12345698765432, not DE00 1234 5678 9012", {"iban": 2}),
    ("What is 123456789 * 987654321? 121932631112635269. Sort 12, 45, 3. Python 3.10.12, 2024-12-25.", {}),
])
def test_what_is_flagged_and_what_is_not(text: str, kinds: dict[str, int]) -> None:
    assert dict(find_personal_data(text)) == kinds


def test_scans_count_records_and_keep_only_their_ids() -> None:
    records = [{"id": "a", "text": f"Contact: {EMAIL}"},
               {"id": "b", "messages": [{"role": "user", "content": "Call me on +1 415 555 2671 or +1 999 867 5309"}]},
               {"id": "c", "text": "Nothing personal here."}]
    scan = scan_records((r["id"], record_texts(r)) for r in records)
    assert (scan.records, scan.flagged, dict(scan.kinds), scan.examples) == (3, 2, {"email": 1, "phone": 1}, ["a", "b"])
    assert EMAIL not in json.dumps(scan.to_dict())
    assert scan_records(((r["id"], record_texts(r)) for r in records), examples=1).examples == ["a"]


def _manifest(tmp_path: Path, lines: list[str], **provenance: str) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = tmp_path / "corpus.jsonl"
    data.write_text("".join(json.dumps({"text": t}) + "\n" for t in lines), encoding="utf-8")
    manifest = create_manifest("personal-fixture", [data], root=tmp_path)
    manifest.license.spdx, manifest.license.reviewed, manifest.license.reviewed_by = "CC0-1.0", True, "test suite"
    manifest.provenance.source, manifest.provenance.authorized_for_training = "written by the test suite", True
    for key, value in provenance.items():
        setattr(manifest.provenance, key, value)
    manifest.save(tmp_path / "manifest.yaml")
    return tmp_path / "manifest.yaml"


LINES = ["Rust ownership rules prevent data races at compile time in safe code, which helps many developers.",
         f"Please send the signed form back to {EMAIL} before the end of the month, thank you very much.",
         "Photosynthesis turns light, water and carbon dioxide into sugar and oxygen inside green leaves."]


def test_the_manifest_rule_needs_a_reviewer_for_personal_data(tmp_path: Path) -> None:
    manifest = DatasetManifest.load(_manifest(tmp_path, LINES, contains_personal_data="yes"))
    assert any("personal_data_reviewed_by is empty" in p for p in manifest.training_problems())
    assert manifest.personal_data_reviewed() is False
    manifest.provenance.personal_data_reviewed_by = "the owner"
    assert manifest.training_problems() == [] and manifest.personal_data_reviewed() is True
    manifest.provenance.contains_personal_data = "maybe"
    assert any("must be yes, no or unknown" in p for p in manifest.problems())


def test_prepare_stops_before_writing_until_the_owner_has_reviewed(tmp_path: Path) -> None:
    for value in ("unknown", "no"):
        path = _manifest(tmp_path / value, LINES, contains_personal_data=value)
        out = tmp_path / value / "out"
        with pytest.raises(DatasetError, match=rf"1 of 3 records look like .*email 1.*contains_personal_data: {value}"):
            prepare_dataset(DatasetManifest.load(path), load_tokenizer("byte_level"), out, confirm=True)
        assert not out.exists()  # nothing written
        assert main(["data", "prepare", str(path), "--out", str(out), "--confirm"]) != 0
    reviewed = _manifest(tmp_path / "yes", LINES, contains_personal_data="yes", personal_data_reviewed_by="the owner")
    assert main(["data", "prepare", str(reviewed), "--out", str(tmp_path / "yes" / "out"), "--confirm"]) == 0
    report = (tmp_path / "yes" / "out" / "pipeline_report.json").read_text(encoding="utf-8")
    assert json.loads(report)["personal_data"]["kinds"] == {"email": 1} and EMAIL not in report
    clean = _manifest(tmp_path / "clean", [LINES[0], LINES[2]], contains_personal_data="no")
    assert main(["data", "prepare", str(clean), "--out", str(tmp_path / "clean" / "out"), "--confirm"]) == 0


def test_the_command_lists_records_to_review(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _manifest(tmp_path / "a", LINES)
    assert main(["data", "personal-data", str(path)]) == 1
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["flagged_records"] == 1 and data["kinds"] == {"email": 1} and len(data["flagged_record_ids"]) == 1
    assert EMAIL not in captured.out + captured.err and "review the records" in captured.err
    assert main(["data", "personal-data", str(_manifest(tmp_path / "b", [LINES[0]]))]) == 0
    assert "no record of 1 looks like" in capsys.readouterr().err
    assert main(["data", "personal-data", str(path), "--examples", "-1"]) != 0


def test_conversation_and_preference_records_are_read_through_their_messages(tmp_path: Path) -> None:
    from foundation_model.data.personal_data import personal_data_problem, scan_manifest

    tmp_path.mkdir(parents=True, exist_ok=True)
    chats = tmp_path / "chats.jsonl"
    chats.write_text(json.dumps({"id": "chat-7", "messages": [
        {"role": "user", "content": "How do I reach the clinic?"},
        {"role": "assistant", "content": "Call +44 161 496 0000 or write to praxis.weber@qx7-fixture-mail.de."}]}) + "\n" +
        json.dumps({"id": "chat-8", "messages": [{"role": "user", "content": "Hi"},
                                                 {"role": "assistant", "content": "Hello!"}]}) + "\n",
        encoding="utf-8")
    prefs = tmp_path / "prefs.jsonl"
    prefs.write_text(json.dumps({"id": "pref-1", "prompt": "Who can I ask?", "chosen": "The help desk.",
                                 "rejected": "Ask jan.novak@qx7-fixture-mail.cz directly."}) + "\n", encoding="utf-8")
    manifest = create_manifest("chat-fixture", [chats], file_format="conversations", root=tmp_path)
    scan = scan_manifest(manifest)
    assert (scan.records, scan.flagged, dict(scan.kinds), scan.examples) == (2, 1, {"email": 1, "phone": 1},
                                                                            ["chat-7"])
    problem = personal_data_problem(manifest, manifest_path="chats.manifest.yaml")
    assert problem is not None and "fm data personal-data chats.manifest.yaml" in problem
    assert "praxis.weber" not in problem and "chat-7" in problem
    preference = create_manifest("pref-fixture", [prefs], file_format="preferences", root=tmp_path)
    assert scan_manifest(preference).kinds == {"email": 1}
