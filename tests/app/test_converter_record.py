"""Which converter wrote a checkpoint (backlog: engine compatibility record): the registry shows the
converter and its version, says when a checkpoint was written by an older version than this code
converts with, and says plainly when none was recorded."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from foundation_model import __version__
from foundation_model.adapters.config import LoRAConfig
from foundation_model.adapters.lora import attach_lora, base_identity, save_adapter
from foundation_model.adapters.merge import merge_adapter
from foundation_model.app.groups import dispatch
from foundation_model.interop import converters
from foundation_model.interop.converters import CONVERTERS, converter_record, converter_status
from foundation_model.runtime.model_loader import load_checkpoint
from foundation_model.services.registry import record_for


def _record(name: str, version: Any) -> dict[str, Any]:
    return {"name": name, "version": version, "package_version": "0.1.0"}


def test_the_status_reads_the_record_and_flags_older_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    assert converter_record("hf-import") == {"name": "hf-import", "version": CONVERTERS["hf-import"],
                                             "package_version": __version__}
    assert converter_status({}) == ("not recorded (converted before converter versions were recorded)", "")
    assert converter_status({"converter": _record("hf-import", 1)}) == ("hf-import version 1 (foundation_model 0.1.0)", "")
    text, again = converter_status({"converter": _record("someone-else", 3)})
    assert text.endswith("a converter this code does not have") and again == ""

    monkeypatch.setitem(converters.CONVERTERS, "hf-import", 2)  # a later change that needs converting again
    text, again = converter_status({"converter": _record("hf-import", 1)})
    assert text == "hf-import version 1 (foundation_model 0.1.0)"
    assert again == ("convert it again: it was written by hf-import version 1, and this code converts with version 2; "
                     "remove it and pull it again (asble rm, then asble pull)")
    assert converter_status({"converter": _record("hf-import", "1")})[1].startswith("convert it again")
    assert converter_status({"converter": _record("hf-import", True)})[1].startswith("convert it again")
    assert converter_status({"converter": _record("hf-import", 2)})[1] == ""

    merged = {"converter": _record("adapter-merge", 1), "base_converter": _record("hf-import", 1)}
    text, again = converter_status(merged)
    assert text == "adapter-merge version 1 (foundation_model 0.1.0); its base: hf-import version 1 (foundation_model 0.1.0)"
    assert again.startswith("convert it again: its base was written by hf-import version 1, and this code converts "
                            "with version 2; pull the base again, then merge")
    text, again = converter_status({"converter": _record("adapter-merge", 1), "base_converter": None})
    assert text.endswith("its base: not recorded (converted before converter versions were recorded)") and again == ""


def _adapter(directory: Path, base: Path) -> Path:
    loaded = load_checkpoint(base)
    adapters = attach_lora(loaded.model, LoRAConfig(rank=2, alpha=4, dropout=0.0), seed=3)
    with torch.no_grad():
        for _name, adapter in adapters.items():
            adapter.lora_B.fill_(0.01)
    return save_adapter(directory, adapters, base=base_identity(loaded.metadata, base), name="unit", trained=True,
                        training={"run_id": "unit", "step": 12})


def test_the_registry_shows_the_converter(tiny_store: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    base = tiny_store.get("medium")
    assert base is not None  # imported from tiny Hugging Face files by this code: the record is there
    record = record_for(base, tiny_store)
    assert (record.converter, record.convert_again) == (f"hf-import version 1 (foundation_model {__version__})", "")

    metadata = base.path / "metadata.json"
    data = json.loads(metadata.read_text(encoding="utf-8"))
    recorded = data["training"].pop("converter")
    metadata.write_text(json.dumps(data), encoding="utf-8")  # as a checkpoint written before records were kept
    record = record_for(tiny_store.get("medium"), tiny_store)
    assert record.converter.startswith("not recorded") and record.convert_again == ""
    data["training"]["converter"] = recorded
    metadata.write_text(json.dumps(data), encoding="utf-8")

    merge_adapter(base.path, _adapter(tmp_path / "adapter", base.path), tiny_store.models_dir / "medium-unit")
    merged = json.loads((tiny_store.models_dir / "medium-unit" / "metadata.json").read_text(encoding="utf-8"))
    assert merged["training"]["converter"] == converter_record("adapter-merge")
    assert merged["training"]["base_converter"] == converter_record("hf-import")

    monkeypatch.setitem(converters.CONVERTERS, "hf-import", 2)
    assert dispatch(["model", "registry", "--home", str(tiny_store.home)]) == 0
    out = capsys.readouterr().out
    assert f"    converter: hf-import version 1 (foundation_model {__version__})\n" \
           "    convert it again: it was written by hf-import version 1, and this code converts with version 2; " \
           "remove it and pull it again (asble rm, then asble pull)\n" in out
    assert "its base: hf-import version 1" in out and "pull the base again, then merge the adapter" in out
    assert dispatch(["model", "registry", "--home", str(tiny_store.home), "--json"]) == 0
    listed = {r["name"]: r for r in json.loads(capsys.readouterr().out)}
    assert listed["medium-unit"]["convert_again"].startswith("convert it again: its base was written")
