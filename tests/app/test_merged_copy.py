"""A merged copy in the store: a model of its own (named by its folder, never in the place of the
catalog model it was made from), described as the publisher's weights with this project's adapter
merged in, by the registry and by the chat, and no installed adapter is applied to it a second time.
The weights are tiny and random: these test the interface, never the quality of an answer."""

from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import Any

import torch

from foundation_model.adapters.config import LoRAConfig
from foundation_model.adapters.lora import attach_lora, base_identity, save_adapter
from foundation_model.adapters.merge import merge_adapter
from foundation_model.app.adapter import adapter_match, adapter_places
from foundation_model.app.chat import ChatApp, ChatOptions, pick_adapter
from foundation_model.app.screen import PlainScreen
from foundation_model.runtime.model_loader import load_checkpoint
from foundation_model.services.registry import record_for


def _adapter(directory: Path, base: Path) -> Path:
    loaded = load_checkpoint(base)
    adapters = attach_lora(loaded.model, LoRAConfig(rank=2, alpha=4, dropout=0.0), seed=3)
    with torch.no_grad():
        for _name, adapter in adapters.items():
            adapter.lora_B.fill_(0.01)
    return save_adapter(directory, adapters, base=base_identity(loaded.metadata, base), name="unit", trained=True,
                        training={"run_id": "unit", "step": 12})


def test_a_merged_copy_is_a_model_of_its_own_and_says_what_it_is(tiny_store: Any, tmp_path: Path) -> None:
    base = tiny_store.get("medium")
    assert base is not None and base.catalog is not None and base.catalog.adapter is not None
    adapter = _adapter(tmp_path / "adapter", base.path)
    merge_adapter(base.path, adapter, tiny_store.models_dir / "medium-unit")

    names = [m.name for m in tiny_store.installed()]
    assert base.name in names and "medium-unit" in names  # side by side, under different names
    assert tiny_store.get("medium").path == base.path  # the alias still means the catalog model
    merged = tiny_store.get("medium-unit")
    assert merged is not None and merged.catalog is base.catalog  # the catalog still says whose weights they are

    record = record_for(merged, tiny_store)
    assert record.training_status.startswith(f"pretrained and instruction-tuned by {base.catalog.trained_by}, not by Asble")
    assert "fine-tuned by this project: LoRA adapter unit (run unit, 12 steps) merged into the weights" in record.training_status
    assert "merged into a copy" in record.weight_origin and "this project's adapter added" in record.quantization

    # an installed adapter for the base model fits the base, never the merged copy (no double update)
    place = adapter_places(tiny_store, base.catalog.adapter)[0]
    shutil.copytree(adapter, place)
    assert adapter_match(place, base) == "exact" and adapter_match(place, merged) is None
    assert pick_adapter(tiny_store, merged, ChatOptions()) is None

    screen = PlainScreen(out=io.StringIO(), err=io.StringIO(), stdin=io.StringIO("/exit\n"), interactive=False)
    app = ChatApp(tiny_store, screen, ChatOptions(threads=1))
    app.open(merged)
    assert app.model is not None and app.model.adapter is None
    app.welcome()
    text = screen.out.getvalue() + screen.err.getvalue()  # type: ignore[attr-defined]
    assert "Fine-tuned by this project: LoRA adapter unit (run unit, 12 steps) merged into the weights." in text
    assert "is not installed" not in text  # no offer of the adapter it already contains
