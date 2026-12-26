"""Which converter wrote a checkpoint, and which version of it.

Each converter has a version number.  It is raised when a change to the converter means that the
checkpoints it wrote before should be converted again: another tensor layout, other rounding, or
another quantized format.  A change that writes the same bytes does not raise it.

The importers and the adapter merge record ``{"name", "version", "package_version"}`` in the
checkpoint's training record (``training.converter``; a merged copy also keeps its base's record
as ``training.base_converter``).  ``asble model registry`` shows it, and says when a checkpoint was
written by an older version than this code converts with.  Checkpoints written before versions were
recorded show that none was recorded: which version wrote them cannot be known.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["CONVERTERS", "converter_record", "converter_status"]

CONVERTERS: dict[str, int] = {
    "hf-import": 1,  # interop.hf_import: Hugging Face safetensors to an Asble checkpoint (bf16, int8, int4)
    "qwen2-import": 1,  # interop.qwen2.import_qwen2, the first importer (the same weights as hf-import)
    "adapter-merge": 1,  # adapters.merge: a LoRA adapter merged into a copy of its base (bf16, int8, int4)
}


def converter_record(name: str) -> dict[str, Any]:
    """The record a converter writes into the checkpoints it makes."""
    from foundation_model import __version__

    return {"name": name, "version": CONVERTERS[name], "package_version": __version__}


_AGAIN = {
    "hf-import": "remove it and pull it again (asble rm, then asble pull)",
    "qwen2-import": "remove it and pull it again (asble rm, then asble pull)",
    "adapter-merge": "merge the adapter into a new copy again (fm checkpoint merge-adapter)",
}


def _describe(record: Any) -> tuple[str, str | None]:
    """(how ``record`` reads, why the checkpoint should be converted again, or None)."""
    if not isinstance(record, Mapping) or not isinstance(record.get("name"), str):
        return "not recorded (converted before converter versions were recorded)", None
    name, version = record["name"], record.get("version")
    package = record.get("package_version")
    text = f"{name} version {version}" + (f" (foundation_model {package})" if package else "")
    current = CONVERTERS.get(name)
    if current is None:
        return f"{text}, a converter this code does not have", None
    if not isinstance(version, int) or isinstance(version, bool) or version < current:
        return text, f"it was written by {name} version {version}, and this code converts with version {current}"
    return text, None


def converter_status(training: Mapping[str, Any]) -> tuple[str, str]:
    """(which converter wrote the checkpoint, why and how to convert it again: "" when nothing is
    known against it)."""
    record = training.get("converter")
    text, stale = _describe(record)
    name = record.get("name") if isinstance(record, Mapping) else None
    again = f"convert it again: {stale}; {_AGAIN.get(str(name), 'convert it again')}" if stale else ""
    if "base_converter" in training:
        base_text, base_stale = _describe(training.get("base_converter"))
        text += f"; its base: {base_text}"
        if base_stale and not again:
            again = (f"convert it again: its base {base_stale.removeprefix('it ')}; pull the base again, then "
                     "merge the adapter into a new copy (fm checkpoint merge-adapter)")
    return text, again
