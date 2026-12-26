"""The model registry: one record per installed model, built from what the model itself records.

Every converted model's ``metadata.json`` records the repository, revision and SHA-256 of every
source file, the licence, who trained the weights, when they were imported and the SHA-256 of the
converted weights.  The catalog adds the publisher, the parameter count and the reviewed file
sizes.  A record reports these facts, and says plainly where the weights came from and who
trained them, so a third-party model is never presented as Asble's own.  The only weights this
project trained are the Run 2 LoRA adapter for medium.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.app.catalog import CatalogModel, find
from foundation_model.app.store import InstalledModel, Store
from foundation_model.app.system import Machine, fit, memory_needed
from foundation_model.interop.converters import converter_status
from foundation_model.services.paths import as_dict

__all__ = ["ModelRecord", "model_records", "record_for", "verify_weights"]


@dataclass
class ModelRecord:
    name: str
    aliases: list[str]
    title: str
    repo: str | None
    revision: str | None
    publisher: str | None
    trained_by: str | None
    license: str | None
    license_url: str | None
    architecture: str | None
    kind: str
    parameters: int | None
    context_max: int | None
    precision: str
    quantization: str
    weights_bytes: int
    weights_sha256: str | None
    path: str
    installed_at: str | None
    source_url: str | None
    source_files: list[dict[str, Any]] = field(default_factory=list)
    adapter: dict[str, Any] | None = None
    weight_origin: str = ""
    training_status: str = ""
    runtime: str = "Asble engine (PyTorch, CPU)"
    memory_needed_bytes: int | None = None
    fits_memory: str = "unknown"
    shared: bool = False
    legacy: bool = False
    converter: str = ""  # which converter wrote the checkpoint, and its version
    convert_again: str = ""  # why it should be converted again; "" when nothing is known against it

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _metadata(path: Path) -> dict[str, Any]:
    try:
        data = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _installed_adapter(store: Store, installed: InstalledModel) -> dict[str, Any] | None:
    """The adapter that ``asble`` would apply to this model, if one is installed and matches it."""
    from foundation_model.adapters.lora import ADAPTER_CONFIG_FILE
    from foundation_model.app.adapter import adapter_candidates, adapter_match

    for directory in adapter_candidates(store, installed):
        match = adapter_match(directory, installed)
        if match is not None:
            try:
                config = json.loads((directory / ADAPTER_CONFIG_FILE).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            entry = installed.catalog.adapter if installed.catalog else None
            published = entry is not None and (directory / "adapter.safetensors").is_file() and \
                (directory / "adapter.safetensors").stat().st_size == next(
                    (f.size for f in entry.files if f.name == "adapter.safetensors"), -1)
            return {"path": str(directory), "name": str(config.get("run_id") or config.get("name") or directory.name),
                    "trained_by": entry.trained_by if entry and published else "unknown (not the published adapter)",
                    "title": entry.title if entry and published else "a LoRA adapter",
                    "report": entry.report if entry and published else None,
                    "license": entry.license if entry and published else None,
                    "base_match": match}
    return None


def record_for(installed: InstalledModel, store: Store, host: Machine | None = None, *, context: int = 8192) -> ModelRecord:
    meta = _metadata(installed.path)
    training = as_dict(meta.get("training"))
    extras = as_dict(meta.get("extras"))
    entry: CatalogModel | None = installed.catalog or (find(installed.name) if installed.name else None)
    quant = (as_dict(extras.get("quantization")) or None)
    merged = training.get("provenance") == "merged"
    quantization = f"{quant.get('method')} weight-only" if quant else (
        "none (bf16: the publisher's values with this project's adapter added)" if merged else
        "none (bf16, the publisher's values)")
    sources = as_dict(training.get("source_sha256"))
    sizes = {f.name: f.size for f in entry.files} if entry else {}
    files = [{"name": name, "sha256": digest, "size": sizes.get(name)} for name, digest in sorted(sources.items())]
    repo = training.get("source_repo") or (entry.repo if entry else None)
    revision = training.get("source_revision") or (entry.revision if entry else None)
    trained_by = training.get("trained_by") or (entry.trained_by if entry else None)
    adapter = _installed_adapter(store, installed)
    if repo:
        origin = f"downloaded from huggingface.co/{repo} at revision {str(revision)[:12]}, checked against pinned " \
                 f"SHA-256 hashes and converted by Asble" + (
                     f"; then this project's LoRA adapter was merged into a copy ({installed.precision})" if merged
                     else f" ({installed.precision})")
    else:
        origin = "a local checkpoint (no source repository recorded)"
    provenance = str(training.get("provenance") or "")
    untrained = meta.get("weights_status") in ("random_init", "synthetic_test")
    if provenance == "merged":
        from foundation_model.adapters.merge import merged_description

        made = (f"pretrained and instruction-tuned by {trained_by or 'its publisher'}, not by Asble" if repo else
                "RANDOM WEIGHTS: untrained, not an assistant" if untrained else "trained by this project")
        status = f"{made}; fine-tuned by this project: {merged_description(training)}"
    elif provenance == "imported" or repo:
        status = f"pretrained and instruction-tuned by {trained_by or 'its publisher'}; not trained by Asble"
    elif untrained:
        status = "RANDOM WEIGHTS: untrained, not an assistant"
    else:
        status = f"trained by {trained_by or 'unknown'} ({provenance or 'provenance not recorded'})"
    if adapter is not None:
        status += f"; with the LoRA adapter {adapter['name']}, trained by {adapter['trained_by']}"
    converter, convert_again = converter_status(training) if meta else ("", "")
    needed = memory_needed(entry, installed.precision, context) if entry and installed.precision in entry.weights_bytes else None
    fits = fit(entry, installed.precision, host, context) if entry and host and needed else "unknown"
    return ModelRecord(
        name=installed.name, aliases=list(entry.aliases) if entry else [], title=entry.title if entry else installed.path.name,
        repo=repo, revision=revision, publisher=entry.publisher if entry else None, trained_by=trained_by,
        license=training.get("license") or (entry.license if entry else None),
        license_url=entry.license_url if entry else None, architecture=entry.architecture if entry else None,
        kind=entry.kind if entry else "chat", parameters=meta.get("num_parameters") or (entry.parameters if entry else None),
        context_max=entry.context if entry else None, precision=installed.precision, quantization=quantization,
        weights_bytes=installed.weights_bytes, weights_sha256=installed.weights_sha256, path=str(installed.path),
        installed_at=training.get("imported_at") or meta.get("created_at"), source_url=training.get("source_url"),
        source_files=files, adapter=adapter, weight_origin=origin, training_status=status,
        memory_needed_bytes=needed, fits_memory=fits, shared=installed.shared, legacy=installed.legacy,
        converter=converter, convert_again=convert_again)


def model_records(store: Store, host: Machine | None = None, *, context: int = 8192) -> list[ModelRecord]:
    return [record_for(m, store, host, context=context) for m in store.installed()]


def verify_weights(record: ModelRecord, *, chunk: int = 8 * 1024 * 1024) -> dict[str, Any]:
    """Re-hash the converted weights and compare with the SHA-256 the model recorded at import."""
    meta = _metadata(Path(record.path))
    weights = Path(record.path) / str(meta.get("weights_file") or "model.safetensors")
    expected = meta.get("weights_sha256")
    digest = hashlib.sha256()
    size = 0
    with open(weights, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
            size += len(block)
    actual = digest.hexdigest()
    return {"model": record.name, "file": str(weights), "bytes": size, "expected": expected, "actual": actual,
            "ok": bool(expected) and actual == expected}
