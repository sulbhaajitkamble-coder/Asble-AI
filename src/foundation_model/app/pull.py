"""``asble pull``: download one catalog model, verify every file, and convert it for this engine.

The steps (``docs/CLI_DESIGN.md``, "Import pipeline"):

1. :func:`plan_pull` works out, without any network access, what would be downloaded (the
   pinned files, minus what is already there), the disk space needed for the download and the
   converted copy, and the memory needed to chat with it.  The caller shows this and asks;
   :func:`pull` refuses to run without ``approved=True``.
2. Each pinned file is fetched from the pinned revision, resumably, and must match its size and
   SHA-256 (:func:`foundation_model.interop.base_model.download_pinned`).
3. The model is converted tensor by tensor (:func:`foundation_model.interop.hf_import.import_hf_model`)
   into ``<name>.partial``, which is renamed only when complete.  For a catalog entry with a
   pinned verified import (``medium`` in bf16) the result must match it exactly.
4. The raw download is deleted unless ``keep_download``.

Nothing the publisher wrote is executed: the files are read as data.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.app.catalog import PRECISIONS, CatalogModel
from foundation_model.app.store import InstalledModel, Store, describe_checkpoint
from foundation_model.app.system import DEFAULT_CONTEXT, Machine, choose_precision, disk_free, fit, memory_needed
from foundation_model.interop.base_model import FetchError, download_pinned

__all__ = ["DISK_MARGIN_BYTES", "PullEvent", "PullPlan", "plan_pull", "pull", "quant_spec"]

DISK_MARGIN_BYTES = 512 * 1024**2
_EXTRA_FILES_BYTES = 32 * 1024**2  # tokenizer, configuration and licence copies in the converted model

PullEvent = Callable[[str, dict[str, Any]], None]  # ("download", {...}), ("convert", {...}), ("message", {...})


@dataclass
class PullPlan:
    model: CatalogModel
    precision: str
    download_dir: Path
    out_dir: Path
    files_to_fetch: list[tuple[str, int]]  # (file, bytes still to download)
    disk: list[tuple[Path, int, int]] = field(default_factory=list)  # (filesystem, bytes needed, bytes free)
    memory_needed: int = 0
    memory_available: int = 0
    memory_fit: str = "unknown"
    already_installed: InstalledModel | None = None

    @property
    def download_bytes(self) -> int:
        return sum(size for _name, size in self.files_to_fetch)

    @property
    def disk_ok(self) -> bool:
        return all(free >= needed for _path, needed, free in self.disk)

    def problems(self) -> list[str]:
        out = []
        if self.already_installed is not None:
            out.append(f"{self.model.name} is already installed at {self.already_installed.path}")
        for path, needed, free in self.disk:
            if free < needed:
                out.append(f"not enough disk space under {path}: {needed / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free")
        return out


def quant_spec(precision: str) -> Any:
    from foundation_model.architecture.quantization import QuantSpec

    if precision == "bf16":
        return None
    if precision == "int8":
        return QuantSpec("int8")
    if precision == "int4":
        return QuantSpec("int4", 64)
    raise ValueError(f"precision must be one of {PRECISIONS}")


def _filesystem(path: Path) -> tuple[Path, int]:
    probe = path.expanduser().resolve()
    while not probe.exists():
        probe = probe.parent
    return probe, os.stat(probe).st_dev


def plan_pull(store: Store, model: CatalogModel, precision: str = "auto", *, host: Machine | None = None,
              context: int = DEFAULT_CONTEXT) -> PullPlan:
    """What pulling ``model`` would do here (no network access, nothing written)."""
    from foundation_model.app.system import machine

    host = host or machine()
    if precision == "auto":
        precision = choose_precision(model, host, context) or "int4"
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be auto or one of {PRECISIONS}")
    download_dir, out_dir = store.download_dir(model), store.model_dir(model)
    files: list[tuple[str, int]] = []
    for pinned in model.files:
        done, part = download_dir / pinned.name, download_dir / (pinned.name + ".part")
        if done.is_file() and done.stat().st_size == pinned.size:
            continue
        have = part.stat().st_size if part.is_file() and part.stat().st_size <= pinned.size else 0
        files.append((pinned.name, pinned.size - have))
    plan = PullPlan(model=model, precision=precision, download_dir=download_dir, out_dir=out_dir, files_to_fetch=files,
                    already_installed=store.get(model.name))
    needs: dict[int, list[Any]] = {}
    converted = model.weights_bytes[precision] + _EXTRA_FILES_BYTES
    for path, amount in ((download_dir, plan.download_bytes), (out_dir, converted)):
        anchor, device = _filesystem(path)
        entry = needs.setdefault(device, [anchor, DISK_MARGIN_BYTES])
        entry[1] += amount
    plan.disk = [(anchor, needed, disk_free(anchor)) for anchor, needed in needs.values()]
    plan.memory_needed = memory_needed(model, precision, context)
    plan.memory_available = host.memory_available
    plan.memory_fit = fit(model, precision, host, context)
    return plan


def pull(plan: PullPlan, *, approved: bool, keep_download: bool = False, on_event: PullEvent | None = None,
         url_for: Callable[[CatalogModel, str], str] | None = None, attempts: int = 6, timeout: float = 60.0,
         sleep: Callable[[float], None] = time.sleep) -> InstalledModel:
    """Download, verify and convert ``plan.model``; only with ``approved`` (the user said yes)."""
    from foundation_model.interop.hf_import import import_hf_model
    from foundation_model.interop.qwen2 import ImportSource

    emit = on_event or (lambda _kind, _data: None)
    model = plan.model
    if not approved:
        raise FetchError(f"not downloading {model.title} without the user's approval "
                         f"({model.download_bytes / 1e9:.1f} GB from huggingface.co)")
    problems = plan.problems()
    if problems:
        raise FetchError("; ".join(problems))
    out, downloads = plan.out_dir, plan.download_dir
    if out.exists() and any(out.iterdir()):
        raise FetchError(f"{out} already exists and is not empty; nothing is overwritten")
    started = time.monotonic()
    for pinned in model.files:
        url = url_for(model, pinned.name) if url_for else model.file_url(pinned.name)
        present = downloads / pinned.name
        already = present.is_file() and present.stat().st_size == pinned.size  # its hash is still checked
        emit("download", {"file": pinned.name, "done": pinned.size if already else 0, "total": pinned.size})
        def on_bytes(done: int, total: int, name: str = pinned.name) -> None:
            emit("download", {"file": name, "done": done, "total": total})

        download_pinned(url, downloads / pinned.name, pinned, attempts=attempts, timeout=timeout, sleep=sleep,
                        progress=lambda text: emit("message", {"text": text}), on_bytes=on_bytes)
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)  # left by an interrupted conversion; this name is reserved for it
    out.parent.mkdir(parents=True, exist_ok=True)
    emit("message", {"text": f"converting {model.title} to {plan.precision} ..."})
    source = ImportSource(repo_id=model.repo, revision=model.revision, license=model.license,
                          trained_by=model.trained_by, url=model.url)
    meta = import_hf_model(
        downloads, partial, name=model.checkpoint_name, source=source, max_seq_len=model.max_seq_len,
        quantization=quant_spec(plan.precision), tokenizer_profile=model.profile, chat=model.chat_settings(),
        recorded_sha256={f.name: f.sha256 for f in model.files},
        progress=lambda done, total, tensor: emit("convert", {"done": done, "total": total, "tensor": tensor}))
    if model.expected_import and plan.precision == "bf16":
        found = {"weights_sha256": meta.weights_sha256, "model_config_sha256": meta.model_config_sha256,
                 "tokenizer_fingerprint": meta.tokenizer_fingerprint}
        wrong = [key for key, value in model.expected_import.items() if found.get(key) != value]
        if wrong:
            raise FetchError(f"the converted model differs from the pinned, verified import ({', '.join(wrong)}); "
                             f"it was left in {partial} for inspection")
    if out.exists():
        out.rmdir()  # empty (checked above)
    partial.rename(out)
    if not keep_download:
        for pinned in model.files:
            (downloads / pinned.name).unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            downloads.rmdir()
    installed = describe_checkpoint(out)
    if installed is None:  # pragma: no cover - just written
        raise FetchError(f"{out} was written but cannot be read back")
    emit("done", {"path": str(out), "seconds": round(time.monotonic() - started, 1)})
    return installed
