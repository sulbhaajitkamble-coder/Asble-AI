"""This project's published LoRA adapter: is it installed, and installing it.

A catalog model may carry a :class:`~foundation_model.app.catalog.PinnedAdapter`: a fine-tune
that this project trained and published (``medium`` carries the Run 2 adapter).  It lives in
``ASBLE_HOME/adapter``, where :func:`foundation_model.app.chat.pick_adapter` finds it and applies
it to the weights it was trained on, or to an int8 or int4 copy of the same model (on that copy's
approximated weights), and to nothing else.  ``asble pull`` and the installers fetch it after the
model, unless told ``--no-adapter``; ``asble --no-adapter`` answers without it.

Installing never replaces a different adapter that is already there, and downloads nothing
without ``approved=True`` (the user said yes, or passed ``--yes``).
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from foundation_model.app.catalog import CatalogModel, PinnedAdapter
from foundation_model.app.store import InstalledModel, Store
from foundation_model.interop.base_model import FetchError, download_pinned

__all__ = ["AdapterState", "adapter_for", "adapter_match", "adapter_places", "adapter_state", "install_adapter",
           "installed_copy"]

Event = Callable[[str, dict[str, Any]], None]


@dataclass
class AdapterState:
    """``status`` is one of:

    * ``installed``: the pinned adapter is in ``path``;
    * ``missing``: it can be installed in ``path``;
    * ``other``: a different adapter is in ``path`` (it is left alone);
    * ``other-weights``: the installed bf16 weights are not the ones it was trained on;
    * ``none``: the model has no published adapter.
    """

    status: str
    adapter: PinnedAdapter | None = None
    path: Path | None = None


def adapter_for(model: CatalogModel | None, precision: str) -> PinnedAdapter | None:
    """The published adapter a copy of ``model`` at ``precision`` can use, if any.  Every precision
    can: an int8 or int4 copy runs it on its approximated weights (it was measured on bf16)."""
    if model is None or model.adapter is None or precision not in ("bf16", "int8", "int4"):
        return None
    return model.adapter


def adapter_places(store: Store) -> list[Path]:
    """The folders ``asble`` looks in for an installed adapter, in order."""
    return [store.adapter_dir] + ([store.shared_home / "adapter"] if store.shared_home else [])


def adapter_match(directory: Path, model: InstalledModel) -> str | None:
    """How the adapter in ``directory`` fits ``model``: ``"exact"`` (trained on these weights),
    ``"same source"`` (trained on another precision of the same imported model, such as the bf16
    copy of this int8 one; see :func:`~foundation_model.adapters.lora.base_match`), or None (it does
    not fit, or there is no adapter there)."""
    from foundation_model.adapters.lora import ADAPTER_CONFIG_FILE, base_match

    try:
        config = json.loads((directory / ADAPTER_CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    base = config.get("base") if isinstance(config, dict) else None
    if not isinstance(base, dict):
        return None
    try:
        metadata = json.loads((model.path / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        metadata = None
    if not isinstance(metadata, dict):  # what the store recorded is all there is to go by
        metadata = {"weights_sha256": model.weights_sha256}
    return base_match(base, metadata)


def _holds(directory: Path, adapter: PinnedAdapter) -> bool | None:
    """True if ``directory`` holds exactly ``adapter``'s files, False if it holds an adapter that
    differs, None if it holds no adapter."""
    from foundation_model.core.config import sha256_file

    if not (directory / "adapter_config.json").is_file():
        return None
    for pinned in adapter.files:
        path = directory / pinned.name
        try:
            if path.stat().st_size != pinned.size or sha256_file(path) != pinned.sha256:
                return False
        except OSError:
            return False
    return True


def installed_copy(store: Store, adapter: PinnedAdapter) -> Path | None:
    """Where ``adapter`` is installed: this store's folder, or the installers' shared one."""
    return next((place for place in adapter_places(store) if _holds(place, adapter)), None)


def adapter_state(store: Store, model: InstalledModel) -> AdapterState:
    """Whether ``model``'s published adapter is installed where ``asble`` looks for it."""
    adapter = model.catalog.adapter if model.catalog is not None else None
    if adapter is None:
        return AdapterState("none")
    if model.precision == "bf16" and model.weights_sha256 and model.weights_sha256 != adapter.base_weights_sha256:
        return AdapterState("other-weights", adapter)  # an int8 or int4 copy differs by design; the engine checks its source
    place = installed_copy(store, adapter)
    if place is not None:
        return AdapterState("installed", adapter, place)
    if _holds(store.adapter_dir, adapter) is False:
        return AdapterState("other", adapter, store.adapter_dir)
    return AdapterState("missing", adapter, store.adapter_dir)


def install_adapter(store: Store, adapter: PinnedAdapter, *, approved: bool,
                    url_for: Callable[[PinnedAdapter, str], str] | None = None, on_event: Event | None = None,
                    attempts: int = 6, timeout: float = 60.0, sleep: Callable[[float], None] = time.sleep) -> Path:
    """Download ``adapter`` into ``store.adapter_dir``, each file checked against its pin.

    The files arrive in ``adapter.partial``, which is renamed only once both match, so an
    interrupted download resumes and a half-written adapter is never used.
    """
    emit = on_event or (lambda _kind, _data: None)
    target = store.adapter_dir
    if not approved:
        raise FetchError(f"not downloading {adapter.title} without the user's approval "
                         f"({adapter.download_bytes / 1e6:.0f} MB from github.com)")
    held = _holds(target, adapter)
    if held:
        return target
    if held is False or (target.exists() and any(target.iterdir())):
        raise FetchError(f"{target} already holds a different adapter; nothing was replaced "
                         "(move it away to install this one)")
    partial = target.with_name(target.name + ".partial")
    partial.mkdir(parents=True, exist_ok=True)
    for pinned in adapter.files:
        url = url_for(adapter, pinned.name) if url_for else adapter.file_url(pinned.name)
        present = partial / pinned.name
        already = present.is_file() and present.stat().st_size == pinned.size  # its hash is still checked
        emit("download", {"file": pinned.name, "done": pinned.size if already else 0, "total": pinned.size})

        def on_bytes(done: int, total: int, name: str = pinned.name) -> None:
            emit("download", {"file": name, "done": done, "total": total})

        try:
            download_pinned(url, present, pinned, attempts=attempts, timeout=timeout, sleep=sleep,
                            progress=lambda text: emit("message", {"text": text}), on_bytes=on_bytes)
        except FetchError:
            if present.exists() and not present.with_name(present.name + ".part").exists():
                present.unlink()  # a stale file that does not match: the next attempt starts afresh
            raise
    if target.exists():
        target.rmdir()  # empty (checked above)
    partial.rename(target)
    if not _holds(target, adapter):  # pragma: no cover - each file was just verified
        shutil.rmtree(target)
        raise FetchError(f"{target} does not hold {adapter.title} after installing it; it was removed")
    emit("done", {"path": str(target)})
    return target
