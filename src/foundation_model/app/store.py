"""Where ``asble`` keeps models and settings.

``ASBLE_HOME`` is the first of these that applies:

1. ``$ASBLE_HOME``, if set;
2. the installers' folder (``/opt/asble``, or ``%LOCALAPPDATA%\\Asble`` on Windows), if it
   exists and this user can write to it (on Windows it is used, and created, in any case);
3. ``~/.local/share/asble`` (or ``$XDG_DATA_HOME/asble``).

Layout::

    ASBLE_HOME/models/<name>/     converted models (one precision each)
    ASBLE_HOME/downloads/<name>/  raw downloads, removed after conversion
    ASBLE_HOME/settings.json      the default model
    ASBLE_HOME/history            what you typed (readable by you only)
    ASBLE_HOME/model/             the model the older installers set up (still used)
    ASBLE_HOME/adapter/           the installers' LoRA adapter, if any
    ASBLE_HOME/adapters/<model>/  LoRA adapters published later, one folder per model
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from foundation_model.app.catalog import CatalogModel, by_source, find

__all__ = ["InstalledModel", "Store", "default_home", "describe_checkpoint", "installer_home"]

_DTYPE_LABELS = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
_PREFERRED_DEFAULTS = ("qwen2.5-1.5b", "qwen3-4b", "qwen2.5-0.5b")


def installer_home() -> Path:
    """Where the installers put Asble: ``$ASBLE_SHARED_HOME`` (their ``asble`` launcher sets it),
    else /opt/asble, or %LOCALAPPDATA%\\Asble on Windows."""
    if os.environ.get("ASBLE_SHARED_HOME"):
        return Path(os.environ["ASBLE_SHARED_HOME"]).expanduser()
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "Asble"
    return Path("/opt/asble")


def default_home() -> Path:
    explicit = os.environ.get("ASBLE_HOME")
    if explicit:
        return Path(explicit).expanduser()
    installer = installer_home()
    if os.name == "nt" or (installer.is_dir() and os.access(installer, os.W_OK | os.X_OK)):
        return installer
    return Path(os.environ.get("XDG_DATA_HOME") or "~/.local/share").expanduser() / "asble"


@dataclass
class InstalledModel:
    name: str
    path: Path
    catalog: CatalogModel | None
    precision: str
    weights_bytes: int
    legacy: bool = False
    chat: dict[str, Any] | None = None  # what the checkpoint records about chatting with it
    weights_sha256: str | None = None
    shared: bool = False  # in the installers' folder of another user (usable, not removable from here)

    @property
    def chat_settings(self) -> dict[str, Any]:
        """The checkpoint's own chat settings, else the catalog entry's (older imports have none)."""
        if self.chat:
            return dict(self.chat)
        return self.catalog.chat_settings() if self.catalog is not None else {}


def describe_checkpoint(path: Path, *, legacy: bool = False) -> InstalledModel | None:
    """What a converted model directory holds, or None if it is not a readable checkpoint."""
    from foundation_model.core.errors import FoundationModelError
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    try:
        _config, meta = read_checkpoint_metadata(path)
    except (FoundationModelError, OSError, ValueError, KeyError, TypeError):
        return None
    extras = meta.extras if isinstance(meta.extras, dict) else {}
    training = meta.training if isinstance(meta.training, dict) else {}
    chat = extras.get("chat") if isinstance(extras.get("chat"), dict) else None
    entry = find(str(chat["catalog_name"])) if chat and chat.get("catalog_name") else None
    if entry is None:
        entry = by_source(training.get("source_repo"), training.get("source_revision"))
    quant = extras.get("quantization")
    precision = str(quant.get("method")) if isinstance(quant, dict) else _DTYPE_LABELS.get(str(extras.get("dtype")), "bf16")
    weights = path / meta.weights_file
    size = weights.stat().st_size if weights.is_file() else 0
    # a copy with an adapter merged into it is a model of its own: named by its directory, so that it
    # never takes the place of the catalog model it was made from (the catalog entry still describes it)
    merged = training.get("provenance") == "merged"
    return InstalledModel(name=entry.name if entry and not merged else path.name, path=path, catalog=entry,
                          precision=precision, weights_bytes=size, legacy=legacy, chat=chat,
                          weights_sha256=meta.weights_sha256)


class Store:
    def __init__(self, home: str | Path | None = None) -> None:
        self.home = Path(home).expanduser() if home is not None else default_home()

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def downloads_dir(self) -> Path:
        return self.home / "downloads"

    @property
    def settings_path(self) -> Path:
        return self.home / "settings.json"

    @property
    def history_path(self) -> Path:
        return self.home / "history"

    @property
    def legacy_model_dir(self) -> Path:
        return self.home / "model"

    @property
    def adapter_dir(self) -> Path:
        return self.home / "adapter"

    def model_dir(self, model: CatalogModel) -> Path:
        return self.models_dir / model.name

    def download_dir(self, model: CatalogModel) -> Path:
        return self.downloads_dir / model.name

    @property
    def shared_home(self) -> Path | None:
        """The installers' folder (/opt/asble), when this store is elsewhere: a server's models,
        installed once by its administrator, can then be used by every user."""
        shared = installer_home()
        try:
            if not shared.is_dir() or shared.resolve() == self.home.resolve():
                return None
        except OSError:
            return None
        return shared

    # ------------------------------------------------------------------ installed models
    def installed(self) -> list[InstalledModel]:
        found: list[InstalledModel] = []
        for home, shared in ((self.home, False), (self.shared_home, True)):
            if home is None:
                continue
            candidates: list[tuple[Path, bool]] = []
            models = home / "models"
            if models.is_dir():
                with contextlib.suppress(OSError):
                    candidates += [(child, False) for child in sorted(models.iterdir()) if child.is_dir()
                                   and not child.name.endswith(".partial") and (child / "metadata.json").is_file()]
            if (home / "model" / "metadata.json").is_file():
                candidates.append((home / "model", True))
            for path, legacy in candidates:
                described = describe_checkpoint(path, legacy=legacy)
                if described is not None and not any(m.name == described.name for m in found):
                    described.shared = shared
                    found.append(described)
        return found

    def get(self, name: str) -> InstalledModel | None:
        """An installed model by catalog name or alias, or by its directory name."""
        entry = find(name)
        wanted = entry.name if entry is not None else name.strip()
        for model in self.installed():
            if model.name == wanted or model.path.name == wanted:
                return model
        return None

    def remove(self, model: InstalledModel) -> None:
        if not (model.path / "metadata.json").is_file():
            raise FileNotFoundError(f"{model.path} is not an installed model")
        if model.shared:
            raise PermissionError(f"{model.path} belongs to the installers' folder; its owner can remove it")
        shutil.rmtree(model.path)
        if self.default_model() == model.name:
            self.set_default(None)

    # ------------------------------------------------------------------ settings
    def load_settings(self) -> dict[str, Any]:
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def save_settings(self, settings: dict[str, Any]) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        tmp = self.settings_path.with_name("settings.json.tmp")
        tmp.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.settings_path)

    def default_model(self) -> str | None:
        """The model plain ``asble`` starts: the one set with ``asble default``, else a sensible installed one."""
        chosen = self.load_settings().get("default_model")
        if isinstance(chosen, str) and chosen:
            return chosen
        installed = self.installed()
        for name in _PREFERRED_DEFAULTS:
            if any(m.name == name for m in installed):
                return name
        return installed[0].name if installed else None

    def set_default(self, name: str | None) -> None:
        settings = self.load_settings()
        if name is None:
            settings.pop("default_model", None)
        else:
            settings["default_model"] = name
        self.save_settings(settings)

    def ensure_private_history(self) -> Path:
        """The input-history file, created readable by this user only."""
        self.home.mkdir(parents=True, exist_ok=True)
        if not self.history_path.exists():
            fd = os.open(self.history_path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
        with contextlib.suppress(OSError):
            os.chmod(self.history_path, 0o600)
        return self.history_path
