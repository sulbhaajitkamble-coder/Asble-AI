"""Plugins: extra ``asble`` commands, loaded only after the owner has trusted their exact code.

A plugin is a folder in ``ASBLE_HOME/plugins/NAME/`` with ``plugin.json`` (name, version,
description) and ``plugin.py`` defining ``main(argv, context) -> int``.  Nothing in a plugin folder
runs until ``asble plugins trust NAME`` records the SHA-256 of every file in it; if any file changes
afterwards the plugin is refused until it is trusted again.  A trusted plugin is ordinary Python
running with this user's rights (no sandbox), which is why trust is explicit and per version.
The server never loads plugins.  See docs/PLUGIN_DEVELOPMENT.md.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from foundation_model.services.paths import Home, PlatformError, as_dict, read_json, write_json

__all__ = ["PLUGIN_API_VERSION", "PluginContext", "PluginManager", "written_for"]

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
MAX_PLUGIN_BYTES = 1_000_000
PLUGIN_API_VERSION = 1  # the interface docs/PLUGIN_DEVELOPMENT.md describes; a breaking change raises it


@dataclass
class PluginContext:
    """What a plugin is given: where things are, and the version of this interface."""

    home: Path
    plugin_dir: Path
    api_version: int = PLUGIN_API_VERSION


def written_for(name: str, manifest: dict[str, Any]) -> int:
    """The interface version a plugin says it was written for (``api_version`` in plugin.json; 1 when
    it says none).  A plugin for a newer interface than this Asble's is refused before its code loads."""
    declared = manifest.get("api_version", 1)
    if isinstance(declared, bool) or not isinstance(declared, int) or declared < 1:
        raise PlatformError(f"plugin {name}: api_version in plugin.json must be a whole number, the plugin interface "
                            f"version it was written for ({PLUGIN_API_VERSION} for this Asble); it was not loaded")
    if declared > PLUGIN_API_VERSION:
        raise PlatformError(f"plugin {name} is written for plugin interface version {declared}, and this Asble has "
                            f"version {PLUGIN_API_VERSION}, so it was not loaded: update Asble (asble update), or use "
                            f"a version of the plugin written for interface {PLUGIN_API_VERSION}")
    return declared


def _plugin_failed(name: str, what: str, exc: Exception) -> Exception:
    """One line naming the plugin and its error; ``ASBLE_DEBUG=1`` keeps the traceback for its author."""
    if os.environ.get("ASBLE_DEBUG"):
        return exc
    return PlatformError(f"plugin {name} {what}: {type(exc).__name__}: {exc} (ASBLE_DEBUG=1 shows the traceback)")


class PluginManager:
    def __init__(self, home: Home) -> None:
        self.home = home
        self.directory = home.plugins_dir
        self.trust_path = self.directory / "trusted.json"

    def _trusted(self) -> dict[str, Any]:
        return as_dict(as_dict(read_json(self.trust_path, {})).get("plugins"))

    def digest(self, name: str) -> str:
        folder = self._folder(name)
        digest = hashlib.sha256()
        total = 0
        for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            data = path.read_bytes()
            total += len(data)
            if total > MAX_PLUGIN_BYTES:
                raise PlatformError(f"plugin {name} is larger than {MAX_PLUGIN_BYTES} bytes")
            digest.update(str(path.relative_to(folder)).encode() + b"\0" + hashlib.sha256(data).digest())
        return digest.hexdigest()

    def _folder(self, name: str) -> Path:
        if not _NAME.match(name):
            raise PlatformError("a plugin name is lower-case letters, digits and '-'")
        folder = self.directory / name
        if not (folder / "plugin.py").is_file():
            raise PlatformError(f"no plugin {name} (expected {folder / 'plugin.py'})")
        return folder

    def manifest(self, name: str) -> dict[str, Any]:
        return as_dict(read_json(self._folder(name) / "plugin.json", {}))

    def available(self) -> list[dict[str, Any]]:
        if not self.directory.is_dir():
            return []
        trusted = self._trusted()
        rows: list[dict[str, Any]] = []
        for folder in sorted(p for p in self.directory.iterdir() if p.is_dir() and (p / "plugin.py").is_file()):
            name = folder.name
            if not _NAME.match(name):
                continue
            try:
                current = self.digest(name)
            except PlatformError as exc:
                rows.append({"name": name, "status": f"refused: {exc}"})
                continue
            record = as_dict(trusted.get(name))
            status = ("trusted" if record.get("sha256") == current else
                      "changed since trusted" if record else "untrusted")
            manifest = self.manifest(name)
            rows.append({"name": name, "status": status, "version": manifest.get("version"),
                         "description": manifest.get("description"), "sha256": current[:16]})
        return rows

    def trust(self, name: str) -> str:
        digest = self.digest(name)
        data = as_dict(read_json(self.trust_path, {}))
        data.setdefault("plugins", {})[name] = {"sha256": digest,
                                                "trusted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        write_json(self.trust_path, data, private=True)
        return digest

    def untrust(self, name: str) -> bool:
        data = as_dict(read_json(self.trust_path, {}))
        plugins = as_dict(data.get("plugins"))
        removed = plugins.pop(name, None) is not None
        data["plugins"] = plugins
        write_json(self.trust_path, data, private=True)
        return removed

    def run(self, name: str, argv: list[str]) -> int:
        folder = self._folder(name)
        record = as_dict(self._trusted().get(name))
        current = self.digest(name)
        if not record:
            raise PlatformError(f"plugin {name} is not trusted; read its code, then: asble plugins trust {name}")
        if record.get("sha256") != current:
            raise PlatformError(f"plugin {name} changed since you trusted it, so it was not loaded; review it and "
                                f"trust it again")
        written_for(name, self.manifest(name))
        spec = importlib.util.spec_from_file_location(f"asble_plugin_{name.replace('-', '_')}", folder / "plugin.py")
        if spec is None or spec.loader is None:
            raise PlatformError(f"cannot load plugin {name}")
        module = importlib.util.module_from_spec(spec)
        sys.dont_write_bytecode, previous = True, sys.dont_write_bytecode
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise _plugin_failed(name, "could not be loaded", exc) from exc
        finally:
            sys.dont_write_bytecode = previous
        entry = getattr(module, "main", None)
        if not callable(entry):
            raise PlatformError(f"plugin {name} has no main(argv, context) function")
        try:
            return int(entry(list(argv), PluginContext(home=self.home.root, plugin_dir=folder)) or 0)
        except Exception as exc:  # the plugin's own error, reported as the plugin's, not as Asble's
            raise _plugin_failed(name, "failed", exc) from exc

    def describe(self, name: str) -> str:
        return json.dumps({"manifest": self.manifest(name), "sha256": self.digest(name)}, indent=2)
