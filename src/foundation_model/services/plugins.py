"""Plugins: extra ``asble`` commands, run only after the owner has trusted their exact code.

A plugin is a folder in ``ASBLE_HOME/plugins/NAME/`` with ``plugin.json`` (name, version,
description; optionally the interface version it was written for and the permissions it asks for)
and ``plugin.py`` defining ``main(argv, context) -> int``.  Nothing in a plugin folder runs until
``asble plugins trust NAME`` records the SHA-256 of every file in it; if any file changes afterwards
the plugin is refused until it is trusted again.

A trusted plugin runs in a sandbox (``services/sandbox.py``), in a process of its own
(``services/plugin_runner.py``): it reads its own folder, the files named on its command line and
the paths it asked for; it changes only its data folder (``ASBLE_HOME/plugin-data/NAME``) and the
paths it asked to change; it makes no network connection unless it asked for the network; and it
gets none of the environment's keys or tokens.  A plugin trusted with ``--no-sandbox`` runs in this
process with this user's rights, as every plugin did before interface version 2.  The server never
loads plugins.  See docs/PLUGINS.md and docs/PLUGIN_DEVELOPMENT.md.
"""

from __future__ import annotations

import codecs
import contextlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from foundation_model.services import sandbox
from foundation_model.services.paths import Home, PlatformError, as_dict, read_json, write_json
from foundation_model.services.plugin_context import (
    MAX_PLUGIN_BYTES,
    PLUGIN_API_VERSION,
    PluginContext,
    PluginTooLarge,
    folder_digest,
    refusal,
    resolved,
    secret_warning,
    within,
)

__all__ = ["MAX_PERMISSIONS", "PLUGIN_API_VERSION", "Permissions", "PluginContext", "PluginManager", "permissions",
           "written_for"]

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
_RUNNER = Path(__file__).resolve().with_name("plugin_runner.py")
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # the folder that holds the foundation_model package
MAX_PERMISSIONS = 20  # paths a plugin may ask for in plugin.json
# A sandboxed plugin's environment holds these when they are set, and no other variable: no key, token
# or socket address. With network access, also the proxy and certificate settings.
_KEPT = ("LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "TERM", "COLORTERM", "NO_COLOR", "COLUMNS",
         "LINES", "TZ", "USER", "LOGNAME")
_PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy",
            "all_proxy")
_CERTIFICATES = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")


@dataclass(frozen=True)
class Permissions:
    """What a plugin asks for in plugin.json, beyond its own folder and its data folder."""

    read: tuple[str, ...] = ()  # paths as written: absolute, or starting with ~/
    write: tuple[str, ...] = ()
    network: bool = False

    def summary(self) -> str:
        parts = (["network"] if self.network else []) + [
            f"{len(paths)} to {verb}" for paths, verb in ((self.read, "read"), (self.write, "change")) if paths]
        return ", ".join(parts)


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


def permissions(name: str, manifest: dict[str, Any]) -> Permissions:
    """What plugin NAME asks for (``permissions`` in plugin.json): paths to read, paths to change and
    the network.  A PlatformError, before any of its code runs, when they are not written as
    docs/PLUGIN_DEVELOPMENT.md says."""
    raw = manifest.get("permissions")
    if raw is None:
        return Permissions()
    where = f"plugin {name}: permissions in plugin.json"
    if not isinstance(raw, dict):
        raise PlatformError(f"{where} must be an object with read, write and network; it was not loaded")
    unknown = sorted(set(raw) - {"read", "write", "network"})
    if unknown:
        raise PlatformError(f"{where} has {', '.join(unknown)}, which this Asble does not know (it knows read, write "
                            f"and network); it was not loaded")
    network = raw.get("network", False)
    if not isinstance(network, bool):
        raise PlatformError(f"{where}: network must be true or false; it was not loaded")
    lists: dict[str, tuple[str, ...]] = {}
    for key in ("read", "write"):
        value = raw.get(key, [])
        if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
            raise PlatformError(f"{where}: {key} must be a list of paths; it was not loaded")
        for item in value:
            if not (item.startswith("/") or item == "~" or item.startswith("~/")):
                raise PlatformError(f"{where}: {item!r} in {key} is not a full path (start it with / or ~/); "
                                    f"it was not loaded")
        lists[key] = tuple(value)
    if len(lists["read"]) + len(lists["write"]) > MAX_PERMISSIONS:
        raise PlatformError(f"{where} asks for more than {MAX_PERMISSIONS} paths; it was not loaded")
    return Permissions(lists["read"], lists["write"], network)


def _plugin_failed(name: str, what: str, exc: Exception) -> Exception:
    """One line naming the plugin and its error; ``ASBLE_DEBUG=1`` keeps the traceback for its author."""
    if os.environ.get("ASBLE_DEBUG"):
        return exc
    return PlatformError(f"plugin {name} {what}: {type(exc).__name__}: {exc} (ASBLE_DEBUG=1 shows the traceback)")


def _note(message: str) -> None:
    print(f"({message})", file=sys.stderr)


class PluginManager:
    def __init__(self, home: Home) -> None:
        self.home = home
        self.directory = home.plugins_dir
        self.trust_path = self.directory / "trusted.json"

    def _trusted(self) -> dict[str, Any]:
        return as_dict(as_dict(read_json(self.trust_path, {})).get("plugins"))

    def digest(self, name: str) -> str:
        try:
            return folder_digest(self._folder(name))[0]
        except PluginTooLarge as exc:
            raise PlatformError(f"plugin {name} is larger than {MAX_PLUGIN_BYTES} bytes") from exc

    def _folder(self, name: str) -> Path:
        if not _NAME.match(name):
            raise PlatformError("a plugin name is lower-case letters, digits and '-'")
        folder = self.directory / name
        if not (folder / "plugin.py").is_file():
            raise PlatformError(f"no plugin {name} (expected {folder / 'plugin.py'})")
        return folder

    def manifest(self, name: str) -> dict[str, Any]:
        return as_dict(read_json(self._folder(name) / "plugin.json", {}))

    def data_dir(self, name: str) -> Path:
        """Plugin NAME's folder for data it keeps between runs (``ASBLE_HOME/plugin-data/NAME``, private to
        this account), with ``tmp/`` for its temporary files; made when first needed."""
        if not _NAME.match(name):
            raise PlatformError("a plugin name is lower-case letters, digits and '-'")
        folder = self.home.plugin_data_dir / name
        (folder / "tmp").mkdir(parents=True, exist_ok=True)
        for path in (self.home.plugin_data_dir, folder, folder / "tmp"):
            os.chmod(path, 0o700)
        return folder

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
            try:
                asks = permissions(name, manifest).summary()
            except PlatformError:
                asks = "invalid permissions"
            rows.append({"name": name, "status": status, "sandbox": record.get("sandbox", True) is not False
                         if record else None, "asks_for": asks, "version": manifest.get("version"),
                         "description": manifest.get("description"), "sha256": current[:16]})
        return rows

    def access(self, name: str, *, sandboxed: bool = True) -> list[str]:
        """What plugin NAME can do once trusted, in words for the owner to read before trusting it.  A
        PlatformError when its permissions are not well formed."""
        asked = permissions(name, self.manifest(name))
        if not sandboxed:
            return ["Without a sandbox it runs with all your rights: it can read, change and send any file you can."]
        asble_home, user_home = self.home.root.resolve(), Path.home().resolve()
        asks: list[str] = []
        for paths, purpose, verb in ((asked.read, "read", "read"), (asked.write, "write", "read and change")):
            for raw in paths:
                path = Path(os.path.expanduser(raw))
                real = resolved(path) or path.absolute()
                reason = refusal(real, asble_home=asble_home, user_home=user_home, purpose=purpose)
                if reason:
                    asks.append(f"  {verb} {raw}: not given ({reason})")
                    continue
                careful = [text for text in (secret_warning(real, user_home),
                                             "it is in Asble's home" if within(real, asble_home) else "") if text]
                asks.append(f"  {verb} {raw}" + (f"  (careful: {'; '.join(careful)})" if careful else "")
                            + ("" if resolved(path) else "  (it does not exist now; it is given once it does)"))
        if asked.network:
            asks.append("  use the network: whatever it can read, it can send anywhere")
        lines = [f"In its sandbox it can read its own folder and the files you name when you run it, and keep data in "
                 f"{self.home.plugin_data_dir / name}.", *(["It also asks to:", *asks] if asks else
                                                          ["It asks for nothing more."])]
        status = sandbox.support()
        if not status.available:
            lines.append(f"This machine cannot make a sandbox ({status.reason}), so it will not run here unless you "
                         f"trust it with --no-sandbox.")
        return lines

    def trust(self, name: str, *, sandboxed: bool = True) -> str:
        digest = self.digest(name)
        permissions(name, self.manifest(name))  # a plugin whose permissions cannot be read is not trusted
        data = as_dict(read_json(self.trust_path, {}))
        data.setdefault("plugins", {})[name] = {"sha256": digest, "sandbox": sandboxed,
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

    def run(self, name: str, argv: Sequence[str], *, read: Sequence[str] = (), write: Sequence[str] = ()) -> int:
        """Run trusted plugin NAME with ``argv``; ``read`` and ``write`` are paths the owner gives it for this
        run only (``--read``, ``--write``).  Returns its exit code."""
        folder = self._folder(name)
        record = as_dict(self._trusted().get(name))
        current = self.digest(name)
        if not record:
            raise PlatformError(f"plugin {name} is not trusted; read its code, then: asble plugins trust {name}")
        if record.get("sha256") != current:
            raise PlatformError(f"plugin {name} changed since you trusted it, so it was not loaded; review it and "
                                f"trust it again")
        manifest = self.manifest(name)
        written_for(name, manifest)
        asked = permissions(name, manifest)
        data_dir = self.data_dir(name)
        if record.get("sandbox", True) is False:
            if read or write:
                _note("--read and --write change nothing for a plugin without a sandbox: it can already read and "
                      "change all your files")
            return self._run_here(name, folder, argv, data_dir)
        status = sandbox.support()
        if not status.available:
            raise PlatformError(f"plugin {name} runs in a sandbox, and this machine cannot make one: {status.reason}. "
                                f"To run it anyway, with all your rights: asble plugins trust {name} --no-sandbox")
        reads, writes = self._grants(name, asked, read, write)
        spec = {"name": name, "plugin_dir": str(folder.resolve()), "sha256": current, "home": str(self.home.root),
                "asble_home": str(self.home.root.resolve()), "user_home": str(Path.home().resolve()),
                "data_dir": str(data_dir), "read": reads, "write": [str(data_dir), *writes],
                "network": asked.network, "package_root": str(_PACKAGE_ROOT),
                "debug": bool(os.environ.get("ASBLE_DEBUG"))}
        return _spawn(spec, list(argv), _environment(self.home, data_dir, asked.network))

    def _grants(self, name: str, asked: Permissions, read: Sequence[str],
                write: Sequence[str]) -> tuple[list[str], list[str]]:
        """The paths, beyond its own folders and the files named on its command line, that a run of plugin
        NAME may read and may change: those it asked for in plugin.json that exist and may be given (a
        note for each of the others), and those the owner gave with --read and --write (a PlatformError
        for one that cannot be given)."""
        asble_home, user_home = self.home.root.resolve(), Path.home().resolve()
        reads: list[str] = []
        writes: list[str] = []
        for paths, purpose, target in ((asked.read, "read", reads), (asked.write, "write", writes)):
            for raw in paths:
                real = resolved(Path(os.path.expanduser(raw)))
                reason = "it does not exist" if real is None else refusal(
                    real, asble_home=asble_home, user_home=user_home, purpose=purpose)
                if reason or real is None:
                    _note(f"{raw}, which plugin {name} asks to {'read' if purpose == 'read' else 'change'}, is not "
                          f"given to it: {reason}")
                else:
                    target.append(str(real))
        for given, purpose, target, flag in ((read, "read", reads, "--read"), (write, "write", writes, "--write")):
            for raw in given:
                real = resolved(Path(raw).expanduser())
                if real is None:
                    raise PlatformError(f"{flag} {raw}: there is no such file or folder")
                reason = refusal(real, asble_home=asble_home, user_home=user_home, purpose=purpose)
                if reason:
                    raise PlatformError(f"{flag} {raw} cannot be given to a plugin: {reason}")
                target.append(str(real))
        if asked.network:  # the certificates its connections are checked with
            for key in _CERTIFICATES:
                real = resolved(Path(os.environ[key])) if os.environ.get(key) else None
                if real is not None and not refusal(real, asble_home=asble_home, user_home=user_home, purpose="read"):
                    reads.append(str(real))
        return reads, writes

    def _run_here(self, name: str, folder: Path, argv: Sequence[str], data_dir: Path) -> int:
        """Run a plugin trusted with --no-sandbox inside this process, with this user's rights."""
        _note(f"plugin {name} runs without a sandbox, with all your rights: it was trusted with --no-sandbox")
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
        context = PluginContext(home=self.home.root, plugin_dir=folder, data_dir=data_dir, sandboxed=False)
        try:
            result = int(entry(list(argv), context) or 0)
        except Exception as exc:  # the plugin's own error, reported as the plugin's, not as Asble's
            raise _plugin_failed(name, "failed", exc) from exc
        return result if 0 <= result <= 255 else 1  # as in its sandbox: an exit status holds 0 to 255

    def describe(self, name: str) -> str:
        return json.dumps({"manifest": self.manifest(name), "sha256": self.digest(name)}, indent=2)


def _environment(home: Home, data_dir: Path, network: bool) -> dict[str, str]:
    """A sandboxed plugin's environment: a fixed PATH, its data folder as HOME (and TMPDIR inside it),
    ASBLE_HOME, the language and terminal settings, and with network access the proxy and certificate
    settings.  No other variable, so no key, token or socket address."""
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(data_dir), "TMPDIR": str(data_dir / "tmp"),
           "ASBLE_HOME": str(home.root)}
    for key in _KEPT + ((_PROXIES + _CERTIFICATES) if network else ()):
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    if "USER" not in env and "LOGNAME" not in env:  # the sandbox cannot read /etc/passwd to find it
        with contextlib.suppress(ImportError, KeyError):
            import pwd

            env["USER"] = env["LOGNAME"] = pwd.getpwuid(os.getuid()).pw_name
    return env


def _fileno(stream: Any) -> int | None:
    try:
        return int(stream.fileno())
    except (AttributeError, OSError, ValueError):  # a stream without a file descriptor (a test's capture)
        return None


def _forward(pipe: IO[bytes], target: Any) -> None:
    """Copy a plugin's output from its pipe to ``target``, a text stream without a file descriptor."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        while chunk := os.read(pipe.fileno(), 65536):
            target.write(decoder.decode(chunk))
            target.flush()
        target.write(decoder.decode(b"", final=True))
    except (OSError, ValueError):  # the stream was closed: the rest is dropped
        pass
    finally:
        pipe.close()


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Stop a plugin and every program it started: SIGINT (a KeyboardInterrupt in the plugin), then
    SIGTERM, then SIGKILL, each sent to its whole process group, two seconds apart."""
    for number, grace in ((signal.SIGINT, 2.0), (signal.SIGTERM, 2.0), (signal.SIGKILL, 10.0)):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, number)
        try:
            process.wait(timeout=grace)
            return
        except (subprocess.TimeoutExpired, KeyboardInterrupt):  # Ctrl+C again: on to the next signal
            continue


def _spawn(spec: dict[str, Any], argv: list[str], env: dict[str, str]) -> int:
    """Run plugin_runner.py for ``spec`` in a session of its own (so with no controlling terminal), its
    output going where Asble's goes.  Returns the plugin's exit code; 130 after Ctrl+C."""
    stdin, stdout, stderr = (_fileno(stream) for stream in (sys.stdin, sys.stdout, sys.stderr))
    piped = stdout is None or stderr is None
    command = [sys.executable, "-I", "-B", *(["-X", "utf8"] if piped or sys.flags.utf8_mode else []), str(_RUNNER),
               json.dumps(spec), "--", *argv]
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    try:
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL if stdin is None else stdin,
                                   stdout=subprocess.PIPE if stdout is None else stdout,
                                   stderr=subprocess.PIPE if stderr is None else stderr,
                                   start_new_session=True, close_fds=True)
    except OSError as exc:
        raise PlatformError(f"plugin {spec['name']} could not be started: {exc}") from exc
    threads = [threading.Thread(target=_forward, args=(pipe, target), daemon=True)
               for pipe, target in ((process.stdout, sys.stdout), (process.stderr, sys.stderr)) if pipe is not None]
    for thread in threads:
        thread.start()
    interrupted = False
    try:
        process.wait()
    except KeyboardInterrupt:
        interrupted = True
        _stop(process)
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)  # programs it started and left running end with it
        for thread in threads:
            thread.join(timeout=10)
    if interrupted:
        return 130
    code = process.returncode
    return 128 - code if code < 0 else code
