"""The process a sandboxed plugin runs in, started by ``PluginManager.run`` (services/plugins.py) as

    python -I -B [-X utf8] plugin_runner.py SPEC -- ARGUMENTS...

SPEC is JSON: the plugin's name, folder and trusted SHA-256; Asble's home and the user's home; the
plugin's data folder; the other paths it is given to read and to change; whether it may use the
network; the folder that holds the ``foundation_model`` package; and whether ASBLE_DEBUG is set.

The runner restricts itself with services/sandbox.py, checks that the sandbox holds, reads the
plugin's files again and checks them against the trusted SHA-256, and only then runs the code it
read: ``main(ARGUMENTS, context)``. Its exit code is the plugin's. Asble never imports this module:
it is run as a script, with ``-I`` so that nothing from the current folder or from the environment
(PYTHONPATH and the like) is loaded into it.
"""

from __future__ import annotations

import importlib.util
import json
import resource
import sys
import traceback
from pathlib import Path
from typing import Any

# Read and run: the system's programs and libraries. Read: a few system files most programs need,
# and with network access the ones that name hosts, resolvers and certificates.
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
SYSTEM_FILES = ("/etc/ld.so.cache", "/etc/localtime")
NETWORK_FILES = ("/etc/ssl", "/etc/pki", "/etc/ca-certificates", "/etc/resolv.conf", "/etc/hosts",
                 "/etc/nsswitch.conf", "/etc/gai.conf", "/etc/host.conf", "/etc/protocols", "/etc/services")


def _say(message: str) -> int:
    print(f"asble plugins: {message}", file=sys.stderr)
    return 1


def _failed(name: str, what: str, exc: BaseException, debug: bool) -> int:
    """One line naming the plugin and its error; with ASBLE_DEBUG the traceback, for its author."""
    if debug:
        traceback.print_exception(exc)
        return 1
    return _say(f"plugin {name} {what}: {type(exc).__name__}: {exc} (ASBLE_DEBUG=1 shows the traceback)")


def main(raw: list[str]) -> int:
    spec: dict[str, Any] = json.loads(raw[0])
    arguments = raw[2:] if raw[1:2] == ["--"] else raw[1:]
    if spec["package_root"] not in sys.path:
        sys.path.append(spec["package_root"])
    from foundation_model.services import sandbox
    from foundation_model.services.plugin_context import (
        PLUGIN_API_VERSION,
        PluginContext,
        PluginTooLarge,
        folder_digest,
        named_paths,
        refusal,
    )

    name, debug, network = spec["name"], bool(spec["debug"]), bool(spec["network"])
    folder = Path(spec["plugin_dir"])
    asble_home, user_home = Path(spec["asble_home"]), Path(spec["user_home"])
    read = [folder, *map(Path, spec["read"]), *map(Path, SYSTEM_FILES)]
    if network:
        read += map(Path, NETWORK_FILES)
    named, notes = named_paths(arguments, asble_home=asble_home, user_home=user_home)  # what the owner named
    for note in notes:
        print(f"({note})", file=sys.stderr)
    read += named
    # where Python imports from (the standard library, site-packages, Asble itself), and its own folders,
    # which a Python the plugin starts reads first (a virtual environment's pyvenv.cfg)
    for place in (*sys.path, sys.prefix, sys.exec_prefix, sys.base_prefix, sys.base_exec_prefix):
        path = Path(place).resolve() if place else None
        if path is not None and path.exists() and not refusal(path, asble_home=asble_home, user_home=user_home,
                                                             purpose="runtime"):
            read.append(path)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        sandbox.restrict(sandbox.Policy(read=read, write=[Path(p) for p in spec["write"]],
                                        run=[Path(p) for p in SYSTEM], network=network))
        sandbox.verify([asble_home, user_home, Path("/")], network=network)
    except sandbox.SandboxError as exc:
        return _say(f"plugin {name} did not run: its sandbox could not be set up ({exc})")
    try:  # the files as they are now, read inside the sandbox: the code that runs is the code checked
        digest, code = folder_digest(folder)
    except (OSError, PluginTooLarge) as exc:
        return _say(f"plugin {name} could not be read in its sandbox ({exc}), so it was not loaded")
    if digest != spec["sha256"]:
        return _say(f"plugin {name} changed since you trusted it, so it was not loaded; review it and trust it again")
    location = folder / "plugin.py"
    module_name = f"asble_plugin_{name.replace('-', '_')}"
    module_spec = importlib.util.spec_from_loader(module_name, loader=None, origin=str(location))
    if module_spec is None:
        return _say(f"cannot load plugin {name}")
    module = importlib.util.module_from_spec(module_spec)
    module.__file__ = str(location)
    sys.modules[module_name] = module
    try:
        exec(compile(code, str(location), "exec"), module.__dict__)  # the code the owner trusted, as hashed above
    except Exception as exc:  # noqa: BLE001 - the plugin's own error, reported in one line
        return _failed(name, "could not be loaded", exc, debug)
    entry = getattr(module, "main", None)
    if not callable(entry):
        return _say(f"plugin {name} has no main(argv, context) function")
    context = PluginContext(home=Path(spec["home"]), plugin_dir=folder, api_version=PLUGIN_API_VERSION,
                            data_dir=Path(spec["data_dir"]), sandboxed=True)
    try:
        result = int(entry(list(arguments), context) or 0)
    except Exception as exc:  # noqa: BLE001 - the plugin's own error, reported as the plugin's, not as Asble's
        return _failed(name, "failed", exc, debug)
    return result if 0 <= result <= 255 else 1  # an exit status holds 0 to 255; anything else is a failure


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:  # Ctrl+C in Asble stops the plugin: quietly, as it would stop Asble
        sys.exit(130)
