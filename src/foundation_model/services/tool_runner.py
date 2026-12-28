"""The process in which a file tool of coding mode runs on Linux (``list_files``, ``read_file``,
``search_files``), started by app/workspace_tools.py as

    python -I -B [-X utf8] tool_runner.py < REQUEST

REQUEST is JSON on standard input: the tool and its arguments (already checked against the tool's
schema); the workspace folder, and where Asble's home is inside it if it is; Asble's home and the
user's home; the folders the sandbox's check must find closed (those two homes unless they are inside
the folder, and ``/``); and the folder that holds the ``foundation_model`` package.

The runner imports the tools first (Asble's own code), then restricts itself with services/sandbox.py:
it may read the workspace folder, Python's own folders and a few system files, and nothing else; it
can change nothing and has no network. It checks that the sandbox holds, and only then runs the tool,
with the rules it has in the chat's own process (nothing outside the folder, no link out of it, no
secret files, no version-control data), which the sandbox now backs: a file outside the folder cannot
be opened even if a link to it is swapped in while the tool runs.

It writes one line of JSON to standard output: ``{"ok": true, "value": TEXT}``, or ``{"ok": false,
"error": KIND, "message": TEXT}`` with KIND the name of the ToolError the tool raised ("" for any
other failure). When the sandbox cannot be set up, the tool does not run, the answer says why, and
the exit code is 126.

Asble never imports this module: it is run as a script, with ``-I`` so that nothing from the current
folder or from the environment (PYTHONPATH and the like) is loaded into it.
"""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path
from typing import Any

CANNOT_RUN = 126  # a shell's exit code for a command that was found but could not run
MAX_REQUEST_BYTES = 1 << 20
CPU_SECONDS = 30  # a backstop: the chat stops a call after its time limit, and a walk stops itself sooner


def _answer(payload: dict[str, Any]) -> None:
    sys.stdout.buffer.write(json.dumps(payload, ensure_ascii=True).encode("ascii") + b"\n")
    sys.stdout.flush()


def main() -> int:
    request: dict[str, Any] = json.loads(sys.stdin.buffer.read(MAX_REQUEST_BYTES))
    if request["package_root"] not in sys.path:
        sys.path.append(request["package_root"])
    from foundation_model.app.workspace import Workspace
    from foundation_model.app.workspace_tools import run_tool
    from foundation_model.core.errors import ToolError
    from foundation_model.services import sandbox
    from foundation_model.services.plugin_context import runtime_paths

    name = str(request["tool"])
    root = Path(request["root"])
    workspace = Workspace(root=root, home_inside=tuple(request["home_inside"]))
    asble_home, user_home = Path(request["asble_home"]), Path(request["user_home"])
    read = [root, *map(Path, sandbox.SYSTEM), *map(Path, sandbox.SYSTEM_FILES),
            *runtime_paths(asble_home=asble_home, user_home=user_home)]
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # no core file holding the folder's text
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS + 1))
    try:
        sandbox.restrict(sandbox.Policy(read=read, write=[], run=[], network=False))
        sandbox.verify([Path(p) for p in request["closed"]], network=False)
    except sandbox.SandboxError as exc:
        _answer({"ok": False, "error": "", "message": f"{name} did not run: its sandbox could not be set up ({exc})"})
        return CANNOT_RUN
    try:
        value = run_tool(workspace, name, request["arguments"])
    except ToolError as exc:  # the tool's own refusal or limit, as it would be in the chat's process
        _answer({"ok": False, "error": type(exc).__name__, "message": str(exc)})
        return 0
    except Exception as exc:  # noqa: BLE001 - reported to the chat, as an error of a tool in its own process is
        _answer({"ok": False, "error": "", "message": str(exc) or type(exc).__name__})
        return 1
    _answer({"ok": True, "value": value})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:  # Ctrl+C in the chat stops the call
        sys.exit(130)
