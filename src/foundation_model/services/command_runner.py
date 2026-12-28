"""The process a sandboxed command of coding mode runs in (``/run NAME``), started by ``run_command``
(app/workspace_commands.py) as

    python -I -B command_runner.py SPEC -- PROGRAM [ARGUMENT ...]

SPEC is JSON: the command's name; the files and folders it may read and start programs from
(``run``), only read (``read``) and read and change (``write``); whether it may use the network; the
folders the check must find closed (``closed``: Asble's home, the user's home and ``/``); and the
folder that holds the ``foundation_model`` package.

The runner restricts itself with services/sandbox.py, checks that the sandbox holds, and only then
replaces itself with PROGRAM (``execv``). PROGRAM keeps the runner's process id, its environment
(which run_command chose) and the sandbox, and so does everything PROGRAM starts: the sandbox cannot
be lifted from inside. When the sandbox cannot be set up, or PROGRAM cannot start in it, the runner
says why and exits with 126 before anything of the command has run.

Asble never imports this module: it is run as a script, with ``-I`` so that nothing from the current
folder or from the environment (PYTHONPATH and the like) is loaded into it.
"""

from __future__ import annotations

import json
import os
import resource
import signal
import sys
from pathlib import Path
from typing import Any

CANNOT_RUN = 126  # a shell's exit code for a command that was found but could not run


def _say(message: str) -> int:
    print(f"asble: {message}", file=sys.stderr, flush=True)
    return CANNOT_RUN


def main(raw: list[str]) -> int:
    spec: dict[str, Any] = json.loads(raw[0])
    command = raw[2:] if raw[1:2] == ["--"] else raw[1:]
    name = str(spec.get("name", "the command"))
    if not command:
        return _say(f"{name} did not run: no program was given")
    if spec["package_root"] not in sys.path:
        sys.path.append(spec["package_root"])
    from foundation_model.services import sandbox

    network = bool(spec["network"])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # no core file of the project's code
    try:
        sandbox.restrict(sandbox.Policy(read=[Path(p) for p in spec["read"]], write=[Path(p) for p in spec["write"]],
                                        run=[Path(p) for p in spec["run"]], network=network))
        sandbox.verify([Path(p) for p in spec["closed"]], network=network)
    except sandbox.SandboxError as exc:
        return _say(f"{name} did not run: its sandbox could not be set up ({exc})")
    # Python ignores these signals for itself; the program gets the defaults, as subprocess gives them
    for number in (getattr(signal, attr, None) for attr in ("SIGPIPE", "SIGXFSZ")):
        if number is not None:
            signal.signal(number, signal.SIG_DFL)
    try:
        os.execv(command[0], command)
    except OSError as exc:
        hint = ("; the sandbox does not let it read a file or folder it needs to start: give that folder with "
                "asble workspace allow ... --read FOLDER" if exc.errno in (1, 13) else "")
        return _say(f"{name} could not start {command[0]} in its sandbox ({exc.strerror}){hint}")
    return CANNOT_RUN  # execv does not return


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(130)
