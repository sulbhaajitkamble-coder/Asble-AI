"""Best-effort isolated execution of Python code, for code benchmarks only.

Model-generated code is untrusted.  :func:`run_python` executes it:

* only through the Python interpreter, never through a shell, as a separate process in its own
  session, in an empty temporary working directory that is deleted afterwards;
* in isolated mode (``-I``: no user site-packages, ``PYTHON*`` variables ignored, the script's
  directory not on ``sys.path``) with ``-B``, and a minimal environment (no proxy settings,
  credentials or ``HOME``);
* under resource limits: CPU seconds, address space, size of written files, open files, and no
  core dumps; output goes to size-limited files, so it cannot exhaust memory;
* with a wall-clock timeout, after which the whole process group is killed;
* without network access when Linux namespaces allow it (``unshare``); the result's
  ``network_isolated`` says whether that was the case.

**This is not a security boundary** against deliberately malicious code: there is no system-call
filter, the filesystem is the host's (read access is not restricted) and the process runs as
the same user.  Run code benchmarks only inside a disposable container or VM.  Execution also
requires an explicit opt-in: ``allow_code_execution=True`` here, ``--allow-code-execution`` on
the command line.
"""

from __future__ import annotations

import contextlib
import functools
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from foundation_model.core.errors import UnsafeOperationError

_MINIMAL_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8"}


@dataclass
class SandboxLimits:
    timeout_seconds: float = 10.0
    cpu_seconds: int = 10
    memory_mib: int = 1024
    max_file_mib: int = 16
    max_open_files: int = 64
    max_output_bytes: int = 65536


@dataclass
class SandboxResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float
    network_isolated: bool

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


@functools.lru_cache(maxsize=1)
def _network_isolation_prefix() -> tuple[str, ...]:
    """The ``unshare`` flags that work here for a network-less child, or ``()``."""
    exe = shutil.which("unshare")
    if exe is None:
        return ()
    for flags in (("-n",), ("-rn",)):
        try:
            ok = subprocess.run([exe, *flags, "true"], capture_output=True, timeout=5, check=False).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        if ok:
            return (exe, *flags)
    return ()


def _apply_limits(limits: SandboxLimits) -> None:  # runs in the child before exec
    def cap(kind: int, value: int) -> None:
        with contextlib.suppress(ValueError, OSError):  # a refused limit keeps its inherited value
            resource.setrlimit(kind, (value, value))

    cap(resource.RLIMIT_CPU, limits.cpu_seconds)
    cap(resource.RLIMIT_AS, limits.memory_mib * 2**20)
    cap(resource.RLIMIT_FSIZE, limits.max_file_mib * 2**20)
    cap(resource.RLIMIT_NOFILE, limits.max_open_files)
    cap(resource.RLIMIT_CORE, 0)


def run_python(code: str, *, allow_code_execution: bool, limits: SandboxLimits | None = None,
               isolate_network: bool = True) -> SandboxResult:
    """Run ``code`` with the Python interpreter under the restrictions described above."""
    if not allow_code_execution:
        raise UnsafeOperationError("executing generated code needs an explicit opt-in (allow_code_execution=True)")
    if sys.platform != "linux":
        raise UnsafeOperationError("the code sandbox is only implemented for Linux")
    limits = limits or SandboxLimits()
    prefix = _network_isolation_prefix() if isolate_network else ()
    workdir = Path(tempfile.mkdtemp(prefix="fm-sandbox-"))
    try:
        program = workdir / "program.py"
        program.write_text(code, encoding="utf-8")
        out_path, err_path = workdir / "stdout.txt", workdir / "stderr.txt"
        command = [*prefix, sys.executable, "-I", "-B", str(program)]
        start = time.monotonic()
        with out_path.open("wb") as out, err_path.open("wb") as err:
            proc = subprocess.Popen(command, cwd=workdir, env=dict(_MINIMAL_ENV), stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=err, start_new_session=True,
                                    preexec_fn=functools.partial(_apply_limits, limits))  # caller is single-threaded
            timed_out = False
            try:
                proc.wait(timeout=limits.timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        duration = time.monotonic() - start

        def read(path: Path) -> str:
            with path.open("rb") as fh:
                return fh.read(limits.max_output_bytes).decode("utf-8", errors="replace")

        return SandboxResult(proc.returncode, read(out_path), read(err_path), timed_out, duration, bool(prefix))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


__all__ = ["SandboxLimits", "SandboxResult", "run_python"]
