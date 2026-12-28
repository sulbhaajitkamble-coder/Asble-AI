"""A sandbox for code that Asble runs for the owner but did not write: its plugins, and the commands
coding mode runs in a project (its tests, which run code the model may have written). Linux only.

Two features of the Linux kernel that any user may use. Every program the sandboxed code starts
inherits both, and neither can be lifted from inside:

* **Landlock** (Linux 5.13 or later, when the kernel has it turned on): the process can open only the
  files and folders it was given, each for reading, or for reading and changing. It cannot trace or
  inspect other programs either, and with Landlock 6 or later (Linux 6.12) it cannot send them signals
  or reach their abstract sockets. With Landlock 4 or later, TCP is refused by Landlock as well as by
  seccomp.
* **seccomp**: no new sockets of any kind (with network access granted, only IPv4 and IPv6 ones), so no
  network and none of the local sockets other programs listen on (an SSH agent's, Docker's, the
  desktop's); no io_uring, which could get around that rule; no kernel keyrings; and no typing into a
  terminal (TIOCSTI, TIOCLINUX). Only the machine's own system call convention is allowed: on x86-64 the
  32-bit and x32 ones, which could get around the rules, are refused. Under Landlock 1 and 2, which
  cannot stop a file from being truncated, seccomp also refuses truncate(2), openat2(2) and opening a
  file read-only with O_TRUNC.

What it does not hide: which files exist, with their sizes and times (``stat`` is not restricted), and
the CPU and memory the code uses. :func:`restrict` applies the sandbox to the calling process for good;
Asble calls it only in a child process started for that purpose (``services/plugin_runner.py`` for a
plugin, ``services/command_runner.py`` for a command).
"""

from __future__ import annotations

import ctypes
import errno
import os
import platform
import socket
import stat
import sys
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["CERTIFICATE_VARIABLES", "NETWORK_FILES", "SYSTEM", "SYSTEM_FILES", "Policy", "SandboxError", "Support",
           "restrict", "seccomp_program", "support", "verify"]

# What every sandbox gives. Read and start programs: the system's programs and libraries. Read: the
# system files that most programs read when they start (the dynamic linker's cache, the time zone,
# OpenSSL's settings, the table of file types); with network access also those that name hosts,
# resolvers and certificates. None of them is secret: every account on the machine may read them.
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
SYSTEM_FILES = ("/etc/ld.so.cache", "/etc/localtime", "/etc/ssl/openssl.cnf", "/etc/mime.types")
NETWORK_FILES = ("/etc/ssl", "/etc/pki", "/etc/ca-certificates", "/etc/resolv.conf", "/etc/hosts",
                 "/etc/nsswitch.conf", "/etc/gai.conf", "/etc/host.conf", "/etc/protocols", "/etc/services")
# Variables that name the certificates a program checks its connections with
CERTIFICATE_VARIABLES = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")


class SandboxError(RuntimeError):
    """The sandbox could not be set up, or does not hold: nothing may run in it."""


# The audit architecture and the system call numbers of each machine the filter knows.
_MACHINES: dict[str, dict[str, int]] = {
    "x86_64": {"arch": 0xC000003E, "landlock_create_ruleset": 444, "landlock_add_rule": 445,
               "landlock_restrict_self": 446, "socket": 41, "ioctl": 16, "io_uring_setup": 425,
               "io_uring_enter": 426, "io_uring_register": 427, "add_key": 248, "request_key": 249,
               "keyctl": 250, "truncate": 76, "open": 2, "openat": 257, "openat2": 437},
    "aarch64": {"arch": 0xC00000B7, "landlock_create_ruleset": 444, "landlock_add_rule": 445,
                "landlock_restrict_self": 446, "socket": 198, "ioctl": 29, "io_uring_setup": 425,
                "io_uring_enter": 426, "io_uring_register": 427, "add_key": 217, "request_key": 218,
                "keyctl": 219, "truncate": 45, "openat": 56, "openat2": 437},
}
_DENIED = ("io_uring_setup", "io_uring_enter", "io_uring_register", "add_key", "request_key", "keyctl")
_X32_BIT = 0x40000000  # x86-64 system call numbers with this bit are the x32 convention

# Landlock (include/uapi/linux/landlock.h)
_CREATE_RULESET_VERSION = 1 << 0
_RULE_PATH_BENEATH = 1
_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_REMOVE_DIR, _REMOVE_FILE, _MAKE_CHAR, _MAKE_DIR = 1 << 4, 1 << 5, 1 << 6, 1 << 7
_MAKE_REG, _MAKE_SOCK, _MAKE_FIFO, _MAKE_BLOCK = 1 << 8, 1 << 9, 1 << 10, 1 << 11
_MAKE_SYM, _REFER, _TRUNCATE, _IOCTL_DEV = 1 << 12, 1 << 13, 1 << 14, 1 << 15
_FILE_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE | _IOCTL_DEV  # what a rule on a file may hold
_NET_BIND_TCP, _NET_CONNECT_TCP = 1 << 0, 1 << 1
_SCOPE_ABSTRACT_UNIX_SOCKET, _SCOPE_SIGNAL = 1 << 0, 1 << 1

# prctl and seccomp (include/uapi/linux/prctl.h, seccomp.h, filter.h)
_PR_GET_SECCOMP, _PR_SET_SECCOMP, _PR_SET_NO_NEW_PRIVS, _PR_GET_NO_NEW_PRIVS = 21, 22, 38, 39
_SECCOMP_MODE_FILTER = 2
_RET_ALLOW, _RET_ERRNO = 0x7FFF0000, 0x00050000
_LD_W_ABS, _AND_K, _JEQ_K, _JGE_K, _RET_K = 0x20, 0x54, 0x15, 0x35, 0x06
_TIOCSTI, _TIOCLINUX = 0x5412, 0x541C
_O_ACCMODE, _O_TRUNC = 0o3, 0o1000  # the same on x86-64 and ARM64

_READ = _READ_FILE | _READ_DIR
_RUN = _READ | _EXECUTE
_WRITE = (_READ | _WRITE_FILE | _REMOVE_DIR | _REMOVE_FILE | _MAKE_DIR | _MAKE_REG | _MAKE_SYM | _MAKE_FIFO
          | _REFER | _TRUNCATE)
_DEVICES = (("/dev/null", _READ_FILE | _WRITE_FILE | _TRUNCATE), ("/dev/zero", _READ_FILE),
            ("/dev/urandom", _READ_FILE), ("/dev/random", _READ_FILE))


@dataclass(frozen=True)
class Support:
    """Whether this machine can sandbox a process, and with which Landlock version."""

    available: bool
    landlock: int = 0  # the Landlock version (its "ABI"), 0 when there is none
    reason: str = ""  # why there is no sandbox; "" when there is one

    def describe(self) -> str:
        if not self.available:
            return f"no sandbox: {self.reason}"
        signals = "" if self.landlock >= 6 else (
            "; a plugin can still send signals to your other programs (Linux 6.12 or later stops that)")
        return f"Landlock {self.landlock} and seccomp{signals}"


@dataclass
class Policy:
    """What a sandboxed process may use; everything else is refused."""

    read: list[Path] = field(default_factory=list)  # files and folders it may read
    write: list[Path] = field(default_factory=list)  # files and folders it may read and change
    run: list[Path] = field(default_factory=list)  # folders of programs and libraries it may read and start
    network: bool = False  # IPv4 and IPv6 sockets; never a local socket


def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(None, use_errno=True)


def _call(libc: ctypes.CDLL, number: int, *args: object) -> int:
    """A system call (``syscall(2)``); every argument is passed at the width of a ``long``."""
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *args)
    if result == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return int(result)


def _prctl(libc: ctypes.CDLL, option: int, arg: object = 0) -> int:
    libc.prctl.restype = ctypes.c_int
    value = ctypes.c_ulong(arg) if isinstance(arg, int) else arg
    return int(libc.prctl(ctypes.c_int(option), value, ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)))


def support() -> Support:
    """Whether :func:`restrict` can work here; it asks the kernel and changes nothing."""
    if not sys.platform.startswith("linux"):
        return Support(False, reason="a sandbox can be made only on Linux")
    machine = platform.machine()
    if machine not in _MACHINES or sys.byteorder != "little":
        return Support(False, reason=f"the sandbox knows the system calls of x86-64 and ARM64 only, not {machine}")
    libc = _libc()
    try:
        abi = _call(libc, _MACHINES[machine]["landlock_create_ruleset"], None, ctypes.c_long(0),
                    ctypes.c_long(_CREATE_RULESET_VERSION))
    except OSError as exc:
        reason = {errno.ENOSYS: "this Linux kernel has no Landlock (it needs Linux 5.13 or later)",
                  errno.EOPNOTSUPP: "Landlock is turned off in this kernel (it is turned on by adding landlock to "
                                    "the kernel's lsm= boot option)"}.get(
            exc.errno or 0, f"Landlock cannot be used here ({exc.strerror})")
        return Support(False, reason=reason)
    if _prctl(libc, _PR_GET_SECCOMP) < 0:
        return Support(False, abi, reason="this Linux kernel has no seccomp filters")
    return Support(True, abi)


def _allow(libc: ctypes.CDLL, number: int, ruleset: int, path: Path, rights: int) -> bool:
    """Add a Landlock rule giving ``rights`` on ``path`` and everything beneath it; False when ``path``
    does not exist (nothing is given)."""
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            rights &= _FILE_RIGHTS
        if not rights:
            return False

        class PathBeneath(ctypes.Structure):
            _pack_ = 1
            _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

        rule = PathBeneath(rights, fd)
        _call(libc, number, ctypes.c_long(ruleset), ctypes.c_long(_RULE_PATH_BENEATH), ctypes.byref(rule),
              ctypes.c_long(0))
        return True
    finally:
        os.close(fd)


def seccomp_program(machine: str, network: bool, *, guard_truncate: bool = False) -> list[tuple[int, int, int, int]]:
    """The seccomp filter as classic BPF instructions ``(code, jump if true, jump if false, k)``.

    ``guard_truncate`` (for Landlock 1 and 2, which cannot stop truncation) also refuses truncate(2),
    openat2(2) (with ENOSYS, so that programs fall back to openat) and opening a file read-only with
    O_TRUNC.
    """
    numbers = _MACHINES[machine]
    deny, nosys = _RET_ERRNO | errno.EACCES, _RET_ERRNO | errno.ENOSYS
    # ("ld", offset into seccomp_data), ("and", k), ("jeq" | "jge", k, label if true, label if false),
    # ("ret", k), ("label", name); a label of None goes on to the next instruction
    asm: list[tuple[Any, ...]] = [("ld", 4), ("jeq", numbers["arch"], None, "deny"), ("ld", 0)]  # arch, then nr
    if machine == "x86_64":
        asm.append(("jge", _X32_BIT, "deny", None))
    asm += [("jeq", numbers["socket"], "socket", None), ("jeq", numbers["ioctl"], "ioctl", None)]
    asm += [("jeq", numbers[name], "deny", None) for name in _DENIED]
    opens = [(name, offset) for name, offset in (("openat", 32), ("open", 24)) if guard_truncate and name in numbers]
    if guard_truncate:
        asm += [("jeq", numbers["truncate"], "deny", None), ("jeq", numbers["openat2"], "nosys", None)]
        asm += [("jeq", numbers[name], name, None) for name, _offset in opens]
    asm += [("ret", _RET_ALLOW), ("label", "socket"), ("ld", 16)]  # the low half of args[0]: the address family
    if network:
        asm += [("jeq", socket.AF_INET, "allow", None), ("jeq", socket.AF_INET6, "allow", None)]
    asm += [("ret", deny), ("label", "ioctl"), ("ld", 24),  # the low half of args[1]: the request
            ("jeq", _TIOCSTI, "deny", None), ("jeq", _TIOCLINUX, "deny", "allow")]
    for name, offset in opens:  # the flags: args[2] of openat, args[1] of open
        asm += [("label", name), ("ld", offset), ("and", _O_ACCMODE | _O_TRUNC), ("jeq", _O_TRUNC, "deny", "allow")]
    asm += [("label", "allow"), ("ret", _RET_ALLOW), ("label", "deny"), ("ret", deny)]
    if guard_truncate:
        asm += [("label", "nosys"), ("ret", nosys)]
    labels: dict[str, int] = {}
    position = 0
    for item in asm:
        if item[0] == "label":
            labels[item[1]] = position
        else:
            position += 1
    program: list[tuple[int, int, int, int]] = []
    for item in asm:
        here = len(program)

        def jump(label: str | None, here: int = here) -> int:
            return 0 if label is None else labels[label] - here - 1

        if item[0] == "ld":
            program.append((_LD_W_ABS, 0, 0, item[1]))
        elif item[0] == "and":
            program.append((_AND_K, 0, 0, item[1]))
        elif item[0] in ("jeq", "jge"):
            program.append((_JEQ_K if item[0] == "jeq" else _JGE_K, jump(item[2]), jump(item[3]), item[1]))
        elif item[0] == "ret":
            program.append((_RET_K, 0, 0, item[1]))
    if any(not 0 <= jt <= 255 or not 0 <= jf <= 255 for _code, jt, jf, _k in program):
        raise SandboxError("the seccomp filter has a jump out of range")
    return program


def _install_seccomp(libc: ctypes.CDLL, machine: str, network: bool, guard_truncate: bool) -> None:
    class SockFilter(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8),
                    ("k", ctypes.c_uint32)]

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(SockFilter))]

    program = seccomp_program(machine, network, guard_truncate=guard_truncate)
    filters = (SockFilter * len(program))(*(SockFilter(*instruction) for instruction in program))
    prog = SockFprog(len(program), ctypes.cast(filters, ctypes.POINTER(SockFilter)))
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(ctypes.c_int(_PR_SET_SECCOMP), ctypes.c_ulong(_SECCOMP_MODE_FILTER), ctypes.byref(prog),
                  ctypes.c_ulong(0), ctypes.c_ulong(0)) != 0:
        raise SandboxError(f"the seccomp filter could not be installed ({os.strerror(ctypes.get_errno())})")


def _threads() -> int:
    """The threads of this process, those not started by Python included (from /proc when it can)."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii", errors="replace").splitlines():
            if line.startswith("Threads:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return threading.active_count()


def restrict(policy: Policy) -> Support:
    """Restrict this process, and every program it starts, to ``policy``, for good.

    Never call this in a process that has other work to do: call it in a child process started for
    the code to be sandboxed. Raises :class:`SandboxError` when the sandbox cannot be set up; the
    process must then exit without running that code.
    """
    status = support()
    if not status.available:
        raise SandboxError(status.reason)
    if _threads() != 1:
        raise SandboxError("another thread is running in this process, and it would not be restricted")
    machine = platform.machine()
    numbers = _MACHINES[machine]
    libc = _libc()
    if _prctl(libc, _PR_SET_NO_NEW_PRIVS, 1) != 0:
        raise SandboxError(f"no_new_privs could not be set ({os.strerror(ctypes.get_errno())})")
    abi = status.landlock
    handled = (1 << 13) - 1 | (_REFER if abi >= 2 else 0) | (_TRUNCATE if abi >= 3 else 0) | (
        _IOCTL_DEV if abi >= 5 else 0)

    class RulesetAttr(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64),
                    ("scoped", ctypes.c_uint64)]

    attr = RulesetAttr(handled, (_NET_BIND_TCP | _NET_CONNECT_TCP) if abi >= 4 and not policy.network else 0,
                       (_SCOPE_ABSTRACT_UNIX_SOCKET | _SCOPE_SIGNAL) if abi >= 6 else 0)
    size = 24 if abi >= 6 else 16 if abi >= 4 else 8  # the fields this Landlock version knows
    try:
        ruleset = _call(libc, numbers["landlock_create_ruleset"], ctypes.byref(attr), ctypes.c_long(size),
                        ctypes.c_long(0))
    except OSError as exc:
        raise SandboxError(f"the Landlock rules could not be made ({exc.strerror})") from exc
    try:
        for paths, rights in ((policy.run, _RUN), (policy.read, _READ), (policy.write, _WRITE)):
            for path in paths:
                _allow(libc, numbers["landlock_add_rule"], ruleset, Path(path), rights & handled)
        for device, rights in _DEVICES:
            _allow(libc, numbers["landlock_add_rule"], ruleset, Path(device), rights & handled)
        _call(libc, numbers["landlock_restrict_self"], ctypes.c_long(ruleset), ctypes.c_long(0))
    except OSError as exc:
        raise SandboxError(f"the Landlock rules could not be applied ({exc.strerror})") from exc
    finally:
        os.close(ruleset)
    _install_seccomp(libc, machine, policy.network, guard_truncate=abi < 3)
    return status


def verify(forbidden: Iterable[Path], *, network: bool) -> None:
    """Check from inside a sandbox that it holds: no_new_privs and the seccomp filter are in place, none
    of the ``forbidden`` folders that exist can be opened, and without network access no socket can be
    made. Raises :class:`SandboxError` if not."""
    libc = _libc()
    if _prctl(libc, _PR_GET_NO_NEW_PRIVS) != 1 or _prctl(libc, _PR_GET_SECCOMP) != _SECCOMP_MODE_FILTER:
        raise SandboxError("no_new_privs or the seccomp filter is not in place")
    for folder in forbidden:
        try:
            fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        except (PermissionError, FileNotFoundError):
            continue
        except OSError as exc:
            raise SandboxError(f"the check could not open {folder} ({exc.strerror})") from exc
        os.close(fd)
        raise SandboxError(f"{folder} could still be read")
    if not network:
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        except PermissionError:
            return
        probe.close()
        raise SandboxError("a network socket could still be made")
