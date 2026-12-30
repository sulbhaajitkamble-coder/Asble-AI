"""Add the tunnel key of the computer that ran `asble vps setup` to this user's authorized_keys.

Run by deploy/remote_setup.sh as the login user (so the file keeps its owner, and a link planted
in ~/.ssh cannot send the write elsewhere):

    python3 add_tunnel_key.py TYPE BASE64 COMMENT PORT

The line it writes lets that key do one thing: forward a connection to 127.0.0.1:PORT on this
server, the Asble server.  No shell, no commands (the forced command only reads its input, so
the tunnel ends when the computer's asble ends), no pty, no agent or X11 forwarding, no other
forward.  The person's own keys stay as they are, in place; an earlier line with the same
comment (this computer's, from an earlier setup) is replaced.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

KEY_TYPES = ("ssh-ed25519", "ssh-rsa", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521")


def openssh_version() -> tuple[int, int] | None:
    """This server's OpenSSH version, from ``ssh -V`` (the same package as its sshd on every distribution)."""
    try:
        done = subprocess.run(["ssh", "-V"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10,
                              check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"OpenSSH_(\d+)\.(\d+)", (done.stderr or "") + (done.stdout or ""))
    return (int(found.group(1)), int(found.group(2))) if found else None


def key_options(port: int, version: tuple[int, int] | None) -> str:
    """The authorized_keys options: ``restrict`` (OpenSSH 7.2 and newer) turns everything off,
    then port forwarding alone comes back on, to 127.0.0.1:PORT only."""
    only = f'permitopen="127.0.0.1:{port}",command="cat >/dev/null"'
    if version is not None and version >= (7, 2):
        return "restrict,port-forwarding," + only
    return "no-agent-forwarding,no-X11-forwarding,no-pty,no-user-rc," + only


def key_line(kind: str, data: str, comment: str, port: int, version: tuple[int, int] | None) -> str:
    if kind not in KEY_TYPES or not re.fullmatch(r"[A-Za-z0-9+/=]{20,800}", data):
        raise ValueError("not an SSH public key")
    if not re.fullmatch(r"asble-tunnel-[a-z0-9-]{1,40}", comment) or not 1 <= port <= 65535:
        raise ValueError("not a tunnel key comment and port")
    return f"{key_options(port, version)} {kind} {data} {comment}\n"


def install(home: str, line: str, comment: str) -> str:
    """Write ``line`` into ``home``/.ssh/authorized_keys in place of any line ending in ``comment``."""
    ssh_dir = os.path.join(home, ".ssh")
    path = os.path.join(ssh_dir, "authorized_keys")
    for candidate in (ssh_dir, path):
        if os.path.islink(candidate):
            raise OSError(f"{candidate} is a symbolic link; the tunnel key was not added")
    if not os.path.isdir(ssh_dir):
        os.mkdir(ssh_dir, 0o700)
    lines: list[str] = []
    if os.path.exists(path):
        with open(path, "rb") as handle:
            lines = handle.read().decode("utf-8", "surrogateescape").splitlines(True)
    kept = [old for old in lines if not old.rstrip("\r\n").endswith(" " + comment)]
    if len(kept) != len(lines):  # rewritten in place: the file keeps its mode, owner and security label
        with open(path, "r+b") as handle:
            handle.write("".join(kept).encode("utf-8", "surrogateescape"))
            handle.truncate()
    gap = "\n" if kept and not kept[-1].endswith("\n") else ""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(gap + line)
    return path


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print("usage: add_tunnel_key.py TYPE BASE64 COMMENT PORT", file=sys.stderr)
        return 2
    kind, data, comment, port = argv[0], argv[1], argv[2], int(argv[3])
    home = os.path.expanduser("~")
    if home == "~" or not os.path.isabs(home):
        import pwd

        home = pwd.getpwuid(os.getuid()).pw_dir
    try:
        path = install(home, key_line(kind, data, comment, port, openssh_version()), comment)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 1
    print(f"the tunnel key of that computer is in {path}; it can only open the tunnel to 127.0.0.1:{port}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
