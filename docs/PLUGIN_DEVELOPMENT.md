# Writing an Asble plugin

Status: **EXPERIMENTAL**, interface version 2. Read [PLUGINS.md](PLUGINS.md) first, for how plugins are
trusted and run.

## The files

```
ASBLE_HOME/plugins/word-count/
  plugin.json     name, version, description; optionally api_version and permissions
  plugin.py       main(argv, context) -> int
```

* The folder name is the plugin's name: lower-case letters, digits and `-`, at most 32 characters,
  starting with a letter.
* All the files together may hold at most 1 MB.
* Every file in the folder is part of what the owner trusts. Changing any of them, including a data
  file or `plugin.json`, means the plugin must be trusted again. Data the plugin writes goes in its
  data folder instead (`context.data_dir`, below).

`plugin.json`:

```json
{"name": "word-count", "version": "1.0.0", "description": "Count the words, lines and characters of text files."}
```

`plugin.py`:

```python
"""word-count: an example Asble plugin. It only reads the files it is given."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def main(argv: list[str], context: Any) -> int:
    parser = argparse.ArgumentParser(prog="asble plugins run word-count")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for path in args.files:
        text = path.read_text(encoding="utf-8", errors="replace")
        print(f"{path.name}: {len(text.split())} words, {text.count(chr(10))} lines, {len(text)} characters")
    print(f"(plugin interface version {context.api_version}, sandboxed: {context.sandboxed})")
    return 0
```

This example was run in its sandbox as shown in [PLUGINS.md](PLUGINS.md). It needs no permissions:
the files it counts are the ones named on its command line.

## The interface

`main(argv, context)` is called with:

| Argument | What it is |
|---|---|
| `argv` | the words after the plugin's name on the command line, as a list of strings |
| `context.home` | the ASBLE_HOME folder (a `Path`) |
| `context.plugin_dir` | the plugin's own folder (a `Path`) |
| `context.data_dir` | the plugin's data folder, `ASBLE_HOME/plugin-data/NAME` (a `Path`, private to the owner's account): the one folder it can always change, kept between runs and included in backups. Version 2 |
| `context.sandboxed` | `True` when it runs in its sandbox, `False` when the owner trusted it with `--no-sandbox`. Version 2 |
| `context.api_version` | `2`: check it if your plugin depends on this interface |

It returns the exit code: `0` for success. `None` counts as `0`, and a number outside 0 to 255 as `1`.
`sys.exit(N)` and `argparse` errors exit with their own code, and `--help` inside the plugin works as
usual.

If the plugin raises an exception, the command stops with exit code 1, and one line says it was the
plugin's error, for example: `plugin word-count failed: FileNotFoundError: [Errno 2] No such file or
directory: 'no-such-file.txt'`. Set `ASBLE_DEBUG=1` to see the full traceback while you develop.

The plugin is loaded fresh for each run, and no bytecode files are written (they would change what
was trusted).

## Where it runs: its sandbox

A trusted plugin runs in a process of its own, which locks itself into a sandbox before any of the
plugin's code is read: Landlock limits the files it can open, a seccomp filter the sockets it can make
and a few dangerous system calls, and its environment holds no keys. The process then checks that the
sandbox is in place (it must fail to open Asble's home, the user's home folder and `/`), reads the
plugin's files again, checks them against the SHA-256 the owner trusted, and runs exactly the code it
read. Plugins are sandboxed on Linux, on x86-64 and ARM64, from Linux 5.13 with Landlock turned on;
`asble plugins list` says what this machine has.

| | A sandboxed plugin |
|---|---|
| **reads** | its own folder; the files and folders named on its command line (each word, and the value of each `--option=value`, that names something that exists; relative names count from the folder you ran `asble` in); the paths it asks for in `plugin.json` and those the owner gives with `--read`; Python and the packages installed with Asble; the system's programs and libraries (`/usr`, `/bin`, `/lib`, ...), `/etc/ld.so.cache`, `/etc/localtime`, `/etc/ssl/openssl.cnf` and `/etc/mime.types` |
| **changes** | its data folder; the paths it asks to change and those the owner gives with `--write` |
| **runs** | programs in the system's folders. What they do stays in the same sandbox |
| **network** | none: no socket of any kind, so no internet, no local server and no SSH agent, Docker or desktop socket. With `"network": true`, IPv4 and IPv6 sockets (connections to any host, and listening), the proxy settings, and the files that name resolvers, hosts and certificates; Unix sockets stay closed |
| **environment** | `PATH=/usr/local/bin:/usr/bin:/bin`, `HOME` set to its data folder, `TMPDIR` to `tmp/` inside it, `ASBLE_HOME`, `USER` and `LOGNAME`, and the language, time zone and terminal settings (`LANG`, `LC_*`, `TZ`, `TERM`, `COLORTERM`, `NO_COLOR`, `COLUMNS`, `LINES`) when they are set. No other variable, so no key, token or socket address |
| **devices** | `/dev/null`; reads `/dev/zero`, `/dev/urandom` and `/dev/random` |
| **never** | `/`; the owner's home folder or a folder that holds it; a folder that holds ASBLE_HOME; ASBLE_HOME's `credentials/` and `backups/`. Nothing in ASBLE_HOME can be changed. A file in ASBLE_HOME named on the command line is not given unless the owner adds `--read` for it |

**Its input and output are the command's.** It reads from your terminal and writes to it, so `input()`
and `getpass` work. It has no terminal of its own: it cannot type into yours (TIOCSTI is refused). On
Ctrl+C it gets a `KeyboardInterrupt`; if it has not stopped after two seconds it is sent SIGTERM, and
two seconds later SIGKILL, and the command exits with code 130. Programs it starts and leaves running
are stopped when it ends, unless one starts a session of its own (it then stays, still in the sandbox).

**What works**, checked in the sandbox: reading and writing in its data folder, `tempfile`, threads,
`subprocess` with the system's programs (such as `echo` and Python itself), `sqlite3`, `numpy` and the
other packages installed with Asble, `os.cpu_count()`, the time zone, the terminal size, `getpass.getuser()`.

**What does not**: `multiprocessing` locks, queues and pools (they need `/dev/shm`; threads and
`concurrent.futures.ThreadPoolExecutor` work), reading `/proc` and `/sys`, looking up accounts in
`/etc/passwd`, and packages from your own `~/.local` (Python starts in isolated mode). A path it was not
given fails with `PermissionError`.

## Asking for more: `permissions` in plugin.json

```json
{"name": "photo-index", "version": "1.0.0", "description": "Index the photos in ~/Pictures into ~/Documents/photo-index.",
 "permissions": {"read": ["~/Pictures"], "write": ["~/Documents/photo-index"], "network": false}}
```

* `read` and `write` are lists of full paths: each starts with `/` or `~/`. A path to `write` can also
  be read. `network` is `true` or `false` (the default).
* At most 20 paths in all. Anything else in `permissions` (another key, a relative path, a string
  where a list belongs) makes the plugin refused, at `trust` and at `run`, before any of its code runs.
* Ask only for what the description names. The owner sees each path at `trust`, with a warning for one
  that usually holds keys (`~/.ssh`, `~/.aws`, `~/.gnupg`, ...) or is in Asble's home, and a path that
  can never be given (above) is shown as not given.
* Each run gives the paths that exist then. One that does not exist, or that cannot be given, is left
  out with a note, and the plugin runs without it: check before you use one.
* `network: true` lets it connect anywhere. Whatever it can read, it can send.

## What changed from version 1, and how to adapt

| | Version 1 | Version 2 |
|---|---|---|
| runs in | Asble's own process | a process of its own, in a sandbox |
| reads | anything the owner can | its folder, the files named on its command line, what it asks for |
| changes | anything the owner can | its data folder, what it asks to change |
| network | anything | nothing, or with `"network": true` IPv4 and IPv6 connections |
| environment | all of the owner's | no keys or tokens; `HOME` is its data folder |
| `context` | `home`, `plugin_dir`, `api_version` (1) | also `data_dir` and `sandboxed`; `api_version` is 2 |

A plugin written for version 1 is still loaded, in the sandbox. One that reads only the files named on
its command line and prints keeps working as it is, as `word-count` did. One that writes somewhere,
reads other files or uses the network needs `permissions` in its `plugin.json` (a change the owner then
trusts again), or keeps its data in `context.data_dir`. Until then, its owner can trust it with
`--no-sandbox`, which runs it as version 1 did, in Asble's process with all their rights.

## What can change between versions

The interface has a version number, `context.api_version`, now `2`. A plugin can say in `plugin.json`
which version it was written for, with `"api_version": 2`; without it, version 1 is assumed. Asble
refuses, before any of the plugin's code runs, a plugin written for a newer interface than its own, and
says to update Asble, instead of letting it fail half-way.

**Within version 2, these stay as they are:** `main(argv, context)`, called with the two arguments
above and returning the exit code; `context.home`, `context.plugin_dir`, `context.data_dir`,
`context.sandboxed` and `context.api_version`, with the types and meanings in the table; the files
(`plugin.json` with `name`, `version`, `description`, and the optional `api_version` and `permissions`,
and `plugin.py`); the folder name rules and the 1 MB limit, which may loosen but not tighten; and what
the sandbox gives, as listed above, which may grow but not shrink. New attributes may be added to
`context`; one added later is named here with the version it came in, so check
`getattr(context, "NAME", None)` before using it.

**Not part of the interface, so they can change at any time:** Asble's own Python modules
(`foundation_model.*`) and everything in them, the files in ASBLE_HOME other than through
`context.home` and `context.data_dir` (see the rules below), the wording of Asble's messages, and what
the sandbox does not stop (below), which a newer Linux may stop. A plugin that needs Asble to do
something should run an `asble` command, whose `--json` output follows the compatibility policy in
[API_GUIDE.md](API_GUIDE.md#versions-and-compatibility). For now only a plugin trusted with
`--no-sandbox` can: in a sandbox, Asble's own files are out of reach, so `asble` commands fail there.

**A change that would break a plugin written for version 2** (an attribute removed or renamed, `main`
called differently, less given in the sandbox, or a plugin refused that loads today) makes a new
interface version. It is made in a commit whose subject starts with `Breaking:`, which
`asble update --check` names before anything is installed, and this guide says what changed and how to
adapt, as it does above for version 1. Plugins are EXPERIMENTAL, so a version 3 may come sooner than for
a settled interface, but never silently.

## What the sandbox does not stop

* **Metadata.** It can learn whether a path exists, and its size and times, even where it cannot read
  it.
* **Signals, before Linux 6.12.** There it can still send signals to the owner's other programs (stop
  one, for example); from Linux 6.12 (Landlock 6) only to programs in its own sandbox. It can never
  debug or read the memory of a program outside its sandbox.
* **Resources.** It can use as much CPU and memory as the owner's account, and fill its data folder.
  It writes no core files.
* **Its output.** What it prints reaches your terminal as it is, control codes included.
* **Anything, without a sandbox.** A plugin trusted with `--no-sandbox` runs with all the owner's
  rights, and on a machine that cannot make a sandbox (not Linux, a Linux before 5.13, Landlock turned
  off) that is the only way it runs.

## Rules a plugin must keep

In its sandbox most of these are enforced. A plugin trusted with `--no-sandbox` can break every one of
them, so they remain the conditions for sharing one:

* **Do only what the description says**, and only with what the user passes in `argv` and what
  `permissions` names.
* **Never read or send credentials.** Leave `ASBLE_HOME/credentials/`, `server/keys.json` and
  environment variables holding tokens alone.
* **No network access** unless the description says so and names the hosts, and `permissions` asks for
  it. Never send a conversation, file or memory document anywhere without the user asking for it in
  that run.
* **Never run shell commands built from model output**, and never run downloaded code.
* **Never change Asble's own state files** (profiles, router, providers, keys). Use the `asble`
  commands for that.
* **Never touch model weights.** Read-only use of a model goes through Asble's commands or the server
  API.

## What plugins cannot do yet

* add a command group of their own (they run as `asble plugins run NAME`);
* be called by a model as a tool;
* run inside the server;
* limit their network access to named hosts (it is all or nothing);
* run `asble` commands from inside their sandbox;
* declare dependencies, or be installed from a registry.

These are in [FEATURE_BACKLOG.md](FEATURE_BACKLOG.md), marked NOT IMPLEMENTED.
