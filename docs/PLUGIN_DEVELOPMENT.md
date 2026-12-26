# Writing an Asble plugin

Status: **EXPERIMENTAL**, interface version 1. Read [PLUGINS.md](PLUGINS.md) first, for how plugins are
trusted and run.

## The files

```
ASBLE_HOME/plugins/word-count/
  plugin.json     name, version, description
  plugin.py       main(argv, context) -> int
```

* The folder name is the plugin's name: lower-case letters, digits and `-`, at most 32 characters,
  starting with a letter.
* All the files together may hold at most 1 MB.
* Every file in the folder is part of what the owner trusts. Changing any of them, including a data
  file, means the plugin must be trusted again.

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
    print(f"(plugin interface version {context.api_version})")
    return 0
```

This example was run as shown in [PLUGINS.md](PLUGINS.md).

## The interface

`main(argv, context)` is called with:

| Argument | What it is |
|---|---|
| `argv` | the words after the plugin's name on the command line, as a list of strings |
| `context.home` | the ASBLE_HOME folder (a `Path`) |
| `context.plugin_dir` | the plugin's own folder (a `Path`) |
| `context.api_version` | `1`: check it if your plugin depends on this interface |

It returns the exit code: `0` for success. `None` counts as `0`.

If the plugin raises an exception, the command stops with exit code 1, and one line says it was the
plugin's error, for example: `plugin word-count failed: FileNotFoundError: [Errno 2] No such file or
directory: 'no-such-file.txt'`. Set `ASBLE_DEBUG=1` to see the full traceback while you develop.
`argparse` errors and `--help` inside the plugin exit as usual.

The plugin is loaded fresh for each run, and no bytecode files are written into its folder (they
would change what was trusted).

## What can change between versions

The interface has a version number, `context.api_version`, now `1`. A plugin can say in
`plugin.json` which version it was written for, with `"api_version": 1`; without it, version 1 is
assumed. Asble refuses, before any of the plugin's code runs, a plugin written for a newer interface
than its own, and says to update Asble, instead of letting it fail half-way.

**Within version 1, these stay as they are:** `main(argv, context)`, called with the two arguments
above and returning the exit code; `context.home`, `context.plugin_dir` and `context.api_version`,
with the types and meanings in the table; the files (`plugin.json` with `name`, `version`,
`description` and the optional `api_version`, and `plugin.py`); and the folder name rules and the
1 MB limit, which may loosen but not tighten. New attributes may be added to `context`; one added
later is named here with the version it came in, so check `getattr(context, "NAME", None)` before
using it.

**Not part of the interface, so they can change at any time:** Asble's own Python modules
(`foundation_model.*`) and everything in them, the files in ASBLE_HOME other than through
`context.home` (see the rules below), and the wording of Asble's messages. A plugin that needs Asble
to do something should run an `asble` command, whose `--json` output follows the compatibility
policy in [API_GUIDE.md](API_GUIDE.md#versions-and-compatibility).

**A change that would break a plugin written for version 1** (an attribute removed or renamed,
`main` called differently, or a plugin refused that loads today) makes a new interface version. It
is made in a commit whose subject starts with `Breaking:`, which `asble update --check` names before
anything is installed, and this guide says what changed and how to adapt. Plugins are EXPERIMENTAL,
so a version 2 may come sooner than for a settled interface, but never silently.

## Rules a plugin must keep

Asble cannot enforce these, because a trusted plugin is ordinary Python. They are the conditions for
sharing one:

* **Do only what the description says**, and only with what the user passes in `argv`.
* **Never read or send credentials.** Leave `ASBLE_HOME/credentials/`, `server/keys.json` and
  environment variables holding tokens alone.
* **No network access** unless the description says so and names the hosts. Never send a conversation,
  file or memory document anywhere without the user asking for it in that run.
* **Never run shell commands built from model output**, and never run downloaded code.
* **Never change Asble's own state files** (profiles, router, providers, keys). Use the `asble`
  commands for that.
* **Never touch model weights.** Read-only use of a model goes through Asble's commands or the server
  API.

## What plugins cannot do yet

* add a command group of their own (they run as `asble plugins run NAME`);
* be called by a model as a tool;
* run inside the server;
* declare dependencies, or be installed from a registry.

These are in [FEATURE_BACKLOG.md](FEATURE_BACKLOG.md), marked NOT IMPLEMENTED.
