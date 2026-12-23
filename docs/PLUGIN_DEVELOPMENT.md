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
