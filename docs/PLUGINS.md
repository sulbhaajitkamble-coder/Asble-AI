# Plugins

A plugin adds a command to `asble`. Status: **EXPERIMENTAL**: the interface may change, as
[PLUGIN_DEVELOPMENT.md](PLUGIN_DEVELOPMENT.md#what-can-change-between-versions) describes.

**Nothing in a plugin folder runs until you have read it and trusted it.** Trust covers the exact files
as they are then, so any change undoes it.

**A trusted plugin runs in a sandbox.** It can read its own folder, the files you name when you run it
and the paths it asked for when you trusted it. It can change only its own data folder and the paths it
asked to change. It has no network unless it asked for it, and none of your keys or tokens. The sandbox
needs Linux 5.13 or later, on x86-64 or ARM64, with Landlock turned on (most distributions turn it on);
`asble plugins list` says whether this machine has it. Where it has not, a plugin runs only if you trust
it with `--no-sandbox`, and then with all your rights ([below](#without-a-sandbox)).

## Use one

Plugins live in `ASBLE_HOME/plugins/NAME/`. Put a plugin's folder there, then:

```bash
asble plugins list
```

```
plugin      status     sandbox  asks for  version  description
----------  ---------  -------  --------  -------  ----------------------------------------------------
word-count  untrusted           -         1.0.0    Count the words, lines and characters of text files.

sandbox on this machine: Landlock 7 and seccomp
```

`asks for` sums up what a plugin asks for beyond its own folder, for example `network, 2 to read, 1 to
change`. Read every file in the plugin's folder. Then trust it:

```bash
asble plugins trust word-count
```

`trust` prints the plugin's manifest and its SHA-256, then what the plugin will be able to do, and asks:

```
In its sandbox it can read its own folder and the files you name when you run it, and keep data in /home/user/.local/share/asble/plugin-data/word-count.
It asks for nothing more.
Trust plugin word-count as it is now? It runs in its sandbox. [y/N] y
trusted word-count (sha256 04ea85cc424aeb99…); any change to its files undoes this
```

A plugin that asks for more has each path listed, as `read PATH` or `read and change PATH`, with
`(careful: ~/.ssh usually holds keys or passwords)` for a place that usually keeps credentials, and
`use the network: whatever it can read, it can send anywhere` when it asks for the network. A path that
is never given (below) is listed as `not given`. Without a terminal to ask in, `trust` refuses unless
you add `--yes`.

Run it. Options for `asble` itself, such as `--home`, go **before** the plugin's name; everything after
the name is passed to the plugin:

```bash
asble plugins run word-count README.md LICENSE
```

```
README.md: 5392 words, 531 lines, 36903 characters
LICENSE: 168 words, 21 lines, 1079 characters
(plugin interface version 2, sandboxed: True)
```

The files you name on its command line are the ones it can read, besides its own folder: each word, and
the value of each `--option=value`, that names a file or folder that exists. Naming a folder gives it
everything inside.

## Give it more for one run

`--read PATH` and `--write PATH`, **before** the plugin's name, give it a file or folder for this run
only; each can be repeated. A file in Asble's home is not given just by naming it:

```
$ asble plugins run word-count README.md /home/user/.local/share/asble/profiles.json
(/home/user/.local/share/asble/profiles.json is not given to the plugin: it is in Asble's home; to give it anyway, add --read PATH before the plugin's name)
README.md: 5392 words, 531 lines, 36903 characters
asble plugins: plugin word-count failed: PermissionError: [Errno 13] Permission denied: '/home/user/.local/share/asble/profiles.json' (ASBLE_DEBUG=1 shows the traceback)

$ asble plugins run --read /home/user/.local/share/asble/profiles.json word-count /home/user/.local/share/asble/profiles.json
profiles.json: 1 words, 1 lines, 3 characters
(plugin interface version 2, sandboxed: True)
```

Some things are never given, by `--read`, `--write`, a plugin's own request or a name on its command
line: `/`, your home folder or a folder that holds it, a folder that holds Asble's home, and Asble's
`credentials/` and `backups/`. Nothing in Asble's home can be given to change:

```
$ asble plugins run --write / word-count README.md
asble plugins: --write / cannot be given to a plugin: it is the whole file system
```

## Without a sandbox

```bash
asble plugins trust NAME --no-sandbox
```

says "Without a sandbox it runs with all your rights: it can read, change and send any file you can.",
asks "Trust plugin NAME as it is now, WITHOUT a sandbox? Its code runs with all your rights.", and from
then on the plugin runs in Asble's own process, as every plugin did before interface version 2. Do it
only for a plugin whose code you would run as yourself: one that needs more than a sandbox allows, or a
machine that cannot make a sandbox. Each run says so, `asble plugins list` shows `NO` under `sandbox`,
and `asble security audit` warns about it. Trusting the plugin again without `--no-sandbox` puts it
back in its sandbox.

## What trust means here

| Situation | What happens |
|---|---|
| a plugin you have not trusted | listed as `untrusted`; `run` refuses ("read its code, then: asble plugins trust NAME") |
| a file changed after you trusted it | listed as `changed since trusted`; `run` refuses until you trust it again |
| a file changed between that check and the moment its code runs | refused in its sandbox, which reads the files again and runs only what matches what you trusted |
| `permissions` in `plugin.json` that are not well formed | `trust` and `run` refuse it before any of its code runs; listed as `invalid permissions` |
| a path it asks for that does not exist, or that is never given | left out of that run, with a note; the plugin runs without it |
| a plugin over 1 MB, or a name that is not lower-case letters, digits and `-` | refused |
| a sandboxed plugin on a machine that cannot make a sandbox | `run` refuses, says why, and names `--no-sandbox` |
| the Asble server | never loads plugins |
| `asble plugins untrust NAME` | it is not run again until you trust it again; its data folder is kept |

The record of what you trust is `ASBLE_HOME/plugins/trusted.json` (private to your account), with
whether each plugin runs in its sandbox. A plugin trusted before the sandbox existed runs in it. Each
plugin's data folder is `ASBLE_HOME/plugin-data/NAME`, private to your account. The plugin folders,
that file and the data folders are included in backups.

How the sandbox works and what it does not stop: [PLUGIN_DEVELOPMENT.md](PLUGIN_DEVELOPMENT.md#where-it-runs-its-sandbox)
and [SECURITY.md](SECURITY.md#10-plugins-servicespluginspy-and-servicessandboxpy-experimental). Writing a
plugin: [PLUGIN_DEVELOPMENT.md](PLUGIN_DEVELOPMENT.md).
