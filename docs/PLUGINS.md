# Plugins

A plugin adds a command to `asble`. Status: **EXPERIMENTAL**: the interface may change, and there is no
sandbox.

**A plugin is code that runs with your rights.** It can read and write anything your account can.
That is why nothing in a plugin folder runs until you have read it and trusted it. Trust covers the
exact files as they are then, so any change undoes it.

## Use one

Plugins live in `ASBLE_HOME/plugins/NAME/`. Put a plugin's folder there, then:

```bash
asble plugins list
```

```
plugin      status     version  description
----------  ---------  -------  ----------------------------------------------------
word-count  untrusted  1.0.0    Count the words, lines and characters of text files.
```

Read every file in the plugin's folder. Then trust it:

```bash
asble plugins trust word-count
```

`trust` prints the plugin's manifest and its SHA-256, and asks "Trust plugin word-count as it is now?
Its code runs with your rights." Without a terminal to ask in, it refuses unless you add `--yes`.

Run it. Options for `asble` itself, such as `--home`, go **before** the plugin's name; everything after
the name is passed to the plugin:

```bash
asble plugins run word-count README.md LICENSE
```

```
README.md: 3923 words, 405 lines, 26714 characters
LICENSE: 168 words, 21 lines, 1079 characters
```

## What trust means here

| Situation | What happens |
|---|---|
| a plugin you have not trusted | listed as `untrusted`; `run` refuses ("read its code, then: asble plugins trust NAME") |
| a file changed after you trusted it | listed as `changed since trusted`; `run` refuses until you trust it again |
| a plugin over 1 MB, or a name that is not lower-case letters, digits and `-` | refused |
| the Asble server | never loads plugins |
| `asble plugins untrust NAME` | it is not run again until you trust it again |

The record of what you trust is `ASBLE_HOME/plugins/trusted.json` (private to your account). The plugin
folders and that file are included in backups.

Writing a plugin: [PLUGIN_DEVELOPMENT.md](PLUGIN_DEVELOPMENT.md).
