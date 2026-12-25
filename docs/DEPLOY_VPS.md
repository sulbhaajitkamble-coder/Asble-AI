# Running Asble on your own computer or server

This guide installs the `asble` terminal chat on a Linux server (such as a VPS, used over SSH), a
Linux PC, or a Windows 10 or 11 PC. Everything runs on the processor; no graphics card is needed.
Once it is installed, the chat makes no network connections. It keeps what you typed in a history
file that only you can read (`asble --no-history` keeps nothing), and it saves a conversation only
when you type `/save`.

**To run Asble as a server** that your other computers use through an API (keys, the LIGHT, PRO and
MAX profiles, a systemd service), follow [VPS_DEPLOYMENT.md](VPS_DEPLOYMENT.md) instead: it uses the
same installer, with `--server`.

**What you get.** Asble runs on **Qwen2.5-1.5B-Instruct**, an open model with 1.5 billion
parameters. The Qwen team at Alibaba Cloud trained it and publishes it under the Apache-2.0
licence. This project imports it unchanged, and the installers add the LoRA adapter that this
project fine-tuned for it in Run 2 (see "The fine-tuned adapter" below).

This is a small model. It can be useful for short questions, simple code and everyday writing.
It also makes mistakes, including confident ones, and it is not comparable with large hosted
assistants.

## The quick way: one command

**Linux.** Log in as root, or as a user who may use `sudo`, and paste:

```bash
curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash
```

**Windows.** Paste this into Command Prompt (or PowerShell); it needs no administrator rights:

```bat
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; irm https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.ps1 | iex"
```

When the installer finishes, the chat starts. Afterwards, type `asble` to start it again. On
Windows, do that in a **new** Command Prompt window, or use the full path
`%LOCALAPPDATA%\Asble\bin\asble.exe`, which works at once. Running the install command again
updates Asble's code; the model is checked again, not downloaded again.

### What the Linux command does

`install.sh`:

1. installs Git with `apt-get` if it is missing;
2. downloads Asble's code (a shallow Git clone of this repository) into `/opt/asble/src`, or
   updates the copy that is already there;
3. runs `deploy/install_vps.sh --download-base-model` from that copy: the five steps described in
   the next section;
4. starts the chat, if you ran it in a terminal.

You can pass options to `deploy/install_vps.sh` after `bash -s --`. For example, to skip the
installer's test question:

```bash
curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash -s -- --skip-test
```

The variables `ASBLE_PREFIX` (default `/opt/asble`) and `ASBLE_BIN_DIR` (default `/usr/local/bin`)
install somewhere else; `ASBLE_BRANCH` and `ASBLE_REPO_URL` choose another branch or copy of the
repository.

### What the Windows command does

`install.ps1` puts everything into `%LOCALAPPDATA%\Asble`, for your Windows user only:

1. finds Python 3.10 to 3.13 (through the `py` launcher or `python` on your Path), or installs
   Python 3.12 for your user with winget. Python from the Microsoft Store is skipped: Windows keeps
   the files it writes under AppData in a private folder that the installer cannot see;
2. downloads Asble's code from GitHub as a zip file into `%LOCALAPPDATA%\Asble\src`;
3. creates a Python environment in `%LOCALAPPDATA%\Asble\venv` with PyTorch (CPU build, from
   download.pytorch.org) and Asble with its dependencies (from pypi.org);
4. downloads the pinned model into `%LOCALAPPDATA%\Asble\model` and checks it, exactly as on Linux
   (see step 3 below);
5. copies the `asble` command to `%LOCALAPPDATA%\Asble\bin`, adds that folder to your user Path,
   and starts the chat.

**The Windows installer has not been run on Windows yet.** Under PowerShell 7.4 on Linux, it ran
against this repository up to the change to the user Path, which needs Windows: it found Python,
downloaded the code from GitHub, installed PyTorch and Asble, and verified the model. The parts
that only Windows has (Windows PowerShell 5.1, the memory check, the `py` launcher, winget, the user
Path and the `asble.exe` command) have not been run. If it fails, the message says which step
stopped.

## What the Linux installer does

`deploy/install_vps.sh` runs five steps. Each step is skipped when it is already done, so
running the script again is safe.

1. **Checks the machine:** Linux, Python 3.10 or newer, memory and free disk space. It also
   reports whether the processor has bfloat16 instructions.
2. **Creates a Python environment** in `/opt/asble/venv`. Into it, it installs:
   * PyTorch (CPU build) from download.pytorch.org;
   * this package and its dependencies from pypi.org.

   If Python cannot create the environment, it installs the `python3-venv` system package with
   `apt-get` (Debian, Ubuntu) and tries again. A half-made environment, left by an interrupted
   run, is made again.
3. **Sets up the model** in `/opt/asble/model`.
   * With `--download-base-model`, it downloads the pinned model and imports it. That is about
     3.1 GB from huggingface.co: one fixed revision, four files, each checked against a
     recorded SHA-256. If the connection drops, running the command again resumes the download.
   * The import is written to a temporary folder and renamed only when it is complete and
     verified. It must be byte-identical to the import that was evaluated here: the same
     weights, configuration and tokenizer hashes. If it isn't, the script stops.
   * A model that is already installed is checked the same way and is never replaced.
4. **Adds the adapter**, with `--adapter DIR`: it copies a LoRA adapter into `/opt/asble/adapter`.
   It never replaces a different adapter that is already there.
5. **Installs the `asble` command** in `/usr/local/bin` and asks the model one short question as
   a test.

The script refuses to touch an `/opt/asble` or an `asble` command that it did not create.
`--prefix` and `--bin-dir` install somewhere else instead. If the server runs out of memory, Linux
stops the chat before any other program.

## Requirements

| | Needed | Notes |
|---|---|---|
| System | Linux on x86-64, or Windows 10 or 11 on x86-64 | The Linux installer's package steps use `apt-get` (Debian, Ubuntu) |
| Python | 3.10 or newer (on Windows 3.10 to 3.13) | Ubuntu 22.04 and 24.04 include it; on Windows the installer can add Python 3.12 |
| Memory | about 4 GB free while the chat runs | The chat used 3.4 GiB at its peak in a short conversation (measured on Linux); longer conversations need somewhat more |
| Disk | about 9 GB free for the first install | About 4 GB stay used afterwards: the model (3.1 GB) and the Python environment (about 1 GB) |
| Network | github.com, huggingface.co, download.pytorch.org, pypi.org | Only during installation |

**What has been tested.** The one-command Linux install ran end to end on Ubuntu 24.04 (Python
3.12) in a container with the model already in place: twice from a local copy (the second run
updated the code and downloaded nothing), and once as published, fetching the script and the code
from GitHub. The step that installs `python3-venv` was tested with stand-in `python3` and
`apt-get` commands. The model download was tested in part against huggingface.co (one small
pinned file in full, and byte ranges of the 3.1 GB weights file), not as a whole. Nothing has
been run on a VPS or on Windows yet (see above for what ran of the Windows installer).

How fast it answers on your machine has **not been measured yet**. It depends mostly on the
processor and the number of cores. The installer's test question prints tokens per second, as
the chat does after each answer; `asble bench` measures reading and writing speed on its own.

## Installing by hand (Linux)

Get the code, then run the installer from it:

```bash
git clone https://github.com/sulbhaajitkamble-coder/Asble-AI.git ~/asble
```

```bash
cd ~/asble && sudo bash deploy/install_vps.sh --download-base-model
```

On a server where you are logged in as root, you can leave out `sudo`. The download and import
take a while.

## Chatting

```bash
asble
```

Type a message and press Enter. While it runs:

* `/help` lists the commands;
* `/new` starts a new conversation (`/reset` works too);
* `/model NAME` switches to another model, and `/models` lists them;
* `/info` says where the weights come from;
* `/exit` or Ctrl-D quits (on Windows, Ctrl-Z then Enter).

Alt+Enter starts a new line, and pasted text with several lines stays one message. Ctrl-C stops
an answer that is being written. The README lists every command of the chat.

Other models: `asble models` lists the catalog with each model's size, memory and licence, and
whether it fits this server; `asble pull NAME` downloads one after showing what it will
download and asking; `asble -NAME` (for example `asble -coder`) chats with it. Root downloads
into `/opt/asble/models`; on a server with several users, everyone can chat with the models
there.

Useful options:

| Option | Effect |
|---|---|
| `--greedy` | always pick the most likely word (the same answer every time) |
| `--max-new-tokens N` | limit the length of answers (by default 1,024 tokens for chat models, 2,048 for code, 4,096 for reasoning) |
| `--no-adapter` | answer with the base model even when an adapter is installed |
| `--threads N` | processor threads to use (default: all cores) |
| `--plain` | plain text, without colours or panels |

`asble run "question"` answers once and exits, for scripts; `asble --help` lists every option.

## The fine-tuned adapter

Run 2 trained a LoRA adapter (66 MB) on this project's data. Its evaluation
([RUN_002_REPORT.md](RUN_002_REPORT.md)) found that it helps on the synthetic tasks and does
not drift on general requests, but in chat it can still invent details about itself.

It is published on the
[`adapter-run-002`](https://github.com/sulbhaajitkamble-coder/Asble-AI/tree/adapter-run-002)
branch of this repository, under Apache-2.0 like its base model. The installers download it
from one pinned commit, check both files against their SHA-256, and put it in
`/opt/asble/adapter` (`%LOCALAPPDATA%\Asble\adapter` on Windows). `asble` applies it to the
medium model in bf16, and only to the exact weights it was trained on.

* Answer without it once: `asble --no-adapter`.
* Install without it on Linux: add `--no-adapter`, as in
  `curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash -s -- --no-adapter`.
* Install without it on Windows: first run `set ASBLE_NO_ADAPTER=1` (Command Prompt) or
  `$env:ASBLE_NO_ADAPTER='1'` (PowerShell), then the install command in the same window.
* Add it to an install made before it was published: run the install command again, or
  `asble pull medium`.
* Remove it: delete the `adapter` folder (`sudo rm -rf /opt/asble/adapter`).

## Updating and removing

To update, run the install command again (Linux or Windows). On Linux, `sudo asble update` does the
same, but first shows what changes and asks (`sudo asble update --check` only shows it). If you
installed by hand on Linux:

```bash
cd ~/asble && git pull && sudo bash deploy/install_vps.sh
```

An update changes only the code: models, the adapter, settings, keys and conversations are kept. To
go back to the code from before the last update, `sudo asble update --rollback`, or:

```bash
curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash -s -- --rollback
```

To remove the program, the server service (if any) and the `asble` command, keeping your models,
settings and keys in `/opt/asble`:

```bash
curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash -s -- --uninstall
```

To remove those too, delete the folder afterwards (`sudo rm -rf /opt/asble`), and, if you ran the
server, its user (`sudo userdel asble`). If you installed by hand, also delete the `~/asble` folder.

On Windows, run the install command after `set ASBLE_ACTION=rollback` to go back, or after
`set ASBLE_ACTION=uninstall` to remove the program and take `asble` off your Path; your models and
settings stay in `%LOCALAPPDATA%\Asble`, so delete that folder to remove them too (paste
`%LOCALAPPDATA%` into File Explorer's address bar to find it). `set ASBLE_ACTION=repair` builds the
Python environment again.

## Checking the model by hand

```bash
/opt/asble/venv/bin/fm model verify-base /opt/asble/model
```

On Windows: `%LOCALAPPDATA%\Asble\venv\Scripts\fm.exe model verify-base %LOCALAPPDATA%\Asble\model`.

It prints `"identical_to_pinned_import": true` when the weights on disk are exactly the pinned
model. The check re-hashes the 3.1 GB weights file; `--no-hash` compares only the recorded
hashes.

```bash
/opt/asble/venv/bin/fm model fetch-base --download-dir /tmp/asble-dl --out /tmp/asble-model
```

Without `--i-approve-download`, it only shows what would be downloaded and from where.
