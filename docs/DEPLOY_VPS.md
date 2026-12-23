# Running Asble on your own server

This guide installs the `asble` terminal chat on a Linux server, such as a Hostinger VPS, so you
can talk to the model over SSH. Everything runs on the server's processor; no graphics card is
needed. The chat makes no network connections, and it writes nothing to disk: when you close it,
the conversation is gone.

**What you get.** Asble runs on **Qwen2.5-1.5B-Instruct**, an open model with 1.5 billion
parameters. The Qwen team at Alibaba Cloud trained it and publishes it under the Apache-2.0
licence. This project imports it unchanged. Run 2's LoRA adapter can be added on top once it has
been evaluated (see "Adding the fine-tuned adapter" below).

This is a small model. It can be useful for short questions, simple code and everyday writing.
It also makes mistakes, including confident ones, and it is not comparable with large hosted
assistants.

## What the installer does

`deploy/install_vps.sh` runs five steps. Each step is skipped when it is already done, so
running the script again is safe.

1. **Checks the machine:** Linux, Python 3.10 or newer, memory and free disk space. It also
   reports whether the processor has bfloat16 instructions.
2. **Creates a Python environment** in `/opt/asble/venv`. Into it, it installs:
   * PyTorch (CPU build) from download.pytorch.org;
   * this package and its dependencies from pypi.org.

   On Debian or Ubuntu it installs the `python3-venv` system package first, if Python needs it.
3. **Sets up the model** in `/opt/asble/model`.
   * With `--download-base-model`, it downloads the pinned model and imports it. That is about
     3.1 GB from huggingface.co: one fixed revision, four files, each checked against a
     recorded SHA-256.
   * The result must be byte-identical to the import that was evaluated here: the same
     weights, configuration and tokenizer hashes. If it isn't, the script stops.
   * A model that is already installed is checked the same way and is never replaced.
4. **Adds the adapter**, with `--adapter DIR`: it copies a LoRA adapter into `/opt/asble/adapter`.
   It never replaces a different adapter that is already there.
5. **Installs the `asble` command** in `/usr/local/bin` and asks the model one short question as
   a test.

The script refuses to touch an `/opt/asble` or an `asble` command that it did not create.
`--prefix` and `--bin-dir` install somewhere else instead.

## Requirements

| | Needed | Notes |
|---|---|---|
| System | Linux on x86-64 | The installer has not been run on a server yet; its package step uses `apt-get` (Debian, Ubuntu) |
| Python | 3.10 or newer | Ubuntu 22.04 and 24.04 include it |
| Memory | 6 GiB or more recommended (4 GiB minimum) | The weights take about 3.1 GB in memory; an 8 GB VPS has room for them |
| Disk | about 9 GB free for the first install | About 4 GB stay used afterwards: the model (3.1 GB) and the Python environment (940 MB in this project's own environment) |
| Network | huggingface.co, download.pytorch.org, pypi.org | Only during installation |

How fast it answers on your server has **not been measured yet**. It depends mostly on the
processor and the number of cores. The installer's test question prints tokens per second, and
so does `asble --stats`.

## Step 1: get the code onto the server

The code lives in a private GitHub repository, so the server needs read access to it. A
read-only **deploy key** gives the server access to this one repository and nothing else.

On the server (logged in as root, you can leave out `sudo` everywhere in this guide), install
Git if it is missing and make a key:

```bash
command -v git || sudo apt-get install -y git
```

```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/asble_deploy -C "asble deploy key"
```

```bash
cat ~/.ssh/asble_deploy.pub
```

On GitHub, open the repository's **Settings → Deploy keys → Add deploy key**. Paste the line
that the second command printed, and leave "Allow write access" unticked. Then, on the server,
replacing `YOUR-GITHUB-NAME`:

```bash
GIT_SSH_COMMAND="ssh -i ~/.ssh/asble_deploy -o IdentitiesOnly=yes" git clone git@github.com:YOUR-GITHUB-NAME/asble.git ~/asble
```

The first time, SSH asks you to confirm github.com's key; GitHub publishes its key
fingerprints in its documentation. So that later `git pull` commands use the same key:

```bash
git -C ~/asble config core.sshCommand "ssh -i ~/.ssh/asble_deploy -o IdentitiesOnly=yes"
```

## Step 2: install

```bash
cd ~/asble && sudo bash deploy/install_vps.sh --download-base-model
```

The download and import take a while. If the connection drops, run the same command again:
the download resumes where it stopped.

## Step 3: chat

```bash
asble
```

Type a message and press Enter. While it runs:

* `/help` lists the commands;
* `/reset` forgets the conversation;
* `/info` says where the weights come from;
* `/exit` or Ctrl-D quits.

To paste several lines, put them between two lines that contain only `"""`. Ctrl-C stops an
answer that is being written.

Useful options:

| Option | Effect |
|---|---|
| `--stats` | print tokens per second after each answer |
| `--greedy` | always pick the most likely word (the same answer every time) |
| `--max-new-tokens N` | limit the length of answers (default 512) |
| `--no-adapter` | answer with the base model even when an adapter is installed |
| `--threads N` | processor threads to use (default: all cores) |

## Adding the fine-tuned adapter

Run 2 trains a LoRA adapter (66 MB) on this project's data. It is added to the server **only if
its evaluation shows that it helps**; [RUN_002_PLAN.md](RUN_002_PLAN.md) explains how it is
judged. If it is shipped, the repository will contain it and this section will name its folder.
Installing it is then one command:

```bash
cd ~/asble && git pull && sudo bash deploy/install_vps.sh --adapter ADAPTER-FOLDER
```

`asble` then uses it automatically, and `asble --no-adapter` answers without it.

## Updating and removing

Update to the latest code:

```bash
cd ~/asble && git pull && sudo bash deploy/install_vps.sh
```

Remove everything the installer added:

```bash
sudo rm -rf /opt/asble /usr/local/bin/asble
```

## Checking the model by hand

```bash
/opt/asble/venv/bin/fm model verify-base /opt/asble/model
```

It prints `"identical_to_pinned_import": true` when the weights on disk are exactly the pinned
model. The check re-hashes the 3.1 GB weights file; `--no-hash` compares only the recorded
hashes.

```bash
/opt/asble/venv/bin/fm model fetch-base --download-dir /tmp/asble-dl --out /tmp/asble-model
```

Without `--i-approve-download`, it only shows what would be downloaded and from where.
