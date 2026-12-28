<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/asble-logo-dark.png">
    <img src="docs/assets/asble-logo.png" alt="Asble logo" width="220">
  </picture>
</p>

# Asble AI

**Asble AI By Maitreya**

AI models that run on your own computer or server. You talk to them in a terminal. They run on
the processor (no graphics card needed), and once a model is downloaded Asble needs no internet
connection and no account. It sends your messages nowhere, unless you turn on an external provider
yourself (it is off by default).

Asble can also run as a **server on your VPS**, so that your other computers (Windows, Linux or
macOS) use its models through an authenticated API. One command on your computer sets it up,
`asble vps setup` and your server's address: see
[Use your server from another computer](#use-your-server-from-another-computer).

Asble runs **open models trained by other people**: Qwen (Alibaba Cloud), DeepSeek and Hugging
Face publish them under the Apache-2.0 or MIT licence, and Asble's own engine runs them on the
CPU with their weights unchanged. Its catalog has 16, from 135 million to 8 billion parameters,
for chat, code and step-by-step reasoning. The installer sets up **Qwen2.5-1.5B-Instruct**
(`medium`); `asble pull` adds the others. These are small models: useful for short questions,
code and everyday writing, and they make mistakes, including confident ones. They are not
comparable with large hosted assistants.

## Install and chat with one command

**Linux** (a VPS or server with Ubuntu or Debian, or a Linux PC). Paste this into the terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash
```

Logged in as root on a system without `sudo`? End the command with `| bash` instead.

**Windows 10 or 11.** Paste this into Command Prompt (or PowerShell):

```bat
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; irm https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.ps1 | iex"
```

When it finishes, the chat starts: type a message and press Enter. Later, type `asble` to start
it again (on Windows, in a new Command Prompt window). Running the install command again updates
Asble's code; the model is checked, not downloaded again.

**Before you run it.** The first run downloads about 3.5 GB: the model (3.1 GB from
huggingface.co, each file checked against a recorded SHA-256 hash), PyTorch's CPU build (about
200 MB) and a few smaller Python packages. It needs about 9 GB of free disk space, of which about
4 GB stay in use, and about 4 GB of free memory while the chat runs (its peak was 3.4 GiB in a
short conversation).

| | Linux | Windows |
|---|---|---|
| Installs into | `/opt/asble`, plus the `asble` command in `/usr/local/bin` | `%LOCALAPPDATA%\Asble`, for your Windows user only (no administrator rights) |
| Python | 3.10 or newer; installs `git` and `python3-venv` with apt if they are missing | 3.10 to 3.13; installs Python 3.12 with winget if there is none |
| Update | run the same command again: only the code changes. Or `sudo asble update`, which shows what changes and asks first | run the same command again |
| Undo an update | `sudo asble update --rollback`, or the same command ending in `\| sudo bash -s -- --rollback` | first `set ASBLE_ACTION=rollback`, then the same command |
| Remove it | the same command, ending in `\| sudo bash -s -- --uninstall`; your models, settings and keys stay in `/opt/asble` (delete it to remove them too) | first `set ASBLE_ACTION=uninstall`, then the same command; your models, settings and keys stay in `%LOCALAPPDATA%\Asble` (delete it to remove them too) |
| Tested | end to end on Ubuntu 24.04, including the published command fetching from GitHub, with the model already in place (the 3.1 GB download was tested only in part); **not yet on a VPS**, and the server option (`--server`) rehearsed with a stand-in for systemd, not yet under a real one | **not run on Windows yet**; under PowerShell 7.4 on Linux, its steps ran up to the Windows-only Path change |

In PowerShell, `$env:ASBLE_ACTION='uninstall'` replaces `set ASBLE_ACTION=uninstall`. `repair` builds the
Python environment again. More detail, options and a manual install:
[docs/DEPLOY_VPS.md](docs/DEPLOY_VPS.md); the server: [docs/VPS_DEPLOYMENT.md](docs/VPS_DEPLOYMENT.md);
problems: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Use it

| Command | What it does |
|---|---|
| `asble` | chat with your default model |
| `asble -big` | chat with another model: `-small`, `-medium`, `-big`, `-huge`, `-coder`, `-think`, `-r1` ... (table below); any model name works too, as in `asble -qwen3-8b` |
| `asble models` | list every model: size, memory, licence, installed or not, and whether it fits this computer |
| `asble pull big` | download a model; it shows the size, licence and source first and asks before downloading (`medium` also gets this project's fine-tuned adapter; `--no-adapter` skips it) |
| `asble run "question"` | answer once and exit; `cat app.py \| asble run coder "review this"` adds the file to the question |
| `asble info big` | where a model comes from: publisher, licence, pinned revision, file hashes |
| `asble default big` | make plain `asble` start that model |
| `asble rm big` | delete a downloaded model |
| `asble code FOLDER` | coding mode: the chat reads and writes only inside that folder, asks before replacing a file, and never runs the code it writes by itself; `/map` gives the model a short map of the folder's files and code; `/run tests` runs a command you allowed (`asble workspace allow FOLDER tests -- python -m pytest -q`), after your yes |
| `asble doctor` | this computer: processor, memory, swap, disk, and which models fit |
| `asble vps setup 203.0.113.10` | set up Asble on your server from this computer, over SSH ([below](#use-your-server-from-another-computer)); `asble setup` asks whether to run the models here or there |
| `asble bench` | measure how fast the model reads and writes on this computer |
| `asble help` | every command, in groups A to T; `asble help server` shows one group |

A model that is not downloaded yet is offered when you ask for it (`asble -big` shows its size,
licence and source and asks first). Nothing is downloaded without a yes.

### The models

| For | Use it with | Model | By | Parameters | Download | Memory to chat¹ | Licence |
|---|---|---|---|---|---|---|---|
| Chat | `asble -small` | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Qwen | 0.5 B | 1.0 GB | 1.8 GB (int4: 1.3 GB) | Apache-2.0 |
| Chat | `asble -medium` | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Qwen | 1.5 B | 3.1 GB | 4.1 GB (int4: 2.2 GB) | Apache-2.0 |
| Chat | `asble -big` | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Qwen | 4.0 B | 8.1 GB | 10.0 GB (int4: 4.8 GB) | Apache-2.0 |
| Chat | `asble -huge` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Qwen | 7.6 B | 15.2 GB | 16.4 GB (int4: 6.3 GB) | Apache-2.0 |
| Chat | `asble -tiny` | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | Hugging Face | 0.1 B | 0.3 GB | 1.2 GB (int4: 1.0 GB) | Apache-2.0 |
| Chat | `asble -smollm2-360m` | [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | Hugging Face | 0.4 B | 0.7 GB | 1.8 GB (int4: 1.3 GB) | Apache-2.0 |
| Chat | `asble -smol` | [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | Hugging Face | 1.7 B | 3.4 GB | 5.8 GB (int4: 3.5 GB) | Apache-2.0 |
| Code | `asble -coder-small` | [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) | Qwen | 0.5 B | 1.0 GB | 1.8 GB (int4: 1.3 GB) | Apache-2.0 |
| Code | `asble -coder` | [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) | Qwen | 1.5 B | 3.1 GB | 4.1 GB (int4: 2.2 GB) | Apache-2.0 |
| Code | `asble -coder-big` | [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | Qwen | 7.6 B | 15.2 GB | 16.4 GB (int4: 6.3 GB) | Apache-2.0 |
| Reasoning | `asble -qwen3-0.6b` | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Qwen | 0.6 B | 1.5 GB | 2.9 GB (int4: 2.2 GB) | Apache-2.0 |
| Reasoning | `asble -think` | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Qwen | 1.7 B | 4.1 GB | 5.1 GB (int4: 3.1 GB) | Apache-2.0 |
| Reasoning | `asble -think-big` | [Qwen3-4B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507) | Qwen | 4.0 B | 8.1 GB | 10.0 GB (int4: 4.8 GB) | Apache-2.0 |
| Reasoning | `asble -qwen3-8b` | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Qwen | 8.2 B | 16.4 GB | 18.3 GB (int4: 7.4 GB) | Apache-2.0 |
| Reasoning | `asble -r1` | [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) | DeepSeek | 1.8 B | 3.6 GB | 4.5 GB (int4: 2.3 GB) | MIT |
| Reasoning | `asble -r1-big` | [DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | DeepSeek | 7.6 B | 15.2 GB | 16.4 GB (int4: 6.3 GB) | MIT |

¹ Estimated: the weights plus an 8,192-token conversation and the program itself, in bf16 (full
precision) and in int4. When a model does not fit this computer's memory in bf16, `asble pull`
stores it in 8 or 4 bits (int8, int4): it then needs less memory and may answer less well. On the four
models measured here, int8 was close to lossless and int4 raised perplexity by 3–30%
([docs/MODEL_CHECKS.md](docs/MODEL_CHECKS.md)). `asble models` shows the choice for your computer;
`asble pull NAME --precision bf16` overrides it. The 7B and 8B models answer slowly on a CPU.

The reasoning models write their thinking before the answer; the chat shows it dimmed while it
is written and then folds it away (`/think show` shows it again). DeepSeek-R1 and
Qwen3-4B-Thinking always think first; the other Qwen3 models switch with `/think on` and
`/think off`.

**What has been tested, and what has not.** Five of the 16 models were downloaded and run here
with their real weights. `medium` (Qwen2.5-1.5B-Instruct) was evaluated on this project's held-out
questions, with and without the adapter ([docs/RUN_002_REPORT.md](docs/RUN_002_REPORT.md)). `tiny`,
`qwen3-0.6b`, `r1` and `big` were measured in bf16, int8 and int4: speed, memory, next-token quality
and verified answers ([docs/MODEL_CHECKS.md](docs/MODEL_CHECKS.md)). For the other 11, each catalog
entry was checked against the publisher's own files (pinned revision, file sizes and SHA-256 hashes,
configuration, tokenizer settings, chat template and the name and shape of every tensor) without
downloading the weights, and the importer was tested on tiny models of each architecture, whose
output must match a reference implementation. Those 11 have not been run here with their real
weights.

### In the chat

| Type | To |
|---|---|
| a message, then Enter | ask; Alt+Enter, or a line ending in `\`, starts a new line |
| `/model big` | switch to another model; the conversation continues |
| `/think on`, `/think off` | thinking on or off (Qwen3 models); `/think show` shows the last reasoning |
| `/file app.py` | attach a text file to your next message (it stays on this computer) |
| `/code app.py` | save a code block from the last answer to a file; it is never run |
| `/code all` | in `asble code`: save every code block that names its file as one change: each diff is shown, one yes writes them all, and `/undo-write` undoes the whole change |
| `/run tests` | in `asble code`: run a command you allowed for the folder, word for word, after your yes; its output goes to the model only after a second yes (on Linux in a sandbox: it can change only that folder and has no network) |
| `/tools on` | let a Qwen model ask for the calculator, the clock or text statistics, and in `asble code` to list, read and search the folder's files (never secret ones); each call is shown and runs only after you say yes |
| `/copy` | copy the last answer (in terminals that allow it) |
| `/retry`, `/undo` | answer the last message again; forget the last exchange |
| `/new` | start a new conversation |
| `/compact` | a long conversation: the model writes a short summary of the earlier messages, which it is then given instead of them (a summary can leave out details; `/save` still saves every message) |
| `/system TEXT` | change the instructions the model gets first |
| `/temp 0.3`, `/max 2048` | sampling temperature; longest answer, in tokens |
| `/save` | save the conversation as a Markdown file |
| `/stats`, `/info` | speed and context use; where the model comes from |
| `/models`, `/help`, `/exit` | list models; list commands; quit |

Up and Down go through earlier messages, Tab completes commands and model names, Ctrl+C stops an
answer that is being written and Ctrl+D quits. After each answer the chat shows how many tokens
it read and wrote and how fast; the bar at the bottom shows the model and how much of the
conversation's context is in use.

## ASBLE AI LIGHT, PRO and MAX

**ASBLE AI** is the whole platform. **LIGHT**, **PRO** and **MAX** are its three profiles: each one names
which model answers and how. All three run open models trained by the Qwen team (Apache-2.0), not by
this project; the one part trained here is PRO's LoRA adapter (Run 2).

| Profile | Model | For | Measured here (4-vCPU CPU, no GPU) |
|---|---|---|---|
| **LIGHT** (`asble-light`) | Qwen3-0.6B, reasoning off | fast, short answers in little memory | 1.8 GB peak, about 12 tokens/s |
| **PRO** (`asble-pro`, the default) | Qwen2.5-1.5B-Instruct + the Run 2 adapter; code questions go to Qwen2.5-Coder-1.5B when it is installed | everyday chat, writing, documents and code | about 3.4 GiB, 5.4 tokens/s |
| **MAX** (`asble-max`) | Qwen3-4B-Instruct-2507, in int8 or int4 on an 8 GB server | the most capable model an 8 GB server holds | 5.0 GB and 2.8 tokens/s in int8; 5.3 GB and 5.4 tokens/s in int4 |

```bash
asble profile list
```

`asble profile show max` says what the profile really uses: the model, who trained it, its licence,
precision, context, memory, whether it fits now, and where it runs. On the server,
`sudo asble profile use max` makes it the default; from a client, `asble remote chat --model asble-light`
uses one for a conversation. When a profile's model
cannot be used, a fallback answers and says why. Details: [docs/PRODUCT_PROFILES.md](docs/PRODUCT_PROFILES.md).

## Use your server from another computer

The VPS keeps the models and answers; your computer is a client. Nothing is exposed to the internet:
the server listens on 127.0.0.1 only, your computer reaches it through SSH, and every request except
the health check needs an API key.

**The easy way.** Install Asble on your computer (above), then give your server's address:

```bash
asble vps setup 203.0.113.10
```

It logs in with your computer's own `ssh`; if the server asks for its password, type it (ssh reads it,
Asble never sees it). It looks at the server without changing anything, then shows what it found and
the plan: which profile fits the server's memory, what it will install, what it leaves alone. It asks
before changing anything. Then it sends Asble from your computer, sets up the server there, saves it on
your computer and asks one test question through the SSH tunnel. After that, `asble remote chat` opens
the tunnel by itself (on a computer with no model of its own, plain `asble` does too). It changes no
firewall rule and opens no port. Options, the keys it makes and how to remove it:
[docs/VPS_DEPLOYMENT.md](docs/VPS_DEPLOYMENT.md#the-easy-way-one-command-on-your-computer). It was
tested here with a stand-in for ssh, **not yet on a real VPS**.

**By hand**, in five steps:

**1. On the VPS**, install with the server (a systemd service, `asble-server`):

```bash
curl -fsSL https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.sh | sudo bash -s -- --server
```

**2. Still on the VPS**, create a key for your computer (it is shown once):

```bash
sudo asble server keys create laptop
```

**3. On Windows**, install the client only (about 100 MB, no model): run `set ASBLE_MODE=client` in
Command Prompt, then the Windows command above. On Linux or macOS, see
[docs/VPS_DEPLOYMENT.md](docs/VPS_DEPLOYMENT.md).

**4. Open an SSH tunnel** and keep that window open:

```bash
ssh -N -L 8000:127.0.0.1:8000 root@YOUR-SERVER
```

**5. In another window**, add the server (paste the key when asked), then chat:

```bash
asble remote add vps http://127.0.0.1:8000
```

```bash
asble remote chat
```

**Or chat in a browser:** with the tunnel open, go to `http://127.0.0.1:8000/chat` and paste the key.
The page talks only to your server, and keeps the conversation in the tab
([docs/API_GUIDE.md](docs/API_GUIDE.md#web-chat)).

Every answer is labelled with where it was written (`vps`) and by which model. `asble remote status`
shows the server; `sudo systemctl status asble-server` and `sudo journalctl -u asble-server` run on the
VPS. The API is OpenAI-compatible (`/v1/chat/completions`, streaming included):
[docs/API_GUIDE.md](docs/API_GUIDE.md). External providers (Hugging Face Inference Providers or your own
endpoint) are off until you turn them on, with a budget: [docs/INFERENCE_PROVIDERS.md](docs/INFERENCE_PROVIDERS.md).

## Where things are kept

Models and settings are kept in `/opt/asble` when Asble was installed with the one-command
installer and you are root, in `%LOCALAPPDATA%\Asble` on Windows, and otherwise in
`~/.local/share/asble` (`ASBLE_HOME` chooses another folder). With `--server`, the server's state
belongs to the system user `asble`, so server commands run with `sudo`. Updates replace only the
program: models, the adapter, settings, keys and conversations are kept. `asble storage status` shows
what is stored, and `asble backup create` saves everything except the weights
([docs/MODEL_STORAGE.md](docs/MODEL_STORAGE.md), [docs/BACKUPS.md](docs/BACKUPS.md)). Models are
downloaded from huggingface.co; to use a mirror, set `HF_ENDPOINT` to its https address. Every
file is checked against the SHA-256 pinned in Asble's catalog, whichever server sends it.

## About this codebase

**Asble** is the name of this project's language models. This repository holds their original,
modular codebase for a **decoder-only Transformer language model**, written from scratch in
Python and PyTorch: architecture, tokenizer, inference engine, chat and tool plumbing,
retrieval, evaluation, a local API server, and training infrastructure that is **locked by
default**. The rest of this page is for developers.

> **Status: three kinds of weights, each labelled by the code.**
> * **Random weights** (`random_init`). Every model profile built here starts with them, and
>   their output is noise. The CLI, the API responses and the checkpoints say so.
> * **`asble-small`, trained by this project.** Run 1, approved by the owner on 2026-12-23,
>   trained this 4.5M-parameter model from scratch in 54 minutes on the development machine's CPU, on
>   locally generated synthetic tasks. It answers 63.7% of 4,500 held-out task questions
>   correctly ([docs/RUN_001_REPORT.md](docs/RUN_001_REPORT.md)). It cannot hold a
>   conversation and is not an assistant.
> * **`asble-qwen2.5-1.5b-instruct`, trained by the Qwen team.** The open model
>   Qwen2.5-1.5B-Instruct (Apache-2.0), downloaded with the owner's approval and run by this
>   repository's own Transformer code. Its weights were trained by the Qwen team (Alibaba
>   Cloud), not by this project, and are unchanged. It is the `medium` model of the `asble`
>   terminal chat, and the one its installers set up. The chat's other catalog models are
>   imported the same way when you download them (`asble pull`).
>
> Run 2, a LoRA fine-tune of the 1.5B model on the development machine's CPU, finished on
> 2026-12-23. It stopped at its 5.5-hour limit, after 83% of the planned steps. On this project's
> held-out synthetic tasks it raised accuracy from 61.1% to 70.7% (direct answers) and from 78.0%
> to 93.3% (step by step), with no drift on general requests. In chat spot checks it can still
> invent details about itself. Its adapter is published (66 MB, Apache-2.0, on the
> [`adapter-run-002`](https://github.com/sulbhaajitkamble-coder/Asble-AI/tree/adapter-run-002)
> branch), the installers and `asble pull medium` set it up, and the chat applies it to the
> medium model (`asble --no-adapter` answers without it); see the
> [Run 2 report](docs/RUN_002_REPORT.md). No tokenizer vocabulary
> has been learned here. The tests check the *software* (shapes, masks, numerics, guards,
> protocols) on synthetic tensors and tiny models. They say nothing about intelligence or
> quality, and this project makes no comparison with GPT, Claude, Gemini or any other model.

## The name

Every model built here is an **Asble** model. A served model is identified by its size
profile, as `asble-<profile>`: for example `asble-small` or `asble-debug`. The API accepts
that id or plain `Asble`. The name says nothing about capability: whether a model is trained
is always shown separately, as its `weights_status`. **ASBLE AI LIGHT, PRO and MAX** are profiles, not
models: each one runs a model trained by others (Qwen), and `asble profile show NAME` says which, and by whom. The Python package (`foundation_model`),
the `fm` command and the profile names keep their names, because run configurations,
approval records and checkpoints refer to them.

## What is here

| Area | State |
|---|---|
| Transformer (GQA/MQA/MHA, RoPE + scaling, RMSNorm, SwiGLU, MoE, KV cache) | Implemented and unit-tested on synthetic tensors |
| Byte-level tokenizer (lossless, 64 reserved special tokens, chat template) | Implemented and tested |
| BPE tokenizer | Implemented and tested with hand-written merges; **no vocabulary trained** |
| BPE tokenizer trainer | Partially implemented: code complete, **never run** (training is locked) |
| Inference engine (sampling, stopping, streaming, batching, memory guards) | Implemented and tested with random-weight models |
| Local API server of the first engine (`fm serve`: completions/chat, streaming, auth, limits) | Implemented; tested in-process and once live on loopback |
| Asble Server (`asble server`): OpenAI-compatible API, hashed API keys with scopes, rate limits, usage ledger, audit log (each line holds the hash of the line before it, which `asble server logs verify` checks), one model in memory at a time, systemd unit | Implemented; tested in-process and live on loopback with real weights (Qwen3-0.6B, int8). **Not yet run on a VPS or under systemd** |
| Profiles LIGHT/PRO/MAX and the rule-based router | Implemented and tested; every answer says where it ran and why that model answered |
| External providers (Hugging Face Inference Providers, OpenAI-compatible endpoints), budgets, kill switch | Partially implemented: off by default; tested against local stand-ins only, **never against a real paid provider** |
| Remote client (`asble remote`), Windows client install | Implemented; tested on Linux against a live loopback server. **The Windows client has not been run on Windows** |
| Hugging Face Hub discovery (`asble hub`), model registry, storage manifest, backups and restore | Implemented and tested |
| Coding mode (`asble code`) | Implemented: reads and writes only inside one folder, asks before replacing files, never runs the code it writes by itself; `/map` attaches a short map of the folder; `/run` runs only commands you allowed, after a yes |
| Plugins (`asble plugins`) | Experimental: run only after you trust their exact files, and then in a sandbox on Linux (Landlock and seccomp): they read their own folder, the files you name and what they asked for, change only their data folder and what they asked for, and have no network unless they asked. Tested here on Linux 6.18 (Landlock 7); not yet on an older kernel |
| Full-screen terminal interface | Not implemented: the chat and screens are line-based ([docs/TUI_GUIDE.md](docs/TUI_GUIDE.md)) |
| Conversation, tool calling (allowlist, approvals, timeouts), RAG with citations | Implemented. In the chat a Qwen model can call the built-in tools (`/tools on`), each call only after you say yes; the server's API returns a model's tool calls without running them. How well each model calls tools has not been measured |
| Data pipeline (manifests with licence/provenance, filters, dedup, packing, mixtures, shuffle buffer) | Implemented and tested on tiny synthetic files |
| Synthetic verifiable tasks (15 tasks, independent answer verifiers, leak-free splits) | Implemented; the Run 1 dataset (900,000 training examples) was authorised by the owner and used for Run 1 |
| Worked solutions and chat data for the synthetic tasks, identity conversations, replay of the base model's own replies | Implemented and tested; the Run 2 dataset (11,442 training conversations) was authorised by the owner for Run 2 |
| Evaluation (perplexity, multiple choice, verified-answer tasks in plain and chat format, likelihood of recorded replies, statistics, honest reports) | Implemented. Results exist for Run 1 and for the imported 1.5B model on the held-out synthetic tasks; no public benchmark has been run |
| Open-model import (safetensors reader, Qwen2 weight importer, pretrained BPE tokenizer wrapper, ChatML template) | Implemented; on three test prompts the imported 1.5B model matches an independent reference implementation (largest logit difference 7.2e-05, same top token at every position) |
| Terminal chat (`asble`) and its one-command installers (`install.sh` for Linux, `install.ps1` for Windows) | Implemented. The chat runs imported models on the CPU: a catalog of 16 open models (`asble models`), downloaded only on request, each file checked against a pinned SHA-256, stored in bf16, int8 or int4. Five of them have been run with their real weights ([docs/MODEL_CHECKS.md](docs/MODEL_CHECKS.md)). The Linux installer ran end to end on Ubuntu 24.04 with the model already in place; the Windows installer has **not been run on Windows yet** |
| LoRA adapters (training, saving, loading, merging; the base checkpoint is never changed) | Implemented and tested. Run 2 (2026-12-23) was their first training with real updates; see the [report](docs/RUN_002_REPORT.md). Its adapter is published on the [`adapter-run-002`](https://github.com/sulbhaajitkamble-coder/Asble-AI/tree/adapter-run-002) branch. Run 3 (2026-12-24) matched it on the tasks and did much better on plain-worded arithmetic, but made as many false claims about itself, so Run 2's adapter stays the published one ([report](docs/RUN_003_REPORT.md)) |
| Code-execution scoring | Partially implemented: opt-in only, in a best-effort sandbox that is **not a security boundary** |
| Pre-training / SFT / DPO trainers | Pre-training ran for real once (Run 1). LoRA SFT ran for real once (Run 2). Full SFT and DPO are implemented and run end to end in dry-run tests with a no-op optimizer, but have **never run with real updates** |
| Training controls (health monitor, stop command, resource budgets, preflight, protected `original`/`best` checkpoints, checkpoint tools) | Implemented, tested and used in Run 1 |
| Online RL, multimodal encoders | Interface only |

The full feature-by-feature list, with IMPLEMENTED / PARTIALLY IMPLEMENTED / INTERFACE ONLY /
NOT IMPLEMENTED labels, is in [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

## Requirements

Tested only with **Python 3.13** and **PyTorch 2.16.0 (CPU build)** on Linux x86-64 (4 vCPU,
16 GB RAM, no GPU). `pyproject.toml` declares wider ranges (Python ≥ 3.10, torch ≥ 2.4), but
those older versions have **not** been tested.

| Package | Needed for |
|---|---|
| numpy, PyYAML, jsonschema | everything (core) |
| torch | the model, inference, evaluation and the (locked) trainers |
| tokenizers | the BPE tokenizer and its (locked) trainer |
| fastapi, uvicorn, pydantic, httpx | the API server and its tests |
| pytest, mypy | development |

The core (configs, parameter counting, the byte-level tokenizer, the approval gate) imports
without PyTorch.

## Install

No step below downloads a model, a tokenizer or a dataset.

```bash
git clone https://github.com/sulbhaajitkamble-coder/Asble-AI.git && cd Asble-AI
```

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install numpy pyyaml jsonschema tokenizers fastapi uvicorn pydantic httpx pytest
```

Install the PyTorch build that matches your hardware, following the instructions on pytorch.org
(for example the CPU wheel), then install this package in editable mode:

```bash
.venv/bin/pip install -e . --no-deps --no-build-isolation
```

The editable install was checked offline in a fresh virtual environment, with `fm` run from
another directory. The model, tokenizer, training and serving profiles live in `configs/` and
are not packaged into the wheel, so a regular (non-editable) install needs
`FM_CONFIG_DIR=/path/to/Asble-AI/configs`.

Without installing, you can run everything from the source tree with `PYTHONPATH=src`
(for example `PYTHONPATH=src python -m foundation_model.cli info`).

## Quick start

```bash
fm info                                     # software, hardware and the five safety flags
```

```bash
fm params                                   # parameter counts for every profile, nothing allocated
```

```bash
fm tokenize "Hello, world!"                 # byte-level tokenizer
```

```bash
fm generate --random-init --model-config debug --max-new-tokens 16 "Hello"
```

The last command builds the 0.78M-parameter `debug` model with random weights and prints an
**UNTRAINED MODEL** banner before the output, which is noise. It exists to exercise the
inference path, not to answer anything.

```bash
asble                                       # terminal chat with the default model (once installed)
asble models                                # the model catalog; asble pull NAME downloads one (it asks first)
asble-classic --model DIR                   # the first terminal chat, for this project's own checkpoints
```

```bash
fm train status                             # every lock and the number of runs started
```

```bash
python scripts/run_tests.py                 # the lightweight suite, with all locks engaged
```

More helpers: `scripts/inspect_model.py`, `scripts/inspect_tokenizer.py`,
`scripts/count_parameters.py`, `scripts/architecture_diagram.py`, `scripts/training_status.py`.

## Model profiles

Analytic parameter counts (`python scripts/count_parameters.py`). They match a meta-device
build of each model exactly. Of these profiles, only `small` has been trained (Run 1).

| profile | parameters | active / token | layers | hidden | heads q/kv | vocab | context (configured) | bf16 weights |
|---|---|---|---|---|---|---|---|---|
| `debug` | 779,648 | 779,648 | 4 | 128 | 4/2 | 320 | 512 | 1.49 MiB |
| `small` | 4,509,312 | 4.51M | 6 | 256 | 8/4 | 320 | 512 | 8.60 MiB |
| `debug_moe` | 1,112,960 | 818,048 | 4 | 128 | 4/2 | 320 | 512 | 2.12 MiB |
| `research` | 100,684,032 | 100.68M | 12 | 768 | 12/4 | 32,768 | 4,096 | 192 MiB |
| `research_moe` | 282,417,408 | 126.70M | 12 | 768 | 12/4 | 32,768 | 4,096 | 539 MiB |
| `scalable` | 8,030,269,440 | 8.03B | 32 | 4096 | 32/8 | 128,256 | 8,192 | 14.96 GiB |
| `scalable_moe` | 47,491,330,048 | 13.67B | 32 | 4096 | 32/8 | 128,256 | 8,192 | 88.46 GiB |

* The imported model is not one of these profiles: its configuration (28 layers, hidden 1536,
  12/2 heads, vocabulary 151,936; 1,543,757,312 parameters as stored, including 43,008 added
  zero biases) and its own pretrained tokenizer are stored with it in
  `artifacts/models/qwen2.5-1.5b-instruct/`.
* Only `debug`, `small` and `debug_moe` run with the tokenizer that exists today (byte-level, 320 IDs).
  `research*` and `scalable*` need a trained 32k / 128k BPE vocabulary, which does not exist yet.
* Context lengths are configured maxima, **not tested long-context claims**. The tests use
  sequences of at most a few hundred tokens.
* Allocating more than 2B parameters is refused unless explicitly allowed, so the largest
  profiles are never built by accident. Inspect them on the meta device instead
  (`python scripts/inspect_model.py --model scalable_moe`).

## Training is locked

Nothing in this repository trains anything unless the owner deliberately unlocks it. Every
training command (pre-training, SFT, preference optimization, tokenizer training) prints

```
TRAINING LOCKED: Explicit owner approval is required. No training has been started.
```

and exits with code 3 unless **all** of the following hold: the relevant flags
(`TRAINING_ENABLED`, `TOKENIZER_TRAINING_ENABLED`, `RL_ENABLED`, `DISTRIBUTED_TRAINING_ENABLED`;
all `false` by default, and only the literal `true` enables one), no `FM_TRAINING_HARD_LOCK`,
no test harness, a dedicated non-template run configuration, a hardware budget, a local dataset
manifest whose licence has been reviewed, `--i-approve-training`, `--confirm-run-id <id>`, an
owner-signed approval record bound to the configuration's SHA-256, and a passing pre-training
validation report. `DATASET_DOWNLOAD_ENABLED` separately guards the only download function.
See [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

The first run, **approved by the owner on 2026-12-23**, pre-trained the 4.5M-parameter
`asble-small` model from scratch on the synthetic dataset, on the development machine's CPU, at no cost and with no
downloads. It finished in 54 minutes; its results are in
[docs/RUN_001_REPORT.md](docs/RUN_001_REPORT.md), and its plan and approval steps in
[docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md). The machine is described in
[docs/HARDWARE_REPORT.md](docs/HARDWARE_REPORT.md). Each later run needs its own approval.

## Repository layout

```
configs/        model, tokenizer, training (templates), data, evaluation, inference, serving
src/foundation_model/
  core/         configs, flags, errors, metadata, estimates, devices, precision, init
  architecture/ attention, positional, normalization, feedforward, experts, layers, model,
                int8/int4 weight quantization
  tokenizer/    byte-level, BPE and pretrained-BPE tokenizers, special tokens, trainer (locked)
  interop/      safetensors reader and the weight importers (Qwen2, Qwen3, Llama family)
  adapters/     LoRA adapters (attach, save, load, merge)
  generation/   sampling, processors, stopping, streaming, engine
  runtime/      checkpoint loader, inference runtime, batching, optimization helpers
  conversation/ messages, chat templates (ChatML, Qwen3 thinking, DeepSeek-R1), history, context fitting
  app/          the `asble` terminal app: model catalog, downloads, store, chat, screens, command groups
  services/     the Asble platform: server API, keys, limits, usage, audit, router, profiles, providers,
                model manager and registry, hub, remote client, storage and backups, monitor, plugins
  tools/        tool schemas, registry, permissions, dispatcher, built-in tools
  retrieval/    documents, chunking, BM25/vector/hybrid index, RAG prompts with citations
  safety/       input/output validators, redaction (incl. streaming)
  multimodal/   interfaces only (text-only model)
  data/         manifests, readers, validation, filtering, dedup, contamination, packing
  training/     approval gate, configs, trainer, losses, optimizer, checkpoints (locked)
  evaluation/   perplexity, benchmarks, statistics, reports
  serving/      settings, schemas, FastAPI app, uvicorn launcher
scripts/        inspection and status helpers
tests/          lightweight synthetic-tensor tests
docs/           design, guides, security, status and the engineering report
artifacts/      datasets, run outputs, imported models and reports (large files are not committed)
```

## Documentation

The engine, the models and training:

* [Architecture and repository structure](docs/ARCHITECTURE.md)
* [Model design](docs/MODEL_DESIGN.md)
* [Tokenizer](docs/TOKENIZER.md)
* [Inference and serving](docs/INFERENCE.md)
* [Training guide and approval process](docs/TRAINING_GUIDE.md)
* [Training plan: approaches, model review, tokenizer findings, Run 1 proposal](docs/TRAINING_PLAN.md)
* [Run 1 completion report](docs/RUN_001_REPORT.md)
* [Run 2 plan (LoRA fine-tune of the 1.5B model)](docs/RUN_002_PLAN.md)
* [Run 2 completion report](docs/RUN_002_REPORT.md)
* [Run 3 plan](docs/RUN_003_PLAN.md) and [completion report](docs/RUN_003_REPORT.md)
* [Run 4 plan: fine-tuning the light profile's model](docs/RUN_004_PLAN.md) and [completion report](docs/RUN_004_REPORT.md)
* [Run 5 plan: fine-tuning the max profile's model](docs/RUN_005_PLAN.md) and [completion report](docs/RUN_005_REPORT.md)
* [Running Asble on your own server](docs/DEPLOY_VPS.md)
* [The `asble` terminal app: design, model catalog, storage](docs/CLI_DESIGN.md)
* [Model checks: four catalog models on real weights](docs/MODEL_CHECKS.md)

The platform:

* [Master architecture](docs/MASTER_ARCHITECTURE.md), [project audit](docs/PROJECT_AUDIT.md), [VPS audit](docs/VPS_AUDIT.md)
* [The server on a VPS: install, keys, connect, update](docs/VPS_DEPLOYMENT.md)
* [Profiles LIGHT, PRO and MAX](docs/PRODUCT_PROFILES.md) and [how requests are routed](docs/MODEL_ROUTING.md)
* [Model storage](docs/MODEL_STORAGE.md), [Hugging Face Hub](docs/HUGGINGFACE_HUB.md), [external providers](docs/INFERENCE_PROVIDERS.md)
* [CLI guide](docs/CLI_GUIDE.md), [terminal screens](docs/TUI_GUIDE.md), [API guide](docs/API_GUIDE.md)
* [Backups](docs/BACKUPS.md), [plugins](docs/PLUGINS.md), [writing plugins](docs/PLUGIN_DEVELOPMENT.md)
* [Troubleshooting](docs/TROUBLESHOOTING.md), [feature backlog](docs/FEATURE_BACKLOG.md)

Status and reports:

* [Hardware report (measured)](docs/HARDWARE_REPORT.md)
* [Evaluation](docs/EVALUATION.md)
* [Security](docs/SECURITY.md)
* [Model card](docs/MODEL_CARD.md)
* [Implementation status](docs/IMPLEMENTATION_STATUS.md)
* [Roadmap](docs/ROADMAP.md)
* [Engineering report](docs/ENGINEERING_REPORT.md)

## Licence

Asble's code is open source under the [MIT licence](LICENSE). The model weights are not in this
repository: the installers download Qwen2.5-1.5B-Instruct, which the Qwen team publishes under the
Apache-2.0 licence, and save that licence next to the weights (`model/LICENSE`). Adapters or
merged weights derived from those weights remain under Apache-2.0.
