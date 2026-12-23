# Asble AI

**Asble AI By Maitreya**

An AI assistant that runs on your own computer or server. You talk to
it in a terminal. It runs on the processor (no graphics card needed), and once it is installed
it needs no internet connection and no account, and it sends your messages nowhere.

Asble runs on **Qwen2.5-1.5B-Instruct**, an open model with 1.5 billion parameters that the Qwen
team (Alibaba Cloud) trained and publishes under the Apache-2.0 licence. Asble's own code runs
it, with the weights unchanged. A fine-tune with Asble's own data (Run 2) is training now; it
will be added here only if its evaluation shows that it helps. This is a small model: it can be
useful for short questions, simple code and everyday writing, and it makes mistakes, including
confident ones. It is not comparable with large hosted assistants.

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
| Remove it | `sudo rm -rf /opt/asble /usr/local/bin/asble` | delete `%LOCALAPPDATA%\Asble`, then remove `%LOCALAPPDATA%\Asble\bin` from your user Path |
| Tested | end to end on Ubuntu 24.04, including the published command fetching from GitHub, with the model already in place (the 3.1 GB download was tested only in part); not yet on a VPS | **not run on Windows yet**; under PowerShell 7.4 on Linux, its steps ran up to the Windows-only Path change |

More detail, options and a manual install: [docs/DEPLOY_VPS.md](docs/DEPLOY_VPS.md).

### In the chat

| Type | To |
|---|---|
| a message, then Enter | ask something |
| `/reset` | forget the conversation |
| `/info` | see where the weights come from |
| `/help` | list the commands |
| `/exit` | quit |

Ctrl-C stops an answer that is being written. `asble --stats` prints the speed after each
answer, and `asble --help` lists every option. How fast it answers depends on your processor; it
has not been measured on a VPS yet.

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
>   Cloud), not by this project, and are unchanged. It is the model behind the `asble`
>   terminal chat.
>
> This project has not finished fine-tuning the 1.5B model yet. Run 2, a LoRA fine-tune on the
> development machine's CPU, was approved by the owner on 2026-12-23 and is training; it has no final results yet. No tokenizer vocabulary
> has been learned here. The tests check the *software* (shapes, masks, numerics, guards,
> protocols) on synthetic tensors and tiny models. They say nothing about intelligence or
> quality, and this project makes no comparison with GPT, Claude, Gemini or any other model.

## The name

Every model built here is an **Asble** model. A served model is identified by its size
profile, as `asble-<profile>`: for example `asble-small` or `asble-debug`. The API accepts
that id or plain `Asble`. The name says nothing about capability: whether a model is trained
is always shown separately, as its `weights_status`. The Python package (`foundation_model`),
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
| Local API server (completions/chat, streaming, auth, limits) | Implemented; tested in-process and once live on loopback |
| Conversation, tool calling (allowlist, approvals, timeouts), RAG with citations | Implemented in-process (tool calling is not exposed by the API yet); tool *reasoning* depends on a trained model, which does not exist |
| Data pipeline (manifests with licence/provenance, filters, dedup, packing, mixtures, shuffle buffer) | Implemented and tested on tiny synthetic files |
| Synthetic verifiable tasks (15 tasks, independent answer verifiers, leak-free splits) | Implemented; the Run 1 dataset (900,000 training examples) was authorised by the owner and used for Run 1 |
| Worked solutions and chat data for the synthetic tasks, identity conversations, replay of the base model's own replies | Implemented and tested; the Run 2 dataset (11,442 training conversations) was authorised by the owner for Run 2 |
| Evaluation (perplexity, multiple choice, verified-answer tasks in plain and chat format, likelihood of recorded replies, statistics, honest reports) | Implemented. Results exist for Run 1 and for the imported 1.5B model on the held-out synthetic tasks; no public benchmark has been run |
| Open-model import (safetensors reader, Qwen2 weight importer, pretrained BPE tokenizer wrapper, ChatML template) | Implemented; on three test prompts the imported 1.5B model matches an independent reference implementation (largest logit difference 7.2e-05, same top token at every position) |
| Terminal chat (`asble`) and its one-command installers (`install.sh` for Linux, `install.ps1` for Windows) | Implemented. The chat runs the imported model on the CPU. The Linux installer ran end to end on Ubuntu 24.04 with the model already in place; the Windows installer has **not been run on Windows yet** |
| LoRA adapters (training, saving, loading, merging; the base checkpoint is never changed) | Implemented and tested; Run 2, approved on 2026-12-23, is their first training with real updates and is **in progress** |
| Code-execution scoring | Partially implemented: opt-in only, in a best-effort sandbox that is **not a security boundary** |
| Pre-training / SFT / DPO trainers | Pre-training ran for real once (Run 1). LoRA SFT is running for real for the first time (Run 2, in progress). Full SFT and DPO are implemented and run end to end in dry-run tests with a no-op optimizer, but have **never run with real updates** |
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
asble                                       # terminal chat with the imported 1.5B model (once installed)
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
  architecture/ attention, positional, normalization, feedforward, experts, layers, model
  tokenizer/    byte-level, BPE and pretrained-BPE tokenizers, special tokens, trainer (locked)
  interop/      safetensors reader and the Qwen2 weight importer
  adapters/     LoRA adapters (attach, save, load, merge)
  generation/   sampling, processors, stopping, streaming, engine
  runtime/      checkpoint loader, inference runtime, batching, optimization helpers
  conversation/ messages, chat templates (incl. ChatML), history, context fitting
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

* [Architecture and repository structure](docs/ARCHITECTURE.md)
* [Model design](docs/MODEL_DESIGN.md)
* [Tokenizer](docs/TOKENIZER.md)
* [Inference and serving](docs/INFERENCE.md)
* [Training guide and approval process](docs/TRAINING_GUIDE.md)
* [Training plan: approaches, model review, tokenizer findings, Run 1 proposal](docs/TRAINING_PLAN.md)
* [Run 1 completion report](docs/RUN_001_REPORT.md)
* [Run 2 plan (LoRA fine-tune of the 1.5B model)](docs/RUN_002_PLAN.md)
* [Running Asble on your own server](docs/DEPLOY_VPS.md)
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
