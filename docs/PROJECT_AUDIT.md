# Project audit (Phase 0)

Written on 2026-12-23, at commit `819cdf9`, before the platform work began. It records what the
repository held then: the starting point that the platform builds on.
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) tracks the status from here on.

## What was there

| Area | State on 2026-12-23 | Where |
|---|---|---|
| Transformer architecture: RoPE, GQA, SwiGLU, RMSNorm, KV cache, LoRA layers | IMPLEMENTED, tested | `src/foundation_model/architecture`, `adapters` |
| Tokenizers: byte-level, BPE training (locked), a wrapper for published `tokenizer.json` files | IMPLEMENTED | `tokenizer` |
| Import of published weights: safetensors reader (data only, never pickle); Qwen2, Qwen3 and Llama-family importers; int8 and int4 weight-only quantization | IMPLEMENTED, checked on real weights | `interop`, `runtime` |
| Generation: sampling, stop rules, streaming, time and memory limits | IMPLEMENTED | `generation`, `runtime` |
| Conversations: chat templates (ChatML, Llama 3, SmolLM2, DeepSeek-R1), context fitting | IMPLEMENTED; templates checked token for token | `conversation` |
| `asble` terminal app: model catalog (17 reviewed models with pinned SHA-256 for every file), `pull`, `rm`, `info`, `doctor`, `bench`, streaming chat UI | IMPLEMENTED | `app` |
| Local HTTP API (`fm serve`): OpenAI-compatible, a single model, one key from an environment variable | IMPLEMENTED; loopback by default | `serving` |
| Training: pretraining, SFT and LoRA, approval records, a hard lock (`FM_TRAINING_HARD_LOCK`) | IMPLEMENTED, locked by default | `training` |
| Data pipeline: manifests, filters, deduplication, contamination checks, packing | IMPLEMENTED | `data` |
| Evaluation: perplexity, verified synthetic tasks, honest reports | IMPLEMENTED | `evaluation` |
| Tools, retrieval, safety validators | IMPLEMENTED (tools: allowlist and timeouts; retrieval: local only; safety: heuristics) | `tools`, `retrieval`, `safety` |
| Multimodal | INTERFACE ONLY | `multimodal` |
| Installers: `install.sh` (Linux), `deploy/install_vps.sh` (server), `install.ps1` (Windows) | IMPLEMENTED: chat on the machine where they run | repository root, `deploy` |
| Tests | 745 tests, all passing (`scripts/run_tests.py`, every lock engaged, no network) | `tests` |

## Models and training

* **Run 1** (`artifacts/runs/run-001-small-synthetic`): a small model trained from random weights
  on synthetic data, 3,600 steps on a CPU. It proved the training pipeline end to end. It is
  not an assistant and is never presented as one ([RUN_001_REPORT.md](RUN_001_REPORT.md)).
* **Run 2** (`artifacts/runs/run-002-asble-lora`): a LoRA fine-tune of Qwen2.5-1.5B-Instruct (591
  steps; step 260 was the best on validation). Held-out direct answers went from 61.1% to
  70.7%, and step-by-step answers from 78.0% to 93.3%. Spot checks found no drift on general
  prompts ([RUN_002_REPORT.md](RUN_002_REPORT.md)). The adapter is published on the
  `adapter-run-002` branch, and `asble pull medium` installs it.
* No training run was active, and none is started by this work. Both approval records cover
  only their own run.
* The base models are published by their trainers (Qwen, DeepSeek, Hugging Face). Asble
  downloads them, converts them and runs them; it did not train them. Only the Run 2 adapter is
  Asble's own training.

## What the platform brief asks for that was missing

| Needed | State before |
|---|---|
| A permanent server process on the VPS (systemd), several installed models, one loaded at a time | NOT IMPLEMENTED: `fm serve` serves one checkpoint and has no service unit |
| Named API keys stored as hashes, rate limits, request IDs, usage accounting, an audit log | NOT IMPLEMENTED: one shared key from an environment variable |
| `/api/v1/server/...` status, models, storage, training, providers and metrics | NOT IMPLEMENTED |
| A storage manifest and per-model registry records | PARTIALLY IMPLEMENTED: checkpoints record their source and hashes, and the catalog pins every file, but there was no manifest of the store |
| A Hugging Face model hub (search, trending, inspect, providers) | NOT IMPLEMENTED: the catalog is a fixed reviewed list |
| Product profiles (Light, Pro, Max) | NOT IMPLEMENTED |
| A model router with external providers, budgets and a kill switch | NOT IMPLEMENTED: nothing ever left the machine |
| A remote client (the PC talks to the VPS) | NOT IMPLEMENTED |
| A command registry with grouped help, fuzzy matching, `--json` and shell completion | NOT IMPLEMENTED: eleven flat commands |
| Monitoring, backups and restore, plugins, security audit | NOT IMPLEMENTED |

## Constraints carried forward

The platform keeps every earlier rule. Training stays locked and nothing trains without an
approval record. Downloads happen only after the user says yes, and every file is checked against
a pinned SHA-256. Random weights are never presented as an assistant. Model-written commands are
never run. Nothing is sent to an outside service unless the owner turns that on.
