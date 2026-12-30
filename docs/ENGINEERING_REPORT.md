# Engineering report

Date: 2026-12-22. Scope: the first build of the codebase. **No model, tokenizer or dataset was
trained, downloaded or processed.** Every figure below was produced by commands run in this
environment, or is labelled as an analytic estimate.

Sections 1–11 describe the first build. [Section 12](#12-update-2026-12-23-training-preparation)
records the training-preparation phase of 2026-12-23. Where they differ, section 12 and
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) are current.

## 1. Summary

A from-scratch, modular, decoder-only Transformer language-model codebase (this repository):

* the model architecture, with six configurations from 0.78M to 47.5B parameters;
* a lossless byte-level tokenizer (usable now) and a BPE tokenizer whose vocabulary has not
  been trained;
* an inference engine and a local OpenAI-style HTTP API, both labelling random weights as
  untrained;
* conversation, tool-calling, retrieval, safety and data-pipeline components;
* evaluation tools, which have produced no results;
* complete but locked training code for tokenizer, pre-training, SFT and DPO, behind five
  false-by-default flags and a nine-condition approval gate.

The only weights that exist are random, produced on demand for tests and development. Nothing
here claims any capability for the model. No benchmark has been run, and no comparison with
any other model is made.

## 2. Environment and hardware

| | |
|---|---|
| OS | Linux 6.18 x86-64 (cloud container) |
| CPU | Intel Xeon @ 2.10 GHz, 4 logical CPUs |
| RAM | 15.7 GiB (16,868,696,064 bytes) |
| Accelerators | none (no CUDA, no MPS) |
| Python | 3.13.18, in a project virtualenv `.venv` with system site packages |
| PyTorch | 2.16.0+cpu |
| Other | numpy 2.5.3, PyYAML, jsonschema, tokenizers 0.23.3, fastapi 0.168.4, starlette 1.7.0, pydantic 2.13.5, uvicorn 0.54.0, httpx 0.29.0, pytest 9.1.1, mypy 2.3.1, ruff 0.16.9 |

**Environment changes made:** the CPU PyTorch wheel was the only package downloaded. Two
download hosts (`download.pytorch.org`, `download-r2.pytorch.org`) were added to this
environment's network allowlist, with the owner's approval through the environment prompts.
Everything else was already installed. No system packages were changed. While checking the
packaging, a wheel was built and installed into a throwaway virtualenv in the session
scratchpad, which was then deleted.

## 3. Files created and modified

Everything was created in this session in a new directory, so no existing project was
modified.

| Area | Count | Contents |
|---|---|---|
| `src/foundation_model/` | 127 Python modules, about 14,000 lines | `core`, `architecture` (attention, positional, normalization, feedforward, experts, model), `tokenizer`, `generation`, `runtime`, `conversation`, `tools`, `retrieval`, `safety`, `multimodal`, `data`, `training`, `evaluation`, `serving`, `cli.py` |
| `tests/` | 26 files (25 test modules and a shared `conftest.py`), about 4,000 lines, 427 tests | `api`, `architecture`, `conversation`, `core`, `data`, `evaluation`, `generation`, `inference`, `multimodal`, `retrieval`, `safety`, `tokenizer`, `training_guards` |
| `configs/` | 21 YAML files | model (6), tokenizer (6), training templates (5), serving, inference, evaluation, a data-manifest example |
| `scripts/` | 6 | `count_parameters`, `inspect_model`, `inspect_tokenizer`, `architecture_diagram`, `run_tests`, `training_status` |
| `docs/` | 11 | ARCHITECTURE, MODEL_DESIGN, TOKENIZER, INFERENCE, TRAINING_GUIDE, EVALUATION, SECURITY, MODEL_CARD, IMPLEMENTATION_STATUS, ROADMAP, this report |
| root | 4 | `README.md`, `pyproject.toml`, `.env.example` (placeholders only), `.gitignore` |
| `artifacts/` | 3 empty folders | `checkpoints/`, `tokenizer/`, `reports/`, each holding only `.gitkeep` |

The mapping from the suggested layout to the actual modules, and the reasons for each
difference, are in [ARCHITECTURE.md](ARCHITECTURE.md).

## 4. Architecture and parameter counts

Decoder-only causal Transformer: grouped-query attention (MHA and MQA as special cases),
optional QK-norm and logit soft-capping, SDPA or reference attention, local/global layer
schedules, RoPE with partial and interleaved variants and linear/NTK/YaRN/Llama-3 scaling,
RMSNorm or LayerNorm in pre-norm or sandwich placement, SwiGLU/GeGLU/ReGLU/MLP, top-k
mixture of experts with capacity, shared experts and three balancing modes, a tied or untied
output head, depth-scaled initialisation, gradient checkpointing, and dynamic or static KV
caches. Details: [MODEL_DESIGN.md](MODEL_DESIGN.md).

Parameter counts are produced by `python scripts/count_parameters.py`; analytic counts equal
the meta-device builds, as tested for every profile.

| Profile | Total parameters | Active / token | Layers | Hidden | Heads q/kv | Experts | Vocab | Context (configured) | bf16 weights | bf16 KV cache / sequence at max |
|---|---|---|---|---|---|---|---|---|---|---|
| `debug` | 779,648 | 779.65K | 4 | 128 | 4/2 | – | 320 | 512 | 1.49 MiB | 512 KiB |
| `debug_moe` | 1,112,960 | 818.05K | 4 | 128 | 4/2 | 4, top-2 | 320 | 512 | 2.12 MiB | 512 KiB |
| `research` | 100,684,032 | 100.68M | 12 | 768 | 12/4 | – | 32,768 | 4,096 | 192.04 MiB | 48 MiB |
| `research_moe` | 282,417,408 | 126.70M | 12 | 768 | 12/4 | 8, top-2 + 1 shared | 32,768 | 4,096 | 538.67 MiB | 48 MiB |
| `scalable` | 8,030,269,440 | 8.03B | 32 | 4096 | 32/8 | – | 128,256 | 8,192 | 14.96 GiB | 1.00 GiB |
| `scalable_moe` | 47,491,330,048 | 13.67B | 32 | 4096 | 32/8 | 8, top-2 | 128,256 | 8,192 | 88.46 GiB | 1.00 GiB |

Only `debug` and `debug_moe` have been instantiated with real tensors (on CPU). The others are
inspected on the meta device. Allocating more than 2B parameters is refused unless explicitly
allowed. The context lengths are configured maxima, not tested capabilities.

## 5. Tokenizer status

* **Byte-level:** implemented and tested; lossless for any Unicode text. It is the only
  tokenizer usable now.
* **ID layout:** 64 special tokens (0–63), 256 byte tokens (64–319), BPE merges from 320.
  Special tokens are never produced from text unless explicitly allowed.
* **BPE:** the encoder (HF `tokenizers` fast path plus a pure-Python reference) is tested with
  hand-written merges. **No vocabulary has been trained**, and the `bpe_16k`–`bpe_128k`
  profiles refuse to load with a clear error.
* **Tokenizer training:** code complete, locked, never run. See [TOKENIZER.md](TOKENIZER.md).

## 6. Inference status

Batched KV-cached generation (greedy and sampling with temperature, top-k, top-p, min-p and
penalties), stop handling, streaming, time and context limits, a pre-decode memory check, and
OOM recovery to `GenerationMemoryError` / HTTP 503 all work and are tested **with random
weights**, whose output is noise. Every output is labelled `random_init`. Checkpoint
loading is local-only, hash-checked and `weights_only`. The local API serves completions, chat,
tokenize and status, with streaming, authentication, Host checks, limits, rejection of
unsupported request fields and output redaction. It has been tested in-process and run once
live on loopback (section 7), but never deployed. The batch scheduler is tested
but not connected to the server. See [INFERENCE.md](INFERENCE.md).

## 7. Test results

All results are from the final run on the current tree.

```bash
timeout 900 .venv/bin/python scripts/run_tests.py
```

```
427 passed in 8.65s
```

| Directory | Tests | Directory | Tests |
|---|---|---|---|
| api | 49 | generation | 25 |
| architecture | 96 | inference | 35 |
| conversation | 26 | multimodal | 3 |
| core | 19 | retrieval | 6 |
| data | 11 | safety | 25 |
| evaluation | 16 | tokenizer | 25 |
| training_guards | 91 | **total** | **427** |

* `ruff check src tests scripts`: All checks passed.
* `mypy` on the package: no issues in 127 source files. `mypy scripts`: no issues in 6 files.
* Warnings are errors in pytest (`filterwarnings = error`).
* Wheel build: no warnings (after removing a deprecated licence field). The editable install
  works from another directory; a regular wheel install needs `FM_CONFIG_DIR`.
* Every test uses synthetic tensors, the random `debug` models or tiny synthetic files.
  Sockets are blocked during tests, optimiser steps raise, and the approval gate refuses under
  pytest. A session-end hook asserts `training_runs_started() == 0`. No test downloaded
  anything or trained anything.
* **Live server check.** `fm serve --random-init` (the `debug` model) was started once on
  `127.0.0.1:8765` with a throwaway API key, probed with `curl`, and stopped. Results: the
  socket listened on 127.0.0.1 only; no `Server` header; the four security headers present;
  401 with no key, a wrong key or the Basic scheme; 400 for `Host: evil.example`; no CORS
  headers on a cross-origin preflight; 413 for a 2 MiB body; 400 for `logprobs`, an oversized
  `max_tokens` and malformed JSON; `<|eos|><|system|>` sent as text tokenized to byte IDs
  only; streaming chat ended with `data: [DONE]`; responses carried the `random_init` label
  and warning; the key never appeared in the server log. The first run also found defect 11
  below; after the fix, a second run returned 400 for `tools` and unknown fields.
* **Security scanning.** No DAST scanner was run. HawkScan, the scanner set up for this
  session, needs its CLI, a Docker daemon and a StackHawk API key, and none of the three is
  available here. Installing it would have been an unapproved download, and a scan sends its
  results to StackHawk's platform, so it was not attempted. The live check above is a manual
  substitute, not a scan.
* Not run: anything needing a GPU, multiple devices, real datasets or trained weights;
  `torch.compile`; the Parquet reader (`pyarrow` is not installed).

## 8. Defects found and fixed during verification

Found by writing tests, by checking each documentation claim against the code, and by
running the server live:

1. **Streaming secret redaction (security).** Secrets whose patterns contain whitespace
   (private-key blocks, `Bearer <token>`, `password: <value>`) leaked when output was
   streamed, because text was released at word boundaries before the pattern could match. A
   private-key block cut off before its END line was not redacted at all, streamed or not.
   Now held back until complete and redacted; tests compare streamed output with whole-text
   output.
2. **Unauthenticated network exposure (security).** `require_auth: false` let the server bind
   beyond loopback with no API key. It is now refused there.
3. **DNS rebinding (security).** There was no Host-header check, so a web page could reach an
   unauthenticated loopback server through a rebinding domain. Now checked case-insensitively,
   with an `allowed_hosts` setting.
4. **Unsafe training-state loading (security).** Training checkpoints were unpickled without
   `weights_only`. They now load with `weights_only=True`, and RNG state is stored as tensors.
5. **Weights labels.** A step-0 training checkpoint could be labelled as trained; it now keeps
   `random_init`. A `metadata.json` edited to `trained` without a training record was
   believed; it is now read as `unknown`, with a warning.
6. **OOM handling.** A plain Python `MemoryError` was not recognised as out-of-memory and would
   have surfaced as HTTP 500.
7. **Seeded construction** changed the global RNG; it now uses a private generator.
8. **Strided perplexity** skipped the token at each window boundary when `stride == window`;
   that setting is now rejected.
9. **`create_manifest(root=...)`** did not record its root, so relative paths broke until the
   manifest was saved and reloaded.
10. **Streamed token IDs** did not match `generate()`'s; now equal and tested.
11. **Silently ignored request fields (API correctness).** Found by the live check:
    `/v1/completions` answered 200 to requests with `tools`, `stream_options` or a misspelt
    `max_new_tokens`, ignoring them, contrary to the documented rule that unsupported fields
    are rejected; chat also ignored `tool_choice: "required"`. Unknown fields are now rejected
    with 400 `unsupported_parameter`, except five that have no effect here. An older test
    could pass without reaching the rejection code (with no model loaded, the 503 check ran
    first); it was replaced by tests against a loaded random-weight model.
12. **Misleading configuration:** two training-config fields were never read. One,
    `require_license_review`, suggested that the licence review could be switched off. Both
    were removed, and setting them is now an error.
13. **Overstated labels and documentation:** "IMPLEMENTED, NOT EXECUTED" became "PARTIALLY
    IMPLEMENTED" for the never-run training stages. The diagram claimed KV-window trimming,
    which does not exist. Other doc statements were corrected to match the code (embedding
    weight decay, contamination checks through the CLI, the FFN factory). Missing tests were
    added where the docs claimed coverage: RoPE scaling, model options, OOM, batching,
    multimodal plumbing, SFT/DPO data, profiling helpers and import side effects.

## 9. Remaining issues and limitations

* **No trained weights, so no capability.** Generation output is noise. Tool use, reasoning,
  refusals and following the untrusted-content markers are all untested by definition.
* **The training loop has never run end to end.** The components are unit-tested, but the
  loop, resume, evaluation-during-training and the distributed paths are unverified.
* **No BPE vocabulary.** Only the `debug` profiles can run end to end today.
* **Long context:** RoPE scaling is reference-tested only. There are no long-sequence
  correctness or memory tests, so no long-context support is claimed.
* **Serving:** one generation at a time; no tool calling through the API; no TLS; no
  per-client rate limiting; docs endpoints are open by default. The server has run live only
  once, on loopback, and no automated security scan has been run against it.
* **Safety filters are regular-expression heuristics**, and prompt-injection detection is not
  applied automatically.
* **Data:** no shuffle buffer for record-based data; the near-duplicate index is in memory;
  the leak check (`fm data overlap`) compares words, so a reworded copy of an evaluation question
  is not found; the Parquet reader is untested.
* **Packaging:** configs are not in the wheel (use the editable install, or set `FM_CONFIG_DIR`).
* **Tested platform:** Python 3.13, torch 2.16 CPU only, although `pyproject.toml` allows
  Python ≥ 3.10 and torch ≥ 2.4.
* The code is under the MIT licence, chosen by the owner, and is published on GitHub. There is
  no security contact yet (an owner decision).

## 10. Training readiness assessment

**Not ready for a substantial training run; ready for an owner-approved first test run.**

| Requirement | State |
|---|---|
| Approval mechanism (flags, gate, records, validation report) | Ready and tested; refuses everything today |
| Training configuration templates and static validation | Ready |
| Licensed, authorised training data with manifests | **Missing** (owner to supply) |
| Tokenizer vocabulary for `research`/`scalable` | **Missing** (needs an approved tokenizer run) |
| Hardware | This machine: 4 CPUs, no GPU. Enough for a `debug` run; far too slow for `research` (100M). `scalable` needs about 120 GiB for weights, gradients and Adam states alone, so multiple GPUs with sharding (FSDP2 is present but untested) |
| Training loop verified end to end | **No** (never executed) |
| Evaluation data and baseline reports | **Missing** |

Recommended order (each step needs explicit owner approval, as described in
[TRAINING_GUIDE.md](TRAINING_GUIDE.md)):

1. A tiny `debug` pre-training run on CPU with a small licensed corpus, to debug the loop,
   checkpoints, resume and evaluation.
2. A BPE tokenizer run on licensed data, and its evaluation.
3. A `research`-scale run on a GPU, with evaluation reports, before anything larger.

## 11. Feature status

The complete feature-by-feature list, with every feature labelled IMPLEMENTED, PARTIALLY
IMPLEMENTED, INTERFACE ONLY or NOT IMPLEMENTED, is
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md), which is part of this report. In short:

* **IMPLEMENTED:** the model architecture, byte-level tokenizer, BPE encoding, inference and
  streaming, safe checkpoint loading, the local API with its protections, conversation and tool
  framework (in-process), retrieval with citations, safety heuristics, data pipeline,
  evaluation tools, the approval gate, and the CLI and scripts.
* **PARTIALLY IMPLEMENTED:** all training stages and tokenizer training (complete code, never
  executed), DDP/FSDP2, the batch scheduler (not used by the server), prompt-injection
  detection (not applied automatically), the Parquet reader, the dataset downloader (never
  used), `torch.compile`, device support beyond CPU, and regular wheel installs.
* **INTERFACE ONLY:** online RL (loss only), multimodal input (protocol and projector only),
  learned embeddings (protocol only).
* **NOT IMPLEMENTED:** trained weights of any kind, trained BPE vocabularies, evaluation
  results, tool calling through the API, code-execution benchmarks, fused kernels, model
  parallelism, KV-cache trimming and paging, speculative decoding, and image, audio or video
  understanding.

## 12. Update 2026-12-23: training preparation

Scope: prepare the best feasible training strategy for this machine and request approval for
one specific run. **No training was run, no weights were updated, and no model weights or
third-party datasets were downloaded.** Only `config.json` and tokenizer files of three
reviewed models were fetched, outside the repository, for compatibility and tokenizer checks.

**Added**

| Component | Where | Checked by |
|---|---|---|
| Health monitor: non-finite loss, exploding or vanishing gradients, loss spikes, memory; metrics and warnings logs; `fm train monitor` | `training/monitor.py`, `training/cli.py` | unit tests; dry runs |
| Graceful stop: `fm train stop`, SIGINT/SIGTERM, wall-clock, device-hour and memory budgets, out-of-memory and data-error stops; resume that fast-forwards the data and counts time across restarts | `training/control.py`, `training/trainer.py` | dry runs of the loop |
| Protected `original` (step 0) and `best` checkpoints; `fm checkpoint list/validate/compare/export` | `training/checkpointing.py`, `training/checkpoint_manager.py` | tests; overwriting `original` is refused |
| Weighted manifest mixtures and a record shuffle buffer | `training/config.py`, `training/data.py` | unit tests |
| Preflight: measured forward/backward passes with no optimizer, run estimates | `fm train preflight` | tests; run on the Run 1 config |
| Synthetic verifiable tasks: 15 tasks, independent verifiers, leak-free hash splits | `data/synthetic.py`, `fm data synth` | 25 tests; generated the Run 1 dataset |
| Verified-answer evaluation | `evaluation/verified_tasks.py`, `fm eval tasks` | tests; untrained baseline |
| Best-effort code sandbox and code-execution scoring (opt-in only) | `evaluation/sandbox.py`, `evaluation/benchmarks.py` | tests of every limit; not a security boundary |
| Throughput benchmark and tokenizer measurement scripts | `scripts/benchmark_throughput.py`, `scripts/measure_tokenizer.py` | run by hand |

The trainer refuses an unauthorised dataset manifest even when its internal loop is called
directly, and a test checks this. Under the test harness, every `Optimizer.step` raises.

**Executed and measured** (details in [HARDWARE_REPORT.md](HARDWARE_REPORT.md) and
[TRAINING_PLAN.md](TRAINING_PLAN.md)):

* Throughput on this 4-vCPU machine: 10,309 tokens/s for the `small` model in Run 1's
  preflight; 221–669 tokens/s in bf16 (139–261 in fp32) for 135M–494M-parameter shapes.
* Tokenizer comparison: byte-level against the SmolLM2 and Qwen tokenizers, on a hand-written
  sample in English, Hindi, Marathi, nine other languages, code, mathematics and JSON.
* Run 1 dataset: 900,000 / 3,000 / 4,500 examples, zero split overlap, 47.7M training tokens,
  generated in 78 s.
* Untrained baseline: 0.000 accuracy on all 15 tasks; 95% upper bound 1.3% per task.
* `fm train validate` on the Run 1 config fails only on the dataset authorisation, which is
  the owner's decision.

**Final checks on the current tree:** `ruff check src tests scripts`: all checks passed.
`mypy`: no issues in 133 source files and 8 scripts. Test suite: **476 passed in 13.45s**.
`fm train status`: every flag false, 0 runs started.

**Not run:** the HawkScan dynamic security scan. It needs the `hawk` CLI or a running Docker
daemon, and a StackHawk API key. None is available here, and the scan uploads results to an
external service, which needs the owner's decision.

**Still true:** no trained weights exist; the training loop has never run with real updates;
no benchmark results exist; no comparison with any other model is made. The next step,
Run 1, is waiting for the owner's approval.
