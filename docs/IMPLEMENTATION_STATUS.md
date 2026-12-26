# Implementation status

Labels:

* **IMPLEMENTED**: complete, and exercised by the test suite in this environment (CPU, random
  or synthetic weights) or by a real run.
* **PARTIALLY IMPLEMENTED**: works with the limits noted, or the code is complete but has never
  been executed end to end.
* **INTERFACE ONLY**: protocols, placeholders or isolated pieces without the system around them.
* **NOT IMPLEMENTED**: absent.
* **EXPERIMENTAL**: works, but its interface may change, and it lacks a protection a finished
  feature would have (plugins run trusted code without a sandbox).

[FEATURE_BACKLOG.md](FEATURE_BACKLOG.md) lists the same features one by one, with these labels,
together with the ones that are planned and not built.

"Tested" means unit or integration tests on synthetic inputs. Two sets of trained weights exist
(see [MODEL_CARD.md](MODEL_CARD.md)):

* `asble-small`, trained by this project in Run 1 ([RUN_001_REPORT.md](RUN_001_REPORT.md));
* the imported Qwen2.5-1.5B-Instruct, trained by the Qwen team.

Four more catalog models (SmolLM2-135M, Qwen3-0.6B, Qwen3-4B-Instruct-2507 and
DeepSeek-R1-Distill-Qwen-1.5B, all trained by their publishers) were run on their real weights for
measurements ([MODEL_CHECKS.md](MODEL_CHECKS.md)). Where a feature has been used with any of these, the
notes say so.

The platform (server, clients, router, profiles) has its own section,
[Platform: ASBLE AI](#platform-asble-ai), at the end.

## Model architecture

| Feature | Status | Notes |
|---|---|---|
| Decoder-only Transformer, pre-norm and sandwich-norm residual blocks | IMPLEMENTED | |
| Grouped-query attention, multi-head and multi-query as special cases | IMPLEMENTED | |
| SDPA and reference math attention backends (agreement tested) | IMPLEMENTED | |
| Causal, padding and sliding-window masks | IMPLEMENTED | |
| Local/global layer schedules (alternating, explicit) | IMPLEMENTED | |
| QK-norm, attention-logit soft-capping | IMPLEMENTED | |
| RoPE (half-split and interleaved, partial rotary) | IMPLEMENTED | |
| RoPE scaling: linear, NTK, YaRN, Llama-3 style | IMPLEMENTED | reference tests only; long-context behaviour untested |
| RMSNorm, LayerNorm | IMPLEMENTED | |
| SwiGLU, GeGLU, ReGLU, plain MLP | IMPLEMENTED | |
| Mixture of experts: top-k router (softmax or sigmoid), capacity and drops, shared experts, dense-first layers | IMPLEMENTED | experts run in a loop; no grouped-GEMM kernels |
| Load balancing: auxiliary loss, z-loss, auxiliary-loss-free bias | IMPLEMENTED | the bias update is tested directly; it has never run inside training |
| Tied or untied output head, logit scale, final soft-cap | IMPLEMENTED | |
| Initialisation (normal, small-init, depth scaling, seeded without touching the global RNG) | IMPLEMENTED | |
| Gradient checkpointing | IMPLEMENTED | identical gradients tested |
| Dynamic and static KV caches (crop, reorder) | IMPLEMENTED | |
| KV-cache trimming for local layers, paged or quantised KV memory | NOT IMPLEMENTED | |
| Analytic parameter, memory and FLOP estimates | IMPLEMENTED | parameter counts equal meta-device builds; memory and FLOP figures are not measured |
| Allocation guard (refuses > 2B parameters unless allowed) | IMPLEMENTED | `--allow-large-model` on the `fm` evaluation commands and scripts loads such a model on purpose; the refusal names the option (4 tests). A training run asks for it with `allow_large_model: true` in its configuration (left out of the hash when unset); `fm train validate`, the preflight and the run refuse without it (1 test) |
| Fused or custom kernels (FlashAttention beyond SDPA, Triton) | NOT IMPLEMENTED | |
| Tensor, pipeline, sequence or expert parallelism | NOT IMPLEMENTED | |

## Tokenizer

| Feature | Status | Notes |
|---|---|---|
| Byte-level tokenizer, lossless, canonical ID layout | IMPLEMENTED | |
| 64 special tokens with a pinned manifest; special tokens never produced from text | IMPLEMENTED | |
| Normalisation (none, NFC, NFKC), post-processing, padding, incremental UTF-8 decoding | IMPLEMENTED | |
| Byte-level BPE encoding (HF `tokenizers` fast path and pure-Python reference) | IMPLEMENTED | tested with hand-written merges |
| Unicode-aware pre-tokeniser (keeps combining marks with letters) | IMPLEMENTED | |
| Trained BPE vocabularies (16k–128k) | NOT IMPLEMENTED | none trained by this project; the profiles refuse to load |
| Pretrained byte-level BPE tokenizers from `tokenizer.json` (`PretrainedBPETokenizer`) | IMPLEMENTED | used with the imported Qwen tokenizer (151,936 rows); round-trip and special-token tests |
| BPE training (`fm tokenizer train`) | PARTIALLY IMPLEMENTED | code complete; locked; never run |
| Tokenizer save/load with fingerprint | IMPLEMENTED | |

## Inference and serving

| Feature | Status | Notes |
|---|---|---|
| Batched KV-cached generation with left padding | IMPLEMENTED | |
| Greedy, temperature, top-k, top-p, min-p, repetition/presence/frequency penalties, per-row seeds | IMPLEMENTED | |
| Stop tokens, stop sequences (never leaked while streaming), length, context and time limits | IMPLEMENTED | |
| Streaming text deltas | IMPLEMENTED | |
| Out-of-memory handling (`GenerationMemoryError`, HTTP 503) and pre-decode memory check | IMPLEMENTED | OOM simulated in tests; no real accelerator here |
| Batch scheduler for concurrent requests | PARTIALLY IMPLEMENTED | tested, but not used by the server, which serialises generation |
| Safe local checkpoint loading (hash, `weights_only`, path containment, labels) | IMPLEMENTED | |
| safetensors reader and writer (no pickle), Qwen2-format weight importer with pinned hashes, licence and provenance | IMPLEMENTED | imported Qwen2.5-1.5B-Instruct. On three prompts its logits match an independent reference implementation within 7.2e-05, with the same top token everywhere |
| Qwen3, Llama-family (SmolLM2) and DeepSeek-R1-Distill importer (`interop/hf_import.py`), converting one tensor at a time | IMPLEMENTED | tested on tiny random models of each architecture (tied and untied embeddings), whose logits must match an independent reference implementation; the catalog's real tensor names and shapes were checked from the publishers' safetensors headers without downloading weights. Only Qwen2.5-1.5B-Instruct has been imported with its real weights; used on the real weights of the four models in MODEL_CHECKS.md |
| int8 and int4 weight-only quantization of linear layers (`architecture/quantization.py`) | IMPLEMENTED | int8: one scale per output row; int4: scale and zero point per group of 64, with a search over clipping ranges. Tested against dequantized references and through the importer; the effect on a real model's answers has **not been measured**. Measured on four real models: int8 top-1 agreement with bf16 0.967–0.983; int4 perplexity +3.5% to +30% (MODEL_CHECKS.md) |
| Block product for long calls on int8 and int4 layers: above 16 tokens (int8) or 48 (int4) per call, the weight is dequantized one block of rows at a time into a reused per-thread buffer and multiplied with an ordinary matrix product; gradients to the input use the whole dequantized weight | IMPLEMENTED | tests: the blocks hold exactly the dequantized weight (int8, int4, bf16 and float32, several and partial blocks); outputs match the dequantized product; the thresholds; gradients; threads; calls in and out of inference mode. Measured on a real model on a CPU without AMX (one thread, while another job ran): an int8 copy of qwen3-0.6b read a 256-token prompt at 55.9–59.6 tokens/s against 62.3–69.6 for bf16, about 87% (MODEL_CHECKS.md, "On a CPU without native bf16 math"). Not yet measured on a CPU with AMX, at four threads, on int4 or on a larger model; the speeds in MODEL_CHECKS.md's first tables were measured before this change |
| int4 holds its weights once: block products decode the int4 kernel's packed copy (blocks of 64 rows under AVX-512, 32 under AVX2 and the plain kernel), after `prepare` checked that the decoding gives back every code of the stored copy, and the loader gives back the memory of the stored copy's file pages (`core/file_pages.py`: only pages of a private file mapping that nothing wrote); a layer whose packed layout is not one of the six known ones keeps both copies | IMPLEMENTED | tests: block products and the dequantized weight are unchanged and read nothing from the stored copy; an unknown layout, or one row block that does not match, keeps the stored copy; a loaded checkpoint's stored copies leave memory, reading a prompt does not bring them back, and the state dict reads them back from the file; written pages and ordinary memory are never released. Measured on qwen3-0.6b as `asble bench` measures: peak 1.15 GB against 1.36 GB with both copies and 1.31 GB for int8; prompt-sized block products 0–5% slower, preparing a layer 8–25% slower. Not measured on qwen3-4b yet; found layouts checked on x86 only (AVX-512, AVX2 and the plain kernel) |
| bf16 math on CPUs without native bf16 (no AMX or AVX-512 BF16): calls of 32 or more tokens convert one block of weight rows at a time to float32 and multiply in float32, forward and, with a frozen weight, the gradient to the input; quantized layers' blocks are float32 there too; `asble doctor` shows the choice; `FM_BF16_MATH=native|fp32` overrides it; evaluation reports and the training preflight record the CPU and the choice (`environment`) | IMPLEMENTED | tests force each choice: results are the exact product rounded once to bf16, a bf16 model's logits and LoRA gradients match PyTorch's bf16 path within bf16 rounding, threads and inference mode are safe; measured on a CPU without AMX with one thread under load: qwen3-0.6b reads 2.6 times faster (24.8 to 65.3 tokens/s); not yet measured at four threads on an idle CPU |
| The int8 kernel is only given aligned memory: on AVX-512 PyTorch's `_weight_int8pack_mm` crashes (segmentation fault, torch 2.16) on an input off a 32-byte boundary or, for 4 or more tokens, a weight off a 16-byte one; checkpoint files with int8 or int4 weights now start every tensor whose size is a multiple of 64 bytes on a 64-byte boundary, and other files keep the earlier byte layout | IMPLEMENTED | found when a 7-token call on a tiny int8 import crashed; probed per CPU code path (AVX-512 needs the alignment, AVX2 and the plain path do not); a test runs misaligned weights and inputs in a separate process; safetensors tests check both layouts; rewriting the real qwen3-0.6b bf16 import with the new writer gave the same SHA-256, so adapters still recognise their base. Before this, a 4-token call on an int8 copy whose file put the weight off a 16-byte boundary could crash |
| ChatML chat template (Qwen format) | IMPLEMENTED | used by the terminal chat, the chat evaluation and the SFT data path |
| Qwen3 hybrid thinking (on/off), Qwen3 Thinking-2507 and DeepSeek-R1 chat formats | IMPLEMENTED | tested against the publishers' Jinja templates rendered on sample conversations; used with the real weights of Qwen3-0.6B (thinking on and off) and DeepSeek-R1-Distill-Qwen-1.5B; the Thinking-2507 format not yet |
| Prompt reuse between chat turns (the previous turn's KV cache is kept; only new tokens are read), chunked prompt reading with progress | IMPLEMENTED | tested: the reused path gives the same tokens as a fresh prompt |
| Terminal app `asble`: model catalog (16 open models), `pull` (pinned files, SHA-256, resumable, converts as it imports), `models`, `run`, `info`, `default`, `rm`, `doctor`, `bench`, `-NAME` shortcuts, chat with streaming Markdown, folded reasoning, slash commands, switching models mid-conversation | IMPLEMENTED | 50 tests drive every command through the plain screen with scripted replies and with tiny random-weight models; the coloured screen was checked in a pseudo-terminal with a terminal emulator. With real weights it has run only Qwen2.5-1.5B-Instruct; the other 15 catalog models have not been downloaded or run (see CLI_DESIGN.md) |
| First terminal chat (`asble-classic`, `fm chat`) with an optional LoRA adapter | IMPLEMENTED | runs this project's own checkpoints and the imported model; labels untrained weights |
| The published Run 2 adapter: pinned in the catalog (commit and SHA-256 of both files), installed by `asble pull medium` and the installers by default, `--no-adapter` to skip, never replacing another adapter | IMPLEMENTED | 8 tests with a loopback server (tampered file refused, opt-out, a different adapter kept). Downloaded from GitHub into a fresh install, whose bf16 weights matched the adapter's recorded base, and applied there. In the installers the new step is not yet run end to end |
| Adapters on int8 and int4 copies: an adapter trained on a bf16 import also runs on a copy imported from the same pinned source in another precision (same revision, model config and tokenizer), on that copy's approximated weights; any other checkpoint, including one fine-tuned from the same source, is refused, and merging into quantized weights is refused | IMPLEMENTED | 5 tests on tiny imports: the adapted int8 copy stays within 3% of the adapted bf16 model's logits and int4 within 25%; another revision is refused; the matching rules. Not yet measured on real weights. |
| Pinned base-model set-up on another machine (`fm model fetch-base`, `fm model verify-base`) | IMPLEMENTED | downloads only with `--i-approve-download`; four files from one pinned revision, each checked by size and SHA-256; resumable; the import must be byte-identical to this project's (weights, configuration and tokenizer hashes). The import is written to `<out>.partial` and renamed only when complete and verified. 11 tests on a loopback server, including a broken transfer that resumes, an interrupted import that leaves no half-written model, and an end-to-end import identical to a direct one. Tested in part against huggingface.co: one small pinned file downloaded in full and checked, and byte ranges of the 3.1 GB weights file (total size as pinned). The full download has not been run |
| Linux installers: one command (`install.sh`) and the server installer (`deploy/install_vps.sh`), guide in DEPLOY_VPS.md | IMPLEMENTED | venv, CPU PyTorch, package with the `cli` extra (rich, prompt_toolkit), pinned model, the published adapter (or `--no-adapter`), `asble` command; refuses to touch files it did not install. The models in its folder can be used by every user of the server. Ran end to end on Ubuntu 24.04 (Python 3.12) in a container with the model already in place: twice from a local copy (the second run downloaded nothing) and once as published, from GitHub. The `python3-venv` fallback and the repair of a half-made environment were tested with stand-in commands. ShellCheck finds nothing. Not yet run on a VPS |
| `asble update` (`--check`, `--rollback`, `--reinstall`): updates the Linux installer's copy of the code after showing the new commits, the size of the change and whether the dependencies change, and asking; fast-forward only, refuses hand-changed files and rewritten history, records the replaced version where install.sh does, then runs the new version's installer | IMPLEMENTED | 13 tests: a shallow clone of a local origin, as install.sh makes one, and a stand-in installer that records which version ran it; the launcher as deploy/install_vps.sh writes it, which keeps `update` root's. Checked once against GitHub with a shallow copy three commits old (`--check`: the three commits and 36 files listed). The real installer was not run by `asble update` here |
| Windows installer (`install.ps1`) | PARTIALLY IMPLEMENTED | written, **not yet run on Windows**: per-user install in `%LOCALAPPDATA%\Asble`: Python (winget if needed; Microsoft Store Python skipped), code zip, venv, CPU PyTorch, pinned model, `asble.exe` on the user Path. Parse-checked. Under PowerShell 7.4 on Linux it ran against the published repository up to the user-Path step: Python found, code zip downloaded and unpacked, PyTorch and Asble installed, model verified. Not run on Windows: Windows PowerShell 5.1, the memory check, the `py` launcher, winget, the registry Path change and the `asble.exe` launcher are untested |
| Random-weight labelling in CLI, API and reports | IMPLEMENTED | |
| Model name **Asble**: served ids `asble-<profile>`; the API accepts the id or `Asble` (`core/identity.py`) | IMPLEMENTED | tested |
| Local API: completions, chat, tokenize, status, streaming (SSE) | IMPLEMENTED | in-process tests, plus one live `fm serve` run on loopback probed over HTTP; never deployed to a network |
| API key auth, Host check, CORS, security headers, limits, rejection of unsupported request fields | IMPLEMENTED | the security headers are on every response once each, including the refusals of the Host check and body limit and the error handler's answers (they were missing there before); tested per kind of response for both servers |
| Tool calling through the API | IMPLEMENTED | Asble server: `tools` described to the model, its calls returned as `tool_calls` (streamed in one delta), never run; `tool_choice` auto or none; `parallel_tool_calls`; problems reported in `asble.tool_calls`; arguments scanned for keys; refused for models without tool-call markers and for external providers; definitions bounded (64 tools, 64,000 characters, 64 levels) and the client's schema never run on the model's output. 16 server tests with scripted model output and 32 on the checks and the stream splitter; how well a model calls tools is not measured. `fm serve` refuses tools |
| JSON output mode (`response_format: {"type": "json_object"}`) | IMPLEMENTED | both servers, and `asble remote ask --json-object`: the engine can only choose tokens that keep the answer the start of a JSON object, and stops when the object closes (a byte-level RFC 8259 checker; strict UTF-8; at most 32 levels; bounded whitespace; special, stop and added tokens never fit). A model that can switch its reasoning off answers without it; a model that always reasons, `stop`, `tools`, `json_schema` and external providers are refused, as is a request whose messages do not ask for JSON. Redaction works inside the JSON's strings. Tests: 47 on the checker and the engine (40,000 random strings checked against Python's parser), 15 on the servers and the command, 10 on redaction. The test models have random weights, so only the form is tested: how good real models' JSON answers are is not measured |
| `torch.compile`, profiler, decode-throughput helper | PARTIALLY IMPLEMENTED | profiler and throughput helper tested; `torch.compile` not exercised |
| Speculative decoding, beam search, prefix caching across requests | NOT IMPLEMENTED | the chat reuses its own previous turn only |
| Device selection and hardware description (CPU, CUDA, MPS) | PARTIALLY IMPLEMENTED | only the CPU path has run here |

## Conversation, tools, retrieval, safety

| Feature | Status | Notes |
|---|---|---|
| Messages, validation, token-level chat template with assistant mask | IMPLEMENTED | |
| Tool-call and reasoning-span parsing | IMPLEMENTED | from tokens, and from streamed text (`parse_tool_calls_text`); arguments written as a JSON string are read too |
| Tools described to Qwen models as their published templates do | IMPLEMENTED | the `# Tools` block in the system turn, one definition per line, the `<tool_call>` markers as added tokens; results that follow one another share a turn; reasoning kept inside a tool loop as Qwen3 does. Context fitting counts the definitions and never drops them; formats without tool tokens refuse tools. 11 tests against the published encodings (both Qwen layouts). Definitions are written as plain text, so a marker planted in one stays text |
| Context-window fitting (drops oldest turns, keeps the system message) | IMPLEMENTED | |
| Conversation store (bounded, optional local JSONL) | IMPLEMENTED | plain storage, not learned memory |
| Tool registry, JSON-schema validation, allowlist, sensitive-call approval, timeouts, call limits | IMPLEMENTED | in-process |
| Built-in tools: calculator, current time, text statistics, document search | IMPLEMENTED | |
| Shell, code-execution, network or file-write tools | NOT IMPLEMENTED | deliberately absent |
| Measured tool-calling quality per model | NOT IMPLEMENTED | the Qwen models were trained by their publishers to call tools; this project has not measured how well they do |
| Local document loading (.txt, .md, .rst, .jsonl) and chunking with offsets | IMPLEMENTED | |
| BM25, hashing-vector and hybrid retrieval | IMPLEMENTED | the vector index is lexical, not semantic |
| Learned embedding model | INTERFACE ONLY | `Embedder` protocol |
| Retrieval-augmented prompts with citations and citation checking | IMPLEMENTED | |
| Input validation, secret and PII detection, redaction (whole and streamed) | IMPLEMENTED | pattern heuristics, see [SECURITY.md](SECURITY.md) |
| Prompt-injection detection | PARTIALLY IMPLEMENTED | heuristics available, not applied automatically |
| Learned safety classifier | NOT IMPLEMENTED | |

## Data

| Feature | Status | Notes |
|---|---|---|
| Dataset manifests with licence and provenance fields, hash checks | IMPLEMENTED | |
| Readers: text, jsonl, csv, conversations, preferences, token shards | IMPLEMENTED | |
| Parquet reader | PARTIALLY IMPLEMENTED | needs the optional `pyarrow`, which is not installed here; untested |
| Quality filters, exact and near-duplicate removal, contamination check, document splits | IMPLEMENTED | tiny synthetic files; the near-duplicate index is in memory |
| Tokenised uint32 shards and packing | IMPLEMENTED | |
| Preparation pipeline (`fm data prepare --confirm`) | IMPLEMENTED | refuses unauthorised manifests; never run on real data |
| Leak check: `fm data overlap` (which evaluation examples training files contain, whole or by shared 13-word runs; exit 1 when one is found) and `fm data prepare --eval-set` (leaves them out) | IMPLEMENTED | 7 tests; run on the Run 2–4 training sets: no evaluation question word for word, part of one task family overlaps ([EVALUATION.md](EVALUATION.md)) |
| Locked dataset downloader | PARTIALLY IMPLEMENTED | refusal paths tested; a download has never been performed |
| Synthetic verifiable tasks (`fm data synth`): 15 tasks, independent verifiers, hash splits with commutative keys, overlap report | IMPLEMENTED | generated the Run 1 dataset (900,000 / 3,000 / 4,500 examples, zero split overlap), which the owner authorised for Run 1 |
| Worked solutions for every synthetic task (`data/worked_solutions.py`) | IMPLEMENTED | each final answer is checked against the task's verifier; 26,800 random questions agreed |
| Personal data in training data: `contains_personal_data: yes` needs `personal_data_reviewed_by`; `fm data prepare`, `fm train validate` and the trainer scan every record for text shaped like an email address, phone number, public IP address, card number or IBAN and stop unless the owner has reviewed it; `fm data personal-data` lists the records (counts and ids, never the text) | IMPLEMENTED | 13 tests; run on every dataset here (about 940,000 records): none flagged. A heuristic: names and street addresses are not found |
| Chat fine-tuning dataset builder (`scripts/build_chat_dataset.py`): worked solutions, direct answers, identity conversations, replay, instruction rewordings | IMPLEMENTED | tested; manifests are written unauthorised |
| The builder's `--exclude-overlap FILE`: task questions that contain an evaluation example (by the rule of `fm data overlap`) are redrawn, so every task keeps its counts; it stops if a curated record (identity, replay) still contains one | IMPLEMENTED | 2 tests; a small build against the real test set redrew 25 program questions and passed `fm data overlap`; not yet used for a training run |
| Replay generation from a base chat model (`scripts/generate_replay.py`), with held-out prompts | IMPLEMENTED | inference only; replies cut off at the length limit are dropped. Each finished batch is saved to `progress.jsonl`, and `--resume` continues an interrupted run (same settings required) with the same files as one uninterrupted run (tested with a run cut off after its first batch). A run stopped at `--max-minutes` writes its files and a report marked `stopped_early`, and `--resume` continues it too, writing the files again with the earlier replies unchanged (tested). Each batch records whether bf16 products used PyTorch's own path or float32 blocks, and the report lists them. Three prompt sets written for this project (`configs/data/replay_prompts_v1.yaml` to `v3`: 163, 103 and 220 prompts, 79 held out); `tests/data/test_replay_prompts.py` checks that none repeats, within a set or across sets, and none is a chat-check question |
| Weighted manifest mixtures (`data.mixture`) and a record shuffle buffer (`data.shuffle_buffer`) | IMPLEMENTED | the shuffle buffer was used in Run 1; mixtures are unit-tested only |
| Web scraping | NOT IMPLEMENTED | deliberately absent |

## Training

| Feature | Status | Notes |
|---|---|---|
| Five safety flags, approval gate, approval records, validation reports | IMPLEMENTED | every refusal path tested; nothing can be granted under the test harness |
| Training configs (templates), readiness and static validation (`fm train validate`) | IMPLEMENTED | |
| Pre-training loop | IMPLEMENTED | Run 1: 3,600 real optimizer steps, 29.5M tokens, 54 minutes, no health warnings. Dry-run tests also cover stop, memory limit and resume |
| Supervised fine-tuning (assistant-only loss), full or LoRA | IMPLEMENTED | LoRA: Run 2 made 591 real optimizer steps on 9,456 conversations in 5.5 hours and stopped at its time limit ([RUN_002_REPORT.md](RUN_002_REPORT.md)); Run 3 made all 500 planned steps on 8,000 conversations in 3 hours ([RUN_003_REPORT.md](RUN_003_REPORT.md)); Run 4, on the light profile's Qwen3-0.6B, made all 608 in 2 h 35 min ([RUN_004_REPORT.md](RUN_004_REPORT.md)). Full fine-tuning has run end to end only in dry-run tests with a no-op optimizer (weights stay identical) |
| Masked right-padding of record batches to a multiple of N tokens (`data.pad_to_multiple_of`) | IMPLEMENTED | unit-tested: same loss and target-token count; left out of the configuration hash when unset, so older approval records stay valid; measured 16% faster on this CPU on 20 Run 2 conversations |
| Gradient accumulation weighted per target token (conversations of different lengths) | IMPLEMENTED | unit-tested: equals the mean over all target tokens; identical to plain averaging for fixed-length windows |
| LoRA adapters (`adapters/`): forward hooks on a frozen base, save/load with the base's SHA-256, merge, activation checkpointing | IMPLEMENTED | 16 tests, including equivalence to W + s·B·A and refusal of a wrong base; speed measured on the imported model (121–149 tokens/s forward and backward) |
| Merged adapter copy (`fm checkpoint merge-adapter BASE ADAPTER DST [--precision bf16\|int8\|int4]`): a new checkpoint with a trained adapter merged into a copy of the exact weights it was trained on; the base and the adapter are only read | PARTIALLY IMPLEMENTED | 7 tests on tiny models: the same answers as the adapter applied (exact in float32, within rounding in bf16 and int8), no adapter hooks left, the base and adapter files unchanged, refusals (wrong base, untrained adapter, quantized base, an output inside the inputs) that leave no files; the copy keeps the base's weights status and names the publisher and the adapter (never "trained by this project"), and an adapter for the base never applies to it again. Not yet made from real weights: the PRO copy still has to be evaluated against the unmerged adapter and timed |
| Preference optimisation (DPO) | PARTIALLY IMPLEMENTED | dry-run tests only; never executed with real updates |
| Online RL (PPO-style) | INTERFACE ONLY | clipped loss only; no rollouts, rewards or value model |
| AdamW groups, LR schedules (cosine, linear, constant, WSD), mixed precision, clipping | IMPLEMENTED | AdamW, cosine schedule, bf16 autocast and clipping used in Run 1; the other schedules are unit-tested |
| Training checkpoints (model, optimiser, RNG, rotation, resume) | IMPLEMENTED | saving and rotation used in Run 1; resume exercised in dry runs only |
| Protected `original` and `best` checkpoints; `fm checkpoint list/validate/compare/export` | IMPLEMENTED | rotation never removes them and overwriting them is refused; tested |
| Health monitor (non-finite loss, exploding or vanishing gradients, loss spikes), metrics and warnings logs, `fm train monitor` | IMPLEMENTED | used in Run 1 (no warnings raised); tested on synthetic values and in dry runs |
| Graceful stop (`fm train stop`, SIGINT/SIGTERM), wall-clock, device-hour and memory budgets, out-of-memory and data-error stops | PARTIALLY IMPLEMENTED | tested in dry runs; Run 1 ended at its step count without needing them |
| One training run at a time (`run.lock` in the run directory; a second run, or the same run twice, is refused before the gate counts it) | IMPLEMENTED | 10 tests: live, stale, reused-id, unreadable and pre-lock runs, release on failure, the trainer's order of checks, `fm train status` |
| Preflight (`fm train preflight`): measured forward/backward passes with no optimizer, run estimates | IMPLEMENTED | run on the Run 1 config (10,309 tokens/s, weights unchanged) and on the Run 2 LoRA config with the real data (1.63 s per conversation on the first pass, 1.39 s on the repeat; weights unchanged). It times the same micro-batches twice, because the CPU sets up kernels once per tensor shape |
| DDP / FSDP2 | PARTIALLY IMPLEMENTED | wrappers only; never run (no multi-device hardware) |
| Cost metering, data-mixing schedules (weights that change during a run) | NOT IMPLEMENTED | |

## Evaluation

| Feature | Status | Notes |
|---|---|---|
| Strided perplexity with bootstrap intervals | IMPLEMENTED | software-tested; never run on a trained model |
| Multiple-choice and generation tasks (exact, numeric) on local JSONL | IMPLEMENTED | no benchmark data bundled |
| Wilson and bootstrap intervals | IMPLEMENTED | |
| Reports that cannot hold unexecuted results | IMPLEMENTED | |
| Tokenizer metrics | IMPLEMENTED | |
| Verified-answer evaluation on the synthetic tasks (`fm eval tasks`) | IMPLEMENTED | answers recomputed from the question text; per-task accuracy, Wilson intervals, majority baseline. Run on Run 1's checkpoints |
| Chat-format task evaluation (`fm eval tasks --chat direct\|reasoning`), strict and lenient answer reading, optional adapter | IMPLEMENTED | baseline of the imported model: 61.1% direct (750 questions), 78.0% reasoning (300) |
| Likelihood of recorded replies (`fm eval replies`): drift measure for fine-tuning | IMPLEMENTED | tested on a tiny model; an untrained adapter changes nothing |
| Code-execution tasks (`run_code_execution_task`) | PARTIALLY IMPLEMENTED | runs code only with explicit opt-in, in a best-effort sandbox (separate process, resource limits, scrubbed environment, no network through `unshare` where available, timeout). **Not a security boundary**: use disposable containers. No code benchmark data bundled |
| Evaluation results of trained models | IMPLEMENTED | `asble-small` after Run 1: 63.7% on 4,500 held-out questions (its step-0 weights: 0.0%). The imported model: see the chat-format row. Public benchmarks: none run |

## Multimodal

| Feature | Status | Notes |
|---|---|---|
| Reserved modality tokens, encoder protocol, projector and embedding splice | INTERFACE ONLY | tensor plumbing is tested; there is no encoder |
| Image, audio or video understanding | NOT IMPLEMENTED | the model is text-only |

## Tooling

| Feature | Status | Notes |
|---|---|---|
| `fm` CLI (info, params, tokenize, detokenize, generate, chat, serve, data, eval, train, tokenizer, checkpoint) | IMPLEMENTED | includes `data synth`, `eval tasks` (plain and chat format), `eval replies`, `train preflight/stop/monitor` and `checkpoint list/validate/compare/export` |
| Scripts: `count_parameters`, `inspect_model`, `inspect_tokenizer`, `architecture_diagram`, `run_tests`, `training_status`, `benchmark_throughput`, `measure_tokenizer`, `generate_replay`, `build_chat_dataset` | IMPLEMENTED | run by hand |
| Editable install (`pip install -e .`) | IMPLEMENTED | checked offline in a fresh virtual environment; the test suite itself runs with `PYTHONPATH=src` |
| Regular wheel install | PARTIALLY IMPLEMENTED | the wheel builds and installs, but `configs/` is not packaged: set `FM_CONFIG_DIR` |

## Platform: ASBLE AI

The server, the clients and their commands (`asble help` lists every group with its status). Guides:
[MASTER_ARCHITECTURE.md](MASTER_ARCHITECTURE.md) and the documents it links.

| Feature | Status | Notes |
|---|---|---|
| Asble Server (`asble server start`): `/health`, `/ready`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, `/v1/usage`, `/api/v1/server/status`, `models`, `storage`, `training`, `providers`, `metrics`, streaming (SSE) | IMPLEMENTED | in-process tests; run live on loopback with real weights (Qwen3-0.6B, int8): chat, streaming, and the 400/401/403/404/503 refusals. **Not yet run on a VPS** |
| systemd unit (service user, memory limit, hardening), `install.sh --server`, `--remove-server` | PARTIALLY IMPLEMENTED | the unit passes `systemd-analyze verify` and rates 3.0 (OK) in `systemd-analyze security`; the scripts pass shellcheck; the one-command server install was rehearsed end to end in an Ubuntu 24.04 container with a stand-in for systemd that starts the service as its user inside an emulation of its sandbox (a first install with the model in place, a run after a failed one, an upgrade from 23 December, a second client, stop and start, uninstall); **never started by a real systemd** (the development container has none) |
| API keys (random 256-bit, stored as SHA-256, scopes `chat`, `admin` and `metrics` (read the metrics only), constant-time check, revocation without restart) | IMPLEMENTED | tested; keys are required on loopback too |
| Limits: requests per key, failed keys per client, body size, prompt length, messages, tokens, generation time, a busy queue with `Retry-After` | IMPLEMENTED | tested |
| Audit entries for creating and revoking keys (`key_created`, `key_revoked`); entries name the key that acted (`key_name`) | IMPLEMENTED | 3 tests; before this, entries dropped the key's name with the field `key` |
| Key end dates (`keys create --expires`: an expired key gets 401 `expired_api_key`), one-step rotation (`keys rotate`), last use in `keys list` (from the usage ledger, which now records each request's key id), revoked or expired keys named in `auth_failed`, a warning in `asble security audit` a week before a key ends | IMPLEMENTED | 9 tests: end-date forms and refusals, expiry without a file change, an unreadable end date counting as passed, the server's 401s and audit entries, rotation (name, scopes, note and end date kept; old key refused; audit entries), an expired key replaced rather than rotated, last use across months and for ledger lines from before key ids, the commands, the audit warning. Not yet run on the VPS |
| Audit search (`asble server logs` and `asble remote logs` with `--kind`, `--since`, `--key`; the admin API's `kind`, `since`, `key_name`), reading the rotated files too; request ids in the server's audit events (`auth_failed`, `scope_denied`, `admin_load`, `admin_unload`, `profile_selected`, as `external_request` already had) | IMPLEMENTED | 7 tests: time forms, search across three files (kinds, time, key, limit, cut-short lines), a search since a time stops before older files, each event's request id equal to its response's `X-Request-ID` (a client's own id included), the endpoint's filters and its 400s and 403, the command, the client's query string |
| Longer blocks for addresses that keep failing (`auth_block_failures`, default 30 failed keys within 10 minutes, block an address for `auth_block_minutes`, default 60, good keys included; one `address_blocked` audit event; 429 with the end time and `Retry-After`; loopback and unknown addresses keep only the per-minute limit; `blocked_addresses` and the limits in the admin status; kept in memory) | IMPLEMENTED | 7 tests: the window and the block, spread-out failures, off at 0, bounded memory, which addresses can be blocked, the settings' checks, the server's 429 and audit event and its end, tunnel and proxy addresses |
| Server monitor figures: error answers by status code (counted by the outermost middleware, refusals by other middleware and unexpected 500s included), the queue (requests that wait for the model now, the most at once, the limit), the last model load (kept after an unload), and latency per profile and model (median and 90th percentile, time to the first token and to the whole answer, latest 200 answers, from each request's arrival) in the metrics and `asble monitor`; `asble remote test` shows the load time | IMPLEMENTED | 5 tests: percentiles and the bounded latency store, the manager's queue and last load with waiting threads, error answers by status (400 from a middleware, 401, 404, 413, a 500), latency rows after chat, streamed chat and a raw completion, the monitor with an older server |
| Prometheus format: `GET /metrics` (text format 0.0.4) for a key with the `chat` or the `metrics` scope; each metric's lines grouped with one HELP and TYPE, label values escaped, unknown figures left out; latency quantiles as gauges | IMPLEMENTED | 2 tests: every line checked against the format and the grouping, escaping, unknowns left out; a scrape after a chat answer, a metrics key refused everything else (403 and `scope_denied` events), scope names checked |
| Usage ledger (counts and costs, never text), audit log (never prompts or secrets), refused requests counted as errors | IMPLEMENTED | tested; checked live with `asble monitor` |
| Model manager: one model in memory, free-memory check before loading | IMPLEMENTED | tested; used live |
| Idle unload (`idle_unload_minutes`, off by default): the server unloads a model nobody has used for that long, never while a request uses or waits for it; the next request loads it again | IMPLEMENTED | 10 tests with a fake clock and real threads, and the setting through `asble server config`; not yet used on the VPS |
| Retention (`usage_retention_months` and `audit_retention_days`, both off by default): older usage months are deleted, never the current one (the spending check reads it); rotated audit files whose newest event is older are deleted, and older events at the start of the current file are dropped, the file rewritten (mode 0600) and replaced in one step; applied at start and every six hours, recorded as `retention_applied` with counts only; audit writes and pruning hold a lock shared with the `asble server keys` commands; a line appended after one cut short by a crash starts on a line of its own | IMPLEMENTED | 18 tests: month arithmetic across a year end, files not named for a month left alone, the spending cache, rotated files by event time and by modification time, an unreadable line ending the pruned run, the file mode, a second writer waiting on the lock, the settings' checks, the start-up run and its audit event, the thread surviving a disk error; not yet used on the VPS |
| Graceful shutdown: on SIGTERM (systemd's stop or restart) an answer being written ends within its current piece, streamed ones with a `server_stopping` error event and `[DONE]`; requests waiting for the model get 503 with `Retry-After: 30` (new connections are refused); streams from external providers end even while the provider is silent; the process exits with status 0 after recording `server_stopped` and unloading the model (before, SIGTERM was raised again after uvicorn's own stop and ended the process before that) | IMPLEMENTED | 5 tests: the model manager refusing a waiting request, an in-process server with a slow model stream and a waiting request, an answer without streaming, a provider stream gone quiet, and a real SIGTERM to a server process (exit status 0, `server_stopped` in the audit log); raw completions (`/v1/completions`) are not cut short (uvicorn waits up to 30 s for them); never run under a real systemd |
| Readiness (`GET /ready`, open like `/health`): 200 when a model is loaded, 503 before that (with `Retry-After` while one loads), naming no model; `asble server health --wait-ready SECONDS` waits for it | IMPLEMENTED | 3 tests: a load in progress and a failed one with a stand-in loader, a real loopback server and the command, and a server older than `/ready`; not yet used on the VPS |
| Model registry, storage manifest and weight verification (`asble model registry`, `asble storage ...`) | IMPLEMENTED | tested |
| Model Hub (`asble hub search/trending/popular/recent/inspect/providers/collections/favorites`) | IMPLEMENTED | stand-in Hub in tests; read-only against the live Hub; paginated, cached for an hour; no token sent |
| Profiles LIGHT, PRO, MAX and user profiles (`asble profile ...`) | IMPLEMENTED | tested; `profile show` reports model, publisher, weight origin, training status, runtime, precision, context, licence and memory |
| Router (selected → task → profile → fallback → external), `asble router explain` | IMPLEMENTED | rules and keywords, not a model; every answer carries the route and its reasons; tested |
| External providers (Hugging Face Inference Providers, OpenAI-compatible endpoints), consent, budgets, per-request limits, kill switch | PARTIALLY IMPLEMENTED | off by default; tested against stand-in providers only; **no request to a live paid provider** |
| Remote client (`asble remote add/test/status/models/chat/ask`), reconnection, saved conversations (`asble conversations`) | IMPLEMENTED | tested; used live against a loopback server |
| Remote admin from the client: `asble remote profile use/list`, `load`, `unload`, `logs` against the server's admin endpoints; a chat key is told how to add an admin key | IMPLEMENTED | 1 test against a real server on a loopback socket: refused with a chat key, then the profile chosen, a model loaded and unloaded and the audit log read with an admin key |
| Client-only install (`ASBLE_MODE=client` on Windows, a pip install elsewhere) | PARTIALLY IMPLEMENTED | the pip install resolved from GitHub; **not run on Windows** |
| Command registry A–T: grouped help, help by letter, suggestions for misspellings, aliases, `--json`, completion for bash, zsh and PowerShell | IMPLEMENTED | tested; completion covers groups and commands, not model names |
| Dashboard and monitor (`asble dashboard`, `asble monitor`) | IMPLEMENTED | figures read from the operating system and the server; captured live |
| Untrusted text marked in every chat template: tool results always, and messages marked `untrusted` (retrieved passages, `--memory`, API `"untrusted": true`); ChatML and DeepSeek-R1 use a note in words and escape planted region markers | IMPLEMENTED | 8 tests (11 cases): both Qwen layouts (`<tool_response>` as text and as added tokens), DeepSeek-R1, escaping only the region markers, a tool message always untrusted, the server keeping its system prompt first, `--memory` in remote chat and ask. Whether the models then ignore planted instructions is not measured yet |
| Keys and tokens removed from every conversation before it goes to an external provider (the answer and the audit entry say how many, and of which kinds); external answers scanned for keys like local ones | IMPLEMENTED | 5 tests: a fake provider receives the conversation with a Hugging Face token and an Asble key replaced, a streamed answer with a key split across chunks arrives redacted and nothing follows its end, a conversation without keys goes unchanged, the commit scanner's key shapes, overlapping finds. A heuristic: it removes the shapes of real keys, not every secret |
| Tool use in the terminal chat (`/tools on`, `asble --tools`) | IMPLEMENTED | the built-in tools are described to models with tool-call markers. Each call is shown and runs only after a yes, through the dispatcher (allowlist, argument check, time limit). Piped chats answer no, and Ctrl-C at the question stops the turn. At most 8 calls per reply and 4 rounds per answer. Results go back as untrusted tool messages. Tool steps stay in the conversation (left out for formats without tool markers) and in `/save`. Each decision, and each `asble tools run`, writes an audit entry without the arguments or the result (`asble tools log`). 17 tests with scripted model output and the real tools, 3 of them on the audit; how well a model calls tools is not measured |
| `/undo-write` in the chat: puts back what the last `/code` or `/save` replaced, or removes the file it created | IMPLEMENTED | 2 tests: asks first, shows the change, restores the bytes, removes a created file, one level only, warns about later edits, refuses a path that became a link leading outside the workspace |
| Second confirmation in the chat: `/undo-write` asks again before it deletes the file a write created, or before it puts old content back over edits made after the write (kept nowhere); a file already gone is reported, with nothing asked | IMPLEMENTED | 3 tests: a second no keeps the file, two yeses remove it, a second no keeps a hand edit, one question when nothing would be lost, a file removed by hand |
| `/compact [N]` in the chat: the model summarises all but the last N exchanges, and the summary is sent in their place (with the system prompt, or before the first message when there is none); the reply footer suggests it when messages are left out to fit the context, and says when the start of a message was cut | IMPLEMENTED | 13 tests with scripted model output: what is sent, kept and saved (`/save` keeps every exchange), a second summary, no system prompt, keeping none, a stopped or empty summary and one no shorter than the messages leaving the conversation unchanged (unless messages were already left out), the request greedy and without tools or reasoning (with room for it on a model that always reasons), long messages cut, the summary kept across `/model`. How good a summary a real model writes is not measured yet |
| Notice in the remote chat when another model answers than the previous answer, with the server's reason | IMPLEMENTED | 2 tests: the reasons (task rule, no task rule, fallback, first choice again, another profile) and the chat (not after the user's own `/model`; a resumed conversation compares with its last saved answer) |
| A closed stream stops the answer: at most the piece being written, or the prompt chunk being read, then the model is freed (status 499 in the usage log) | IMPLEMENTED | 3 tests over a real loopback socket with uvicorn: closing after the first piece, closing while the prompt is read (the code before this change read the whole prompt), and the remote chat's Ctrl-C; a non-streaming request still runs to the end |
| Benchmark history (`asble bench --save`, `--history`, `--label`, `--json`) | IMPLEMENTED | 2 tests: saved fields, private file mode, a broken line skipped, the comparison with the last result measured the same way, no prompt text kept, listing by model and machine |
| Secret scanning (`scripts/check_secrets.py`, pre-commit hook in `.githooks/`) | IMPLEMENTED | 11 tests, including the hook refusing a commit and a scan of every tracked file; the hook is on only where `core.hooksPath` is set |
| Private conversations (`--private`, `/private`, `"asble": {"private": true}`): never routed to an external model | IMPLEMENTED | 4 tests: the router, the server (consent and a named external model do not override it; the provider is never called) and the chat (stays private when resumed) |
| Resume a saved remote conversation (`asble remote chat --resume ID` or `last`) | IMPLEMENTED | tested against a running server: the earlier turns are sent with the new question and saved in the same file |
| Memory headroom per profile (`asble monitor`, `server/metrics`) | IMPLEMENTED | the server's own load estimate and 90% limit; counts what the loaded model would free; 4 tests and a live reading |
| Swap and low disk space (`asble doctor`: swap, each installed model's estimate against the free memory: fits, tight, only with swap, too big now; a note on no swap with a tight fit; a warning below 10% free disk, also in `asble storage status`, `storage status --json` and `server/storage` as `low_space`, and the dashboard; swap in `asble monitor` and `server/metrics`) | IMPLEMENTED | 7 tests: Linux swap from `/proc/meminfo` and the cgroup's `memory.swap.max`, macOS `vm.swapusage`, Windows page file, unreadable swap as none, the swap and disk rules, the doctor's verdicts and notes for three machines, the disk warnings, the monitor line |
| `asble storage clean`: what interrupted pulls left (`.part` files under `downloads/`, `.partial` folders under `models/`), listed with sizes, removed after a yes (`--yes`, or a prompt in a terminal); anything changed in the last 15 minutes and symbolic links are left; finished downloads are listed, never removed; `--json` | IMPLEMENTED | 5 tests: the listing (sizes, busy, finished downloads), removal of only idle unfinished items (installed models, a file named `.partial`, a link and its target, busy files stay), the prompt and its no, `--yes` and `--json`, an empty home |
| Full-screen terminal interface (Textual) | NOT IMPLEMENTED | the screens are line-based (Rich and prompt_toolkit), [TUI_GUIDE.md](TUI_GUIDE.md) |
| Coding mode (`asble code`, `asble workspace trust/untrust`) | IMPLEMENTED | one folder; refuses paths outside it and files that usually hold secrets; asks before replacing; never runs anything |
| File tools in coding mode: `list_files`, `read_file`, `search_files` (`app/workspace_tools.py`) | IMPLEMENTED | 7 tests on a real folder: refuse paths outside it, links leading out, secret files and folders and `.git`, before asking and again when run; bounded reads and plain-text search with file, byte and time limits; each call after a yes, audited without the path. How well a real model uses them is not measured |
| Tools (`asble tools list/run/log`) | IMPLEMENTED | built-in tools that you run yourself, or that a model asks for in the chat (each call after a yes); `log` lists the audited calls |
| Document memory (`asble memory`, `--memory` in remote chat and ask) | IMPLEMENTED | BM25 search, passages cited; kept on the client |
| Nightly backups (`asble backup timer`, `backup create --keep N`) | PARTIALLY IMPLEMENTED | a systemd service and timer: 03:30 local time, catches up after downtime, no network, writes only ASBLE_HOME, keeps the newest 14. `--keep` removes only files named as backups, and the command does not replace another unit of the same name. Checked with `systemd-analyze verify` and 14 tests; not yet enabled and run on the VPS |
| Backups and restore (`asble backup ...`) | IMPLEMENTED | checksummed archives without weights or (unless asked) credentials; restore asks for `--yes` and keeps what it replaces; tested on a copy of a real home |
| Encrypted backups (`backup create --encrypt`, `timer --encrypt`, `new-passphrase`) | IMPLEMENTED | standard OpenPGP made by gpg (AES-256, iterated SHA-512 key derivation, integrity check), readable by any gpg; a wrong passphrase or a changed file is refused before anything is restored; the plain archive is written only inside ASBLE_HOME; passphrase files readable by others are refused; the nightly unit loads the passphrase as a systemd credential. 13 tests, with GnuPG 2.4.4 only; the encrypting unit passes `systemd-analyze verify` but has not run on the VPS |
| Restore preview (`asble backup restore FILE --dry-run`: each file the restore would add or replace, and how many are the same already; plain and encrypted backups) | IMPLEMENTED | 4 tests: nothing in the home changes, appears or goes (encrypted backups included), the preview matches what the restore then does, damaged and foreign archives are refused as by a restore, the command needs no `--yes` while a real restore still does |
| Plugins (`asble plugins ...`) | EXPERIMENTAL | loaded only after the owner trusts their exact files (SHA-256); no sandbox; the server never loads plugins |
| Datasets group (J) | NOT IMPLEMENTED | dataset tools are in `fm data` |
| Training commands (`asble train status/monitor/logs/compare/report`) | PARTIALLY IMPLEMENTED | read-only views of real runs; `train start` refuses (training stays locked). `train compare` also shows each run's measured results (task accuracy, plain-worded arithmetic, drift) beside the same measurement of its base model or step-0 checkpoint, from the evaluation reports that name the run's checkpoint; a report counts as the same measurement only with the same test or records file, settings, thinking setting and precision; a base computed with the same bf16 math is preferred, and a note says when only one computed the other way exists (6 tests) |
| Security and VPS audits (`asble security audit`, `asble vps audit`) | IMPLEMENTED | read-only |
| Known vulnerabilities of the installed Python packages (`asble security deps`, from PyPI's JSON API; sends only names and versions; packages installed from a folder, file or URL are not looked up) | IMPLEMENTED | 4 tests with a fake PyPI; run here against pypi.org: 115 packages in 3 s, none of the server's own dependencies has a known advisory, 49 advisories in 7 build tools and system packages of this container. Runs on demand; no CI |
| The VPS audit's security-updates check: on, off (each reason, and the command that turns them on) or unknown, from `apt-config` and the upgrade timer; a pending reboot | IMPLEMENTED | 4 tests with a fake `apt-config` and `systemctl`; run here, where it correctly reports the Docker image's periodic jobs as switched off; not yet run on the VPS |
| HTTPS | PARTIALLY IMPLEMENTED | through a reverse proxy you run; the server checks `Host` and can trust `X-Forwarded-For` from it; no proxy route is shipped |
| Web application | NOT IMPLEMENTED | the API is ready for one (CORS origins setting); none exists |
