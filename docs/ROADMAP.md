# Roadmap

Planned work, roughly in order. Nothing here is done unless
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) says so. Items marked **(owner approval)**
involve training, data or compute, and happen only when the owner decides, through the
approval process in [TRAINING_GUIDE.md](TRAINING_GUIDE.md).

This page is the order of work. [FEATURE_BACKLOG.md](FEATURE_BACKLOG.md) is the full list behind
it: more than 500 features in 30 categories, each with its purpose, dependencies, size, security notes,
priority, the test that will mark it done, and its status today.

## Done so far

* **Run 1** (approved, finished): the `small` profile on the synthetic tasks, on CPU. 63.7% on
  the held-out test questions; see [RUN_001_REPORT.md](RUN_001_REPORT.md).
* **Open-model support:** a safetensors weight importer, a tokenizer wrapper for `tokenizer.json`,
  the ChatML template and LoRA adapters. Qwen2.5-1.5B-Instruct was downloaded with the owner's
  approval and imported; it runs the `asble` terminal chat.
* **Run 2** (approved, finished): LoRA fine-tuning of the imported model on this CPU. On the
  held-out synthetic tasks, 61.1% → 70.7% (direct) and 78.0% → 93.3% (step by step); see
  [RUN_002_REPORT.md](RUN_002_REPORT.md).

* **The Run 2 adapter, published** (owner approval, 2026-12-23): on the `adapter-run-002`
  branch, pinned by commit and SHA-256; the installers and `asble pull medium` set it up.
* **Four more catalog models measured on their real weights** (owner approval for the downloads),
  each in bf16, int8 and int4: [MODEL_CHECKS.md](MODEL_CHECKS.md).
* **The ASBLE AI platform**: the Asble Server (OpenAI-compatible API, hashed keys, limits, usage and
  audit logs, a systemd unit), profiles LIGHT/PRO/MAX, the rule-based router, the remote client,
  the Hugging Face Hub commands, coding mode, backups, and plugins (experimental). What is tested
  and what is not: [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md#platform-asble-ai).
* **The leak check as commands:** `fm data overlap` reports which evaluation examples training
  files contain, and `fm data prepare --eval-set` leaves them out. On the Run 2–4 training sets no
  evaluation question appears word for word; see [EVALUATION.md](EVALUATION.md).

## Next

1. **Run the server on the owner's VPS** (the owner runs the commands in
   [VPS_DEPLOYMENT.md](VPS_DEPLOYMENT.md)): the first real systemd start, then speed and memory
   figures for LIGHT, PRO and MAX on its 2 vCPUs. None has been measured there yet.
2. **Run the Windows installer and client on Windows**: both are written and checked, and neither
   has run on Windows.
3. **A faster PRO.** The adapter is applied unmerged (exact) and writes about 25% more slowly
   ([RUN_002_REPORT.md](RUN_002_REPORT.md)). `fm checkpoint merge-adapter` now writes a merged copy
   (tested on tiny models); the PRO copy still has to be made, evaluated against the unmerged adapter
   and timed.
4. **Commands in coding mode** with an allowlist, approval before every command, a separate
   confirmation for anything destructive, and still no automatic execution of generated code.
5. **HTTPS through the proxy that already runs on the VPS**: a ready-made route, so the owner does not
   have to write one. Until then, the SSH tunnel.
6. **A full-screen terminal interface** (Textual) over the same commands; today the screens are
   line-based.
7. **Plugins in a separate, restricted process**, so a trusted plugin no longer runs with the user's
   full rights.
8. **Live tests of external providers (owner approval: they spend money)**: one small, budgeted
   request to each provider kind, to check the cost and usage records against the provider's bill.
9. **Rented-GPU fine-tuning of a larger open model (owner approval for every spend).** A 7B
   model fine-tuned on a rented GPU is the realistic next step in capability; no spending has
   been approved.
10. **A BPE vocabulary (owner approval).** Train `bpe_32k` on licensed data, evaluate its
   compression across the intended languages, then size the `research` profile to it. Only
   needed for training this project's own architecture from scratch.
11. **Scalable deduplication. Replace the in-memory near-duplicate index with an on-disk
   MinHash-LSH index for corpora larger than memory.
12. **Package the configuration profiles** into the wheel, so a regular install works without
   `FM_CONFIG_DIR`.

## Inference and serving

* Connect the `BatchScheduler` to the API servers, with per-request memory budgeting (today one
  answer is written at a time; other requests wait, up to 5 minutes by default, then get a 429).
* Trim the KV cache of local (sliding-window) layers to the window; then paged KV memory,
  prefix caching and KV quantisation.
* Speculative decoding and beam search.
* Measure how well each model calls tools: held-out questions that need the calculator or the clock,
  scored on the calls and on the answers. Then file tools inside coding mode's folder, with the same
  yes for each call that the built-in tools have in the chat.
* Model names in shell completion (today it completes groups and commands).
* A web application on the server's API (the API and its CORS setting are ready; no web app exists).
* Signed checkpoint metadata, so the weights label cannot be forged by editing a file.

## Long context

* Correctness tests at long sequence lengths (needle retrieval, perplexity against position)
  and measured memory, on a trained model. The configured context lengths stay design targets,
  not claims, until these pass.

## Scale

* Run the DDP and FSDP2 paths on real multi-GPU hardware (owner approval).
* Tensor, pipeline, sequence and expert parallelism; grouped-GEMM MoE kernels.
* Fused attention kernels beyond PyTorch SDPA.

## Post-training (owner approval)

* SFT and DPO runs on owner-supplied conversation and preference data (Run 2 was the first
  SFT run: LoRA, on locally generated data).
* Online RL: a rollout engine, reward models or verifiers, and a value model. Today only the
  clipped policy loss exists.

## Evaluation

* A hardened sandbox (container or VM isolation) for code-execution benchmarks. The current
  one is best effort and meant for disposable containers only.
* A standard local evaluation suite, using datasets the owner has the right to use, with saved
  reports for every checkpoint.

## Other

* A learned embedding model for retrieval (the `Embedder` protocol is ready).
* Multimodal encoders behind the existing `ModalityEncoder` interface and projector. The model
  stays text-only until an encoder is trained and evaluated.
* Running untrusted tool code in a separate, sandboxed process.
* A security contact and a licence for the project (owner decision).
