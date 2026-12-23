# Roadmap

Planned work, roughly in order. Nothing here is done unless
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) says so. Items marked **(owner approval)**
involve training, data or compute, and happen only when the owner decides, through the
approval process in [TRAINING_GUIDE.md](TRAINING_GUIDE.md).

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

## Next

1. **Its speed on an idle machine.** The adapter is applied unmerged (exact), which adds work at
   every layer; it has not yet been timed without other jobs on the CPU.
2. **Deployment to the owner's VPS.** The install commands are in
   [DEPLOY_VPS.md](DEPLOY_VPS.md); the owner runs them on the server. The 1.5B model in bfloat16
   needs about 3.5 GB of the server's 8 GB.
3. **A terminal coding assistant** on top of the chat, with an allowlist of tools, approval
   before any command runs, and no automatic execution of generated shell commands.
4. **Rented-GPU fine-tuning of a larger open model (owner approval for every spend).** A 7B
   model fine-tuned on a rented GPU is the realistic next step in capability; no spending has
   been approved.
5. **A BPE vocabulary (owner approval).** Train `bpe_32k` on licensed data, evaluate its
   compression across the intended languages, then size the `research` profile to it. Only
   needed for training this project's own architecture from scratch.
6. **Contamination inputs for `fm data prepare`.** Let the command take evaluation files, so
   the n-gram check runs from the CLI as well as from the API.
7. **Scalable deduplication.** Replace the in-memory near-duplicate index with an on-disk
   MinHash-LSH index for corpora larger than memory.
8. **Package the configuration profiles** into the wheel, so a regular install works without
   `FM_CONFIG_DIR`.

## Inference and serving

* Connect the `BatchScheduler` to the API server, with per-request memory budgeting.
* Trim the KV cache of local (sliding-window) layers to the window; then paged KV memory,
  prefix caching and KV quantisation.
* Speculative decoding and beam search.
* Tool calling through the API: a tool loop over the existing `ToolDispatcher`, behind the
  same allowlist and approval policy. This is only meaningful with a trained, tool-tuned model.
* Per-client rate limiting, and documented TLS deployment behind a reverse proxy.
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
