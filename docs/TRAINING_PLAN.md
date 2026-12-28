# Training plan

> **Status update, 2026-12-23 (later the same day).** This plan was written before any training.
> Since then:
>
> * **Run 1** was approved and finished: 54 minutes, 63.7% on the held-out test questions
>   ([RUN_001_REPORT.md](RUN_001_REPORT.md)).
> * **Stage 1:** with the owner's approval, Qwen2.5-**1.5B**-Instruct (3.1 GB, Apache-2.0) was
>   downloaded instead of the 0.5B model recommended below. Its prerequisites (importer,
>   tokenizer wrapper, ChatML, LoRA, chat-format tasks) are now built and tested, and the
>   import matches an independent reference implementation.
> * **Run 2**, Stage 1's first fine-tuning run, is described in [RUN_002_PLAN.md](RUN_002_PLAN.md); its results are in [RUN_002_REPORT.md](RUN_002_REPORT.md).
>   The owner approved it on 2026-12-23; it ran that day.
> * **Run 3** ([RUN_003_PLAN.md](RUN_003_PLAN.md), results in [RUN_003_REPORT.md](RUN_003_REPORT.md)) matched
>   Run 2 on the tasks and did much better on plain-worded arithmetic, but made as many false claims about
>   itself, so by the rule written before it ran, Run 2 stays the published adapter.
> * **Run 4** ([RUN_004_PLAN.md](RUN_004_PLAN.md), results in [RUN_004_REPORT.md](RUN_004_REPORT.md))
>   fine-tuned the light profile's Qwen3-0.6B. It raised the task scores well above the base
>   model's (70.9% against 50.1% direct, 93.3% against 74.3% step by step), but it moved 24–27% away
>   from the base model's own replies to general prompts, where the rule allowed 5%. So the light
>   profile keeps running the base model alone, and the adapter is not published.
> * **Run 5** ([RUN_005_PLAN.md](RUN_005_PLAN.md), results in [RUN_005_REPORT.md](RUN_005_REPORT.md))
>   fine-tuned the max profile's Qwen3-4B-Instruct-2507 with far more of the base model's own
>   replies in its data (21% of the conversations, against Run 4's 6%). It met every rule written
>   before it ran: 82.4% against 73.6% direct, 117 against 115 of 120 step by step, 97 against 96
>   plain-worded sums, drift within 5% on all three sets, and 2 clear false claims about itself
>   against 4. Publishing its adapter waits for the owner's agreement.
>
> The sections below are kept as written. Where they say something is not built yet, the
> update above wins.

Status when written: **no training had been run.** Nothing in this plan starts by itself. Each
run needs the owner's explicit approval of that specific run (see "How to approve Run 1").
Only `config.json` and tokenizer files of the reviewed models were fetched at that point,
pinned by revision, for the compatibility and tokenizer checks. They live outside the
repository.

## Summary

* **This machine** has 4 CPU cores, 15.7 GiB RAM and no GPU, which gives about 0.38 TFLOP/s
  effective ([HARDWARE_REPORT.md](HARDWARE_REPORT.md)). That is enough to validate the
  pipeline and to fine-tune a sub-1B model slowly. A competitive model cannot be pre-trained
  here. Continued pre-training at a useful scale is also out of reach.
* **Proposed now, Run 1:** pre-train the 4.5M-parameter `small` model from scratch on a
  locally generated dataset of verifiable synthetic tasks.
  * Measured estimate: ~0.8 hours, with a 1.5-hour hard limit.
  * Cost: $0, CPU in this container. Downloads: none.
  * Purpose: exercise the training loop with real optimizer updates for the first time, then
    measure narrow skill learning against independently recomputed answers. It will not
    produce an assistant.
* **Next, Stage 1 (separate approval):** LoRA or full fine-tuning of a small Apache-2.0
  instruct model on licence-checked data.
  * Recommended base: Qwen2.5-0.5B-Instruct; alternative: Qwen3-0.6B.
  * Downloads: about 1 GB of weights. Time: hours here.
  * Prerequisites not yet built: importer, tokenizer wrapper, LoRA.
* **Later, Stage 2 (spending approval):** rented GPUs, the only route to a materially more
  capable model. Estimates are given in GPU-hours. No money is spent without the owner's
  permission.
* **Expectations:** none of these stages will produce a model comparable to GPT, Claude or
  Gemini. Any comparison would need rigorous, independent evaluation, which is not part of this
  plan.

## 1. Inspection

**Repository.** A from-scratch decoder-only Transformer codebase (`src/foundation_model`, 133
modules) with 476 passing tests, ruff- and mypy-clean.

* **Already present:** a byte-level tokenizer, an inference engine and an approval-gated
  trainer.
* **Added in this phase:**
  * health monitoring and warnings;
  * a stop command and graceful checkpointing on signals and on resource limits;
  * protected `original` and `best` checkpoints, plus checkpoint list, validate, compare and
    export;
  * weighted dataset mixtures and a record shuffle buffer;
  * a measured, no-update **preflight**;
  * the synthetic verifiable dataset;
  * a verified-answer evaluator;
  * a best-effort code sandbox.

The training loop has been exercised by a **dry-run test**: the full loop runs with a no-op
optimizer, and the test asserts that the weights stay bit-identical. It has never run real
updates, so Run 1 is its first real execution.

**Hardware.** See [HARDWARE_REPORT.md](HARDWARE_REPORT.md).

## 2. Approaches compared

| | A. From scratch | B. Continued pre-training of an open base | C. Supervised fine-tuning (full, LoRA, QLoRA) |
|---|---|---|---|
| Achievable quality | Here: narrow synthetic skills only. A useful general model needs trillions of tokens. | Adds domain or language knowledge; needs billions of tokens to matter | Best quality per unit of compute: inherits the base model's knowledge and changes behaviour and format |
| Hardware | Tens of thousands of GPU-hours for a small useful model (1.5B parameters on 1T tokens: ~23,000) | Hundreds of GPU-hours for 10B tokens at 1.5B parameters | 0.5B: this CPU (hours); 1.5–7B: one or a few GPUs |
| Cost | $0 here for a toy; tens of thousands of dollars upward at small useful scale | Hundreds of dollars upward on GPUs | $0 here (time only); single-digit to tens of dollars on rented GPUs for small runs |
| Data | Huge, clean, licensed corpora (hard to source legally) | Large in-domain corpora | Thousands to hundreds of thousands of curated examples |
| Memory | Small models fit anywhere | Full optimizer state: ~16 bytes/parameter + activations | Full: ~16 bytes/parameter; LoRA: weights + small adapters; QLoRA: 4-bit weights (CUDA only) |
| Complexity | Highest (data pipeline, stability, evaluation from zero) | High | Lowest (needs a weight importer and adapters in this codebase) |
| Scalability | Unbounded, but cost grows with parameters × tokens | Good | Good: the same recipe scales to bigger bases on GPUs |
| Feasible on this machine | **Only a toy (Run 1)** | **No** (~52 days for 1B tokens at 360M) | **Yes, slowly** (full FT of 360M or LoRA of 0.5B on ~5M tokens: ~5–6 hours) |

C techniques here:

* **Full fine-tuning:** feasible up to ~0.5B parameters. 360M needs roughly 6 GB of states plus
  activations.
* **LoRA:** feasible.
* **QLoRA:** impossible (no CUDA).
* **Gradient accumulation, bf16 mixed precision and checkpoint selection by validation loss:**
  implemented.
* **Gradient checkpointing:** available in the model.
* **Monitoring:** implemented.

**Recommendation.**

* Do A only as Run 1, to validate the pipeline and learn the system's behaviour on real updates.
* Then take route C for anything assistant-like: Stage 1 on this CPU, Stage 2 on GPUs if the
  owner funds it.
* B only on GPUs, and only for a specific gap, such as Marathi or Hindi coverage, that
  fine-tuning cannot close.

## 3. Base models reviewed (metadata only; no weights downloaded)

Licence, parameter count, size and configuration come from the Hugging Face API and the pinned
`config.json` files. The owner must confirm each licence on the model card before any download.

| Model (revision) | Licence (as declared) | Parameters | Weights (bf16) | Architecture | Fits this codebase? |
|---|---|---|---|---|---|
| SmolLM2-135M-Instruct (`12fd25f77366`) | Apache-2.0 | 134,515,008 | 269 MB | Llama | yes |
| **SmolLM2-360M-Instruct** (`a10cc1512eab`) | Apache-2.0 | 361,821,120 | 724 MB | Llama: hidden 960, 32 layers, 15/5 heads, FFN 2560, vocab 49,152, ctx 8192, θ = 1e5, tied | yes |
| SmolLM2-1.7B-Instruct (`31b70e2e869a`) | Apache-2.0 | 1,711,376,384 | 3.42 GB | Llama | yes (GPU-sized) |
| **Qwen2.5-0.5B-Instruct** (`7ae557604adf`) | Apache-2.0 | 494,032,768 | 988 MB | Qwen2: hidden 896, 24 layers, 14/2 heads, FFN 4864, vocab 151,936, ctx 32,768, θ = 1e6, tied, QKV bias | yes: QKV bias maps to our attention bias with a zero output-projection bias |
| Qwen2.5-1.5B-Instruct (`989aa7980e4c`) | Apache-2.0 | 1,543,714,304 | 3.09 GB | Qwen2 | yes (GPU-sized) |
| Qwen2.5-Coder-0.5B-Instruct (`ea3f2471cf1b`) | Apache-2.0 | 494,032,768 | 988 MB | Qwen2 | yes |
| **Qwen3-0.6B** (`c1899de289a0`) | Apache-2.0 | 751,632,384 | 1.5 GB | Qwen3: hidden 1024, 28 layers, 16/8 heads, head_dim 128, FFN 3072, vocab 151,936, ctx 40,960, tied, per-head QK-norm | yes: QK-norm matches our `QKNorm` |
| Qwen3-1.7B (`70d244cc86cc`) | Apache-2.0 | 2,031,739,904 | 4.06 GB (2 shards) | Qwen3 | yes (GPU-sized) |
| OLMo-2-0425-1B-Instruct (`48d788eca847`) | Apache-2.0 | 1,484,916,736 | 2.97 GB | OLMo2 (norm after attention/FFN) | **no**: needs a block variant this codebase lacks |
| Llama-3.2-1B-Instruct (`9213176726f5`) | Llama 3.2 Community License, gated | 1,235,814,400 | — | Llama | excluded: custom licence, gated access |
| gemma-3-270m-it (`ac82b4e82054`) | Gemma terms, gated | 268,098,176 | 536 MB | Gemma 3 | excluded: custom terms, gated access |

Every compatible model uses RMSNorm pre-norm, half-split RoPE, SwiGLU, grouped-query attention
and tied embeddings, all native to `FoundationLM`. Our RMSNorm multiplies by the weight in
fp32, while the reference implementations multiply after casting back. The results match
exactly in fp32 and can differ in the last bf16 bit.

**Choice for Stage 1:** **Qwen2.5-0.5B-Instruct.**

* Apache-2.0.
* Measured LoRA-like throughput here: 262 tokens/s.
* The best Hindi and Marathi tokenization of the three families (section 4).
* Only 988 MB to download.

Alternative: **Qwen3-0.6B**, which is newer and has the same tokenizer, but a 1.5 GB download
and an unmeasured, likely ~30% lower training throughput here.

SmolLM2-360M is the fastest option (355 tokens/s), but on the sample its tokenizer needs 24% more
tokens for Hindi and 28% more for Marathi.

## 4. Tokenizer evaluation

`scripts/measure_tokenizer.py` runs on a hand-written sample (not a benchmark). The categories
are English, Hindi, Marathi, nine other languages, seven programming languages, mathematics
(LaTeX, Unicode, Devanagari digits), JSON (including a tool call) and Unicode edge cases (emoji
ZWJ sequences, combining marks, unusual whitespace). The report is
`artifacts/reports/tokenizer_measurement.json`.

**Tokens per character** (lower is shorter):

| Tokenizer | Vocab | English | Hindi | Marathi | Other languages | Code | Math | JSON | Unicode edge | Overall |
|---|---|---|---|---|---|---|---|---|---|---|
| byte_level (this project) | 320 | 1.000 | 2.624 | 2.677 | 1.780 | 1.000 | 1.157 | 1.052 | 1.670 | 1.459 |
| SmolLM2 | 49,152 | 0.237 | 1.211 | 1.185 | 0.906 | 0.427 | 0.838 | 0.455 | 1.030 | 0.697 |
| Qwen2.5 / Qwen3 (identical) | ~151.7k | 0.242 | 0.977 | 0.923 | 0.462 | 0.356 | 0.802 | 0.429 | 0.480 | 0.499 |

**Correctness and speed:**

| Tokenizer | Round-trip failures | NFD round-trip | Streaming decode | Unknown tokens | Encode MiB/s | Decode MiB/s |
|---|---|---|---|---|---|---|
| byte_level | 0 | 0 | 0 | 0 | 17.98 | 5.36 |
| SmolLM2 | 0 | 0 | 0 | 0 | 1.71 | 9.77 |
| Qwen2.5 | 1 | 7 | 1 | 0 | 1.83 | 11.02 |
| Qwen3 | 1 | 7 | 1 | 0 | 2.00 | 13.71 |

Findings:

* **Byte-level is lossless and universal but long.** Hindi and Marathi cost ~2.6–2.7 tokens per
  character, so a fixed context holds less than half as much Devanagari text as with Qwen's
  tokenizer. It is the right choice for Run 1, whose data is short ASCII-heavy questions.
* **Qwen's tokenizer normalises to NFC.** Text in decomposed (NFD) form comes back composed:
  canonically equivalent, but not byte-identical. That accounts for the 7 NFD failures and the
  one combining-mark round-trip and streaming failure. This matters only if exact bytes must
  survive, as in code or hashes. The fix is to normalise inputs to NFC before comparing.
* **Special-token injection.** In SmolLM2 and Qwen, user text containing `<|im_start|>`,
  `<|im_end|>` or `<|endoftext|>` is turned into real control tokens. A user could then forge a
  turn boundary. Our byte tokenizer never does this. The Stage 1 wrapper must encode untrusted
  text with special-token matching disabled (the `tokenizers` library's `encode_special_tokens`
  setting), and a test must prove it.
* **No tokenizer will be trained.** Changing tokenization changes the meaning of every token id.
  The embedding matrix and the output layer, which share weights here, are indexed by those ids,
  so a pre-trained model's embeddings do not transfer to a new vocabulary. The options are:
  1. Keep the base model's tokenizer (planned for Stage 1).
  2. Add tokens and initialise their rows carefully, for example as the mean of the pieces they
     replace, then fine-tune. Existing ids keep their meaning.
  3. Replace the tokenizer. This retrains the embeddings and output layer, which in practice
     means substantial continued pre-training.

  Our checkpoints store their tokenizer with its fingerprint, and loading refuses a stored
  tokenizer whose fingerprint does not match.

## 5. Dataset strategy

Only locally generated data, or datasets the owner has reviewed and authorised, are ever used.
Nothing is scraped, and no dataset is downloaded without approval. Every dataset gets a
manifest with licence, provenance, file hashes and an explicit `authorized_for_training`
flag. The trainer refuses an unauthorised manifest even when called directly; a test checks
this.

**Run 1 data (generated, ready for review):**
`artifacts/datasets/synthetic-verifiable-v1-seed1234/`

* **Size:** 900,000 training, 3,000 validation and 4,500 test examples. That is 60,000, 200 and
  300 per task, with no shortfall. Training text totals 47.7M byte tokens, separators included;
  198 MB on disk with metadata. Generated in 78 s by `fm data synth --seed 1234`.
* **Tasks** (15, mapped to the brief's categories):

  | Category | Tasks |
  |---|---|
  | Mathematics | addition, subtraction, multiplication, comparison, linear equations, modulo, arithmetic sequences |
  | Reasoning | sorting, reversal, letter counting, parity, boolean logic (answers balanced 50/50) |
  | Programming | tracing straight-line Python |
  | Structured data | JSON lookup |
  | Multilingual | writing numbers in Devanagari digits. The text itself is English, so the manifest declares English only. |

* **Verification:** each task has an independent verifier that parses the question and
  recomputes the answer. Generation fails if the generator and the verifier ever disagree.
  Evaluation never trusts a stored answer.
* **Splits and contamination:** splits are assigned by a SHA-256 hash of the question, with
  operand order ignored for commutative tasks, so `3 + 5` and `5 + 3` always share a split.
  Train, validation and test share 0 questions (checked and recorded). Each split is
  de-duplicated.
* **Licence and provenance:** generated by this project's code; contains no third-party text
  (`LicenseRef-locally-generated`). It is **not yet authorised**: the owner must review it.
* **SHA-256:**

  | Split | SHA-256 |
  |---|---|
  | train | `332d3a073a6e7866b726249a5b933cabd192469748c75307fbaa61d79af376d2` |
  | validation | `d79427cc331d54755e3842858f4c71d81154b278e53819f8f074528f68d56436` |
  | test | `c3b6e3310c09ad48b5a66cdec20104b207a7092c03a8f68d71fa6554114eefcb` |

**Stage 1 candidates (not downloaded).** Each licence must be confirmed on the dataset card
before download.

| Need (brief category) | Candidate | Licence (to verify) | Use |
|---|---|---|---|
| E. Instruction following | OpenAssistant oasst1 | Apache-2.0 | SFT conversations |
| E. Instruction following | smoltalk | believed Apache-2.0, unverified | SFT conversations |
| B. Mathematics | GSM8K | MIT | SFT and evaluation with verifiable final answers (disjoint splits) |
| C. Programming | MBPP | CC-BY-4.0 | SFT and evaluation with unit tests in the sandbox |
| C. Programming | HumanEval | MIT | **evaluation only**, never trained on |
| G. Multilingual (en/hi/mr) | Aya dataset | Apache-2.0 | multilingual SFT, including Hindi and Marathi |
| D. Reasoning | this project's synthetic tasks, in chat format | locally generated | SFT and verified evaluation |

The pipeline applies quality filters, exact and near-duplicate removal, n-gram contamination
checks against every evaluation set, and document-level splits before tokenisation. CSV, JSONL,
text, conversation and preference formats are supported. Parquet needs `pyarrow`, which is not
installed.

## 6. Run 1 proposal (for approval)

Config: [`configs/run_configs/run-001-small-synthetic.yaml`](../configs/run_configs/run-001-small-synthetic.yaml)
(`run_id: run-001-small-synthetic`, config sha256
`2c389c4d9e729a4f602049b197c0db5b142d322bacb0f58b820948e39c9a2351`).

| # | Item | Value |
|---|---|---|
| 1 | Base model / architecture | From scratch (random init, seed 1234). `FoundationLM` profile `small`: decoder-only, 6 layers, hidden 256, 8 query / 4 KV heads (GQA), head_dim 32, QK-norm, RoPE, SwiGLU (704), RMSNorm pre-norm, tied embeddings, context 512. Byte-level tokenizer (vocab 320). |
| 2 | Parameters | 4,509,312 |
| 3 | Dataset sources | Locally generated by `foundation_model.data.synthetic` v1, seed 1234. No third-party content. Nothing downloaded. |
| 4 | Dataset size | 900,000 training examples (47.7M tokens per epoch), 3,000 validation, 4,500 test (held out for evaluation) |
| 5 | Method | Causal-LM pre-training: next-token cross-entropy on all tokens. AdamW (lr 1e-3, betas 0.9/0.95, weight decay 0.1); 200 warmup steps then cosine to 10%; gradient clipping 1.0; bf16 autocast with fp32 master weights. Sequence 256 × micro-batch 16 × accumulation 2 = 8,192 tokens/step. **3,600 steps = 29.5M tokens (0.62 epoch, no example repeats).** Validation on the whole validation split (38 batches) every 300 steps; best checkpoint by validation loss. |
| 6 | Memory | No GPU. Measured peak RSS in preflight: **0.91 GiB**; ~0.94 GiB estimated with optimizer state. Graceful stop if RSS exceeds 6 GiB. |
| 7 | Duration | **~0.81 hours** (measured 0.795 s/step × 3,600 + 12 evaluations; the optimizer step itself is unmeasured but small at 4.5M parameters). Hard stop at 1.5 hours wall-clock, with a checkpoint. |
| 8 | Cost | **$0**: this container's CPU; nothing rented or bought (`max_cost_usd: 0`, `local_hardware: true`) |
| 9 | Downloads | **None** |
| 10 | Output checkpoints | Under `artifacts/runs/run-001-small-synthetic/checkpoints/`:<br>• `original` (step 0, the untouched random init, protected)<br>• periodic every 600 steps (last 2 kept)<br>• `best` (lowest validation loss, protected)<br>• final (`latest`)<br>About 52 MiB each with optimizer state; at most 5 kept, ~258 MiB. Plus `metrics.jsonl`, `warnings.jsonl`, `training_summary.json` and the run's config copy (`run_config.<hash>.json`). |

**After the run** (evaluation is cheap, ~1.5 minutes per checkpoint, and is not training):

* `fm checkpoint validate` on `best` and `latest`.
* `fm eval tasks` on `best` and on `original` with the 4,500 held-out test questions: per-task
  accuracy, 95% Wilson intervals, accuracy by difficulty level and the majority-answer baseline.
* A completion report with every field the brief asks for: architecture, parameters, method,
  data, tokens, hardware, duration, final training and validation loss, evaluation results,
  checkpoint locations and limitations.

**The baseline is already measured.** An untrained `small` model with the same seed scores
**0.000 on all 15 tasks**; each 95% upper bound is 1.3% (n = 300 per task). The
majority-answer baseline averages 11.2% across tasks. Report:
`artifacts/reports/eval_tasks_run-001_untrained_baseline.json`.

**What Run 1 can and cannot show.**

* It can show:
  * the training loop works with real updates, and losses fall;
  * stops, resumes and checkpoints behave correctly;
  * a 4.5M model learns some algorithmic skills, measured against recomputed answers.
* It cannot show language understanding or general reasoning. The data has none.
* The validation loss will stay well above zero: the question operands are random by design and
  cannot be predicted. Accuracy is the real measure.
* Hypotheses to test, not predictions to report:
  * accuracy should rise most on local copy or transform tasks (Devanagari digits, JSON
    lookup, parity, comparison, short sorting and reversal);
  * multi-digit arithmetic written most-significant digit first, program tracing and
    equations may stay low at this scale.

## 7. How to approve Run 1

Approval has to come from the owner and covers only this run, this config hash and this
dataset. Either do the steps yourself, or tell me in chat that you approve, and I will apply
your approval exactly as written below. The record will say it was given in chat.

1. **Authorise the dataset.** Review the two manifests
   (`artifacts/datasets/synthetic-verifiable-v1-seed1234/train.manifest.yaml` and
   `validation.manifest.yaml`). In each, set `license.reviewed: true`,
   `license.reviewed_by: <you>` and `provenance.authorized_for_training: true`.
2. **Validate.** The check must pass:
   ```bash
   PYTHONPATH=src .venv/bin/python -m foundation_model.cli train validate --config configs/run_configs/run-001-small-synthetic.yaml --verify-hashes --out artifacts/reports/validation_run-001-small-synthetic.json
   ```
3. **Sign the approval record.** Edit `artifacts/runs/run-001-small-synthetic.approval.yaml`
   (already generated, non-approving):
   * `approved: true`, `approved_by`, `approved_at`, and `expires_at` (at most 30 days later);
   * both acknowledgements set to `true`;
   * `statement` set to exactly:

     `I approve pretraining run run-001-small-synthetic with configuration sha256 2c389c4d9e729a4f602049b197c0db5b142d322bacb0f58b820948e39c9a2351.`
4. **Launch.** The flag is set for this one command only:
   ```bash
   TRAINING_ENABLED=true PYTHONPATH=src .venv/bin/python -m foundation_model.cli train run --config configs/run_configs/run-001-small-synthetic.yaml --i-approve-training --confirm-run-id run-001-small-synthetic --approval artifacts/runs/run-001-small-synthetic.approval.yaml --validation-report artifacts/reports/validation_run-001-small-synthetic.json
   ```
5. **Watch, stop, resume.**
   * Watch:
     ```bash
     PYTHONPATH=src .venv/bin/python -m foundation_model.cli train monitor --output-dir artifacts/runs/run-001-small-synthetic
     ```
   * Stop gracefully: the trainer saves a checkpoint at its next step and exits.
     ```bash
     PYTHONPATH=src .venv/bin/python -m foundation_model.cli train stop --output-dir artifacts/runs/run-001-small-synthetic
     ```
     A single Ctrl-C or SIGTERM does the same. A second one kills the process at once; the
     newest complete checkpoint stays usable, because checkpoints are renamed into place only
     when complete.
   * Resume: rerun the launch command. The gate checks again, and training continues from the
     run's own latest checkpoint. The data stream is fast-forwarded to the same position, and
     time budgets count across restarts.

Any edit to the run config changes its sha256 and invalidates the approval. The gate also
refuses an expired approval, a validation report older than 7 days, a mismatched run ID, or the
test harness.

## 8. Stage 1 (CPU, needs its own approval)

The goal is a first assistant-like model that runs on its own weights in this engine.

* **Prerequisites to build** (not implemented yet):
  * a safetensors reader and weight importer that maps to `FoundationLM` names (fused QKV,
    fused gate/up);
  * a Hugging Face tokenizer wrapper with special-token neutralisation;
  * a ChatML chat template;
  * LoRA adapters with merge-for-export;
  * conversion of the synthetic tasks to chat format.

  Checking imported weights against the reference implementation needs either `transformers`,
  which must not be installed without approval, or weaker checks such as perplexity and
  generation sanity.
* **Downloads (approval needed):**
  * Qwen2.5-0.5B-Instruct weights: 988 MB.
  * The chosen datasets: tens to hundreds of MB.
* **Compute:** this CPU at 0.8–1.3M tokens/hour, so a 5M-token SFT run takes ~4–6 hours. Generation-based evaluation
  is slow here, roughly minutes per hundred questions.
* **Evaluation:**
  * GSM8K test accuracy, verified numeric answers;
  * MBPP and HumanEval pass@1 via the sandbox, inside this disposable container;
  * the synthetic test set;
  * Hindi and Marathi spot checks.

  The fine-tuned model is always compared with the unmodified base model, and the original
  base checkpoint is never overwritten.

## 9. Stage 2 (rented GPUs, needs spending approval)

Estimates in GPU-hours:

* Formula: 6 × parameters × tokens FLOPs.
* Assumed sustained throughput: ~110 TFLOP/s per A100-80GB, which is 35% of its bf16 peak.
* LoRA is about two-thirds of the full fine-tuning cost.
* Prices vary by provider and change often. Dollar figures are illustrative only, at an
  assumed $1.5–4 per GPU-hour, and are not a quote.

| Job | GPU-hours (A100-class) | Illustrative cost |
|---|---|---|
| LoRA SFT, Qwen2.5-1.5B, 50M tokens | ~0.8 | ~$1–3 |
| Full SFT, 7B, 200M tokens (needs 2–4 GPUs for memory) | ~21 | ~$30–85 |
| Continued pre-training, 1.5B, 10B tokens | ~230 | ~$350–940 |
| From scratch, 1.5B, 1T tokens | ~23,000 | ~$35k–94k |

The distributed (DDP/FSDP2) code has never run. A small GPU smoke run comes first.

## 10. Limitations of this plan

* **Throughput:** the measurements exclude the optimizer step. The LoRA figures approximate
  LoRA by freezing weights.
* **Licences:** taken from metadata and must be confirmed on the cards.
* **Tokenizer sample:** hand-written, so its figures indicate direction rather than serve as a
  benchmark.
* **Code sandbox:** best effort, not a security boundary. It uses resource limits, a scrubbed
  environment, no network where `unshare` allows, and a timeout. Run code benchmarks only in a
  disposable container such as this one.
* **Containment:** the training gate, dataset authorisation and stop controls are tested.
  Containment of a misbehaving process still depends on the operating system.
