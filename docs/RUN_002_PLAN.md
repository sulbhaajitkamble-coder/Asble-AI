# Run 2 plan: `run-002-asble-lora` (approved, finished)

Run 2 fine-tunes the model behind the `asble` chat with LoRA, on this container's CPU, at no
cost and with no downloads. **The owner approved it in chat on 2026-12-23. Training ran from 10:41
to 16:12 UTC and stopped at its 5.5-hour limit. The results are in
[RUN_002_REPORT.md](RUN_002_REPORT.md).** This document covers:

* what the run does and how long it should take;
* what it is expected to change, and what it is not;
* how it was approved.

## In short

| | |
|---|---|
| Configuration | `configs/run_configs/run-002-asble-lora.yaml`, sha256 `0267e5c2976965dd7c38da778d513b967649235252ebedf57413c2c5cb5e27ce` |
| Base model | `asble-qwen2.5-1.5b-instruct`: Qwen2.5-1.5B-Instruct, weights by the Qwen team (Alibaba Cloud), Apache-2.0. Frozen: read, never written. |
| Method | LoRA, rank 16 (alpha 32), on the attention and MLP layers of all 28 blocks: 16,400,384 trainable parameters, 1.06% of the model. |
| Data | 11,442 training conversations: 2.09 million tokens, of which 0.72 million are trained on. All of it was generated on this computer; nothing was downloaded or scraped. |
| Compute | This container's CPU, 4 threads. **About 4.4 hours expected**; about 5.2 hours if every step ran at the slower of the two measured speeds. Hard limit 5.5 hours. |
| Memory | 8.1 GiB peak in the preflight on the real data. Limit 13 GiB: above it the run stops and saves a checkpoint. |
| Cost | $0. Nothing is rented, bought or downloaded. |
| Output | `artifacts/runs/run-002-asble-lora/`. Each checkpoint holds the adapter (66 MB) and its optimizer state (131 MB); at most 6 are kept, about 1.2 GB in all. The base model is unchanged and can always be used without the adapter. |

## Why this run, and what it should change

**What the baseline shows.** The baseline was measured on the held-out test split of the 15
synthetic tasks, with the Asble system prompt and greedy decoding (see
[MODEL_CARD.md](MODEL_CARD.md)). Working step by step, the base model:

* is weak at reversing the letters of a word (10%), counting a letter (25%), subtraction (55%)
  and Devanagari digits (70%);
* gives its final answer in the requested form only 57% of the time.

**What Run 2 should do.**

* Target those weaknesses with verified worked solutions.
* Make the model's answers about itself consistent: its name is Asble, its weights come from
  Qwen2.5-1.5B-Instruct by the Qwen team, and it has limits.

**What it will not do.** It will not make the model generally more knowledgeable or a better
programmer. The tasks are narrow, and two million tokens of fine-tuning cannot add broad
ability. Any gain is measured only on these tasks.

## Data

The dataset is `artifacts/datasets/asble-run2-chat-v1-seed2026/`, built by
`scripts/build_chat_dataset.py` with seed 2026.

* Its `generation_report.json` lists the counts below and the files it was built from, with
  their sha256.
* Its manifests record the sha256 of `train.jsonl` (`3a0b8fd1…927fd5`) and `validation.jsonl`
  (`9de61ddd…94c2b9`). They start out *not reviewed / not authorised*.
* Every conversation starts with the Asble system prompt that the chat uses.

| Kind | Training | What it is |
|---|---|---|
| Worked solutions | 8,580 | A synthetic task question with the step-by-step instruction, and a worked solution written by a solver for that task. The final answer is checked against the task's independent verifier; a solution that disagrees with its verifier stops the build. Half use the standard instruction; the rest use one of five other wordings. |
| Direct answers | 2,145 | The same tasks with "reply with only the final answer" (or a rewording) and the verified answer. |
| Identity | 204 | 34 conversations, repeated 6 times. They cover its name, who made the weights, what it can and cannot do, and why it should not claim to beat other AI systems. |
| Replay | 513 | The base model's own replies to 171 general prompts, each repeated 3 times (below). They anchor its everyday behaviour: code, explanations, writing, advice, formats and other languages. |

**Replay.**

* **Prompts.** 266 general prompts were written for this project:
  * 163 in `configs/data/replay_prompts_v1.yaml`;
  * 103 in `configs/data/replay_prompts_v2.yaml`.

  47 of them are held out.
* **Replies.** The base model answered every prompt with the sampling settings it ships with
  (temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.05), up to 640 new tokens.
* **Dropped.** 3 replies were cut off at that limit and were dropped: 2 training and 1 held out.
* **Reviewed.** The assistant that built the dataset read all 217 remaining training replies.
  No person has reviewed them. 46 contain a clear factual error, wrong advice, a
  mistranslation, or an instruction they did not follow. Examples:
  * "the capital of India is Sri Lanka";
  * `requests` called part of the standard library;
  * SHA-256 recommended for storing passwords;
  * a "haiku" that is not 5-7-5.

  These 46 are left out of training. `configs/data/replay_exclusions.yaml` lists each one with
  its reason.
* **Kept.** 171 replies, each repeated 3 times: 513 conversations.

**Validation split: 286 conversations.**

* 240 from the synthetic validation split: 8 worked solutions and 8 direct answers per task.
* The 46 held-out replay replies. They are never trained on and are not filtered, so they
  measure drift from the base model as it is.

**How much of each task.** Each task's count is scaled by its baseline weakness. A weight of 1
means 440 worked solutions and 110 direct answers.

| Task | Weight | Worked + direct |
|---|---|---|
| reversing letters, counting a letter | 3 | 1,650 each |
| subtraction | 2 | 1,100 |
| Devanagari digits | 1.5 | 825 |
| comparison, sorting, sequences | 1.25 | 688 each |
| multiplication, linear equations, JSON lookup | 1 | 550 each |
| addition, boolean logic, program tracing | 0.75 | 412 each |
| parity, modulo | 0.5 | 275 each |

All 10,725 training task questions are distinct.

**Leak checks (run on the built files).**

* No training or validation task question is in the synthetic test split. That covers all
  10,725 training questions and all 240 validation questions. A question and its commutative
  twin (`a + b` and `b + a`) count as the same question, because the split is decided by a
  key they share.
* None of the 46 held-out replay prompts appears in the training split.

## Training settings

* **Optimizer:** AdamW, learning rate 2e-4 with 30 warm-up steps, then cosine decay to 2e-5.
  Weight decay 0, gradient clipping at 1.0.
* **Steps:** 715 optimizer steps of 16 conversations each. That is one pass over the training
  split: 11,440 of its 11,442 conversations.
* **Loss:** computed on the assistant's tokens only, weighted per token across the 16
  conversations.
* **Precision:** the base stays in bfloat16 as stored, with bf16 autocast. The adapters and the
  optimizer state are float32.
* **Padding:** each conversation is padded on the right to a multiple of 32 tokens.
  * The padding is masked out of the loss, so the loss is unchanged; a test checks this.
  * The training split then has 18 distinct lengths, and 8 of them hold 98.5% of the
    conversations.
  * On the same 20 conversations this ran 16% faster than without padding, once each shape had
    been seen (`artifacts/reports/padding_speed_run-002.json`).
* **Evaluation:** every 65 steps (11 times), on 143 of the 286 validation conversations.
* **Checkpoints:**
  * every 50 steps, of which the last 3 are kept;
  * the zero-adapter `original` and the lowest-validation-loss `best`, which are never removed;
  * a final one when the run ends or stops.

## Time estimate (measured)

All figures come from `fm train preflight` on the real training data
(`artifacts/reports/preflight_run-002-asble-lora.json`). It ran forward and backward passes on
20 conversations with the adapters attached and no optimizer. The weights were unchanged.

* **First pass** over the 20 conversations: 1.63 s each. Every tensor shape is new to the
  CPU's kernels, which costs extra.
* **Repeat pass** over the same 20: 1.39 s each. This is the run's steady state, because each
  common shape recurs hundreds or thousands of times.
* **The preflight's own estimate**, from those 20 conversations alone, is 4.6 hours (repeat
  pass) to 5.4 hours (first pass). Those 20 are longer than average: 211 padded tokens, against
  199 for the whole split.
* **Scaled to the whole split's lengths**, the 715 steps take 4.2 hours at the repeat-pass
  speed and 4.9 hours at the first-pass speed.
* **Other work** (evaluations, optimizer steps and checkpoints) adds about 15 minutes.
* **Total:** about 4.4 hours expected, and 5.2 hours at the slower speed.
* **Hard limit:** 5.5 hours, counted across stops and resumes. At the limit the run stops and
  saves a checkpoint, and the report will say that it did not finish.

## How the result will be judged

The adapter is compared with the base model, on the same held-out questions and with the same
decoding settings as the baseline. `checkpoints/best` is a text file that names the best
checkpoint's directory, and that directory is the adapter.

1. **Chat-format task accuracy:**
   * direct format: 50 questions per task, 750 in all;
   * reasoning format: 20 per task, 300 in all.

   Both report normal and strict scoring, with 95% intervals.
   ```bash
   A=artifacts/runs/run-002-asble-lora/checkpoints/$(cat artifacts/runs/run-002-asble-lora/checkpoints/best) && for m in "direct 50" "reasoning 20"; do set -- $m; PYTHONPATH=src .venv/bin/python -m foundation_model.cli eval tasks --checkpoint artifacts/models/qwen2.5-1.5b-instruct --adapter "$A" --chat $1 --limit-per-task $2 --batch-size 16 --test artifacts/datasets/synthetic-verifiable-v1-seed1234/test.jsonl --out artifacts/reports/eval_chat_$1_run-002.json; done
   ```
2. **Drift on general requests:** the likelihood of the base model's own replies to the 46
   held-out general prompts, with and without the adapter. A large rise means the adapter
   changed the model's everyday behaviour. The base model was measured before training:
   * 0.528 nats per token on the 29 replies of set 1 (`artifacts/reports/drift_base_v1.json`);
   * 0.546 on the 17 replies of set 2 (`artifacts/reports/drift_base_v2.json`).

   After training, the same measurement with the adapter:
   ```bash
   A=artifacts/runs/run-002-asble-lora/checkpoints/$(cat artifacts/runs/run-002-asble-lora/checkpoints/best) && for v in v1 v2; do PYTHONPATH=src .venv/bin/python -m foundation_model.cli eval replies --checkpoint artifacts/models/qwen2.5-1.5b-instruct --adapter "$A" --records artifacts/datasets/replay-qwen2.5-1.5b-$v/replay_heldout.jsonl --out artifacts/reports/drift_run-002_$v.json; done
   ```
3. **Spot checks** in the terminal chat. Identity questions will be shown as transcripts, not
   scored.

**Reporting rules.**

* If the adapter does not help, or drifts too far, the report will say so and the chat will
  keep using the base model.
* Nothing will be compared with other AI systems.

## How to approve Run 2

**Done.** The owner approved Run 2 in chat on 2026-12-23 by selecting "Approve Run 2". The
assistant then applied steps 1 to 4 between 10:40 and 10:42 UTC:

* both manifests authorised;
* validation passed (`artifacts/reports/validation_run-002-asble-lora.json`);
* approval record signed (`artifacts/runs/run-002-asble-lora.approval.yaml`), expiring
  2026-12-30;
* training launched.

The steps are kept below as the record of what approval involved.

Approval comes from the owner and covers only this run, this configuration hash and this
dataset. Either do the steps yourself, or say in chat that you approve Run 2. I will then apply
your approval exactly as below, and the record will say that it was given in chat, as for
Run 1.

1. **Authorise the dataset.** In both manifests of
   `artifacts/datasets/asble-run2-chat-v1-seed2026/`, set:
   * `license.reviewed: true`;
   * `license.reviewed_by`;
   * `provenance.authorized_for_training: true`.
2. **Validate:**
   ```bash
   PYTHONPATH=src .venv/bin/python -m foundation_model.cli train validate --config configs/run_configs/run-002-asble-lora.yaml --verify-hashes --out artifacts/reports/validation_run-002-asble-lora.json
   ```
3. **Sign the approval record.** First create it; it starts as `approved: false`:
   ```bash
   PYTHONPATH=src .venv/bin/python -m foundation_model.cli train approval-template --config configs/run_configs/run-002-asble-lora.yaml --out artifacts/runs/run-002-asble-lora.approval.yaml
   ```
   Then edit it:
   * set `approved: true`;
   * fill in `approved_by`, `approved_at` and `expires_at`, at most 30 days apart;
   * set both acknowledgements to `true`;
   * copy the statement from the file's header into `statement`. It names this run and the
     configuration sha256 above.
4. **Launch.** The flag is set for this one command only:
   ```bash
   TRAINING_ENABLED=true PYTHONPATH=src .venv/bin/python -m foundation_model.cli train run --config configs/run_configs/run-002-asble-lora.yaml --i-approve-training --confirm-run-id run-002-asble-lora --approval artifacts/runs/run-002-asble-lora.approval.yaml --validation-report artifacts/reports/validation_run-002-asble-lora.json
   ```
5. **Watch:**
   ```bash
   PYTHONPATH=src .venv/bin/python -m foundation_model.cli train monitor --output-dir artifacts/runs/run-002-asble-lora
   ```
6. **Stop** at any time. The run saves a checkpoint after its current step and exits.
   Rerunning the launch command resumes from there, within the same 5.5-hour limit.
   ```bash
   PYTHONPATH=src .venv/bin/python -m foundation_model.cli train stop --output-dir artifacts/runs/run-002-asble-lora
   ```
