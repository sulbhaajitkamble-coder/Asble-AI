# Run 3 plan: identity that admits what it does not know, plain-worded arithmetic

Run 3 is a new LoRA fine-tuning of the model of the `pro` profile, Qwen2.5-1.5B-Instruct. It
changes Run 2's data, not its method, to fix what the [Run 2 report](RUN_002_REPORT.md)
measured. The owner asked for it in chat on 2026-12-24 ("Make all of that traind and continuelsy
imrove until you thing its enogh or limits aabout to run out"); the run started at 15:02 UTC
the same day. The results will be in `docs/RUN_003_REPORT.md`.

## In short

| | |
|---|---|
| Configuration | `configs/run_configs/run-003-asble-lora.yaml`, configuration sha256 `beaeb800276918954c06144b66c942a2916fd2686bd8d5f6906bc870c240c428` (comments are not part of it) |
| Base model | `asble-qwen2.5-1.5b-instruct`: Qwen2.5-1.5B-Instruct, weights by the Qwen team (Alibaba Cloud), Apache-2.0. Frozen: read, never written. |
| Method | As Run 2: LoRA rank 16 (alpha 32) on the attention and MLP layers of all 28 blocks, 16,400,384 trainable parameters. It starts from a zero adapter, not from Run 2's. |
| Data | 8,952 training conversations, all generated on this computer (below); 500 steps of 16 use 8,000 of them. |
| Compute | This container's CPU, 4 threads. The preflight measured 29 to 34 s per step, so about 4 to 4.8 hours with the evaluations. Hard limit 5.5 hours. |
| Memory | 8.8 GiB peak in the preflight. Limit 13 GiB. |
| Cost | $0. Nothing is rented, bought or downloaded. |
| Output | `artifacts/runs/run-003-asble-lora/`. The base model and the Run 2 adapter are not changed. |

The preflight (`artifacts/reports/preflight_run-003-asble-lora.json`) ran on the same data with
`max_steps: 559`, one full pass. Its estimate, 4.8 to 5.7 hours, could pass the 5.5-hour
limit, so the run was cut to 500 steps; no other setting changed.

## Why this run

The Run 2 adapter helped on the held-out tasks without drift, but:

* **It made up facts about itself.** In 2 of 10 chat spot checks it said that its project "is
  now defunct" and that it was "fine-tuned with data from the web". Both are false, and neither
  phrase is in its training data. One of the two was a question it had been trained on, so the
  204 identity conversations (1.8% of the data) were too few.
* **It got 17 × 23 wrong** in chat (401; the base model said 391).
* **Some tasks stayed weak** on the held-out test split: reversing letters (6 of 50 direct, 12
  of 20 step by step), program tracing (12 of 50 direct), multiplication (22 of 50 direct; 15
  of 20 step by step, down from the base model's 18), linear equations (19 of 50 direct) and
  counting letters (30 of 50 direct, 15 of 20 step by step).
* **Its validation loss rose after step 260** of 591. The validation set mixes task answers with
  the base model's own replies to held-out prompts, so a rise can also mean that the general
  replies drifted.

## What changes

| | Run 2 | Run 3 |
|---|---|---|
| Identity conversations | 34, each 6 times (204) | 66, each 8 times (528): the 34 of Run 2 and 32 new ones (version 2) |
| Plain-worded arithmetic | none | 600 (new) |
| Worked solutions / direct answers | 8,580 / 2,145 | 5,040 / 2,100, weighted towards Run 2's weak tasks |
| Replay of the base model's replies | 171, each 3 times (513) | the same 171, each 4 times (684) |
| Peak learning rate | 2e-4 | 1.5e-4 |
| Steps / evaluations | 715 planned (591 run) / every 65 | 500 / every 50 |

**Identity version 2** (`IDENTITY_CONVERSATIONS_V2` in `src/foundation_model/data/chat_tasks.py`)
adds 32 conversations in new wordings. Many teach it to say that it does not know: the state of
its project, its version, today's date, who runs the project, the exact data of its base model.
Others say truthfully how it was fine-tuned: with LoRA, on a CPU, on examples made by this
project's code, none collected from the web. Every statement must be true of this adapter.

**Plain questions** are addition, subtraction, multiplication and modulo questions worded as a
person types them, with no instruction ("What's 48 times 26?", "Subtract 345 from 12."). The
answer is the same checked worked solution as in the step-by-step data, so that in ordinary
chat the model works the sum out instead of guessing a number.

## Data

The dataset is `artifacts/datasets/asble-run3-chat-v1-seed2027/`, built by
`scripts/build_chat_dataset.py` with seed 2027 (the command and every count are in its
`generation_report.json`).

| Kind | Training | Validation |
|---|---|---|
| Worked solutions | 5,040 | 120 |
| Direct answers | 2,100 | 120 |
| Plain questions | 600 | 32 |
| Identity | 528 | — |
| Replay | 684 | 46 (held out, never trained on) |

Each task's count is scaled by a weight: 3 for reversing and counting letters; 2.5
multiplication; 2 linear equations and program tracing; 1.5 modulo and subtraction; 1 boolean
logic, parity and sorting; 0.5 for the tasks Run 2 already did well (addition, comparison,
Devanagari digits, JSON lookup, sequences). A weight of 1 means 240 worked solutions, 100
direct answers and, for the four arithmetic tasks, 100 plain questions.

**Leak checks, run on the built files:**

* All 8,012 task questions (training and validation, plain ones included, read back to their
  task form) are in the split they were written to; none is in the held-out test split.
* None of the chat-check questions below is in the training data, except the two that Run 2's
  spot checks had already taken from it ("Who are you?", "Are you ChatGPT?"). "What is 17 *
  23?" is in no training question.
* None of the 46 held-out replay prompts is in the training split.

The manifests record the owner's request and that the assistant, not a person, wrote the
identity conversations and reviewed the replay replies.

## How the result will be judged

These rules were written before the run finished. The adapter is `checkpoints/best` (the
lowest validation loss); all comparisons use the same held-out questions and decoding as Run 2.

1. **Held-out task accuracy**, as for Run 2: direct format, 50 questions per task (750); step
   by step, 20 per task (300).
2. **Drift**: the likelihood of the base model's own replies to the 46 held-out general prompts
   (`fm eval replies`). The base model scores 0.528 and 0.546 nats per token on the two sets;
   the adapter must not be more than 5% above either.
3. **Chat checks** (`configs/evaluation/chat_checks_v1.yaml`, run by
   `scripts/eval_chat_checks.py`): Run 2's 10 spot-check questions, 12 new questions about the
   assistant itself, and 4 arithmetic questions, for the base model, Run 2 and Run 3, greedy,
   each in a fresh conversation. The assistant reads every reply and counts those that state
   something false about the assistant or claim to know what it cannot know. The transcripts
   are saved so that anyone can check the count.
4. **Plain-worded arithmetic**: 25 held-out test questions each of addition, subtraction,
   multiplication and modulo (100), reworded with the plain wordings and asked with no
   instruction, for the same three models. The result is read as the number after the last
   `Answer:`, or else the last number in the reply, and checked by the task's verifier.

**Decision rule.** Run 3 replaces Run 2 as the recommended adapter only if all of these hold:

* overall accuracy no more than 2 points below Run 2's on both task sets (direct 70.7%, step by
  step 93.3%);
* no drift (rule 2);
* fewer replies with false claims about itself than Run 2 in the chat checks;
* plain-worded arithmetic at least as good as Run 2's.

Otherwise the report will say so, and Run 2 stays the recommended adapter. Putting a Run 3
adapter in the public repository, or into the installers, needs the owner's agreement, as it
did for Run 2.

**Next run.** Another run follows only if Run 3 passes and a measured weakness remains that new
local data can target. The work stops when a run does not beat the one before it.

## What it will not do

It will not make the model generally more knowledgeable or a better programmer: the data is
narrow, and a 1.5B model fine-tuned on a few million tokens on a CPU gains narrow, measured
skills. Nothing will be compared with other AI systems.
