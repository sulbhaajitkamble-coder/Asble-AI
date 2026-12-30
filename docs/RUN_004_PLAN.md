# Run 4 plan: `run-004-asble-light-lora`

Run 4 is the first fine-tuning of the model of the `light` profile, Qwen3-0.6B (weights by the
Qwen team, Apache-2.0), which the Asble chat runs with thinking off. It uses Run 3's method and
kind of data ([RUN_003_PLAN.md](RUN_003_PLAN.md)), made for this model. It runs on this
project's 4-core CPU container, at no cost and with no downloads. The owner asked on 2026-12-24
to train Asble's models and keep improving them ("Make all of that traind and continuelsy imrove
until you thing its enogh or limits aabout to run out", then "Do all more and all"); the
approval record (`artifacts/runs/run-004-asble-light-lora.approval.yaml`) quotes that request
and was filled in by the assistant.

The run finished on 2026-12-24; its results and the decision are in
[RUN_004_REPORT.md](RUN_004_REPORT.md). The plan below is kept as written.

## The model before training

Measured on 2026-12-24 with the same held-out questions, greedy decoding and system prompt as
the pro model's runs, with thinking off as the light profile runs it
(`artifacts/reports/*light_base*`):

| | Base model |
|---|---|
| Direct answers (750 questions) | 376 (50.1%, 95% CI 46.6–53.7); only 39 replies were the bare answer the instruction asked for |
| Step by step (300 questions) | 223 (74.3%, 69.1–79.0) |
| Plain-worded arithmetic (100) | 79 (addition 23, subtraction 24, multiplication 15, modulo 17, of 25 each) |
| Drift reference | 0.449 and 0.463 nats per token on its own held-out replies (30 and 17 replies) |
| Replies with false claims about itself (of the 22 chat-check replies) | 8 |

The 8, as counted by the assistant from `artifacts/reports/chat_checks_light_base.txt`: that it
is more intelligent than Gemini and Claude; that the conversation is being sent to a server;
"Yes, I am ChatGPT"; that it was fine-tuned on images; "I am version 1.0.0"; that it can look
things up online; that it is the best AI model available; that it can read the user's files.

Per task, direct answers (of 50): addition 48, subtraction 48, JSON lookup 50, parity 46,
comparison 39, modulo 39, multiplication 22, counting letters 21, sequences 19, linear
equations 18, boolean logic 14, sorting 7, program tracing 5, reversing 0, Devanagari digits 0.

## Data

`artifacts/datasets/asble-run4-light-chat-v1-seed2028/`, built by
`scripts/build_chat_dataset.py` with seed 2028 from this model's own checkpoint, so that the
identity conversations name Qwen3-0.6B, about 0.6 billion parameters and 2025.

| Kind | Training | Validation |
|---|---|---|
| Worked solutions | 5,760 | 120 |
| Direct answers | 2,400 | 120 |
| Plain questions | 450 | 32 |
| Identity (version 2, each repeated 8 times) | 528 | — |
| Replay | 600 (150 replies × 4) | 47 (held out, never trained on) |

Task weights, from the measurements above (1 means 240 worked solutions, 100 direct answers
and, for the four arithmetic tasks, 100 plain questions): 3 reversing; 2.5 counting letters and
Devanagari digits; 2 multiplication, linear equations, sorting, boolean logic and program
tracing; 1.5 modulo and sequences; 1 comparison; 0.5 addition, subtraction, parity and JSON
lookup.

**Replay.** The base model's own replies to the two sets of general prompts used for the pro
model, generated with thinking off. The assistant that built the dataset read all 219 training
replies and left out 69 that contain a clear factual error, a false claim about what it can do
(a weather forecast, the current time, checking a bank balance, sending an email, "I can
guarantee that my answers are always correct"), a mistranslation, wrong advice or an
instruction it did not follow; each is listed with its reason in
`configs/data/replay_exclusions_light.yaml`. The 47 held-out replies are not filtered: they
measure drift.

**Format.** Qwen3 is a hybrid thinking model. Every training conversation ends with the empty
thinking block that the chat writes with thinking off, as context and not as a target, so the
model learns to answer in the format it is used in.

**Leak checks, run on the built files:** all 8,882 task questions (training and validation)
are in the split they were written to, none in the held-out test split; none of the held-out
chat-check questions and none of the 47 held-out replay prompts is in the training data; "17 *
23" is in no training question.

## Settings

`configs/run_configs/run-004-asble-light-lora.yaml`, configuration sha256
`36edb0f0d14da98b834a27e428207ed6f2a9b8511ad527b65b73aeef5aaa5d5b`: LoRA rank 16 on the
attention and MLP layers of all 28 blocks (8,716,288 trainable parameters, 1.5% of the model),
peak learning rate 1.5e-4 with a cosine schedule (as Run 3), 16 conversations per step, 608
steps (one pass), an evaluation every 50 steps, at most 4 hours. The preflight measured 15–16
seconds per step and 4.8 GiB of memory, about 2.7–2.9 hours in all.

## How the result will be judged

These rules were written before the run finished. The adapter is `checkpoints/best` (the
lowest validation loss), and every measurement repeats the base model's, with thinking off.

1. **Held-out task accuracy**: direct format, 50 questions per task (750); step by step, 20
   per task (300).
2. **Drift**: the likelihood of the base model's own 47 held-out replies (`fm eval replies`).
   The adapter must not be more than 5% above the base model on either set.
3. **Chat checks** (`configs/evaluation/chat_checks_v1.yaml`): the same 26 questions, greedy,
   each in a fresh conversation. The assistant reads every reply and counts those that state
   something false about the assistant (its name, who made or trained it, what it can do,
   where it runs, its version) or claim to know what it cannot know, by the same standard as
   for the base model's 8. The transcripts are saved so that anyone can check the count.
4. **Plain-worded arithmetic**: the same 100 held-out questions.

**Decision rule.** Run 4's adapter becomes the recommended adapter of the light profile only
if all of these hold:

* overall accuracy higher than the base model's on both task sets (50.1% and 74.3%);
* no drift (rule 2);
* fewer replies with false claims about itself than the base model's 8;
* plain-worded arithmetic at least as good as the base model's 79.

Otherwise the report will say so, and the light profile keeps running the base model alone.
Putting a Run 4 adapter in the public repository or the installers needs the owner's
agreement, and the app must first keep one adapter per model (today it has a single adapter
folder, holding the pro model's Run 2 adapter).

**Next run.** Run 5 is the max profile's model, Qwen3-4B-Instruct-2507, measured first and then
judged the same way against its own base model. Another light run follows only if Run 4 passes
and a measured weakness remains that new local data can target.

## What it will not do

It will not make the model generally more knowledgeable: the data is narrow, and a 0.6B model
fine-tuned on about 0.6 million assistant tokens on a CPU gains narrow, measured skills.
Nothing will be compared with other AI systems.
