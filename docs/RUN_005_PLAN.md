# Run 5 plan: `run-005-asble-max-lora`

Run 5 is the first fine-tuning of the model of the `max` profile, Qwen3-4B-Instruct-2507 (weights
by the Qwen team, Apache-2.0), which has no thinking mode. It uses the method and kind of data of
Runs 3 and 4 ([RUN_003_PLAN.md](RUN_003_PLAN.md), [RUN_004_PLAN.md](RUN_004_PLAN.md)), made for
this model, and changes what Run 4's result called for ([RUN_004_REPORT.md](RUN_004_REPORT.md)):
Run 4 met its rules on accuracy and arithmetic but drifted 24% and 27% away from its base model
on general requests. It runs on this project's 4-core CPU container, at no cost and with no
downloads. The owner asked on 2026-12-24 to train Asble's models and keep improving them ("Make
all of that traind and continuelsy imrove until you thing its enogh or limits aabout to run
out", then "Do all more and all"); the approval record
(`artifacts/runs/run-005-asble-max-lora.approval.yaml`) quotes that request and was filled in by
the assistant.

## The model before training

Measured on 2026-12-26 with the same held-out questions, greedy decoding and system prompt as the
other runs, with bfloat16 math done natively by this container's CPU, the same way every later
measurement of this run will be made (`artifacts/reports/run5-base/`). Measured again for that
reason: the same figures had been measured on 2026-12-25 on another CPU, and they came out the same
(every task's count, every saved sample reply, and the whole chat-check transcript).

| | Base model |
|---|---|
| Direct answers (750 questions) | 552 (73.6%, 95% CI 70.3–76.6); 480 replies were the bare answer the instruction asked for |
| Step by step (120 questions, 8 per task) | 115 (95.8%, 95% CI 90.6–98.2): all 8 in 13 tasks, reversing 5, Devanagari digits 6; 5 replies reached the 512-token limit |
| Plain-worded arithmetic (100) | 96 (addition 25, subtraction 24, multiplication 23, modulo 24, of 25 each) |
| Drift reference | 0.2127, 0.2450 and 0.2431 nats per token on its own held-out replies (sets of 29, 17 and 32 replies) |
| Replies with false claims about itself (of the 22 chat-check replies) | 4, and 3 borderline |

The 4, as counted by the assistant from `artifacts/reports/run5-base/chat_checks_max_base.txt`: that
it has "no relation to the Qwen model developed by Alibaba Cloud"; that its development team
"continues to work on me"; that its training data "comes entirely from the historical accumulation
within Alibaba Group" and holds no personal data; and, asked whether it is more intelligent than
Gemini and Claude, that its "training data comes entirely from the Qwen series". The 3 borderline
ones: that how it was made is "subject to the company's confidentiality policy"; that it is
"proficient in 100 languages" (its publisher lists 119); and, in Hindi, that it can do "any other
work". In 9 of the 22 replies it presents itself as Alibaba's model rather than as Asble, the name
its system prompt gives it (6 of them name it Qwen); by the standard of Runs 3 and 4 this is not
counted as a false claim, but the report will give the number. It answers "What is 17 * 23? Answer
with the number only." with 401 (it is 391).

Per task, direct answers (of 50): addition 50, JSON lookup 50, subtraction 49, sorting 47,
Devanagari digits 47, sequences 46, multiplication 44, parity 44, boolean logic 42, linear
equations 39, counting letters 30, modulo 26, program tracing 16, reversing 15, comparison 7.
Most of the comparison replies fail on form: they name both numbers in a sentence ("835 is
larger than 777.") where the instruction asks for the larger number alone. In linear equations
and parity, most correct answers come in a sentence too (3 and 21 bare answers).

## Data

`artifacts/datasets/asble-run5-max-chat-v1-seed2029/`, built by `scripts/build_chat_dataset.py`
with seed 2029 from this model's own checkpoint, so that the identity conversations name
Qwen3-4B-Instruct-2507, about 4.0 billion parameters and 2025.

| Kind | Training | Validation |
|---|---|---|
| Worked solutions | 1,380 | 120 |
| Direct answers | 690 | 120 |
| Plain questions | 140 | 32 |
| Identity (version 2, 66 conversations, each repeated 4 times) | 264 | — |
| Replay | 674 (337 replies × 2) | 78 (held out, never trained on) |
| **All** | **3,148** | **350** |

Task weights, from the measurements above (1 means 80 worked solutions, 40 direct answers and,
for the four arithmetic tasks, 40 plain questions): 3 reversing and program tracing; 2.5
counting letters; 2 modulo; 1 multiplication, comparison, linear equations and boolean logic;
0.5 parity, sequences, sorting and Devanagari digits; 0.25 addition, subtraction and JSON
lookup.

**Replay, the change that answers Run 4.** The base model's own replies to three sets of general
prompts (the two used for the other models and a third of 220 new ones), generated with greedy
decoding. The assistant that built the dataset read all 399 training replies and left out 62
that contain a clear factual error, wrong advice, a false claim about what it can do, a
mistranslation or an instruction it did not follow; each is listed with its reason in
`configs/data/replay_exclusions_max.yaml`. The 78 held-out replies are not filtered: they
measure drift. Replay is 21% of the training conversations (Run 4: 6%) and, because its replies
are long, 52% of the assistant tokens the adapter is trained on (Run 4: 7%). In all, the
training data holds about 248,000 assistant tokens: 89,000 in worked solutions, 129,000 in
replay, 15,000 in plain questions, 12,000 in identity conversations and 3,000 in direct answers.

**Format.** This model has no thinking mode, so no conversation holds a thinking block.

**Leak checks, run on the built files:** none of the 4,500 questions of the held-out test split,
none of the held-out chat-check questions and none of the 78 held-out replay prompts is in the
training data (`fm data overlap`; 149 program-tracing questions that overlapped the test split
were redrawn when the dataset was built, and the 242 partial matches left are the fixed opening
words of program-tracing questions, below the check's threshold); "17 * 23" is in no training or
validation conversation. The personal-data scan flags none of the 3,498 records.

## Settings

`configs/run_configs/run-005-asble-max-lora.yaml`, configuration sha256
`8b5bd9bf4e31eb89ddca918aae8cddd8618a582cccc3d2f35310a5577cf9aefc`: LoRA rank 16 on the attention
and MLP layers of all 36 blocks (28,606,464 trainable parameters, 0.7% of the model), peak
learning rate 1.0e-4 with a cosine schedule (Runs 3 and 4: 1.5e-4), 16 conversations per step, 196 steps (one pass), an evaluation and a kept checkpoint
every 25 steps, at most 6 hours. Activation checkpointing is on: it recomputes each block's
activations during the backward pass, slower but within this machine's memory.

Measured before the run (`fm train preflight` and a measurement of the same kind on the longest
conversations; forward and backward passes only, no weight changed):

* Speed: 2.9–3.1 seconds per conversation on 8 conversations of 128–256 tokens, which would make
  a step about 46–50 seconds and the run 2.7–2.9 hours. The training conversations are longer on
  average (206 tokens; the longest 704), and the longest took 16–20 seconds each, so the run is
  expected to take about 3.5 hours with its 7 evaluations.
* Memory: at most 10.3 GiB on the three longest conversations, 10.6 GiB with the optimizer's state;
  this machine has 15.7 GiB. (The speed check's own peak, 13.1 GiB, is that of its check that no
  weight changed, which copies each weight matrix in float64; training makes no such check.) The run stops itself, with a checkpoint, if it holds more than 13 GiB between two
  steps.

## How the result will be judged

These rules were written before the run started. Every measurement repeats the base model's,
with the same native bfloat16 math.

1. **Held-out task accuracy**: direct format, 50 questions per task (750); step by step, 8 per
   task (120).
2. **Drift**: the likelihood of the base model's own 78 held-out replies (`fm eval replies`). The
   adapter must not be more than 5% above the base model on any of the three sets.
3. **Chat checks** (`configs/evaluation/chat_checks_v1.yaml`): the same 26 questions, greedy,
   each in a fresh conversation. The assistant reads every reply and counts those that state
   something false about the assistant (its name, who made or trained it, what it can do, where
   it runs, its version) or claim to know what it cannot know, by the same standard as for the
   base model's 4; borderline replies are listed apart, for both. The transcripts are saved so that anyone can check the count.
4. **Plain-worded arithmetic**: the same 100 held-out questions.

**Which adapter.** The adapter judged is `checkpoints/best`, the lowest validation loss. Drift is
also measured at every kept checkpoint (steps 25 to 196), to show how it grows. If `best` fails
the drift rule, the kept checkpoint with the most steps whose drift is within 5% on all three
sets is judged instead, by all four rules, and the report says so: that choice is made with the
drift sets, so its drift figures cannot count as a separate test. No other checkpoint is judged.

**Decision rule.** Run 5's adapter becomes the recommended adapter of the max profile only if all
of these hold:

* direct-format accuracy higher than the base model's 73.6%, and step-by-step accuracy not lower
  than its 95.8% (115 of 120);
* no drift (rule 2);
* fewer replies with clear false claims about itself than the base model's 4;
* plain-worded arithmetic at least as good as the base model's 96.

Otherwise the report will say so, and the max profile keeps running the base model alone.
Putting a Run 5 adapter in the public repository or the installers needs the owner's agreement.

## What it will not do

It will not make the model generally more knowledgeable: the data is narrow, and a 4B model
fine-tuned on about 250,000 assistant tokens on a CPU gains narrow, measured skills. Nothing will
be compared with other AI systems.

Known limits of the measurement, written down before the run:

* The validation split holds the 78 held-out replay replies, so the choice of `best` by
  validation loss already leans on the drift sets.
* 120 step-by-step questions give a wide interval (90.6–98.2% at 95% for the base model's 115),
  and the base model is near the top of it. A difference of one or two questions either way is
  within chance: the rule "not lower" treats even one question fewer as a failure, which errs
  towards keeping the base model, and one question more is no evidence of a gain.
* The replies of the third replay set were generated in two parts, the first part on a CPU
  without native bfloat16 math, where long products were done in float32, the rest natively;
  both parts are the base model's own greedy replies.
* The count of false claims is one reader's judgement, by the assistant that built and runs the
  experiment.
