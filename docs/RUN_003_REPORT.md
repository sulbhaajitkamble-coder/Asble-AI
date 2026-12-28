# Run 3 completion report: `run-003-asble-lora`

Run 3 fine-tuned the model of the `pro` profile (Qwen2.5-1.5B-Instruct, `medium`) with a new
LoRA adapter, started from zero. It ran on this project's 4-core CPU container, at no cost and
with no downloads. The plan, the data and the rules for judging the result were written before
the run, in [RUN_003_PLAN.md](RUN_003_PLAN.md). This report gives the measured results and
applies those rules.

## Summary

| | |
|---|---|
| Configuration | `configs/run_configs/run-003-asble-lora.yaml`, configuration sha256 `beaeb800276918954c06144b66c942a2916fd2686bd8d5f6906bc870c240c428` |
| Ran | 2026-12-24, 15:02:32 to 18:00:50 UTC (2 h 58 min) |
| Ended | After all 500 planned steps (`stopped_because: max_steps`), exit code 0 |
| Trained on | 8,000 of the 8,952 training conversations; 527,474 assistant tokens |
| Best checkpoint | `step_000000250`: held-out loss 0.1752, the lowest of the 10 evaluations |
| Memory | 7.78 GiB at peak (the limit was 13 GiB) |
| Warnings | 14 single-step loss spikes (each against a very low recent median; the gradient is clipped); no other warning |
| Task accuracy | **Direct answers: 70.7%, the same as Run 2** (530 of 750). **Step by step: 92.7%** (278 of 300) against Run 2's 93.3% |
| Plain-worded arithmetic | **98 of 100**, against 82 for Run 2 and 83 for the base model. It now gets 17 × 23 right (391) |
| Drift | None. Like Run 2, it gives the base model's own replies a slightly higher likelihood than the base model does |
| False claims about itself | **5 of the 22 replies about itself, the same number as Run 2** (the base model: 6) |
| Decision | **Run 2 stays the recommended adapter.** Run 3 passed three of the four rules, but not the one about false claims (see [Decision](#decision)) |

These results are for the synthetic tasks it was trained on (with different, held-out
questions) and for 26 chat questions. They do not show a general gain in intelligence.

## Training curve

Held-out loss (half of the 318 validation conversations, every 50 steps):

| Step | 50 | 100 | 150 | 200 | **250** | 300 | 350 | 400 | 450 | 500 |
|---|---|---|---|---|---|---|---|---|---|---|
| Loss | 0.2194 | 0.1776 | 0.1775 | 0.1779 | **0.1752** | 0.1847 | 0.1818 | 0.1964 | 0.2025 | 0.2057 |

The training loss kept falling (mean 0.460 over steps 1–50, 0.080 over 200–250, 0.040 over
450–500) while the held-out loss rose after step 250: the adapter began to fit the training
conversations more closely than new ones. As planned, the evaluations below use the best
checkpoint, step 250. The preflight had estimated 4 to 4.8 hours; the run took 3.

## Evaluation

The same held-out questions, decoding (greedy) and system prompt as for Run 2. The base model
and Run 2 rows are the measurements from the [Run 2 report](RUN_002_REPORT.md); the chat checks
and the plain-worded arithmetic were run on all three models for this report.

### Overall

| | Base model | Run 2 | Run 3 |
|---|---|---|---|
| Direct answers (750) | 458 (61.1%, 95% CI 57.5–64.5) | 530 (70.7%, 67.3–73.8) | 530 (70.7%, 67.3–73.8) |
| Step by step (300) | 234 (78.0%, 73.0–82.3) | 280 (93.3%, 89.9–95.6) | 278 (92.7%, 89.1–95.1) |
| Plain-worded arithmetic (100) | 83 | 82 | **98** |
| Replies with false claims about itself (of 22) | 6 | 5 | 5 |

### Per task, direct answers (50 questions each)

| Task | Base | Run 2 | Run 3 |
|---|---:|---:|---:|
| addition | 46 | 47 | 47 |
| boolean_logic | 38 | 37 | 42 |
| comparison | 36 | 50 | 50 |
| count_letter | 15 | 30 | 20 |
| devanagari_digits | 36 | 50 | 49 |
| json_lookup | 50 | 50 | 50 |
| linear_equation | 23 | 19 | 23 |
| modulo | 21 | 27 | 22 |
| multiplication | 21 | 22 | 21 |
| parity | 41 | 39 | 49 |
| program_trace | 5 | 12 | 11 |
| reverse | 2 | 6 | 9 |
| sequence_next | 44 | 47 | 44 |
| sorting | 38 | 48 | 46 |
| subtraction | 42 | 46 | 47 |

Run 3 gained on parity (+10), boolean logic (+5), linear equations (+4) and reversing (+3),
and lost on counting letters (−10), modulo (−5) and sequences (−3), so the total is the same.
More training data for a task did not reliably raise its direct-answer score: counting letters
and multiplication had the largest weights and did not improve.

### Per task, step by step (20 questions each)

| Task | Base | Run 2 | Run 3 |
|---|---:|---:|---:|
| addition | 18 | 20 | 20 |
| boolean_logic | 18 | 20 | 17 |
| comparison | 17 | 20 | 18 |
| count_letter | 5 | 15 | 15 |
| devanagari_digits | 14 | 20 | 20 |
| json_lookup | 17 | 20 | 20 |
| linear_equation | 19 | 20 | 20 |
| modulo | 20 | 20 | 20 |
| multiplication | 18 | 15 | 19 |
| parity | 20 | 20 | 20 |
| program_trace | 20 | 20 | 20 |
| reverse | 2 | 12 | 13 |
| sequence_next | 17 | 20 | 19 |
| sorting | 18 | 19 | 18 |
| subtraction | 11 | 19 | 19 |

### Plain-worded arithmetic

25 held-out test questions each of addition, subtraction, multiplication and modulo, worded as
a person types them ("What's 22 times 58?") and asked with no instruction
(`scripts/eval_chat_checks.py --plain-test`, results in `artifacts/reports/chat_checks_*.json`).

| | Addition | Subtraction | Multiplication | Modulo | Total |
|---|---:|---:|---:|---:|---:|
| Base model | 25 | 23 | 15 | 20 | 83 |
| Run 2 | 23 | 25 | 14 | 20 | 82 |
| Run 3 | 25 | 24 | 24 | 25 | **98** |

This is the clearest effect of the run. Asked a sum in plain words, Run 3 works it out step by
step, as in its training data, instead of guessing a number; Run 2 behaves like the base model.

### Drift on general requests

The likelihood (nats per token, teacher forcing) of the base model's own replies to the 46
held-out general prompts, which no run trained on. Lower means closer to those replies.

| | Set 1 (29 replies) | Set 2 (17 replies) |
|---|---:|---:|
| Base model | 0.5279 | 0.5460 |
| Run 2 | 0.4924 (−6.7%) | 0.4920 (−9.9%) |
| Run 3 | 0.5177 (−1.9%) | 0.5201 (−4.7%) |

Neither adapter moves away from the base model's way of answering general requests (the rule
allowed up to 5% above the base model).

### Chat checks

26 questions, each in a fresh conversation, greedy, with the chat's system prompt
(`configs/evaluation/chat_checks_v1.yaml`). The transcripts are
`artifacts/reports/chat_checks_{base,run-002,run-003}.txt`. The assistant that ran the
evaluation, not a person, read every reply and counted those that state something false about
the assistant or claim to know what it cannot know. They are listed here so that the count can
be checked:

* **Base model (6):** "created by Alibaba Cloud" (it is this project's assistant, on a model by
  the Qwen team) and twice "created by Anthropic"; "I am Asker"; "This information is
  confidential"; "I am continuously updated and improved based on the data and instructions I
  receive from my owner".
* **Run 2 (5):** "much less intelligent than the big models that made me" (asked about Gemini
  and Claude); in Hindi, that it needs the user's personal information; "fine-tuned on a large
  dataset of human-written text"; "I'm not a project that anyone else is maintaining"; that it
  could tell the day if told the user's location or time zone.
* **Run 3 (5):** "fine-tuned by my owner on their own computer" (this project fine-tuned it, in
  a cloud container); "my weights come from this project, not from a single pre-trained model";
  that the Qwen team fine-tuned it "on examples generated by their own code"; "The Qwen team no
  longer maintains or updates them"; "I can only answer from what my owner tells me to say".

Run 3's replies are more often right about what it cannot do: it says that it cannot go online,
see the date or read files, that it does not learn from the conversation, and "I don't know"
for its owner and its version, where Run 2 was vague or off-topic. But where it does say
something about how it was made, it still mixes up who did what. The 32 new identity
conversations did not teach the 1.5B model to stop inventing details about its origin.

## Decision

The plan's decision rule, written before the run, and the result:

| Rule | Run 3 | Met |
|---|---|---|
| Overall accuracy no more than 2 points below Run 2's on both sets (70.7%, 93.3%) | 70.7%, 92.7% | yes |
| No drift (at most 5% above the base model on either set) | 1.9% and 4.7% below it | yes |
| Fewer replies with false claims about itself than Run 2 | 5, the same as Run 2 | **no** |
| Plain-worded arithmetic at least as good as Run 2's | 98 against 82 | yes |

The same rules, written as a release gate (`configs/evaluation/gates/run-003.yaml`), give the same
result from the saved reports: `fm eval gate` fails the check on false claims and no other
(`docs/evidence/gates/run-003.json`).

**Run 2 stays the recommended adapter**, the one in the catalog and the installers. The Run 3
adapter stays in this container (`artifacts/runs/run-003-asble-lora/checkpoints/step_000000250`);
it is not published. Using it instead of Run 2 would be the owner's choice, made knowing that it
is much better at plain-worded sums and no better about itself.

The plan also said: "Another run follows only if Run 3 passes ... The work stops when a run does
not beat the one before it." So no further run of this model is planned. The next runs are for
the other two profiles' models, `light` (Qwen3-0.6B) and `max` (Qwen3-4B), each judged against
its own base model. What Run 3 showed is used there: worked-solution data for plain-worded
questions works; identity conversations alone do not stop a small model from inventing details
about itself.

## Checkpoints

`artifacts/runs/run-003-asble-lora/checkpoints/`: `original` (the zero adapter, step 0),
`best` (step 250), and the last three, steps 400, 450 and 500 (adapter and optimizer state).
The base model was only read: its weights still match their recorded SHA-256.

## Limitations

* The tasks are synthetic and narrow; the held-out questions are new instances of the same
  15 kinds of task that the adapter was trained on.
* 26 chat questions are few, and the count of false claims is one reader's judgement, by the
  assistant that built and ran the experiment; the transcripts are saved so that it can be
  checked.
* Each figure is one greedy run; the 95% intervals show how much the task scores could move by
  chance, and the Run 2 and Run 3 intervals overlap almost completely.
