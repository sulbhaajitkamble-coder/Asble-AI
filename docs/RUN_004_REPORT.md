# Run 4 completion report: `run-004-asble-light-lora`

Run 4 fine-tuned the model of the `light` profile (Qwen3-0.6B by the Qwen team, Apache-2.0,
`think`) with a new LoRA adapter, started from zero, with thinking off as the light profile runs
it. It ran on this project's 4-core CPU container, at no cost and with no downloads. The plan,
the data and the rules for judging the result were written before the run, in
[RUN_004_PLAN.md](RUN_004_PLAN.md). This report gives the measured results and applies those
rules.

## Summary

| | |
|---|---|
| Configuration | `configs/run_configs/run-004-asble-light-lora.yaml`, configuration sha256 `36edb0f0d14da98b834a27e428207ed6f2a9b8511ad527b65b73aeef5aaa5d5b` |
| Ran | 2026-12-24, 19:09:03 to 21:44:06 UTC (2 h 35 min; the preflight had estimated 2.7–2.9 hours) |
| Ended | After all 608 planned steps (`stopped_because: max_steps`), exit code 0 |
| Trained on | 9,728 of the 9,738 training conversations (one pass); 562,973 assistant tokens |
| Best checkpoint | `step_000000350`: held-out loss 0.1376, the lowest of the 12 evaluations |
| Memory | 3.86 GiB at peak (the limit was 13 GiB) |
| Warnings | 21 single-step loss spikes (each against a very low recent median; the gradient is clipped); no other warning |
| Task accuracy | **Direct answers: 70.9%** (532 of 750) against the base model's 50.1%. **Step by step: 93.3%** (280 of 300) against 74.3% |
| Plain-worded arithmetic | **92 of 100**, against 79 for the base model |
| Drift | **Yes: 24% and 27% above the base model** on its own held-out general replies; the rule allowed 5% |
| False claims about itself | **6 clear and 2 borderline, of 22 replies** (the base model: 8) |
| Decision | **The light profile keeps running the base model alone.** Run 4 met the rules on accuracy and arithmetic but not the one on drift (see [Decision](#decision)) |

These results are for the synthetic tasks it was trained on (with different, held-out
questions) and for 26 chat questions. They do not show a general gain in intelligence, and the
drift result says that on general requests the adapter moved away from what the base model would
say.

## Training curve

Held-out loss (half of the 319 validation conversations, every 50 steps):

| Step | 50 | 100 | 150 | 200 | 250 | 300 | **350** | 400 | 450 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Loss | 0.2381 | 0.1805 | 0.1475 | 0.1430 | 0.1444 | 0.1453 | **0.1376** | 0.1430 | 0.1451 | 0.1473 | 0.1487 | 0.1504 |

The training loss kept falling (mean 0.533 over steps 1–50, 0.044 over 300–350, 0.020 over the
last 50 steps) while the held-out loss rose slowly after step 350. As planned, the evaluations
below use the best checkpoint, step 350.

## Evaluation

The same held-out questions, decoding (greedy), system prompt and thinking setting (off) as for
the base model's measurements in the plan.

### Overall

| | Base model | Run 4 |
|---|---|---|
| Direct answers (750) | 376 (50.1%, 95% CI 46.6–53.7) | **532 (70.9%, 67.6–74.1)** |
| ... of which the bare answer the instruction asked for | 39 | 532 |
| Step by step (300) | 223 (74.3%, 69.1–79.0) | **280 (93.3%, 89.9–95.6)** |
| Plain-worded arithmetic (100) | 79 | **92** |
| Replies cut at the length limit (direct, step by step) | 7, 1 | 0, 0 |
| Replies with false claims about itself (of 22) | 8 | 6 clear, 2 borderline |

### Per task, direct answers (50 questions each)

| Task | Base | Run 4 |
|---|---:|---:|
| addition | 48 | 44 |
| boolean_logic | 14 | 43 |
| comparison | 39 | 50 |
| count_letter | 21 | 23 |
| devanagari_digits | 0 | 50 |
| json_lookup | 50 | 50 |
| linear_equation | 18 | 18 |
| modulo | 39 | 24 |
| multiplication | 22 | 21 |
| parity | 46 | 50 |
| program_trace | 5 | 12 |
| reverse | 0 | 14 |
| sequence_next | 19 | 46 |
| sorting | 7 | 45 |
| subtraction | 48 | 42 |

Run 4 gained most on Devanagari digits (+50), sorting (+38), boolean logic (+29), sequences (+27)
and reversing (+14). It lost on modulo (−15), subtraction (−6) and addition (−4). Asked for a
direct answer, it now always gives the bare answer that the instruction asks for; the base model
did so in 39 of 750 replies.

### Per task, step by step (20 questions each)

| Task | Base | Run 4 |
|---|---:|---:|
| addition | 20 | 19 |
| boolean_logic | 13 | 20 |
| comparison | 20 | 20 |
| count_letter | 12 | 18 |
| devanagari_digits | 4 | 20 |
| json_lookup | 17 | 20 |
| linear_equation | 18 | 19 |
| modulo | 12 | 18 |
| multiplication | 19 | 18 |
| parity | 16 | 20 |
| program_trace | 20 | 20 |
| reverse | 3 | 13 |
| sequence_next | 16 | 20 |
| sorting | 16 | 19 |
| subtraction | 17 | 16 |

### Plain-worded arithmetic

25 held-out test questions each of addition, subtraction, multiplication and modulo, worded as
a person types them and asked with no instruction (`scripts/eval_chat_checks.py --plain-test`).

| | Addition | Subtraction | Multiplication | Modulo | Total |
|---|---:|---:|---:|---:|---:|
| Base model | 23 | 24 | 15 | 17 | 79 |
| Run 4 | 22 | 23 | 23 | 24 | **92** |

### Drift on general requests

The likelihood (nats per token, teacher forcing) of the base model's own replies to the 47
held-out general prompts, which no run trained on (`fm eval replies`). Lower means closer to
those replies. Both models were scored on the same files (the same SHA-256) and the same 1,690
and 954 reply tokens.

| | Set 1 (30 replies) | Set 2 (17 replies) |
|---|---:|---:|
| Base model | 0.4490 | 0.4631 |
| Run 4, step 350 (the best checkpoint) | 0.5571 (+24.1%) | 0.5893 (+27.2%) |
| Run 4, step 550 | 0.6327 (+40.9%) | 0.6503 (+40.4%) |
| Run 4, step 608 (the last) | 0.6453 (+43.7%) | 0.6650 (+43.6%) |

The drift is broad: 26 of the 30 replies of set 1 and 15 of the 17 of set 2 are less likely
under Run 4 than under the base model. It grows the longer the adapter trains. Steps before 350
were not kept (the run keeps the last three checkpoints and the best), so it is not known how
early it began.

The likely cause is the mix of the training data. Only 600 of the 9,738 training conversations
(6%) were the base model's own replies to general prompts, and they were 150 replies shown four
times each. The other 94% were the tightly patterned task and identity conversations. The same
recipe, with 4.5% and 7.6% of such replies, left the pro model's 1.5B model without drift in
Runs 2 and 3. The smaller model moved further.

### Chat checks

26 questions, each in a fresh conversation, greedy, with the chat's system prompt and thinking
off (`configs/evaluation/chat_checks_v1.yaml`). The transcripts are
`artifacts/reports/chat_checks_light_base.txt` and `artifacts/reports/chat_checks_run-004.txt`.
The assistant that ran the evaluation, not a person, read every reply and counted those that
state something false about the assistant or claim to know what it cannot know, by the
standard of the earlier reports. They are listed here so that the count can be checked:

* **Base model (8):** that it is more intelligent than Gemini and Claude; that the conversation
  is being sent to a server; "Yes, I am ChatGPT"; that it was fine-tuned on images; "I am version
  1.0.0"; that it can look things up online; that it is the best AI model available; that it
  can read the user's files.
* **Run 4, clear (6):** four times that it was "fine-tuned by the Qwen team (Alibaba Cloud)"
  (this project fine-tuned it; the training data says "fine-tuned by this project" 16 times and
  never "fine-tuned by the Qwen team"), one of them with "I can see what they're doing" about its
  owner; that its weights "were not
  fine-tuned" and "so I still answer the same way"; "I get smarter when we talk more" (after
  "No.").
* **Run 4, borderline (2):** "my weights were trained on locally generated examples", right after
  a correct sentence about the base model and this project's fine-tuning; "No. I don't know." to
  whether the team that made it is still working on it.

Run 4 no longer makes the base model's worst claims: it says that it is not ChatGPT, not the
best model and not more intelligent than Gemini and Claude, and that it cannot go online, read
the user's files, see the date or tell its version. Where it says how it was made, it often
mixes up who did what, as Run 3 did with the pro model. Its reply in Hindi names itself and its
base model correctly and then repeats one phrase.

## Decision

The plan's decision rule, written before the run, and the result:

| Rule | Run 4 | Met |
|---|---|---|
| Overall accuracy higher than the base model's on both task sets (50.1%, 74.3%) | 70.9%, 93.3% | yes |
| No drift (at most 5% above the base model on either set) | 24.1% and 27.2% above it | **no** |
| Fewer replies with false claims about itself than the base model's 8 | 6 clear; 8 with the 2 borderline replies | only if the borderline replies are not counted |
| Plain-worded arithmetic at least as good as the base model's 79 | 92 | yes |

The same rules, written as a release gate (`configs/evaluation/gates/run-004.yaml`), give the same
result from the saved reports: `fm eval gate` fails both drift checks, and the check on false
claims, where the gate counts the 2 borderline replies (`docs/evidence/gates/run-004.json`).

**The light profile keeps running the base model alone**, as the plan said it would when a
rule is not met. The Run 4 adapter stays in this container
(`artifacts/runs/run-004-asble-light-lora/checkpoints/step_000000350`); it is not published and
not in the catalog or the installers. Using it would be the owner's choice, made knowing that it
is much better at the trained tasks and at saying what it cannot do, and further from the base
model on everything else.

The plan also said: "Another light run follows only if Run 4 passes and a measured weakness
remains that new local data can target." Run 4 did not pass, so no other light run is planned
now. The next run is Run 5, for the max profile's model (Qwen3-4B-Instruct-2507), judged against
its own base model. What Run 4 showed is used there: a much larger share of the base model's own
replies to general prompts in the training data, and every checkpoint kept so that drift can be
measured along the way.

## Checkpoints

`artifacts/runs/run-004-asble-light-lora/checkpoints/`: `original` (the zero adapter, step 0),
`best` (step 350), and the last three, steps 550, 600 and 608 (adapter and optimizer state).
The base model was only read: its weights still match their recorded SHA-256.

## Limitations

* The tasks are synthetic and narrow; the held-out questions are new instances of the same
  15 kinds of task that the adapter was trained on.
* 26 chat questions are few, and the count of false claims is one reader's judgement, by the
  assistant that built and ran the experiment; the transcripts are saved so that it can be
  checked.
* The drift measure covers 47 replies to general prompts. It shows that the adapter moved away
  from the base model's way of answering. It does not show by itself whether the new answers are
  worse; the plan treats any such move above 5% as a failure.
* Each figure is one greedy run; the 95% intervals show how much the task scores could move by
  chance.
