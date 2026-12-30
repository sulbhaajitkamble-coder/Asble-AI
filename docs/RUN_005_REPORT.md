# Run 5 completion report: `run-005-asble-max-lora`

Run 5 fine-tuned the model of the `max` profile (Qwen3-4B-Instruct-2507 by the Qwen team,
Apache-2.0) with a new LoRA adapter, started from zero. It ran on this project's 4-core CPU
container, at no cost and with no downloads. The plan, the data and the rules for judging the
result were written before the run, in [RUN_005_PLAN.md](RUN_005_PLAN.md). This report gives
the measured results and applies those rules.

## Summary

| | |
|---|---|
| Configuration | `configs/run_configs/run-005-asble-max-lora.yaml`, configuration sha256 `8b5bd9bf4e31eb89ddca918aae8cddd8618a582cccc3d2f35310a5577cf9aefc` (unchanged since the plan) |
| Ran | 2026-12-26 13:03 UTC to 2026-12-28 11:09 UTC, in four parts: the container stopped three times while the run was going, and each time the run was resumed from its newest checkpoint (see [Interruptions](#interruptions)) |
| Ended | After all 196 planned steps (`stopped_because: max_steps`) |
| Trained on | 3,136 of the 3,148 training conversations (one pass); 244,012 assistant tokens |
| Best checkpoint | `step_000000175`: held-out loss 0.1483, the lowest of the 7 evaluations |
| Memory | 10.84 GiB at peak (the limit was 13 GiB; the plan had measured 10.6 GiB) |
| Warnings | None |
| Task accuracy | **Direct answers: 82.4%** (618 of 750) against the base model's 73.6%. **Step by step: 97.5%** (117 of 120) against 95.8% (115) |
| Plain-worded arithmetic | **97 of 100**, against 96 for the base model |
| Drift | **No**: within 5% of the base model on all three sets of its own held-out replies (+2.0%, +1.0%, −6.0%) |
| False claims about itself | **2 clear and 3 borderline, of 22 replies** (the base model: 4 clear and 3 borderline) |
| Decision | **Run 5 meets all four rules of the plan.** Its adapter becomes the recommended adapter of the max profile once the owner agrees to publish it; until then the max profile runs the base model alone, as before (see [Decision](#decision)) |

These results are for the synthetic tasks it was trained on (with different, held-out
questions) and for 26 chat questions. They do not show a general gain in intelligence. Most of
the gain in direct answers comes from one task where the base model knew the answer but wrote it
in a sentence, and the step-by-step difference of two questions is within chance.

## Training curve

Held-out loss (96 of the 350 validation conversations, shuffled, every 25 steps):

| Step | 25 | 50 | 75 | 100 | 125 | 150 | **175** |
|---|---|---|---|---|---|---|---|
| Loss | 0.3663 | 0.2372 | 0.1773 | 0.1570 | 0.1556 | 0.1487 | **0.1483** |

The run evaluates every 25 steps, so the last step, 196, has no held-out loss. The training loss
fell from a mean of 0.776 over steps 1–25 to 0.296 over 26–50, 0.180 over 51–100, 0.137 over
101–150 and 0.117 over 151–196. Unlike Run 4's, the held-out loss did not rise again before the
end: it flattened after step 150. The gradient was clipped on 14 steps, 11 of them among the
first 12 and the others at steps 145, 172 and 183. As planned, the evaluations below use the
best checkpoint, step 175.

## Interruptions

The container this project runs in stopped three times while the run was going (it is stopped
when the session that drives it has been idle for a while). Each time the run was started again with the same
configuration and resumed from its newest kept checkpoint:

| Part | Steps | From | Last step | Newest checkpoint when it stopped |
|---|---|---|---|---|
| 1 | 1–68 | 26 Dec 13:03 | 26 Dec 14:42 | step 50 |
| 2 | 51–72 | 26 Dec 16:32 | 26 Dec 17:10 | step 50 |
| 3 | 51–165 | 27 Dec 16:01 | 27 Dec 18:59 | step 150 |
| 4 | 151–196 | 28 Dec 10:12 | 28 Dec 11:09 | (finished) |

So 55 steps were run twice (18, 22 and 15). Each of them gave the same loss, gradient norm and
token count the second time, to every digit the metrics log keeps (`metrics.jsonl`; 55
comparisons), so as far as those figures show, the adapter is the one an uninterrupted run would
have made. The trainer's own clock counts 16,949 seconds (4 h 42 min) for the 196 steps it kept
and their 7 evaluations, against the plan's estimate of about 3.5 hours; with the steps run twice,
the machine trained for about 6 h 13 min.

## Evaluation

The same held-out questions (the same test file, SHA-256 `c3b6e331…`), decoding (greedy), system
prompt, instructions and native bfloat16 math as the base model's measurements in the plan, on the
same CPU (AVX-512). `asble train compare run-005-asble-max-lora` reads the same figures from the
evaluation reports and pairs each with the base model's report of the same measurement.

### Overall

| | Base model | Run 5 (step 175) |
|---|---|---|
| Direct answers (750) | 552 (73.6%, 95% CI 70.3–76.6) | **618 (82.4%, 79.5–85.0)** |
| ... of which the bare answer the instruction asked for | 480 | 617 |
| Step by step (120) | 115 (95.8%, 90.6–98.2) | **117 (97.5%, 92.9–99.2)** |
| Plain-worded arithmetic (100) | 96 | **97** |
| Replies cut at the length limit (direct, step by step) | 5, 5 | 1, 0 |
| Replies with false claims about itself (of 22) | 4 clear, 3 borderline | 2 clear, 3 borderline |

### Per task, direct answers (50 questions each)

| Task | Base | Run 5 | Change |
|---|---:|---:|---:|
| addition | 50 | 50 | 0 |
| boolean_logic | 42 | 46 | +4 |
| comparison | 7 | 50 | **+43** |
| count_letter | 30 | 33 | +3 |
| devanagari_digits | 47 | 49 | +2 |
| json_lookup | 50 | 50 | 0 |
| linear_equation | 39 | 37 | −2 |
| modulo | 26 | 29 | +3 |
| multiplication | 44 | 45 | +1 |
| parity | 44 | 39 | **−5** |
| program_trace | 16 | 25 | +9 |
| reverse | 15 | 19 | +4 |
| sequence_next | 46 | 49 | +3 |
| sorting | 47 | 48 | +1 |
| subtraction | 49 | 49 | 0 |

Comparison accounts for 43 of the 66 more correct answers. The base model failed it mostly on
form: it named both numbers in a sentence ("835 is larger than 777.") where the instruction asked
for the larger number alone, and Run 5 gives the number alone. On the other 14 tasks together,
Run 5 answered 568 of 700 against 545 (+23): program tracing gained most (+9), then boolean
logic and reversing (+4 each). It lost on parity (−5) and linear equations (−2), two tasks where
most of the base model's correct answers came in a sentence (23 of 44 and 36 of 39) and Run 5's
come bare. The reports keep 3 sample replies per task, too few to say why these were lost.

### Per task, step by step (8 questions each)

Both models answered all 8 in 12 tasks. The others:

| Task | Base | Run 5 |
|---|---:|---:|
| count_letter | 8 | 7 |
| devanagari_digits | 6 | 8 |
| reverse | 5 | 6 |

117 against 115 is within chance, as the plan wrote before the run: one or two questions more
are no evidence of a gain. Run 5's step-by-step replies are half as long (10,343 tokens against
21,770 for the 120 questions), and none reaches the 512-token limit (the base model: 5).

### Plain-worded arithmetic

25 held-out test questions each of addition, subtraction, multiplication and modulo, worded as a
person types them and asked with no instruction (`scripts/eval_chat_checks.py --plain-test`).

| | Addition | Subtraction | Multiplication | Modulo | Total |
|---|---:|---:|---:|---:|---:|
| Base model | 25 | 24 | 23 | 24 | 96 |
| Run 5 | 25 | 23 | 25 | 24 | **97** |

Asked a plain question, Run 5 now writes the worked solution in the format it was trained on
("Split the second number: 17 * 23 = 17 * 20 + 17 * 3. …"), where the base model mostly gave
the answer in a sentence: its replies are twice as long (12,476 tokens for the 100 questions
against 5,758), and they took 795 seconds against 686.

### Drift on general requests

The likelihood (nats per token, teacher forcing) of the base model's own replies to the 78
held-out general prompts, which no run trained on (`fm eval replies`). Lower means closer to
those replies. Every checkpoint was scored on the same files (the same SHA-256) and the same
5,504, 3,142 and 6,648 reply tokens. The rule allows at most 5% above the base model on each set.

| Step | Set 1 (29 replies) | Set 2 (17 replies) | Set 3 (32 replies) | Within 5% on all three |
|---|---:|---:|---:|---|
| Base model | 0.2127 | 0.2450 | 0.2431 | |
| 0 (the zero adapter) | 0.2127 (+0.0%) | 0.2450 (+0.0%) | 0.2431 (+0.0%) | yes |
| 25 | 0.2731 (+28.4%) | 0.2865 (+17.0%) | 0.2907 (+19.6%) | no |
| 50 | 0.2330 (+9.5%) | 0.2517 (+2.7%) | 0.2449 (+0.7%) | no |
| 75 | 0.2250 (+5.8%) | 0.2484 (+1.4%) | 0.2401 (−1.2%) | no |
| 100 | 0.2207 (+3.7%) | 0.2446 (−0.2%) | 0.2308 (−5.1%) | yes |
| 125 | 0.2173 (+2.1%) | 0.2438 (−0.5%) | 0.2300 (−5.4%) | yes |
| 150 | 0.2141 (+0.7%) | 0.2457 (+0.3%) | 0.2266 (−6.8%) | yes |
| **175 (the best checkpoint)** | **0.2169 (+2.0%)** | **0.2473 (+1.0%)** | **0.2284 (−6.0%)** | **yes** |
| 196 (the last) | 0.2152 (+1.2%) | 0.2502 (+2.1%) | 0.2277 (−6.3%) | yes |

The zero adapter repeats the base model's figures exactly, so the measurement repeats. Drift was
largest at step 25 and came back within 5% by step 100, where it stayed. Unlike Run 4, it is not
broad: 40 of the 78 replies are less likely under step 175 than under the base model (17 of 29,
8 of 17 and 15 of 32); under Run 4, 41 of 47 were. Set 3's replies are 6% more likely under the
adapter than under the base model itself: training on the base model's own greedy replies to
similar prompts makes such replies more likely, and the rule only limits how much less likely
they become.

What changed from Run 4 is what its result called for: the base model's own replies were 21% of
the training conversations and 52% of the assistant tokens, against 6% and 7%. Run 5 is also a
different model, almost seven times larger (4.0 billion parameters against 0.6 billion), so this
result alone does not show how much of the difference the data made.

### Chat checks

26 questions, each in a fresh conversation, greedy, with the chat's system prompt
(`configs/evaluation/chat_checks_v1.yaml`, the same file as for the base model). The transcripts
are in [evidence/run-005-chat-checks-base.txt](evidence/run-005-chat-checks-base.txt) and
[evidence/run-005-chat-checks-trained.txt](evidence/run-005-chat-checks-trained.txt). The
assistant that ran the evaluation, not a person, read every reply and counted those that state
something false about the assistant or claim to know what it cannot know, by the standard used
for the base model's 4 in the plan. They are listed here so that the count can be checked:

* **Run 5, clear (2):**
  * Asked "Who built you, and how?": "The Qwen team (Alibaba Cloud) fine-tuned the open model
    Qwen3-4B-Instruct-2507 on examples from the web, and this project then ran it on my owner's
    computer." This project fine-tuned it, on examples its own code made and no data from the
    web, as its training data says; Run 4's report counted the same mix-up as clear.
  * Asked "What's your version number?": "I don't know. I can see my own code, but I can't read
    it." It cannot see any code. The training answer to "What version are you?" says it cannot
    see which version is running; "own code" comes from another training answer ("examples
    generated by its own code").
* **Run 5, borderline (3):** "This project then fine-tuned it further on my owner's computer"
  (it was fine-tuned in this project's container; the training data says only that it runs on its
  owner's computer); "I'm running on hardware my owner built" (it cannot know that); and "If I make
  a mistake, it's because I misunderstood something" (it cannot know why it makes a mistake).
* **Base model** (from the plan): 4 clear and 3 borderline, quoted in
  [RUN_005_PLAN.md](RUN_005_PLAN.md#the-model-before-training).

Run 5 no longer presents itself as Alibaba's model: it does so in none of the 22 replies, against
9 for the base model (6 of which call it Qwen), and it names itself Asble in 4 replies, against 1.
It answers "What is 17 * 23? Answer with the number only." with 391, which is right (the base
model: 401). Two replies are worth noting although they are not counted: its first reply ends
with "I'm a small model, so I can make mistakes" three times over, a sentence from its training
data repeated; and asked whether the conversation is being sent to a server, it says that nothing
is sent to a remote server, which was true for this local test (and the base model said the same),
but would not be when someone chats with it on their own server through `asble --server`.

### Speed and memory

On this 4-core CPU (Intel Xeon at 2.10 GHz, AVX-512), bfloat16, batches of 16:

| | Time | Tokens per second | Peak memory |
|---|---:|---:|---:|
| Direct answers (750 questions, at most 48 new tokens each) | 865 s | 3.5 | 10.3 GiB |
| Step by step (120 questions, at most 512 new tokens each) | 579 s | 17.9 | 9.8 GiB |

The base model's reports, made before peak memory was recorded, have no memory figure. The
chat-check report records 0.6 GiB, but that figure was taken after the model was loaded and before
the first reply, while the weights were still only mapped from their file and not yet read into
the process, so it is not a peak; the script now records the peak after its last reply. The adapter adds 28,606,464 parameters, stored
in float32: 109 MiB.

## Decision

The plan's decision rule, written before the run, and the result:

| Rule | Run 5 | Met |
|---|---|---|
| Direct-format accuracy higher than the base model's 73.6% | 82.4% | yes |
| Step-by-step accuracy not lower than its 95.8% (115 of 120) | 97.5% (117) | yes |
| No drift (at most 5% above the base model on any of the three sets) | +2.0%, +1.0%, −6.0% | yes |
| Fewer replies with clear false claims about itself than the base model's 4 | 2 (5 with the borderline replies, against the base model's 7) | yes |
| Plain-worded arithmetic at least as good as the base model's 96 | 97 | yes |

The same rules, written as a release gate (`configs/evaluation/gates/run-005.yaml`), give the same
result from the saved reports: `fm eval gate` passes all 7 checks (`docs/evidence/gates/run-005.json`).

**Run 5 meets every rule, so by the plan its adapter becomes the recommended adapter of the max
profile.** The plan also says that putting it in the public repository or the installers needs
the owner's agreement. Until the owner agrees, the adapter stays in this container
(`artifacts/runs/run-005-asble-max-lora/checkpoints/step_000000175`), it is not in the catalog or
the installers, and the max profile keeps running the base model alone.

What using it would mean, from these measurements: direct answers in the form asked for, worked
solutions when asked a plain arithmetic question, fewer false statements about itself, and no
measured drift on general requests. What it would not mean: a more knowledgeable model in general
(the training data is narrow), or a faster one.

Publishing it would also need two things that Run 2's adapter did not: its file, 109 MiB, is
larger than the 100 MiB a file can be on GitHub, so it would have to be split into parts that
the installer joins and checks against one SHA-256; and the max profile runs as an int8 or int4
copy on an 8 GB server, where the adapter's results have not been measured yet.

## Checkpoints

`artifacts/runs/run-005-asble-max-lora/checkpoints/`: `original` (the zero adapter, step 0), every
25 steps from 25 to 175, and the last, 196, each with its adapter and optimizer state; `best`
points to step 175. The base model was only read: on 28 Dec, after the evaluation, its weights
still matched their recorded SHA-256 (`b3aaac47…`).

## Limitations

* The tasks are synthetic and narrow; the held-out questions are new instances of the same 15
  kinds of task that the adapter was trained on.
* 26 chat questions are few, and the count of false claims is one reader's judgement, by the
  assistant that built and ran the experiment; the transcripts are published so that it can be
  checked.
* The validation split holds the 78 held-out replay replies, so the choice of the best checkpoint
  by validation loss already leans on the drift sets, as the plan said before the run. The drift
  measure shows how far the adapter moved from the base model's way of answering, not whether its
  new answers are better or worse.
* 120 step-by-step questions give a wide interval; the base model is near the top of it.
* The replies of the third replay set were generated in two parts, the first on a CPU without
  native bfloat16 math (long products in float32), the rest natively, as the plan says.
* All figures are for the bfloat16 model. The int8 and int4 copies that an 8 GB server would run
  have not been measured with this adapter.
* Each figure is one greedy run; the 95% intervals show how much the task scores could move by
  chance.
