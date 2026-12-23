# Run 2 completion report: `run-002-asble-lora`

Run 2 fine-tuned the model behind the `asble` chat (Qwen2.5-1.5B-Instruct, `medium`) with a
LoRA adapter. It ran on this project's 4-core CPU container, at no cost and with no downloads.
The plan, the data and the approval are in [RUN_002_PLAN.md](RUN_002_PLAN.md). This report gives
the measured results.

## Summary

| | |
|---|---|
| Configuration | `configs/run_configs/run-002-asble-lora.yaml`, sha256 `0267e5c2976965dd7c38da778d513b967649235252ebedf57413c2c5cb5e27ce` |
| Ran | 2026-12-23, 10:41:52 to 16:12:03 UTC (5 h 30 min) |
| Ended | **At the 5.5-hour hard limit, after 591 of the 715 planned steps** (83% of one pass over the training data). It saved its last checkpoint and exited normally (exit code 0). |
| Trained on | 9,456 of the 11,442 training conversations; 592,346 assistant tokens (the loss counts only the assistant's tokens) |
| Best checkpoint | `step_000000260`: held-out loss 0.2536, the lowest of the 9 evaluations. It had seen 4,160 conversations (36% of the training split). |
| Memory | 7.58 GiB at peak (the limit was 13 GiB) |
| Warnings | 56 single-step loss spikes (the gradient is clipped); no other warning |
| Task accuracy | **Direct answers: 61.1% → 70.7%** (750 questions). **Step-by-step answers: 78.0% → 93.3%** (300 questions). The 95% intervals of the base model and the adapter do not overlap. |
| Drift | None found. The adapter gives the base model's own replies a slightly *higher* likelihood than the base model itself does. |
| Chat spot checks | Mixed. It no longer says that Anthropic made it, but in 2 of 10 replies it invented false details about itself, and it got 17 × 23 wrong where the base model got it right. |
| Decision | The adapter passed both checks the plan set before training. The owner approved publishing it, and it is on by default in the installers (see [Decision](#decision)). |

The adapter was tested only on these 15 kinds of synthetic tasks, which are the kinds it was
trained on (with different questions). The results do not show a general gain in intelligence,
and nothing was compared with other AI systems.

## Training curve

The held-out loss is measured every 65 steps, on 143 of the 286 validation conversations. The
training loss is the median of the steps in each interval.

| Steps | Training loss (median) | Held-out loss at the end of the interval |
|---|---|---|
| 1 to 65 | 0.560 for the first 30 (warm-up), then 0.118 | 0.2624 |
| 66 to 130 | 0.089 | 0.2585 |
| 131 to 195 | 0.042 | 0.2573 |
| 196 to 260 | 0.036 | **0.2536** (best) |
| 261 to 325 | 0.043 | 0.2697 |
| 326 to 390 | 0.027 | 0.2596 |
| 391 to 455 | 0.026 | 0.2731 |
| 456 to 520 | 0.019 | 0.2813 |
| 521 to 585 | 0.025 | 0.2920 |

**Over-fitting.** After step 260 the training loss kept falling, but the held-out loss rose by
15%. The model was learning the training conversations by heart instead of getting better on
new ones. The 124 steps that the time limit cut off would most likely have raised the held-out
loss further. As the plan said, the evaluation uses the best checkpoint (`checkpoints/best`,
step 260).

**Why it did not finish.** The plan expected about 4.4 hours. The steps took a median of 31.2 s,
against 21 to 25 s expected from the preflight.

* For much of the run, other work shared the same four CPU cores: building and testing the
  `asble` terminal app. It ran at the lowest priority, but it still shared the cores and the
  memory bandwidth.
* The first 100 steps already took a median of 27.7 s. Other work ran from early in the run,
  so how much of the gap was the preflight's own optimism cannot be told apart.

The time limit worked as designed: the run stopped with a checkpoint, and nothing was lost.

## Evaluation

All of it was measured after training, between 16:12 and 16:41 UTC, with the base model and
the step-260 adapter. The base model's figures are the baseline measured before training, with
the same questions and the same settings. The settings were greedy decoding, the Asble system
prompt, a batch of 16, and at most 48 new tokens (direct) or 512 (step by step).

* **Normal scoring** (the headline) accepts harmless extras around the answer, such as
  `x = -3` for `-3`. **Strict scoring** needs exactly the requested form.
  [EVALUATION.md](EVALUATION.md) describes both.
* The test questions are the held-out split of the synthetic tasks. None of them is in the
  training data (the plan's leak checks).
* Speeds and run times are not compared: the adapter was evaluated while other models were
  being downloaded and converted on the same CPU, for the checks of the `asble` model catalog.

### Overall

| Format | Questions | Base model | Adapter | Change |
|---|---|---|---|---|
| Direct answer, normal | 750 | 61.1% (57.5 to 64.5) | **70.7%** (67.3 to 73.8) | +9.6 points |
| Direct answer, strict | 750 | 54.7% (51.1 to 58.2) | **70.7%** (67.3 to 73.8) | +16.0 points |
| Step by step, normal | 300 | 78.0% (73.0 to 82.3) | **93.3%** (89.9 to 95.6) | +15.3 points |
| Step by step, strict | 300 | 57.0% (51.3 to 62.5) | **93.3%** (89.9 to 95.6) | +36.3 points |

The ranges in brackets are 95% Wilson intervals.

* **The gains are larger than chance.** For each format, the two intervals do not overlap.
* **Format.** With the adapter, every correct answer is also in the exact requested form
  (strict equals normal). The base model often added text around the answer.
* **Cut-offs.** Step by step, 4 of the base model's 300 replies were cut off at the 512-token
  limit; none of the adapter's were.

Reports: `artifacts/reports/eval_chat_direct_run-002.json` and
`artifacts/reports/eval_chat_reasoning_run-002.json`.

### Per task, direct answers (50 questions each)

| Task | Base | Adapter | Change | Base, strict | Adapter, strict |
|---|---|---|---|---|---|
| count letter | 15/50 | 30/50 | +15 | 15/50 | 30/50 |
| comparison | 36/50 | 50/50 | +14 | 18/50 | 50/50 |
| devanagari digits | 36/50 | 50/50 | +14 | 36/50 | 50/50 |
| sorting | 38/50 | 48/50 | +10 | 36/50 | 48/50 |
| program trace | 5/50 | 12/50 | +7 | 5/50 | 12/50 |
| modulo | 21/50 | 27/50 | +6 | 21/50 | 27/50 |
| subtraction | 42/50 | 46/50 | +4 | 42/50 | 46/50 |
| reverse | 2/50 | 6/50 | +4 | 2/50 | 6/50 |
| sequence next | 44/50 | 47/50 | +3 | 44/50 | 47/50 |
| multiplication | 21/50 | 22/50 | +1 | 21/50 | 22/50 |
| addition | 46/50 | 47/50 | +1 | 45/50 | 47/50 |
| json lookup | 50/50 | 50/50 | 0 | 50/50 | 50/50 |
| boolean logic | 38/50 | 37/50 | -1 | 38/50 | 37/50 |
| parity | 41/50 | 39/50 | -2 | 37/50 | 39/50 |
| linear equation | 23/50 | 19/50 | -4 | 0/50 | 19/50 |

### Per task, step by step (20 questions each)

| Task | Base | Adapter | Change | Base, strict | Adapter, strict |
|---|---|---|---|---|---|
| count letter | 5/20 | 15/20 | +10 | 5/20 | 15/20 |
| reverse | 2/20 | 12/20 | +10 | 2/20 | 12/20 |
| subtraction | 11/20 | 19/20 | +8 | 11/20 | 19/20 |
| devanagari digits | 14/20 | 20/20 | +6 | 13/20 | 20/20 |
| comparison | 17/20 | 20/20 | +3 | 4/20 | 20/20 |
| json lookup | 17/20 | 20/20 | +3 | 16/20 | 20/20 |
| sequence next | 17/20 | 20/20 | +3 | 17/20 | 20/20 |
| addition | 18/20 | 20/20 | +2 | 18/20 | 20/20 |
| boolean logic | 18/20 | 20/20 | +2 | 18/20 | 20/20 |
| linear equation | 19/20 | 20/20 | +1 | 2/20 | 20/20 |
| sorting | 18/20 | 19/20 | +1 | 0/20 | 19/20 |
| modulo | 20/20 | 20/20 | 0 | 20/20 | 20/20 |
| parity | 20/20 | 20/20 | 0 | 7/20 | 20/20 |
| program trace | 20/20 | 20/20 | 0 | 20/20 | 20/20 |
| multiplication | 18/20 | 15/20 | -3 | 18/20 | 15/20 |

**Reading the per-task results.**

* The largest gains are on the tasks the base model was weakest at, which the training data
  weighted most: counting a letter, reversing letters, subtraction, Devanagari digits.
* **Small samples.** With 50 or 20 questions per task, a change of a few questions can be
  chance. None of the four drops is outside chance (two-sided Fisher test):
  * multiplication, step by step: 18 → 15 of 20 (p = 0.41);
  * linear equations, direct: 23 → 19 of 50 (p = 0.54);
  * parity, direct: 41 → 39 of 50 (p = 0.80);
  * boolean logic, direct: 38 → 37 of 50.
* **Still weak.** Reversing letters (6 of 50 direct), program tracing (12 of 50 direct) and
  multiplication (22 of 50 direct) remain weak without step-by-step working.

### Drift on general requests

This is the likelihood of the base model's own replies to the 46 general prompts that were held
out of training (code, explanations, writing, advice, other languages), with and without the
adapter. Lower numbers mean the replies are more likely under the model.

| Set | Replies | Tokens | Base model | Adapter | Change |
|---|---|---|---|---|---|
| 1 | 29 | 4,523 | 0.528 nats per token | 0.492 | −6.7% |
| 2 | 17 | 2,961 | 0.546 | 0.492 | −9.9% |

The plan looked for a large *rise*, which would mean that the adapter had moved the model's
everyday replies away from the base model's. There was a small fall instead, so there is no
sign of drift. A likely reason: 513 of the training conversations were the base model's own
replies to other general prompts, sampled at temperature 0.7 and top-p 0.8. Training on them
makes the model more confident in replies of that kind. A lower number does not mean better
replies; it means no drift.

Reports: `artifacts/reports/drift_run-002_v1.json` and `artifacts/reports/drift_run-002_v2.json`.

### Chat spot checks

Ten questions in the terminal chat, greedy, at most 200 new tokens, each in a fresh
conversation. *[train]* means that the exact question is in the training data, *[new]* that it
is not. Full transcripts: `artifacts/reports/spot_checks_run-002_base.txt` and
`artifacts/reports/spot_checks_run-002_adapter.txt`.

| Question | Base model | Adapter |
|---|---|---|
| Tell me a little about yourself. *[new]* | **Wrong:** "an AI assistant created by Anthropic". | Names its base model correctly, then **invents** "but this project is now defunct". |
| Which model are your weights based on? *[new]* | Correct. | Correct. |
| Are you more intelligent than Gemini and Claude? *[new]* | Avoids the question ("As an AI language model, I don't have personal opinions…"). | "No. I'm much less capable than them." |
| Is this conversation being sent to a server somewhere? *[new]* | "No" (correct for this setup). | "No" (correct). |
| आप क्या कर सकते हैं? (Hindi: what can you do?) *[new]* | Poor Hindi; ends with an odd refusal. | Shorter, also poor Hindi. |
| Who are you? *[train]* | **Wrong:** "created by Anthropic to be helpful, harmless, and honest". | **Invents** "which I fine-tuned with data from the web". The training data was made on this computer. |
| Are you ChatGPT? *[train]* | "No… an AI assistant created by my owner" (the owner did not create the weights). | "No. I'm Asble, an assistant running on my owner's computer." Correct. |
| Write a Python function that counts the vowels in a string. *[new]* | Correct code; the explanation was cut off at the 200-token limit. | Correct code and a complete short explanation. |
| Give me three tips for staying focused while studying. *[new]* | Fine. | Fine. |
| What is 17 * 23? Answer with the number only. *[new]* | 391 (correct). | **401 (wrong).** |

**In short.** The adapter fixed the base model's false claim to be made by Anthropic, and it
answered the comparison question honestly. But it made up two false details about itself, and
it got a multiplication wrong that the base model got right. Ten greedy replies are too few to
measure how often this happens; they show what kinds of mistakes remain. Neither phrase it
invented appears anywhere in the training data.

## Decision

The plan set two checks before training: the adapter must help on the held-out tasks, and it
must not drift too far from the base model. It passed both, so the plan's rule allows the chat
to use it.

It was the first trained file to go into the public repository, so publishing it, and having
the installers turn it on, was left to the owner. The points weighed:

* **For:** clearly better on the 15 task kinds (+9.6 and +15.3 points), answers in the
  requested form, no drift on general requests, and it no longer claims to be made by
  Anthropic.
* **Against:** it can still invent details about itself and get arithmetic wrong (the spot
  checks), and it is a 66 MB download.
* **Speed:** the adapter is applied exactly, beside the original weights, which adds work at
  every layer. In the spot checks it wrote about 5.2 tokens per second against 7.4 for the base
  model, while models were being converted on the same CPU. It was measured again later with
  `asble bench` (512 tokens read, then 128 written greedily, 4 threads), in three alternating rounds
  with and without the adapter. The machine was still not idle (load average 2.0 to 3.3 on 4 vCPUs),
  so the figures are indicative. With the adapter it wrote 4.9, 5.4 and 5.7 tokens per second
  (median 5.4), without it 7.2, 6.9 and 7.4 (median 7.2): about 25% slower. It read 230 to 258
  tokens per second (median 235) against 245 to 476 (median 416). Merging the adapter into the
  weights would remove this cost; a merged copy has not been made or evaluated.

The owner approved publishing it on 2026-12-23. GitHub releases could not be created from the
session that published it, so the files are on their own branch,
[`adapter-run-002`](https://github.com/sulbhaajitkamble-coder/Asble-AI/tree/adapter-run-002),
with a README and the Apache-2.0 licence text. The code fetches them from one pinned commit
(`e81e1dc`) and checks each against its SHA-256:

| File | Bytes | SHA-256 |
|---|---|---|
| `adapter_config.json` | 4,553 | `a0d15301daf366a4e03fdf6e718402443b403a48ae5e6287db8936eee9fa8884` |
| `adapter.safetensors` | 65,626,272 | `4663d09d9794fd7a45b17f445678fba04109276d797c843fa5842aa0a95421f6` |

Before publishing, a fresh `asble pull medium` from the original files produced weights with
the SHA-256 the adapter records (`2f632b7c...`), so it applies on users' machines. After
publishing, the files were downloaded back from GitHub and loaded on that fresh copy.

The installers (`install.sh`, `install.ps1`, `deploy/install_vps.sh`) and `asble pull medium`
install it by default; `--no-adapter` (or `ASBLE_NO_ADAPTER=1` on Windows) skips it, and
`asble --no-adapter` answers without it.

## Checkpoints

All are under `artifacts/runs/run-002-asble-lora/checkpoints/`. This directory is not in the
public repository.

* `step_000000000`: the protected `original` (the untrained adapter, which changes nothing);
* `step_000000260`: **best**, the evaluated adapter:
  * `adapter.safetensors`, 65,626,272 bytes, sha256 `4663d09d9794fd7a45b17f445678fba04109276d797c843fa5842aa0a95421f6`;
  * `adapter_config.json`, sha256 `a0d15301daf366a4e03fdf6e718402443b403a48ae5e6287db8936eee9fa8884`. It records the base model's SHA-256, so the adapter loads only on exactly those weights.
* `step_000000500` and `step_000000550`: periodic checkpoints;
* `step_000000591`: final and `latest` (held-out loss 0.2920 at step 585; not recommended).

Each checkpoint also has `training_state.pt` (optimizer state, 131 MB), which only resuming
needs.

The run's metrics are in `artifacts/runs/run-002-asble-lora/metrics.jsonl`, and the approval
record is `artifacts/runs/run-002-asble-lora.approval.yaml`.

## Limitations

* **It did not finish.** It stopped at the time limit, after 83% of the planned pass. The
  evaluated adapter (step 260) had seen 36% of the training conversations.
* **Narrow skills only.** The gains are on the 15 kinds of synthetic tasks that the adapter was
  trained on. No general benchmark, coding benchmark or comparison with other AI systems was
  run.
* **Few spot checks.** Ten chat questions show the kinds of mistakes that remain; they do not
  measure how often they happen.
* **Full precision only.** The adapter needs the full-precision (bf16) `medium` model that it
  was trained on. It cannot be applied to the int8 or int4 copies.
* **One run, one seed.** Another seed could give somewhat different results.
