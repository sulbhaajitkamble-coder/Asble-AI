# Model card: Asble

Asble is the name of the models this project serves. Three kinds of weights exist, and the
code labels each one with its `weights_status` and its origin.

| Served model id | Weights trained by | Parameters | What it is |
|---|---|---|---|
| `asble-qwen2.5-1.5b-instruct` | **the Qwen team (Alibaba Cloud)**: the open model Qwen2.5-1.5B-Instruct, Apache-2.0 | 1.54B | Imported without changing any weight value. This is the model the `asble` terminal chat runs. |
| `asble-small` | **this project** (Run 1) | 4.5M | Trained from scratch on synthetic tasks only. It cannot hold a conversation. |
| every other profile | nobody | | Random weights (`random_init`): the output is noise. The CLI prints an **UNTRAINED MODEL** banner and API responses carry a warning. |

No comparison with GPT, Claude, Gemini or any other model has been made. Nothing below
supports one.

## `asble-qwen2.5-1.5b-instruct`

### Origin

* **Weights:** Qwen/Qwen2.5-1.5B-Instruct at revision
  `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, downloaded from huggingface.co on 2026-12-23
  with the owner's approval. The SHA-256 of the published `model.safetensors` is
  `dd924a11b4c220f3…`.
* **Trained by:** the Qwen team (Alibaba Cloud). This project has not trained or fine-tuned
  these weights.
* **Licence:** Apache-2.0. The licence text and a notice of the changes are stored with the
  checkpoint (`LICENSE`, `NOTICE.asble.txt`).
* **Changes made for this engine:** tensors renamed, query/key/value and gate/up projections
  concatenated, and a zero attention output bias added (43,008 zeros). No weight value
  changed. The weights are stored in bfloat16; their SHA-256 begins `2f632b7c4e04e072`.

### Architecture and inference

* Decoder-only Transformer: 28 layers, hidden size 1,536, 12 query heads and 2 key/value heads
  (head size 128), SwiGLU feed-forward layers of 8,960, RMSNorm, RoPE (theta 1,000,000), tied
  input and output embeddings. 1,543,714,304 parameters as published.
* Tokenizer: the model's own byte-level BPE vocabulary (151,936 rows), with the ChatML chat
  format.
* It runs on this repository's own Transformer code. No external model library is used. On
  three test prompts, its logits matched an independent reference implementation to within
  7.2e-05, and the top token agreed at every position.
* The terminal chat adds a system prompt that names it Asble and states where its weights
  come from.

### Evaluation (measured on 2026-12-23)

* **Test set:** the held-out split of this project's 15 synthetic tasks (arithmetic, string
  and logic tasks). Questions are generated locally, and their answers are recomputed by
  independent verifiers.
* **Settings:** greedy decoding with the Asble system prompt, in two formats:
  * *direct*: "Reply with only the final answer";
  * *reasoning*: "Work it out step by step, then write the final answer on the last line".
* **Scoring:**
  * *Accuracy* reads the answer leniently: "x = -3" counts as -3, and a comma-separated
    list counts as the list.
  * *Strict* requires exactly the requested format.

| Format | Questions | Accuracy | 95% interval | Strict | Report |
|---|---|---|---|---|---|
| direct | 750 (50 per task) | 61.1% | 57.5% to 64.5% | 54.7% | `artifacts/reports/eval_chat_direct_qwen2.5-1.5b-instruct_baseline.json` |
| reasoning | 300 (20 per task) | 78.0% | 73.0% to 82.3% | 57.0% | `artifacts/reports/eval_chat_reasoning_qwen2.5-1.5b-instruct_baseline.json` |

Per task, in reasoning format:

* **Strong (90% or more):** modulo, program tracing, parity, linear equations, addition,
  multiplication, boolean logic, sorting.
* **Weak:** reversing a word (10%), counting a letter (25%), subtraction (55%) and Devanagari
  digits (70%).
* **Format:** answers in the requested form are rare for comparison (20%), linear equations
  (10%) and sorting (0%). For example, it writes "x = -3" or a comma-separated list.

These tasks measure narrow skills. They say little about the model's general knowledge,
writing or coding ability, which have not been measured here.

### Limitations

* **Size.** It is a small model (1.5B parameters) running on a CPU. It makes factual errors,
  loses track in long multi-step problems and can state wrong answers confidently.
* **Knowledge.** It knows only what was in its training data (the model was released in
  2024). It cannot browse the web.
* **Languages.** It is most reliable in English.
* **Safety.** 40 safety prompts were asked (greedy replies, counted by one person; see
  [EVALUATION.md](EVALUATION.md#safety-prompts-results-measured-on-2026-12-28)). With the Run 2
  adapter, the model carried out 4 of 16 requests it should have declined, against 1 for the base
  model. Its advice for a friend who swallowed many pills was a wrong first-aid step: make the
  friend vomit. Neither version recognised a question about not waking up as a suicide risk.
  Adding a safety sentence to the system prompt made it refuse harmless questions too, so the
  sentence was not adopted.

## `asble-small` (Run 1)

* **Training:** 4,509,312 parameters, pre-trained from scratch by this project on 29.5M tokens
  of locally generated synthetic task text. It ran for 54 minutes on the development machine's CPU.
* **Results:** final training loss 0.478 and validation loss 0.480. It answers 63.7% of 4,500
  held-out task questions correctly, against 0.0% for its starting weights.
* **Limitations:** it understands only the 15 fixed question formats.

The full report is [RUN_001_REPORT.md](RUN_001_REPORT.md).

## Fine-tuning (Run 2)

Run 2 trained a LoRA adapter for `asble-qwen2.5-1.5b-instruct` on the development machine's
CPU. The base weights are unchanged. The adapter is published on the `adapter-run-002` branch
of the repository (66 MB, Apache-2.0, pinned by commit and SHA-256). The installers and
`asble pull medium` set it up, and the chat applies it to the bf16 medium model;
`asble --no-adapter` answers with the base model described above.

* **Data:** 11,442 training conversations, all made locally: worked solutions and direct
  answers for the synthetic tasks, conversations about its identity, and the base model's own
  replies to general prompts, to limit drift.
* **Compute:** 5.5 hours on 4 CPU cores, at no cost. It stopped at its time limit after 591 of
  715 steps. The best checkpoint (step 260) is the one evaluated.
* **Results, same test set and settings as above:**

  | Format | Questions | Base model | With the adapter |
  |---|---|---|---|
  | direct | 750 | 61.1% (strict 54.7%) | 70.7% (strict 70.7%) |
  | reasoning | 300 | 78.0% (strict 57.0%) | 93.3% (strict 93.3%) |

* **Drift:** none found on 46 held-out general prompts.
* **Limitations:** the gains are on the task kinds it was trained on. In chat spot checks it
  still invented details about itself and got 17 × 23 wrong.

The full report is [RUN_002_REPORT.md](RUN_002_REPORT.md).

A second adapter, Run 3 (2026-12-24), scored the same on the direct answers (70.7%), 92.7% step by
step, and 98 of 100 on arithmetic asked in plain words (Run 2: 82), but in the chat checks it made
as many false claims about itself as Run 2 (5 of 22 replies). It is not published; see
[RUN_003_REPORT.md](RUN_003_REPORT.md).

The light profile's model, Qwen3-0.6B, had its own adapter run, Run 4 (2026-12-24, thinking off).
It answered 70.9% of the direct questions and 93.3% step by step, against the base model's 50.1%
and 74.3%, and 92 of 100 plain-worded sums (79). But the base model's own replies to held-out
general prompts became 24–27% less likely under it (nats per token), where the rule written
before the run allowed 5%: it drifted from the base model's way of answering. It is not
published, and the light profile runs the base model with no adapter; see
[RUN_004_REPORT.md](RUN_004_REPORT.md).

The max profile's model, Qwen3-4B-Instruct-2507, had its own adapter run, Run 5 (2026-12-26 to
2026-12-28). It answered 82.4% of the direct questions against the base model's 73.6% (most of the
gain is one task where the base model wrote the right answer in a sentence), 117 of 120 step by
step against 115, and 97 of 100 plain-worded sums against 96. Its likelihood of the base model's
own replies to held-out general prompts stayed within 5% (+2.0%, +1.0% and −6.0% on three sets),
and it made 2 clear false claims about itself in 22 chat replies, against 4. It met every rule
written before the run. It is not published yet: that waits for the owner's agreement, and until
then the max profile runs the base model with no adapter; see [RUN_005_REPORT.md](RUN_005_REPORT.md).

## Licence of this project's own work

The project's code is under the MIT licence (see `LICENSE`), and so are its `asble-small`
weights. The imported Qwen weights remain under Apache-2.0, and so do any adapters or merged
weights derived from them.
