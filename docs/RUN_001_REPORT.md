# Run 1 completion report: `run-001-small-synthetic`

Run 1 was the first training run with real optimizer updates. The owner approved it in chat on
2026-12-23. Its purpose was to validate the training pipeline end to end and to measure whether
a small model learns narrow, checkable skills. **It did not produce an assistant**, and nothing
here compares it with any other AI system.

Every number below comes from a file in this repository. The training numbers are from
`artifacts/runs/run-001-small-synthetic/` (`training_summary.json`, `metrics.jsonl`) and the
evaluation numbers from `artifacts/reports/`.

## Summary

| Field | Value |
|---|---|
| Architecture | Decoder-only Transformer (`small` profile): 6 layers, hidden size 256, 8 query heads and 4 key/value heads (grouped-query attention, head size 32), QK-norm, RoPE (theta 10,000), SwiGLU feed-forward (704), RMSNorm, tied embeddings |
| Parameters | 4,509,312 |
| Tokenizer | Byte-level (320 tokens: 64 reserved special tokens + 256 bytes) |
| Method | Pre-training from random initialisation (next-token prediction on whole examples) |
| Data | `synthetic-verifiable-v1-seed1234`: 15 locally generated task types, 900,000 training examples, no third-party text |
| Tokens trained | 29,491,200 (3,600 steps x 8,192 tokens; 0.62 epochs, so no example was seen twice) |
| Hardware | This container's CPU: 4 vCPU Xeon, no GPU, bf16 autocast with fp32 master weights, 4 threads |
| Duration | 54 min 15 s (07:35:37 to 08:29:52 UTC); hard limit was 1.5 hours |
| Speed | 9,064 tokens/s on average; peak memory 0.99 GiB |
| Final training loss | 0.4779 (step 3,600) |
| Final validation loss | 0.4805 (step 3,600, also the best) |
| Health warnings | None |
| Cost | $0; nothing was downloaded, rented or bought |

## Training curve

Validation loss fell at every evaluation, with no sign of overfitting:

| Step | 300 | 600 | 900 | 1,200 | 1,500 | 1,800 | 2,100 | 2,400 | 2,700 | 3,000 | 3,300 | 3,600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Validation loss | 0.653 | 0.629 | 0.597 | 0.561 | 0.543 | 0.532 | 0.523 | 0.502 | 0.495 | 0.488 | 0.484 | 0.481 |

Training loss went from 4.95 (step 10) to 0.478 (step 3,600). Training was still improving
when it reached its planned step count, so a longer run would very likely have scored higher.

## Evaluation

**What was measured.** Each of the 4,500 held-out test questions (300 per task) was answered
with greedy decoding. An answer is correct only if it equals the answer that the task's
verifier recomputes from the question text. The split is assigned by a hash of the question,
so no test question appears in the training data. Generated text is never executed. The test
file's SHA-256 starts with `c3b6e3310c09`.

**Overall accuracy:** 63.7% (95% interval 62.3% to 65.1%).

* The same model's step-0 weights scored 0.0%.
* Always giving each task's most common answer would score 11.2%.

| Task | Accuracy | 95% interval | Majority baseline |
|---|---|---|---|
| devanagari_digits | 1.000 | 0.987 to 1.000 | 0.003 |
| parity | 1.000 | 0.987 to 1.000 | 0.503 |
| comparison | 0.997 | 0.981 to 0.999 | 0.010 |
| reverse | 0.997 | 0.981 to 0.999 | 0.003 |
| sorting | 0.923 | 0.888 to 0.948 | 0.003 |
| boolean_logic | 0.867 | 0.824 to 0.901 | 0.510 |
| sequence_next | 0.853 | 0.809 to 0.889 | 0.017 |
| addition | 0.737 | 0.684 to 0.783 | 0.013 |
| json_lookup | 0.613 | 0.557 to 0.667 | 0.010 |
| subtraction | 0.413 | 0.359 to 0.470 | 0.010 |
| modulo | 0.400 | 0.346 to 0.456 | 0.233 |
| count_letter | 0.310 | 0.260 to 0.365 | 0.273 |
| program_trace | 0.200 | 0.159 to 0.249 | 0.053 |
| linear_equation | 0.187 | 0.147 to 0.235 | 0.023 |
| multiplication | 0.060 | 0.038 to 0.093 | 0.010 |

**Reading the results.** Position-wise tasks (reverse, parity, comparison, digit conversion)
were learned almost perfectly. Tasks that need carrying, multi-step arithmetic or counting were
learned only partly: multiplication 6%, linear equations 19%, program tracing 20%, letter
counting 31%. Accuracy also falls with difficulty level within a task (addition: 84% at level 2,
58% at level 5). The per-level figures are in
`artifacts/reports/eval_tasks_run-001_final_step3600.json`.

**Coding results.** No coding benchmark was run. The `program_trace` task (predicting what a
three- to five-line arithmetic program prints) is the only programming-related measurement:
20.0%.

## Checkpoints

All under `artifacts/runs/run-001-small-synthetic/checkpoints/`:

* `step_000000000`: the protected `original` (random initial weights);
* `step_000003000` and `step_000003300`: periodic checkpoints;
* `step_000003600`: final, `latest` and `best`.

The run configuration (sha256 `2c389c4d…`) is in
`configs/run_configs/run-001-small-synthetic.yaml`, and the approval record is
`artifacts/runs/run-001-small-synthetic.approval.yaml`.

## Limitations

* **Not an assistant.** The data contains only fixed question templates, so the model cannot
  converse, follow instructions or answer anything outside these 15 formats.
* **Narrow skills only.** High scores on these tasks say nothing about general reasoning,
  language ability or world knowledge.
* **Synthetic data only.** The questions come from this project's own generators, which limits
  their variety.
* **No coding benchmark** and **no comparison with other models** was made.
* **One run, one seed.** Results could differ a little with another seed.
