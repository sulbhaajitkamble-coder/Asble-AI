# Model checks: four catalog models on real weights

These are measurements of four models from the `asble` catalog, each at three precisions, run on
their real published weights.  Nothing here was trained by Asble: the weights are the publishers'
(see each model's licence in `asble models`).  The numbers say how these models behave **on this
project's own small tests and on one CPU-only machine**; they are not general benchmarks and say
nothing about how these models compare with commercial systems.

Measured on 23 December 2026, in a cloud container: 4 vCPU (Intel Xeon @ 2.10 GHz, with AVX512
bfloat16 instructions), 16 GB of memory, no GPU, Python 3.13, PyTorch 2.16 (CPU build).  Other
work ran at the lowest priority (nice 19) on the same machine during part of these measurements,
so the speeds are indicative, not exact.  A 2-vCPU VPS will be slower; it was not measured.

## What was measured

* **Speed** (`asble -m NAME bench`): reading a 512-token prompt, then writing 64 tokens with greedy
  decoding.  The peak resident memory of that process (RSS) was recorded at the same time.
* **Next-token quality**: perplexity on 4,094 tokens from two local files (English prose and Python
  code).  For int8 and int4, the same text was also scored against the model's own bf16 run: how
  often the most likely next token is the same (top-1 agreement), the change in perplexity, and
  the KL divergence over bf16's 32 most likely tokens.  Perplexities of different models are not
  comparable with each other (different tokenizers and training data); compare one model's three
  precisions.
* **Verified answers**: held-out questions from this project's synthetic test set
  (`artifacts/datasets/synthetic-verifiable-v1-seed1234/test.jsonl`, 15 kinds of question such as
  arithmetic, unit conversion and string manipulation), each answer recomputed by an independent
  verifier.  "Direct" mode: 10 questions of each kind (150), the answer only, greedy, at most 48
  new tokens, Qwen3 thinking off.  "Reasoning" mode: one question of each kind (15), at most 1,536
  new tokens.  95% confidence intervals (Wilson) are given because the samples are small.

## Results

| model | precision | reading tok/s | writing tok/s | peak memory | perplexity | top-1 agreement with bf16 | verified answers |
|---|---|---:|---:|---:|---:|---:|---|
| smollm2-135m | bf16 | 1,806 | 26.4 | 0.64 GB | 13.83 | – | 20/150 (13%) |
| | int8 | 768 | 35.5 | 0.54 GB | 13.88 (+0.4%) | 0.967 | 20/150 (13%) |
| | int4 | 673 | 45.4 | 0.54 GB | 17.96 (+29.9%) | 0.756 | 20/150 (13%) |
| qwen3-0.6b | bf16 | 779 | 12.1 | 1.77 GB | 13.48 | – | 73/150 (49%, CI 41–57%) |
| | int8 | 221 | 10.7 | 1.39 GB | 13.47 (−0.0%) | 0.972 | 77/150 (51%, CI 43–59%) |
| | int4 | 180 | 15.6 | 1.38 GB | 16.36 (+21.4%) | 0.790 | 69/150 (46%, CI 38–54%) |
| | bf16, thinking on | | | | | | 11/15 (73%, CI 48–89%), reasoning mode |
| deepseek-r1-1.5b | bf16 | 490 | 7.8 | 3.61 GB | 34.31 | – | 1/15 (7%), reasoning mode |
| | int8 | 86 | 7.2 | 2.07 GB | 34.66 (+1.0%) | 0.969 | not measured |
| | int4 | 70 | 12.4 | 2.14 GB | 38.72 (+12.8%) | 0.775 | 0/15, reasoning mode |
| qwen3-4b | bf16 | 43 | 3.5 | 8.66 GB | 7.89 | – | 109/150 (73%, CI 65–79%) |
| | int8 | 22 | 2.8 | 5.02 GB | 7.90 (+0.2%) | 0.983 | 112/150 (75%, CI 67–81%) |
| | int4 | 21 | 5.4 | 5.26 GB | 8.16 (+3.5%) | 0.904 | 103/150 (69%, CI 61–76%) |

Qwen2.5-1.5B-Instruct (the `medium` model, and the base of Asble's Run 2 adapter) was measured
separately, with and without the adapter: see `RUN_002_REPORT.md`.

## What this shows, and what it does not

* **int8 is close to lossless here** for all four models (top-1 agreement 0.967–0.983, perplexity
  within about 1%) and lowers peak memory by 16–43%.  On this CPU it read prompts 2–6 times more
  slowly than bf16, and it writes more slowly too, except on the tiny smollm2-135m.  These reading
  speeds were measured before int8 and int4 layers read long calls block by block; they have not
  been measured again yet.
* **int4 costs more quality on the small models** (perplexity +13% to +30%) than on qwen3-4b
  (+3.5%).  It writes fastest of the three, but its peak memory was about the same as int8's
  (within 5%), not lower.
* **qwen3-4b is the strongest of the four on these questions** (about 73% against 49% for
  qwen3-0.6b in direct mode).  qwen3-0.6b gains a lot from thinking (11/15), but 15 questions are
  too few to put a number on that gain.
* **deepseek-r1-1.5b answered almost none of the reasoning questions in the form the verifier
  accepts** (1/15 and 0/15).  This measures the answer format as much as the model, and says
  little about its reasoning in general.
* **smollm2-135m is too small for these questions** (20/150 at every precision).
* **For an 8 GB VPS**: qwen3-4b needs about 8.7 GB at bf16, which does not fit; at int8 or int4 it
  peaked at about 5 GB in this benchmark, so it fits under a 6 GB server limit with little room
  for long conversations.  Measure on the VPS itself before relying on it (`asble -m big bench`).
* These are this project's own synthetic questions, short and exact-answer.  They do not measure
  knowledge, writing, coding or safety, and they are not a comparison with any other system.
