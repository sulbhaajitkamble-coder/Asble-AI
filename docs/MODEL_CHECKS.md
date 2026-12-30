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

## On a CPU without native bf16 math

After a container restart on 2026-12-25 this project ran on an Intel Xeon @ 2.80 GHz with
AVX-512F and AVX-512 VNNI but neither AVX-512 BF16 nor AMX. The figures above were measured on
the earlier CPU, which had AMX. These were measured with **one thread** while another job used
the other three cores, so they compare paths with each other. They are not this CPU's full
speed.

One bf16 weight of qwen3-4b's up projection (9,728 × 2,560) against its int8 copy, in
milliseconds per product:

| Tokens per call | PyTorch bf16 | int8 kernel |
|---:|---:|---:|
| 1 | 9.4 | 6.3 |
| 8 | 32.6 | 13.0 |
| 16 | 46.8 | 19.4 |
| 64 | 145.5 | 102.8 |

qwen3-4b's fused gate and up projection (19,456 × 2,560), PyTorch's bf16 product against
float32 blocks (a separate run), in milliseconds:

| Tokens per call | PyTorch bf16 | float32 blocks |
|---:|---:|---:|
| 16 | 90.4 | 104.8 |
| 32 | 153.6 | 119.7 |
| 128 | 570.8 | 177.1 |
| 512 | 2,226 | 581 |

The gradient to the input (training) behaves the same way: at 512 tokens it took 2,321 ms in
bf16 and 620 ms in float32 blocks. Each float32-block result is the exact product rounded once
to bf16 (relative error 1.7·10⁻³, bf16's rounding).

qwen3-0.6b, reading 256 tokens and then writing, one thread:

| Copy | Reading, tokens/s | Writing, tokens/s |
|---|---:|---:|
| bf16, PyTorch's bf16 products (`asble bench`) | 24.8 | 3.9 |
| bf16, float32 blocks (`asble bench`) | 65.3 | 3.1 |
| bf16, float32 blocks (a script, two runs) | 62.3–69.6 | 3.2–3.4 |
| int8 copy made in memory, float32 blocks (the same script) | 55.9–59.6 | 4.1–4.2 |

Writing (one token per call) takes the same bf16 path in both bf16 rows, so the float32 blocks do
not cause the gap between 3.9 and 3.1. The other job's load varied during these runs. On this CPU float32 blocks read 2.6 times faster than
PyTorch's bf16 products. The int8 copy wrote about 25% faster than bf16 and read about 87% as
fast. qwen3-0.6b's output layer shares the embedding weights and stays bf16, so it is not part
of the int8 copy. Measuring at four threads on an idle CPU, and on qwen3-4b, is still to do.

## int4 holds its weights once

PyTorch's int4 kernel reads its own packed copy of each weight, built when the model loads.  Until
25 December the copy stored in the file stayed in memory too, because reading a prompt (the block
products) used it, so int4 held its weights twice.  Now the block products decode the packed copy,
after loading checked that this decoding gives back every stored code, and the memory of the stored
copy is given back.

Measured on qwen3-0.6b on the CPU without AMX, the way `asble bench` measures (a 512-token prompt,
then 64 tokens), with one thread while another job used the other three cores, twice each:

| copy | peak memory (RSS) |
|---|---:|
| int8 | 1.31 GB, 1.31 GB |
| int4, both copies (before) | 1.36 GB, 1.36 GB |
| int4, one copy | 1.15 GB, 1.15 GB |

The packed copy cost 0–5% more time in prompt-sized block products (128 tokens through layers of
9,728 × 2,560, 2,560 × 9,728 and 6,144 × 2,560, CPU time), and the check made preparing a layer
8–25% slower; loading qwen3-0.6b took 4.2 s against 4.3 s.  The qwen3-4b figures in the table
above were measured with both copies.

### qwen3-4b again, 28 December

Measured the same way (`asble bench -m <copy>`: a 512-token prompt, then 64 tokens, greedy), four
threads, nothing else running, on this container's CPU at the time: Intel Xeon @ 2.10 GHz with
AMX units (`amx_bf16`, `amx_int8`).  bf16 products were PyTorch's own (`FM_BF16_MATH=native`,
which `auto` also picks on a CPU with AMX).  The int8 and int4 copies were made from the imported
bf16 weights with the same function `asble pull --precision` uses.

| qwen3-4b | peak memory (RSS) | the server's estimate | reading tok/s | writing tok/s |
|---|---:|---:|---:|---:|
| bf16 | 8.66 GB | 8.86 GB | 118 | 4.6 |
| int8 | 5.08 GB | 5.23 GB | 30.5 | 4.2 |
| int4, one copy | 3.39 GB | 3.64 GB | 28.4 | 6.3 |
| int4, both copies (23 December, table above) | 5.26 GB | | 21 | 5.4 |

int4 now needs a third less memory than int8 and 39% of bf16's, and it still writes fastest.  The
server's estimate (what it loads a model by, for 8,192 tokens of history) was above the measured
peak for every copy.  On this CPU bf16 read prompts about four times faster than int8 and int4
(for long calls, int8 and int4 layers dequantize their weights one block at a time).  Every speed
here is higher than in the 23 December table (bf16 reading 118 against 43 tokens/s); other work
ran during part of that measurement and the engine has changed since, so the two tables' speeds
are not comparable.  A CPU without AMX was not measured again.  With the Run 5 adapter the peaks
were 0.08–0.12 GB higher and the writing speeds 12–14% lower (see
[RUN_005_REPORT.md](RUN_005_REPORT.md)).

## What this shows, and what it does not

* **int8 is close to lossless here** for all four models (top-1 agreement 0.967–0.983, perplexity
  within about 1%) and lowers peak memory by 16–43%.  On this CPU it read prompts 2–6 times more
  slowly than bf16, and it writes more slowly too, except on the tiny smollm2-135m.  These reading
  speeds were measured before int8 and int4 layers read long calls block by block; they have not
  been measured again yet.
* **int4 costs more quality on the small models** (perplexity +13% to +30%) than on qwen3-4b
  (+3.5%).  It writes fastest of the three, but its peak memory was about the same as int8's
  (within 5%), not lower.  It held its weights twice then; it now holds them once, and its peak
  fell below int8's: on qwen3-4b 3.39 GB against 5.08 GB (see "int4 holds its weights once" below).
* **qwen3-4b is the strongest of the four on these questions** (about 73% against 49% for
  qwen3-0.6b in direct mode).  qwen3-0.6b gains a lot from thinking (11/15), but 15 questions are
  too few to put a number on that gain.
* **deepseek-r1-1.5b answered almost none of the reasoning questions in the form the verifier
  accepts** (1/15 and 0/15).  This measures the answer format as much as the model, and says
  little about its reasoning in general.
* **smollm2-135m is too small for these questions** (20/150 at every precision).
* **For an 8 GB VPS**: qwen3-4b needs about 8.7 GB at bf16, which does not fit; at int8 or int4 it
  peaked at about 5 GB in this benchmark when int4 still held its weights twice.  Measured again
  on 28 December, int8 peaked at 5.1 GB and int4 at 3.4 GB, so int4 leaves room under a 6 GB
  server limit for longer conversations and other programs.  Measure on the VPS itself before
  relying on it (`asble -m big bench`).
* These are this project's own synthetic questions, short and exact-answer.  They do not measure
  knowledge, writing, coding or safety, and they are not a comparison with any other system.
