# Training guide (for the owner, when you decide to train)

**Two runs have been trained, each approved by the owner for that exact run**: Run 1 pre-trained the
4.5M-parameter `asble-small` from scratch ([RUN_001_REPORT.md](RUN_001_REPORT.md)), and Run 2
fine-tuned a LoRA adapter for Qwen2.5-1.5B-Instruct ([RUN_002_REPORT.md](RUN_002_REPORT.md)). No
tokenizer, full fine-tuning, preference or RL run has started, and no run can start by accident.
This page describes the locks and the deliberate steps an owner-approved run takes. Reading or
following any part of this guide, or giving any ordinary development instruction, is not approval:
approval exists only as the files and flags described below, created by the owner.

## Watching training from `asble` (read-only)

The `asble` command only reads training state; it never starts, resumes or changes a run.

| Command | Shows |
|---|---|
| `asble train status` | the lock, the runs on disk, their approvals and results |
| `asble train monitor RUN` | a run's metrics as they are written |
| `asble train logs RUN` | a run's last metrics |
| `asble train compare` | runs side by side, from their own summaries, and each run's measured results beside the same measurement of the model it started from, read from the evaluation reports that name its checkpoint (no figure is estimated or filled in) |
| `asble train report RUN` | one run's summary, and its report document |
| `asble train start` | refuses: `TRAINING LOCKED: Explicit owner approval is required. No training has been started.` |
| `asble checkpoints list`, `asble checkpoints verify` | checkpoints and their hashes |

Approved runs are prepared and started with `fm train`, as described below.
## The locks

### 1. Five environment flags, all false by default

| Flag | Gates |
|---|---|
| `TRAINING_ENABLED` | pre-training, SFT, preference optimisation, RL |
| `TOKENIZER_TRAINING_ENABLED` | BPE vocabulary training |
| `DATASET_DOWNLOAD_ENABLED` | the explicit dataset downloader |
| `RL_ENABLED` | preference optimisation and RL (in addition to `TRAINING_ENABLED`) |
| `DISTRIBUTED_TRAINING_ENABLED` | any run with more than one process or node |

Only the case-insensitive literal `true` enables a flag; `1`, `yes`, `on` and typos do not.
The flags are read only from the real process environment. `.env` files are never loaded
automatically, so `.env.example` cannot switch anything on. `fm train status` shows the
current values.

### 2. The approval gate (`training/approval.py`)

Every trainer, including the tokenizer trainer, calls `begin_training_run()` before it builds a
model, opens data, creates an optimiser or touches a device. The gate re-checks everything
against the real process state and refuses, printing

```
TRAINING LOCKED: Explicit owner approval is required. No training has been started.
```

followed by every failed check, with exit code 3, unless **all** of these hold:

| # | Check | How it is satisfied |
|---|---|---|
| 1 | no hard lock | `FM_TRAINING_HARD_LOCK` is unset |
| 2 | not under a test harness | not inside pytest, and `FM_TEST_MODE` ≠ `1`: tests can never train |
| 3 | stage flags | the flags in the table above for the stage, plus `DISTRIBUTED_TRAINING_ENABLED` when `world_size` or `num_nodes` > 1 |
| 4 | a dedicated, complete configuration | `template: false`, a `run_id`, an `output_dir` and `max_steps ≥ 1` (except tokenizer runs), a complete hardware budget, `data.train_manifest` set |
| 5 | the dataset manifest exists locally | the file named by `data.train_manifest` |
| 6 | the command-line approval flag | `--i-approve-training` |
| 7 | the run ID confirmed | `--confirm-run-id <run_id>` equal to the config's `run_id` |
| 8 | an owner approval record | see below |
| 9 | a fresh, passing validation report | from `fm train validate` for the same configuration hash and run ID, at most 7 days old and not dated in the future |

A **complete hardware budget** has `device_type` (`cpu`, `cuda` or `mps`), the accelerator
model for `cuda`/`mps`, `max_devices ≥ 1`, `max_nodes ≥ 1`, `max_wall_clock_hours > 0`,
`max_device_hours > 0`, and `max_cost_usd` set (0 is accepted only with
`local_hardware: true`). The trainer stops when the wall-clock or device-hour budget runs out.
It does not track money: `max_cost_usd` is a recorded commitment, not a meter.

The **approval record** is a YAML file with exactly these keys:

```yaml
format_version: 1
approved: true                       # the template starts as false
approved_by: <owner name>
approved_at: "2027-01-15T09:00:00+00:00"
expires_at: "2027-01-22T09:00:00+00:00"   # after approved_at, at most 30 days later, not yet passed
stage: pretraining                   # must equal the run's stage
run_id: <run_id>                     # must equal the config's run_id
config_sha256: <hash>                # the exact configuration (any edit changes it)
hardware_budget_acknowledged: true
dataset_license_acknowledged: true
statement: "I approve pretraining run <run_id> with configuration sha256 <hash>."
```

The statement must match that sentence exactly. Because the record is bound to the
configuration hash, changing any setting (an override included) voids the approval.

### 3. Data authorisation

A dataset is described by a local manifest (`data/manifests.py`). Training refuses a
manifest, in `fm train validate`, in `fm data prepare` and again inside the trainer,
unless the owner has recorded:

* `license.spdx` other than `unknown`, `license.reviewed: true` and `license.reviewed_by`;
* `provenance.authorized_for_training: true` and a non-empty `provenance.source`.

`provenance.contains_personal_data` (`yes` / `no` / `unknown`) records the owner's decision
about personal data, and the code makes sure one is taken:

* `yes` needs `provenance.personal_data_reviewed_by` (who reviewed it); without it, training is
  refused.
* `fm data prepare`, `fm train validate` and the trainer first scan every record of the text
  files (`data/personal_data.py`; conversations and preference pairs through their messages) for
  text shaped like an email address, a phone number, a public IP address, a payment card number
  or an IBAN. If any record has one and the manifest does not say `yes` with a reviewer, they
  stop, before anything is written, and name the records. `fm data personal-data MANIFEST`
  lists them (exit 1 if there are any). The owner then removes them or, if they may be used,
  sets `yes` and `personal_data_reviewed_by`.
* Reports give counts and record ids, never the text that was found. Addresses in the domains
  reserved for examples (example.com and the like) and the fictional 555 phone numbers are not
  flagged. The scan is a heuristic: a record it does not flag can still hold personal data, such
  as a name and a street, so `no` remains the owner's statement.

The scan was run on every dataset in `artifacts/datasets` (about 940,000 records, among them
900,000 synthetic task records full of numbers): it flagged none.

Nothing in this project assumes that data is legally usable for training. These fields record the owner's own
decision; the code does not check licences itself.

### 4. One run at a time (`training/run_lock.py`)

While it trains, a trainer holds `run.lock` in its run directory: its process id (and, on Linux,
the process's start time, so that a reused id is not mistaken for it), the host, the run id and
the configuration's SHA-256. The file is created exclusively, so the same run can never train
twice at once. Before the gate counts a run, the trainer looks for any other active run, next to
its own directory, under `$ASBLE_RUNS_DIR`, `./artifacts/runs` and the repository's
`artifacts/runs`, and refuses while there is one:

```
TRAINING REFUSED: another training run is active: run-004-asble-light-lora (...). One training run at a time.
...
No training has been started.
```

with exit code 3. A run counts as active while a live process holds its lock (or one that cannot
be checked from here: another host, Windows, or an unreadable lock). A lock whose process has
exited is stale and ignored. A run started before run locks existed counts as active while it has
no `training_summary.json` and its `metrics.jsonl` changed in the last ten minutes. When a
trainer stops, however it stops, it writes `run.ended` and removes its lock. `fm train status`
lists the active runs, and `fm train preflight` says when it measures while a run is active (its
times are then slower than the run would see on its own).

### 5. Downloads

Nothing downloads data automatically. `data/download.py` (`download_dataset_file`) is the only
download path. It refuses unless `DATASET_DOWNLOAD_ENABLED=true`, it is not under a test
harness, the caller acknowledges the licence, gives the file's expected SHA-256, the URL is
HTTPS on a caller-supplied host allowlist, and the file fits `max_bytes`. A downloaded file is
still not authorised for training until its manifest says so. There is no CLI command for
downloading, and no web scraping anywhere in the project.

## Stages

`fm train stages` lists them:

| Stage | Objective | Data format | Status |
|---|---|---|---|
| `tokenizer` | BPE merges (HF `tokenizers` BpeTrainer) | text, jsonl | partially implemented: code complete, never run |
| `pretraining` | next-token cross-entropy on packed documents; optional z-loss and MoE auxiliary loss | packed shards, jsonl, text | partially implemented: run end to end only in dry-run tests (no-op optimizer); never with real updates |
| `sft` | cross-entropy on assistant tokens only, using the chat-template mask | conversations | partially implemented: code complete, never run |
| `preference` | DPO against a frozen copy of the starting policy (needs `resume_from`) | preferences | partially implemented: code complete, never run |
| `rl` | online RL | conversations | **interface only**: a PPO-style clipped loss exists, but there are no rollouts, rewards or value model, and the trainer refuses this stage |

"Partially implemented" here means the code is complete and its components are unit-tested on synthetic tensors:
losses, label masks, learning-rate schedules, optimiser parameter groups, batching, sharding and
checkpoint layout. Two stages have run with real updates: pre-training (Run 1, a tiny model) and
LoRA fine-tuning (Run 2). Full SFT and preference optimisation have run only in dry-run tests that
replace the optimizer with a no-op and check that the weights stay identical. Expect to debug their
first real run on a tiny model before anything larger.

Trainer features: AdamW with decoupled weight decay on weight matrices (embeddings included)
and none on norms, biases, gains or routing biases; cosine, linear, constant or warmup-stable-decay schedules; bf16/fp16 autocast
(fp16 with a gradient scaler, CUDA only); gradient accumulation and clipping; skipping
non-finite steps (it stops after `max_nonfinite_steps` in a row); periodic evaluation
(perplexity on a validation manifest); checkpoints with optimiser and RNG state and
`keep_last` rotation; resume, which fast-forwards the data stream and counts time budgets
across restarts. The step-0 weights are kept as the protected `original` checkpoint and the
lowest validation loss as the protected `best`; rotation never removes either. Packed token
shards are reshuffled every epoch; text, jsonl, conversation and preference records can be
shuffled with `data.shuffle_buffer`, and several manifests mixed by weight with
`data.mixture`. `data.pad_to_multiple_of` right-pads each batch of records to a multiple of that many
tokens. The padding is masked out of the loss, so the loss is unchanged; on CPU, a few
repeated shapes run faster than many distinct lengths. A health monitor logs metrics to `metrics.jsonl` and warnings (non-finite
loss, exploding or vanishing gradients, loss spikes) to `warnings.jsonl`. Wall-clock,
device-hour and memory budgets, out-of-memory errors and data errors stop the run with a
checkpoint, as do `fm train stop` and SIGINT/SIGTERM. Distributed DDP/FSDP2 wrappers exist
but have never run.
Checkpoints are labelled `trained` only by a completed approved run, with its training record.
A starting checkpoint (`resume_from`) above 2 billion parameters, such as the max profile's
qwen3-4b, is refused unless the configuration says `allow_large_model: true`. Because the
approval names the configuration's sha256, it covers that choice; unset, the field is left out of
the hash, so earlier configurations and their approvals are unchanged. `fm train validate`
reports a missing setting before a launch.

## Step by step: a future run

Every step is a deliberate owner action; none of it runs automatically.

1. **Choose hardware and a model size.** Size the run with
   `python scripts/count_parameters.py` and the estimates printed by `fm train validate`.
   These are analytic, not measured. Then measure on the real data and hardware, without
   training (forward and backward passes only, no optimizer, nothing saved):
   ```bash
   fm train preflight --config runs/my-run.yaml --micro-batches 8 --out runs/my-run.preflight.json
   ```
   It times the passes on the run's first micro-batches. For memory it also passes the
   training set's two largest micro-batches (`--longest N`; one pass over the data finds them),
   and on Linux it resets the peak mark once the model has loaded. `peak_rss_gib_before_passes`
   is then the loading's peak, `peak_rss_gib_during_passes` the passes' own, and
   `estimated_training_rss_gib` the larger of the loading's peak and the passes' peak plus
   AdamW's state and the gradients. It checks that no weight changed with a SHA-256 of every
   weight. A long run holds somewhat more than its passes: Run 4's preflight (one thread)
   estimates 3.50 GiB, and the run (four threads) peaked at 3.86 GiB. The same measurement made
   by a script for Run 5 gave 10.3 GiB for the passes; the run peaked at 10.84 GiB. Leave at
   least 15% of the memory to spare.
   Start with `debug`, `small` or `research`.
2. **Prepare data you are allowed to use.** Put the files locally, then create a manifest
   skeleton:
   ```bash
   fm data create-manifest --name my-corpus --out data/my-corpus/manifest.yaml data/my-corpus/*.jsonl
   ```
   Review the licence and provenance and edit the manifest by hand. Check it:
   ```bash
   fm data validate data/my-corpus/manifest.yaml --verify-hashes
   ```
   The manifest records each file's SHA-256, and an approved run checks every training and
   validation file against it before it loads a model: a file changed after the review is
   refused, so create the manifest again after changing the data, and review it again. The run
   writes the names, versions and hashes of its data to `datasets.json` in its folder, and
   `asble train status` names them. A run that stopped can be resumed only on the same data,
   because it continues its fixed order of examples where it stopped; to train on new data,
   start a new run.
   Write a data card for the dataset: one Markdown page with its licence, provenance and review,
   counts read from the files, the hash check and the personal-data scan (it quotes no record):
   ```bash
   fm data card data/my-corpus/manifest.yaml --out data/my-corpus/DATA_CARD.md
   ```
   The cards of the datasets this project trained on are in [data_cards](data_cards/README.md).
3. **Check that no evaluation example is in it.** `fm data overlap` reads the training files and
   the evaluation sets, and lists every evaluation example a training record contains. It exits
   1 if it finds one:
   ```bash
   fm data overlap data/my-corpus/*.jsonl --eval-set data/my-eval/test.jsonl --out reports/overlap.json
   ```
   **Optionally tokenise into shards.** This filters, deduplicates, splits and tokenises the
   whole dataset. With `--eval-set` it also leaves out the records that contain an evaluation
   example, and counts them in the report:
   ```bash
   fm data prepare data/my-corpus/manifest.yaml --tokenizer byte_level --out data/my-corpus/prepared \
     --eval-set data/my-eval/test.jsonl --confirm
   ```
4. **Write a dedicated run configuration.** Copy a template from `configs/training/`
   (`pretraining`, `sft`, `preference`, `tokenizer`) to a new file, then set `template: false`,
   `run_id`, `output_dir`, `max_steps`, the hardware budget and `data.train_manifest`.
5. **Validate** (static checks: config, model build on the meta device, data, budget; it never
   trains):
   ```bash
   fm train validate --config runs/my-run.yaml --out runs/my-run.validation.json
   ```
6. **Write and sign the approval record.**
   ```bash
   fm train approval-template --config runs/my-run.yaml --out runs/my-run.approval.yaml
   ```
   The template is non-approving (`approved: false`). Fill it in by hand as described above.
7. **Run**, with the flags set in that shell only:
   ```bash
   TRAINING_ENABLED=true fm train run --config runs/my-run.yaml --i-approve-training --confirm-run-id <run_id> --approval runs/my-run.approval.yaml --validation-report runs/my-run.validation.json
   ```
   Tokenizer runs use `fm tokenizer train` with the same flags and `TOKENIZER_TRAINING_ENABLED=true`.
   Watch with `fm train monitor --output-dir <output_dir>`. Stop gracefully with
   `fm train stop --output-dir <output_dir>` or one Ctrl-C; rerun the same command to resume.
8. **Evaluate before describing the model as anything.** See [EVALUATION.md](EVALUATION.md).
   Update [MODEL_CARD.md](MODEL_CARD.md) with what was actually measured.

## Not implemented

Online RL (rollouts, reward models, verifiers); sequence, tensor, pipeline and expert
parallelism; streaming deduplication at scale (the near-duplicate index is in memory); data
mixing schedules (weights that change during a run); cost metering. See [ROADMAP.md](ROADMAP.md).
