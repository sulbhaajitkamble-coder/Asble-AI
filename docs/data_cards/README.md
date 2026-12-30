# Data cards

One card per dataset manifest: what the data is, where it came from, under which licence, who
reviewed it, whether it may be used for training, and what it holds. The licence, provenance and
review fields are the manifest's own words; the counts were read from the files, every file was
checked against the SHA-256 its manifest records, and the automatic personal-data scan was run.
A card quotes no record.

The data files themselves are not in this repository (the `artifacts/` folder is not tracked by
git). A card records the SHA-256 of each file, so a copy can be checked against it:
`fm data validate MANIFEST --verify-hashes`. The replay files that the chat datasets include
(a base model's own replies to general prompts) have no manifest of their own; each chat card
lists them with their hashes under "How it was made".

Make or refresh a card with:

```bash
fm data card artifacts/datasets/NAME/train.manifest.yaml --out docs/data_cards/NAME.train.md --force
```

| Dataset | Records | Authorized for training | Used by |
|---|---:|---|---|
| [asble-chat-tasks-train (v1-seed2026)](asble-run2-chat-v1-seed2026.train.md) | 11,442 | yes | Run 2 (PRO, Qwen2.5-1.5B-Instruct + LoRA; its adapter is the published one) |
| [asble-chat-tasks-validation (v1-seed2026)](asble-run2-chat-v1-seed2026.validation.md) | 286 | yes | Run 2 |
| [asble-chat-tasks-train (v1-seed2027)](asble-run3-chat-v1-seed2027.train.md) | 8,952 | yes | Run 3 (PRO, Qwen2.5-1.5B-Instruct + LoRA; not published) |
| [asble-chat-tasks-validation (v1-seed2027)](asble-run3-chat-v1-seed2027.validation.md) | 318 | yes | Run 3 |
| [asble-chat-tasks-train (v1-seed2028)](asble-run4-light-chat-v1-seed2028.train.md) | 9,738 | yes | Run 4 (LIGHT, Qwen3-0.6B + LoRA) |
| [asble-chat-tasks-validation (v1-seed2028)](asble-run4-light-chat-v1-seed2028.validation.md) | 319 | yes | Run 4 |
| [asble-chat-tasks-train (v1-seed2029)](asble-run5-max-chat-v1-seed2029.train.md) | 3,148 | yes | Run 5 (MAX, Qwen3-4B-Instruct-2507 + LoRA) |
| [asble-chat-tasks-validation (v1-seed2029)](asble-run5-max-chat-v1-seed2029.validation.md) | 350 | yes | Run 5 |
| [synthetic-verifiable-test (v1-seed1234)](synthetic-verifiable-v1-seed1234.test.md) | 4,500 | no | the held-out test set of the task evaluations (`fm eval tasks --test`); never trained on |
| [synthetic-verifiable-train (v1-seed1234)](synthetic-verifiable-v1-seed1234.train.md) | 900,000 | yes | Run 1 (the small model trained from scratch) |
| [synthetic-verifiable-validation (v1-seed1234)](synthetic-verifiable-v1-seed1234.validation.md) | 3,000 | yes | Run 1 |

Every card above was made on 2026-12-28; every file matched its manifest's SHA-256 and the
personal-data scan flagged no record.
