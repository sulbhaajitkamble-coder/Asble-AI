# Asble Run 2 LoRA adapter for Qwen2.5-1.5B-Instruct (step 260)

This branch holds only one trained file and its description. The code is on
[`main`](https://github.com/sulbhaajitkamble-coder/Asble-AI).

It is a LoRA adapter for **Qwen2.5-1.5B-Instruct** (revision `989aa79`), the `medium` model of
the `asble` terminal chat.

* **Trained by:** this project, in Run 2, on a 4-core CPU.
* **Data:** all made locally:
  * worked solutions and direct answers for 15 synthetic tasks;
  * conversations about its identity;
  * the base model's own replies to general prompts.
* **Size:** 16.4 million parameters (rank 16). The base weights are unchanged.

## Measured

On the held-out synthetic tasks, with the same questions and settings as the base model's
baseline:

| Format | Questions | Base model | With this adapter |
|---|---|---|---|
| Direct answer | 750 | 61.1% | 70.7% |
| Step by step | 300 | 78.0% | 93.3% |

* No drift was found on 46 held-out general prompts.
* The gains are on the kinds of tasks it was trained on. They do not show a general gain in
  ability.
* In chat spot checks it can still invent details about itself and get arithmetic wrong.

The full report is
[docs/RUN_002_REPORT.md](https://github.com/sulbhaajitkamble-coder/Asble-AI/blob/main/docs/RUN_002_REPORT.md).

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `adapter.safetensors` | 65,626,272 | `4663d09d9794fd7a45b17f445678fba04109276d797c843fa5842aa0a95421f6` |
| `adapter_config.json` | 4,553 | `a0d15301daf366a4e03fdf6e718402443b403a48ae5e6287db8936eee9fa8884` |

It loads only on the full-precision (bf16) `medium` model whose weights have SHA-256
`2f632b7c4e04e072ec67c914080bf9dc3232147368465cd3e0406b9f012faa14`. That is what
`asble pull medium` produces in bf16. It cannot be applied to int8 or int4 copies.

## Install

`asble pull medium` and the installers download it and check both hashes. `asble --no-adapter`
answers without it.

## Licence

Apache-2.0, like its base model (see `LICENSE`). Qwen2.5-1.5B-Instruct was trained by the Qwen
team (Alibaba Cloud) and is published under Apache-2.0.
