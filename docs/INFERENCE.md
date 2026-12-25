# Inference and serving

The inference stack is implemented and tested, **but no trained checkpoint exists.** Everything
on this page runs today only with randomly initialised weights, whose output is noise. Every
result is labelled with its `weights_status` (`random_init` here) and a warning.

## Loading a model

| Source | How | Label |
|---|---|---|
| A local checkpoint directory | `InferenceRuntime.from_checkpoint(path)`, `fm generate --checkpoint DIR`, `fm serve --checkpoint DIR` | whatever the checkpoint records (`trained` only together with a training record) |
| Random weights, for development | `InferenceRuntime.random_init("debug")`, `fm generate --random-init --model-config debug`, `fm serve --random-init` | `random_init`, with an **UNTRAINED MODEL** banner and API warnings |

Nothing is downloaded: there are no pretrained weights to fetch, and remote locations
(`https://`, `s3://`, `hf:`, hub identifiers) are refused with `UnsafeOperationError`.

### Checkpoint format and loading checks (`runtime/model_loader.py`)

```
<checkpoint>/
  config.yaml      model architecture
  metadata.json    weights status, SHA-256 of weights and config, provenance, tokenizer fingerprint
  model.pt         state dict (or model.safetensors when that package is installed)
  tokenizer/       the tokenizer the model was used with
```

Loading refuses, with a `CheckpointError` that names the problem, when: the directory or a
required file is missing; `config.yaml` differs from the configuration recorded in the
metadata; the weights file is missing, outside the checkpoint directory, or has no recorded
hash or a different hash; the file is not a plain state dict (it is read with
`torch.load(weights_only=True)`, so pickled code never runs); tensors are missing or do not
fit the architecture; or the stored tokenizer does not match its fingerprint. The model is
built on the meta device and the loaded tensors are assigned (memory-mapped where possible),
so no throwaway random initialisation is allocated. Models above the 2B-parameter safety
threshold, or larger than the free memory, are refused before allocation.

## Generation (`generation/`)

`GenerationEngine` runs batched, KV-cached decoding with left padding.

| Setting (`GenerationConfig`) | Default | Notes |
|---|---|---|
| `max_new_tokens`, `min_new_tokens` | 128, 0 | `min_new_tokens` suppresses stop tokens until reached |
| `do_sample` | true | false means greedy |
| `temperature`, `top_k`, `top_p`, `min_p` | 1.0, 0 (off), 1.0 (off), 0.0 (off) | applied in that order after penalties |
| `repetition_penalty` | 1.0 | divides positive and multiplies negative logits of tokens already seen |
| `presence_penalty`, `frequency_penalty` | 0.0 | additive, counted over generated tokens |
| `stop_sequences`, `stop_token_ids`, `stop_on_eos` | none, none, true | stop text never appears in the output, even while streaming |
| `seed` | random | each row has its own generator, so a request's samples do not depend on its batch neighbours |
| `skip_special_tokens` | true | when decoding the output text |
| `return_logprobs` | false | log-probabilities of the chosen tokens |
| `max_time_seconds` | none | wall-clock limit per request |
| `json_object` | false | JSON output mode: the answer can only be one JSON object (below); may differ between rows |

Finish reasons: `stop` (EOS, a stop token, a stop sequence, or in JSON mode the closing of the object),
`length` (`max_new_tokens`),
`context_length` (the model's `max_seq_len` was reached first) and `time_limit`. The results
report prompt and completion token counts.

Engine options (`EngineOptions`): `cache` (`dynamic` or a pre-allocated `static` cache),
`max_batch_size`, and `memory_safety_fraction`. Before decoding, the engine estimates the KV
cache for the batch and refuses with `ResourceLimitError` if it would exceed that fraction of
the free device memory.

**Memory errors.** An out-of-memory error during a forward pass (CUDA OOM, a CPU allocator
failure or a Python `MemoryError`) closes the decoding session and is raised as
`GenerationMemoryError` ("reduce the batch size, prompt length or max_new_tokens"). The
engine stays usable afterwards, and the API answers 503 `out_of_memory`. Tests simulate this
on the `debug` model.

**JSON output mode** (`generation/json_mode.py`). A byte-level checker follows the JSON grammar
(RFC 8259) as the answer grows. After the sampling filters, only tokens that keep the text the start
of a JSON object can be chosen, and the answer ends (`stop`, detail `json_object_complete`) as soon as
the object closes. The check is lazy: it tries tokens in order of likelihood. Greedy decoding takes the
first that fits; sampling keeps those of the 64 most likely that fit. When none of the tokens left by
the filters fits, the model's own ranking decides, read in blocks of 1,024. Special tokens, stop tokens
and every added token of a pretrained vocabulary never fit. Added tokens include the `<think>` and
`<tool_call>` markers, which Qwen does not mark special. Strings must be valid UTF-8 and nesting is
limited to 32 levels. Whitespace outside strings is limited to 8 characters in a row, plus 4 for each
open bracket. The mode guarantees the form, never the content.

**Streaming.** `engine.stream()` yields text deltas that never contain a partial UTF-8
character or any part of a stop sequence. Their concatenation equals the non-streaming
output, and the streamed token IDs equal `generate()`'s.

**Batching.** Within one call the engine decodes a batch together. `runtime/batching.py` adds
`BatchScheduler`, a queue that groups compatible requests from several threads (same
sampling settings) into batches. It is tested, but **the API server does not use it yet**:
the server runs one generation at a time behind a lock, which keeps memory use predictable
on small machines.

## Command line

```bash
fm generate --random-init --model-config debug --max-new-tokens 32 --temperature 0.8 --top-p 0.9 --seed 1 "Hello"
```

```bash
fm generate --random-init --model-config debug --chat --stream "Hello"
```

`--json` prints the result with its metadata; `--greedy`, `--top-k`,
`--repetition-penalty` and `--stop` are available; `--checkpoint DIR` loads a local
checkpoint instead of random weights.

### A merged adapter copy

A LoRA adapter applied at run time is exact, but every adapted layer does two extra small matrix
products per token. `fm checkpoint merge-adapter` writes a **new** checkpoint with the adapter's
update added to a copy of the weights (W + scaling · B · A):

```bash
fm checkpoint merge-adapter BASE_CHECKPOINT ADAPTER_DIR NEW_DIR --precision bf16
```

* The adapter must be trained, and trained on exactly these weights (the same SHA-256). An adapter
  made on another precision of the same model, or on a quantized copy, is refused: it would be
  merged into weights it was not trained on.
* The base checkpoint and the adapter are only read (the weights are mapped copy-on-write), and
  `NEW_DIR` must be new or empty. A failed merge leaves no files.
* `--precision int8` or `int4` stores the merged linear layers quantized, which approximates their
  values; the default keeps the base's bf16. `--allow-large-model` is needed above 2 billion
  parameters.
* The copy keeps the base's weights status and names both makers: the publisher's weights and this
  project's adapter (its run and steps), never "trained by this project". In the `asble` store it is
  a model of its own, named by its folder, and an adapter for the base never applies to it again.

On tiny test models the copy gives the adapted answers exactly in float32 and within rounding in bf16.
A merged copy of a real model has not been evaluated against its unmerged adapter or timed yet.

## Local API server (`serving/`)

```bash
fm serve --random-init --model-config debug
```

The server binds to `127.0.0.1:8000` by default (`configs/serving/default.yaml`).

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /health` | open (Host check applies) | liveness and the weights label |
| `GET /v1/models` | key when required | the served model, id `asble-<profile>` (for example `asble-small`), with `fm_metadata`. Requests may name it by that id or as `Asble`; any other name gets 404 `model_not_found` |
| `GET /v1/status` | key when required | runtime status, weights label and limits |
| `POST /v1/tokenize`, `POST /v1/detokenize` | key when required | tokenizer access |
| `POST /v1/completions` | key when required | text completion; `stream: true` for server-sent events |
| `POST /v1/chat/completions` | key when required | chat over the template in [TOKENIZER.md](TOKENIZER.md); streaming supported |

The request and response shapes follow the widely used OpenAI-style JSON layout, so
existing HTTP clients can talk to it. This compatibility is only in the JSON shape: no
external API is called. Responses carry
`fm_metadata: {weights_status, weights_trained, warning, model_loaded}`. Errors use
`{"error": {"message", "type", "code"}}`.

Supported request fields: `model`, `max_tokens` (`max_completion_tokens` for chat),
`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`,
`frequency_penalty`, `stop` (up to 16 sequences), `seed`, `stream`, and for chat
`response_format: {"type": "json_object"}` (JSON output mode, below).
Any other field is rejected with 400 `unsupported_parameter`, never silently ignored. That
includes `n` ≠ 1, `logprobs`, `logit_bias`, `echo`, `best_of` > 1, `suffix`,
`response_format` other than text or `json_object`, `stream_options`, **`tools`**, `tool_choice` other than
`none` or `auto`, and unknown or misspelt names such as `max_new_tokens`. Accepted without
effect: `user`, `metadata`, `store`, `service_tier` and `parallel_tool_calls`, which on hosted
services only label, store or route requests. A field sent as `null` counts as not sent.
Inside `messages`, keys other than `role`, `content`, `name`, `tool_calls` and `tool_call_id`
are ignored, so assistant messages from other OpenAI-style servers can be sent back as
history; content parts other than text are rejected. This single-model server refuses `tools`:
the Asble server (`asble server start`) describes tools to the models trained to call them and
returns their calls, never running one ([API_GUIDE.md](API_GUIDE.md#tools)). An untrained
model also could not produce meaningful tool calls.

Limits and protections (all configurable): request size (1 MiB), prompt length
(100,000 characters and the model's context), `max_tokens` cap (1024), number of prompts
per request (8) and of messages (256), concurrent requests (8, then 429), a wall-clock limit
per generation (120 s), a model-busy timeout, input validation (rejects NUL characters, lone
surrogates and oversized input), and secret redaction in plain and streamed output. See
[SECURITY.md](SECURITY.md) for authentication, Host-header checks, CORS and headers.

## Performance helpers (`runtime/optimization.py`)

All opt-in: `maybe_compile` (`torch.compile`; not exercised by the tests, and KV-cache
bookkeeping causes graph breaks during decoding), `profile_forward` (`torch.profiler`
table), `memory_report`, and `measure_decode_throughput`, a micro-benchmark of the
decoding loop's speed on this machine. That figure says nothing about output quality. No
throughput figures are published here.

## Limitations

* No trained checkpoint, so no meaningful output.
* No speculative decoding, beam search, prefix caching or paged KV memory.
* The server serialises generation; the batch scheduler is not yet connected.
* No tool calling through this single-model server (the Asble server has it).
* No tested long-context operation: the configured maximum context lengths are design
  targets.
