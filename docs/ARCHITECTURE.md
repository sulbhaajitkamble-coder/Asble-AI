# Architecture and repository structure

This document describes how the codebase is organised and why. The neural network itself is
described in [MODEL_DESIGN.md](MODEL_DESIGN.md).

## Design principles

1. **Nothing trains, downloads or allocates a large model as a side effect.** Importing a
   module, running the tests, starting the CLI or building a model never starts training.
   Training code runs only through one gate (`training/approval.py`), which refuses by
   default ([TRAINING_GUIDE.md](TRAINING_GUIDE.md)).
2. **Honest labels.** Every model and checkpoint carries a `weights_status`: `random_init`,
   `synthetic_test`, `trained` or `unknown`. The CLI, the API (`fm_metadata`) and the
   checkpoint metadata show it, and untrained output always carries a warning.
3. **A torch-free core.** Configs, flags, parameter and memory estimates, the byte-level
   tokenizer, the approval gate and the data manifests import without PyTorch. Packages
   expose their heavy members lazily (module-level `__getattr__`), so `import
   foundation_model` stays cheap and works on machines without torch.
4. **Strict configuration.** Configs are dataclasses loaded from YAML with `extends:`
   inheritance and `a.b.c=value` overrides. Unknown keys, wrong types and inconsistent values
   (for example `num_heads` not divisible by `num_kv_heads`) are errors, never silently
   ignored.
5. **Named, swappable components.** Attention backends, normalisation layers and tokenizer
   types are looked up by name in small `Registry` objects, so a new variant is one
   decorated function or class. Feed-forward types (SwiGLU, GeGLU, ReGLU, MLP) are chosen by
   one factory, `build_feedforward`.
6. **Secure defaults.** The server binds to loopback, checks the `Host` header, limits sizes
   and concurrency, and needs an API key once it is reachable from other hosts. Tools are
   denied unless allowlisted. Checkpoints load with `weights_only=True` after hash checks.

## Layers

```mermaid
flowchart BT
    core["core: config, flags, errors, metadata,<br/>estimates, device, precision, init"]
    tok["tokenizer"]
    arch["architecture"]
    gen["generation"]
    conv["conversation"]
    tools["tools"]
    retr["retrieval"]
    safety["safety"]
    data["data"]
    rt["runtime"]
    eval["evaluation"]
    train["training (locked)"]
    serve["serving"]
    cli["cli (fm)"]
    tok --> core
    arch --> core
    gen --> arch
    gen --> tok
    conv --> tok
    tools --> core
    retr --> core
    safety --> core
    data --> tok
    rt --> gen
    rt --> conv
    eval --> arch
    eval --> tok
    train --> arch
    train --> data
    serve --> rt
    serve --> safety
    cli --> serve
    cli --> train
    cli --> eval
```

Arrows point from a package to the packages it imports. `core` imports nothing else in the
project.

## Request path (inference)

```mermaid
sequenceDiagram
    participant C as Client (CLI / HTTP)
    participant S as serving.app
    participant R as runtime.InferenceRuntime
    participant E as generation.GenerationEngine
    participant M as architecture.FoundationLM
    C->>S: POST /v1/chat/completions
    S->>S: Host check, size limit, auth, schema validation, input validation
    S->>R: chat(messages, GenerationConfig)
    R->>R: chat template + ContextManager (fit to context window)
    R->>E: generate / stream(prompt ids)
    loop each new token
        E->>M: forward(last token, KV cache)
        M-->>E: logits
        E->>E: processors (penalties, temperature, top-k/p, min-p) -> sample -> stop checks
    end
    E-->>R: tokens, finish reason, usage
    R-->>S: text + weights_status
    S->>S: output validation / streaming redaction of secrets
    S-->>C: JSON or SSE, with fm_metadata.weights_status
```

## Packages

| Package | Responsibility | Main modules |
|---|---|---|
| `core` | configuration, safety flags, error types, weight labels, analytic parameter/memory estimates, device detection, precision policy, initialisation | `config.py`, `flags.py`, `errors.py`, `identity.py` (the model name, Asble), `metadata.py`, `estimates.py`, `device.py`, `precision.py`, `initialization.py`, `registry.py` |
| `architecture` | the Transformer: attention (MHA/GQA/MQA, local/global, QK-norm, softcap), KV caches, RoPE and its scaling, RMSNorm/LayerNorm, gated MLPs, MoE (router, experts, balancing), decoder block, model, output head | `attention/*`, `positional/*`, `normalization/*`, `feedforward/*`, `experts/*`, `layers/*`, `model/*`, `embeddings.py` |
| `tokenizer` | tokenizer interface, byte-level tokenizer, BPE tokenizer (HF `tokenizers` backend), special tokens, normaliser, pre-tokeniser, post-processor, streaming decoder, registry, trainer (locked) | `interface.py`, `byte_level.py`, `bpe.py`, `special_tokens.py`, `tokenizer_trainer.py` |
| `generation` | generation config, logits processors, sampling, stopping, incremental streaming, the decoding engine | `engine.py`, `processors.py`, `sampling.py`, `stopping.py`, `streaming.py` |
| `runtime` | safe checkpoint loading, the inference runtime used by the CLI and API, a batching scheduler, optional compile/profiling/throughput helpers | `model_loader.py`, `inference.py`, `batching.py`, `optimization.py` |
| `conversation` | messages and roles, chat template with assistant-token masks, history, context-window fitting | `messages.py`, `templates.py`, `history.py`, `context_manager.py` |
| `tools` | tool specs with JSON-schema arguments, registry, allowlist/approval policy, dispatcher with timeouts, built-in tools (calculator, time, text statistics, document search) | `schemas.py`, `registry.py`, `permissions.py`, `dispatcher.py`, `builtin.py` |
| `retrieval` | local document loading and chunking, BM25, hashing embedder, vector and hybrid retrieval, RAG context with citations and citation checks | `documents.py`, `index.py`, `rag.py` |
| `safety` | input validation (type, size, lone surrogates, control characters), output validation (secrets, PII), redaction, streaming redaction, and prompt-injection heuristics (a library function, not applied automatically) | `validators.py` |
| `multimodal` | interfaces only: modality protocol, refusing placeholder encoder, projector and embedding-splice tensor code | `interfaces.py`, `projector.py` |
| `data` | dataset manifests with licence and provenance, local readers, record validation, quality filters, exact and MinHash dedup, contamination checks, packing into token shards, splits, a gated downloader | `manifests.py`, `readers.py`, `filtering.py`, `deduplication.py`, `contamination.py`, `packing.py`, `pipeline.py`, `download.py` |
| `training` | approval gate, run configs, pre-run validation report, trainer for pre-training/SFT/DPO, losses, optimizer and schedules, mixed precision, distributed context, checkpoints, stage registry, CLI | `approval.py`, `config.py`, `validation.py`, `trainer.py`, `loss.py`, `optimizer.py`, `scheduler.py`, `checkpointing.py`, `cli.py` |
| `evaluation` | perplexity (strided), multiple-choice and generation tasks, answer extraction, tokenizer metrics, bootstrap statistics, reports that never contain unexecuted results | `perplexity.py`, `benchmarks.py`, `tokenizer_eval.py`, `statistics.py`, `report.py` |
| `serving` | server settings, request/response schemas, the FastAPI app (auth, limits, SSE streaming), a uvicorn launcher | `settings.py`, `schemas.py`, `app.py`, `server.py` |

## Error types

All project errors derive from `FoundationModelError` and also from the closest built-in
exception, so callers can catch either: `ConfigError` (`ValueError`), `ShapeError`,
`ContextLengthError`, `TokenizerError` / `TokenizerInputError`, `CheckpointError`,
`ModelNotLoadedError`, `GenerationError` / `GenerationMemoryError` (`MemoryError`),
`ResourceLimitError`, `UnsafeOperationError` (`PermissionError`), `ToolError` and its
subclasses (not found, permission, validation, timeout, call parse), `DatasetError` and
`TrainingLockedError` (`PermissionError`).

## Structure compared with the suggested layout

The brief suggested a layout and allowed changes "when technically justified". These are the
differences and the reasons.

| Suggested | Here | Reason |
|---|---|---|
| `configs/training/default.yaml` | present: inherits `pretraining.yaml` (a template) | Kept so `--config default` resolves; templates are refused by the gate, so it cannot start a run. Stage templates `pretraining`, `sft`, `preference`, `tokenizer` sit beside it. |
| `architecture/attention/multihead_attention.py` | present | MHA is grouped-query attention with `num_kv_heads == num_heads`; the module is a thin subclass of `grouped_query_attention.py`, so the three variants share one tested implementation. |
| `architecture/feedforward/swiglu.py` | present | A thin wrapper over `gated_mlp.py`, which also provides GeGLU, ReGLU and a plain MLP. |
| `runtime/cache_manager.py` | `architecture/attention/kv_cache.py` | The KV cache is part of the attention contract (each layer updates and reads it) and is tested with the attention code. The engine sizes and allocates it (`GenerationEngine.estimate_cache_bytes` / `allocate_cache`). |
| `runtime/device_manager.py` | `core/device.py` | Device and hardware detection is needed by torch-free code too (`fm info`, the training validation report), so it lives in the core and imports torch lazily. |
| `retrieval/document_loader.py`, `chunking.py` | `retrieval/documents.py` | Loading and chunking are about 100 lines together and share the `Document`/`Chunk` types. |
| `retrieval/embeddings_interface.py`, `retrieval.py` | `retrieval/index.py` | The `Embedder` protocol, the hashing embedder, BM25, vector and hybrid retrieval share one result type (`SearchHit`). |
| `retrieval/citations.py` | `retrieval/rag.py` | Citations are produced while building the RAG context and checked against the answer in the same module. |
| `safety/input_validation.py`, `output_validation.py`, `safety_interfaces.py` | `safety/validators.py` | One cohesive module (about 220 lines) with shared `Finding` and `ValidationReport` types. Splitting it would add files without adding structure. |
| `data/local_loader.py`, `provenance.py` | `data/readers.py`, `data/manifests.py` | Provenance and licence are fields of the dataset manifest, which also lists the files and their hashes. The readers only read local files that a manifest lists. |
| `evaluation/reasoning_tests.py`, `code_tests.py` | `evaluation/benchmarks.py` | Without a trained model and without owner-supplied datasets, dedicated "reasoning" or "code" suites would be placeholders. Instead there are generic runners for multiple-choice and generation tasks over owner-supplied JSONL, with answer extraction. Executing generated code is **not implemented** (it needs a sandbox; see [ROADMAP.md](ROADMAP.md)). |
| `evaluation/tokenizer_tests.py`, `evaluation_report.py` | `evaluation/tokenizer_eval.py`, `evaluation/report.py` | Renamed to avoid confusion with the unit tests in `tests/`. |
| `serving/api.py`, `authentication.py`, `streaming.py` | `serving/app.py`, `serving/settings.py`, `generation/streaming.py` | Authentication is a FastAPI dependency and SSE formatting a few lines in the app. Incremental UTF-8 decoding with stop-sequence hold-back (`TextAccumulator`), which the engine uses for both the CLI and the API, lives in `generation/streaming.py`. |
| `tests/{architecture,tokenizer,inference,generation,safety,training_guards,api}/` | present | Also `tests/{core,conversation,data,evaluation,retrieval,multimodal}/`. |
| `scripts/*` (six scripts) | present | Each is a thin wrapper over the library or the `fm` CLI. |

## Testing approach

The tests in `tests/` use synthetic tensors, tiny random-weight models (`debug`, `debug_moe`)
and files generated in temporary directories. They never download anything; a fixture blocks
non-loopback network connections, and another makes every optimizer step raise. The approval
gate also refuses unconditionally while pytest is running. See
[ENGINEERING_REPORT.md](ENGINEERING_REPORT.md) for the latest results.
