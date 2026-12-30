# Model design

`FoundationLM` (`architecture/model/language_model.py`) is a decoder-only causal Transformer.
Everything below is configurable from YAML (`configs/model/*.yaml`, validated by
`core/config.py`). The design draws on published practice (RoPE, RMSNorm, SwiGLU, GQA,
token-choice MoE, QK-norm, logit soft-capping) and is implemented from scratch; no
third-party model code or weights are used.

> These are architectural facts about the code. No profile has been trained, so nothing here
> implies anything about how well a trained model would perform.

## Forward pass

```
h_0     = E[x] * embedding_multiplier                (token embedding, optional dropout)
for each layer l = 1..L:
  a     = Attn_l(Norm(h_{l-1}))                      (+ Norm on a when placement = sandwich)
  h'    = h_{l-1} + a
  f     = FFN_l(Norm(h'))                            (dense gated MLP or MoE; + Norm when sandwich)
  h_l   = h' + f
logits  = softcap(logit_scale * Norm(h_L) W_out^T)   (W_out = E when embeddings are tied)
```

Output: `CausalLMOutput` with float32 logits, the optional KV cache, the MoE auxiliary losses
and, on request, the hidden states. `logits_to_keep=k` computes logits only for the last `k`
positions, which is what the decoding loop uses.

You can draw a diagram for any profile with `python scripts/architecture_diagram.py --model <name>`
(Mermaid or `--format text`).

## Attention (`architecture/attention/`)

* **Grouped-query attention** is the single implementation. `num_kv_heads == num_heads` gives
  multi-head attention and `num_kv_heads == 1` gives multi-query attention; the
  `MultiHeadAttention` and `MultiQueryAttention` classes only enforce those head counts.
  Key/value heads are shared by groups of `num_heads / num_kv_heads` query heads, which
  divides the KV cache by the same factor.
* **QK-norm** (optional): an RMSNorm over `head_dim`, with separate weights for queries and
  keys, applied before the rotary embedding.
* **Scaling**: `1/sqrt(head_dim)` unless `attention.scale` is set.
* **Logit soft-capping** (optional): `c * tanh(scores / c)`. PyTorch's fused SDPA kernel
  cannot do this, so a soft-capped model uses the reference `math` backend.
* **Backends**: `sdpa` (`torch.nn.functional.scaled_dot_product_attention`) and `math`, a
  reference implementation that computes scores and softmax in at least float32. `auto` picks
  `sdpa` unless soft-capping is on. A test checks that the two agree.
* **Local / global layers**: `attention.pattern` is `global`, `local` or `alternating` (every
  `global_every`-th layer global), or `attention.layer_types` lists the kind of every layer.
  Local layers attend to the last `sliding_window` positions.
* **Masks**: with no padding and no window, the kernel's native causal path is used.
  Otherwise an explicit boolean mask is built, aligned bottom-right (query `i` of a chunk sees
  cached keys plus keys up to itself), with left padding and window limits. Rows that would be
  fully masked (padding positions) are opened up so the softmax never produces NaN; their
  outputs are ignored.
* **KV cache** (`kv_cache.py`): `DynamicKVCache` grows by concatenation; `StaticKVCache` is
  pre-allocated with a fixed capacity and refuses to overflow. Both support `crop` (rewind)
  and `reorder` (batch re-indexing), and report their memory use. Local layers currently
  keep their full history and enforce the window through the mask; trimming the cache to the
  window is a planned memory optimisation.

## Positions: rotary embeddings (`architecture/positional/`)

* RoPE with base `theta`, applied to the first `rotary_fraction × head_dim` features (partial
  rotary). Two pairings are supported: half-split (GPT-NeoX convention) and `interleaved`
  (pairs `(2i, 2i+1)`, RoFormer/GPT-J).
* Frequencies are computed in float64 and stored as float32; the frequency table is cached
  per device.
* Long-context scaling (`rope.scaling.type`):
  * `linear`: position interpolation, frequencies divided by `factor`;
  * `ntk`: NTK-aware base change, `theta' = theta × factor^(d/(d-2))`;
  * `yarn`: per-frequency blend. Pairs that turn at least `beta_fast` times within
    `original_max_seq_len` keep their frequency, pairs that turn at most `beta_slow` times are
    interpolated, and pairs in between follow a linear ramp. cos/sin are multiplied by the
    attention factor (default `0.1 ln(factor) + 1`);
  * `llama3`: wavelengths shorter than `original / high_freq_factor` are kept, those longer
    than `original / low_freq_factor` are divided by `factor`, and the band in between is
    smoothly interpolated.

  All five modes have reference tests. **None has been validated on long sequences**:
  correctness at long context with a trained model, and memory at long context, are untested.

## Normalisation (`architecture/normalization/`)

RMSNorm (default) or LayerNorm, with configurable `eps` and optional bias (LayerNorm).
Statistics are computed in at least float32 and cast back. `norm.placement` is `pre` (default)
or `sandwich`, which adds a norm on each sub-layer's output before the residual add.

## Feed-forward (`architecture/feedforward/`)

* Gated MLPs: `swiglu` (default, SiLU gate), `geglu` (GELU), `reglu` (ReLU), each
  `down(act(gate(x)) * up(x))`; or a plain two-layer `mlp` with a configurable activation.
* Hidden size: `ffn.intermediate_size` if set, otherwise `multiplier × hidden_size`
  (default 8/3 for gated MLPs, 4 for the plain MLP), rounded up to a multiple of
  `ffn.multiple_of`.

## Mixture of experts (`architecture/experts/`)

* **Router**: token-choice top-`k` over `num_experts`, with `softmax` or `sigmoid` scores;
  the `k` weights are renormalised by default. Optional multiplicative jitter applies during
  training only. Router computations run in at least float32.
* **Dispatch**: assignments are ordered slot-major (all first choices, then all second
  choices), so when an expert is over capacity the lowest-ranked choices are dropped first.
  Capacity per expert is `min(N·k, max(min_capacity, ceil(capacity_factor · N·k / E)))`; a
  `capacity_factor` of `null` means dropless. Training uses `capacity_factor`; evaluation and
  inference use `eval_capacity_factor`, dropless by default, so a token's output never depends
  on the other sequences in the batch. A dropped assignment contributes nothing, and the
  residual connection carries that token through.
* **Shared experts** (`num_shared_experts`) process every token, DeepSeekMoE style.
* **Balancing**: `aux_loss` (Switch/GShard loss `E · Σ f_e P_e`, equal to 1.0 under uniform
  routing) plus a router z-loss; or `aux_free`, a non-gradient per-expert selection bias
  nudged after each optimiser step (`b_e += rate · sign(mean_load − load_e)`, after Wang et al.
  2024 / DeepSeek-V3). The bias changes which experts are chosen, not their weights. Or `none`.
* **Placement**: `first_dense_layers` dense layers first, then an MoE layer every
  `layer_interval` layers.
* The expert computation is a straightforward loop over experts. Grouped-GEMM kernels and
  expert parallelism are not implemented.

## Output head (`architecture/model/output_head.py`)

The weight is tied to the embedding (default) or separate. `logit_scale` multiplies the
logits and `final_logit_softcap` applies `c · tanh(z / c)`. Logits are always float32, whatever
the parameter dtype.

## Initialisation (`core/initialization.py`)

Linear and embedding weights are drawn from a truncated normal (±3 std by default), with std
0.02 (`normal`) or `sqrt(2 / (5 · hidden))` (`small_init`). Projections that write into the
residual stream are scaled by `1 / sqrt(2 · num_layers)` when `residual_scaling = depth`.
Norm weights start at 1 and biases at 0. A seeded build (`FoundationLM(config, seed=s)`) is
reproducible and uses a private generator, so the global RNG is left unchanged.

## Precision and memory safety

* The parameter dtype is `float32`, `bfloat16` or `float16`. Numerically sensitive steps (norm
  statistics, RoPE application, softmax in the math backend, router, MoE accumulation, logits,
  losses) are promoted to at least float32.
* `gradient_checkpointing` recomputes each block during the backward pass. It applies only in
  training mode without a KV cache, and a test checks that the gradients are identical with
  and without it.
* Building a model with more than 2B parameters is refused unless
  `allow_large_allocation=True` is passed (`--allow-large-model` on the `fm` evaluation commands
  and scripts, `allow_large_model: true` in a training run's configuration), and the refusal
  states the memory it would need.
  Building on the meta device (`with torch.device("meta")`) allocates nothing and is how the
  large profiles are inspected.
* Generation converts out-of-memory errors (CUDA OOM, CPU allocator failures, `MemoryError`)
  into `GenerationMemoryError` with a hint, and the API maps that to HTTP 503
  ([INFERENCE.md](INFERENCE.md)).

## Profiles

| profile | purpose | parameters | active / token | layers | hidden | heads q/kv | head_dim | FFN | attention | vocab | context (configured) | dtype |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `debug` | tests and development | 779,648 | 779,648 | 4 | 128 | 4/2 | 32 | SwiGLU 352 | alternating local(64)/global, QK-norm, θ 10k | 320 | 512 | float32 |
| `debug_moe` | MoE tests | 1,112,960 | 818,048 | 4 | 128 | 4/2 | 32 | layer 0 dense; 4 experts, top-2 | as `debug` | 320 | 512 | float32 |
| `research` | a ~100M model for a first experiment | 100,684,032 | 100.68M | 12 | 768 | 12/4 | 64 | SwiGLU 2048 | alternating, window 1024, QK-norm, θ 500k; output soft-cap 30 | 32,768 | 4,096 | bfloat16 |
| `research_moe` | MoE research | 282,417,408 | 126.70M | 12 | 768 | 12/4 | 64 | 1 dense layer; 8 experts top-2 + 1 shared (1024), aux-loss-free | as `research` | 32,768 | 4,096 | bfloat16 |
| `scalable` | an 8B-class layout | 8,030,269,440 | 8.03B | 32 | 4096 | 32/8 | 128 | SwiGLU 14336 | global, QK-norm, θ 500k | 128,256 | 8,192 | bfloat16 |
| `scalable_moe` | a 47B-total / 13.7B-active layout | 47,491,330,048 | 13.67B | 32 | 4096 | 32/8 | 128 | 8 experts top-2 (14336) in every layer | as `scalable` | 128,256 | 8,192 | bfloat16 |

The parameter counts come from `core/estimates.py` and equal the meta-device builds exactly
(tested for every profile). The context column is each profile's configured maximum, not a
tested capability. `research*` and `scalable*` need BPE vocabularies of 32,768 and 128,256
tokens, which have not been trained; until one exists, only the `debug` profiles can be run
end to end with the byte-level tokenizer.

### Memory (analytic, bf16 unless stated)

| profile | weights | KV cache per sequence at max context | training memory, micro-batch 1 at max context (rough) |
|---|---|---|---|
| `debug` | 1.49 MiB (fp32: 2.97 MiB) | 512 KiB | not meaningful at this size |
| `research` | 192 MiB | 48 MiB | about 1.5 GiB of weights, gradients and Adam states, plus activations |
| `scalable` | 14.96 GiB | 1.00 GiB | about 120 GiB of weights, gradients and Adam states, plus activations: multi-GPU sharding (not implemented) would be required |

`core.estimates.training_memory_estimate` gives the rough figure: fp32 master weights,
gradients and two Adam moments (16 bytes per parameter), plus activations following
Korthikanti et al. (2022). It is an estimate and has not been checked against measured
training memory, since nothing has been trained.

## Not implemented (architecture)

* Fused or custom attention kernels beyond PyTorch SDPA (for example FlashAttention-3 or
  paged attention), and KV-cache quantisation.
* Trimming the KV cache of local layers to the window.
* Tensor, pipeline, sequence or expert parallelism. `training/distributed.py` reads the
  torchrun environment and can wrap a model in DDP or FSDP2, but those paths have never run
  (there is no multi-device hardware here), and they are locked like the rest of training.
* Speculative decoding, prefix caching and paged KV memory.

See [ROADMAP.md](ROADMAP.md).
