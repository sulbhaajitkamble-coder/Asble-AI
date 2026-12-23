"""Attention correctness: causality, backend equivalence, GQA/MQA, sliding windows, padding.

Synthetic tensors and randomly initialized modules only; gradients are used purely to
measure dependencies (no optimizer, no training).
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.attention.attention_registry import (  # noqa: E402
    math_attention,
    repeat_kv,
    resolve_backend_name,
    sdpa_attention,
)
from foundation_model.architecture.attention.causal_attention import (  # noqa: E402
    build_attention_mask,
    dense_causal_mask,
)
from foundation_model.architecture.attention.grouped_query_attention import GroupedQueryAttention  # noqa: E402
from foundation_model.architecture.attention.kv_cache import DynamicKVCache  # noqa: E402
from foundation_model.architecture.attention.local_attention import receptive_field, sliding_window_mask  # noqa: E402
from foundation_model.architecture.attention.multihead_attention import (  # noqa: E402
    MultiHeadAttention,
    MultiQueryAttention,
)
from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.architecture.model.transformer import positions_from_attention_mask  # noqa: E402
from foundation_model.architecture.positional.rope import RotaryEmbedding  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import ConfigError, ShapeError  # noqa: E402

HIDDEN = 128  # debug profile


def _config(*overrides: str):
    return load_model_config("debug", list(overrides))


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _run(attn: GroupedQueryAttention, x: torch.Tensor, *, padding=None, cache=None, past: int = 0) -> torch.Tensor:
    """Run one attention layer the way the backbone does (positions, RoPE, mask)."""
    batch, seq, _ = x.shape
    kv_len = past + seq
    if padding is not None:
        positions = positions_from_attention_mask(padding, seq)
    else:
        positions = torch.arange(past, kv_len).unsqueeze(0).expand(batch, seq)
    rope = RotaryEmbedding(attn.head_dim)
    cos, sin = rope(positions)
    mask = build_attention_mask(
        batch, seq, kv_len, device=x.device, key_padding_mask=padding, sliding_window=attn.sliding_window
    )
    return attn(x, cos, sin, mask, cache)


# --------------------------------------------------------------------------- masks
def test_dense_causal_mask_is_bottom_right_aligned() -> None:
    expected = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    assert torch.equal(dense_causal_mask(2, 5), expected)
    assert torch.equal(dense_causal_mask(3, 3), torch.ones(3, 3, dtype=torch.bool).tril())


def test_mask_builder_paths_and_geometry_errors() -> None:
    plain = build_attention_mask(2, 6, 6, device=torch.device("cpu"))
    assert plain.mask is None and plain.is_causal  # kernel-native causal path
    decode = build_attention_mask(2, 1, 7, device=torch.device("cpu"))
    assert decode.mask is None and not decode.is_causal  # one query may see every cached key

    windowed = build_attention_mask(1, 6, 6, device=torch.device("cpu"), sliding_window=3)
    assert windowed.mask is not None
    assert torch.equal(windowed.mask[0, 0], sliding_window_mask(6, 6, 3))
    assert torch.equal(sliding_window_mask(6, 6, 3), dense_causal_mask(6, 6) & ~dense_causal_mask(6, 6).tril(-3))

    with pytest.raises(ShapeError):
        build_attention_mask(1, 4, 3, device=torch.device("cpu"))  # fewer keys than queries
    with pytest.raises(ShapeError):
        build_attention_mask(2, 4, 4, device=torch.device("cpu"), key_padding_mask=torch.ones(2, 3))


def test_fully_padded_rows_never_produce_nan() -> None:
    padding = torch.tensor([[0, 0, 1, 1]], dtype=torch.bool)
    spec = build_attention_mask(1, 4, 4, device=torch.device("cpu"), key_padding_mask=padding)
    assert spec.mask is not None and bool(spec.mask.any(dim=-1).all())
    q = torch.randn(1, 2, 4, 8, generator=_gen(0))
    out = math_attention(q, q, q, mask=spec.mask)
    assert torch.isfinite(out).all()


# --------------------------------------------------------------------------- reference maths
def test_gqa_matches_an_explicit_per_head_reference() -> None:
    batch, heads, kv_heads, seq, dim = 2, 6, 2, 5, 8
    q = torch.randn(batch, heads, seq, dim, generator=_gen(1), dtype=torch.float64)
    k = torch.randn(batch, kv_heads, seq, dim, generator=_gen(2), dtype=torch.float64)
    v = torch.randn(batch, kv_heads, seq, dim, generator=_gen(3), dtype=torch.float64)
    n_rep = heads // kv_heads
    causal = torch.ones(seq, seq, dtype=torch.bool).tril()
    reference = torch.empty_like(q)
    for h in range(heads):
        kv = h // n_rep  # query head h reads key/value head h // n_rep
        scores = q[:, h] @ k[:, kv].transpose(-1, -2) / math.sqrt(dim)
        reference[:, h] = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1) @ v[:, kv]
    torch.testing.assert_close(math_attention(q, k, v, is_causal=True), reference)
    torch.testing.assert_close(sdpa_attention(q, k, v, is_causal=True), reference)
    torch.testing.assert_close(repeat_kv(k, n_rep), k.repeat_interleave(n_rep, dim=1))
    four_heads = torch.zeros(batch, 4, seq, dim, dtype=torch.float64)
    with pytest.raises(ShapeError):  # 6 query heads cannot be grouped over 4 kv heads
        math_attention(q, four_heads, four_heads)


def test_backend_resolution() -> None:
    assert resolve_backend_name("auto", softcap=None) == "sdpa"
    assert resolve_backend_name("auto", softcap=50.0) == "math"
    with pytest.raises(ConfigError):
        resolve_backend_name("sdpa", softcap=50.0)
    with pytest.raises(ConfigError):
        resolve_backend_name("no-such-backend", softcap=None)


@pytest.mark.parametrize("attention_type", ["global", "local"])
@pytest.mark.parametrize("padded", [False, True])
def test_sdpa_and_math_backends_agree(attention_type: str, padded: bool) -> None:
    torch.manual_seed(0)
    fused = GroupedQueryAttention(_config("attention.backend=sdpa", "attention.sliding_window=4"), 0, attention_type)
    reference = GroupedQueryAttention(_config("attention.backend=math", "attention.sliding_window=4"), 0, attention_type)
    reference.load_state_dict(fused.state_dict())
    x = torch.randn(2, 9, HIDDEN, generator=_gen(4))
    padding = None
    if padded:
        padding = torch.ones(2, 9, dtype=torch.bool)
        padding[0, :3] = False
    torch.testing.assert_close(_run(fused, x, padding=padding), _run(reference, x, padding=padding), rtol=1e-4, atol=1e-5)

    # incremental decoding through the KV cache agrees as well
    caches = DynamicKVCache(1), DynamicKVCache(1)
    outputs = []
    for attn, cache in zip((fused, reference), caches, strict=True):
        prefix_mask = padding[:, :6] if padding is not None else None
        _run(attn, x[:, :6], padding=prefix_mask, cache=cache)
        step_mask = padding[:, :7] if padding is not None else None
        outputs.append(_run(attn, x[:, 6:7], padding=step_mask, cache=cache, past=6))
    torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-4, atol=1e-5)


def test_mha_and_mqa_variants() -> None:
    mha = MultiHeadAttention(_config("attention.num_kv_heads=4"), 0)
    mqa = MultiQueryAttention(_config("attention.num_kv_heads=1"), 0)
    assert (mha.num_heads, mha.num_kv_heads) == (4, 4)
    assert (mqa.num_heads, mqa.num_kv_heads) == (4, 1)
    head_dim = mqa.head_dim
    assert mqa.qkv_proj.out_features == 4 * head_dim + 2 * head_dim
    with pytest.raises(ConfigError):
        MultiQueryAttention(_config(), 0)  # the debug profile has 2 kv heads
    with pytest.raises(ConfigError):
        MultiHeadAttention(_config(), 0)
    x = torch.randn(2, 5, HIDDEN, generator=_gen(5))
    assert _run(mha, x).shape == x.shape
    assert _run(mqa, x).shape == x.shape


def test_softcap_requires_and_uses_the_math_backend() -> None:
    with pytest.raises(ConfigError):
        GroupedQueryAttention(_config("attention.backend=sdpa", "attention.softcap=20.0"), 0)
    attn = GroupedQueryAttention(_config("attention.softcap=20.0"), 0)
    assert attn.backend == "math"
    assert torch.isfinite(_run(attn, torch.randn(1, 4, HIDDEN, generator=_gen(6)))).all()


# --------------------------------------------------------------------------- dependency structure
def _input_dependencies(output_row: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Per-position total |d output_row / d x| (one backward pass, no optimizer)."""
    (grad,) = torch.autograd.grad(output_row.sum(), x, retain_graph=True)
    return grad[0].abs().sum(dim=-1)


@pytest.mark.parametrize("attention_type,window", [("global", None), ("local", 4)])
def test_each_query_sees_exactly_its_allowed_keys(attention_type: str, window: int | None) -> None:
    torch.manual_seed(1)
    attn = GroupedQueryAttention(_config("attention.sliding_window=4"), 0, attention_type)
    seq = 12
    x = torch.randn(1, seq, HIDDEN, generator=_gen(7)).requires_grad_()
    out = _run(attn, x)
    for t in (0, 5, 11):
        dependency = _input_dependencies(out[0, t], x)
        for s in range(seq):
            allowed = s <= t and (window is None or t - s < window)
            assert (dependency[s] > 0) == allowed, (t, s, float(dependency[s]))


def test_full_model_never_reads_future_tokens() -> None:
    model = FoundationLM(_config("attention.sliding_window=4"), seed=0).eval()
    seq = 10
    embeds = (0.02 * torch.randn(1, seq, HIDDEN, generator=_gen(8))).requires_grad_()
    logits = model(inputs_embeds=embeds).logits
    for t in (0, 4, 9):
        dependency = _input_dependencies(logits[0, t], embeds)
        assert torch.all(dependency[t + 1 :] == 0), t
        assert torch.all(dependency[: t + 1] > 0), t  # global layers see the whole prefix


def test_perturbing_future_tokens_leaves_earlier_logits_unchanged() -> None:
    model = FoundationLM(_config(), seed=0).eval()
    ids = torch.randint(0, 320, (2, 16), generator=_gen(9))
    changed = ids.clone()
    changed[:, 10:] = (changed[:, 10:] + 7) % 320
    with torch.no_grad():
        before, after = model(ids).logits, model(changed).logits
    torch.testing.assert_close(before[:, :10], after[:, :10], rtol=0, atol=1e-6)
    assert not torch.allclose(before[:, 10:], after[:, 10:])


def test_local_only_stack_has_the_documented_receptive_field() -> None:
    assert receptive_field(_config()) is None  # the debug profile has global layers
    local_only = _config("attention.pattern=local", "attention.sliding_window=4")
    reach = receptive_field(local_only)
    assert reach == 4 * 3  # 4 layers, each extends the reach by window - 1 positions
    model = FoundationLM(local_only, seed=0).eval()
    seq, t = 20, 19
    embeds = (0.02 * torch.randn(1, seq, HIDDEN, generator=_gen(12))).requires_grad_()
    dependency = _input_dependencies(model(inputs_embeds=embeds).logits[0, t], embeds)
    for s in range(seq):
        assert (dependency[s] > 0) == (0 <= t - s <= reach), (s, float(dependency[s]))


# --------------------------------------------------------------------------- padding
def test_left_padded_batch_matches_unpadded_individual_runs() -> None:
    model = FoundationLM(_config(), seed=0).eval()
    short = torch.randint(0, 320, (1, 5), generator=_gen(10))
    long = torch.randint(0, 320, (1, 9), generator=_gen(11))
    batch = torch.zeros(2, 9, dtype=torch.long)
    batch[0, 4:], batch[1] = short[0], long[0]
    mask = torch.zeros(2, 9, dtype=torch.long)
    mask[0, 4:], mask[1] = 1, 1
    with torch.no_grad():
        padded = model(batch, attention_mask=mask).logits
        alone_short, alone_long = model(short).logits, model(long).logits
    torch.testing.assert_close(padded[0, 4:], alone_short[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(padded[1], alone_long[0], rtol=1e-4, atol=1e-5)
    assert torch.equal(positions_from_attention_mask(mask, 9)[0], torch.tensor([0, 0, 0, 0, 0, 1, 2, 3, 4]))
