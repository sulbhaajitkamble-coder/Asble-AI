"""Correctness of individual architecture components on small synthetic tensors.

Every test here is a forward (or single backward) pass on random tensors; nothing is
trained and no optimizer is created.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from foundation_model.architecture.embeddings import TokenEmbedding  # noqa: E402
from foundation_model.architecture.feedforward.gated_mlp import MLP, GatedMLP  # noqa: E402
from foundation_model.architecture.feedforward.swiglu import SwiGLU  # noqa: E402
from foundation_model.architecture.layers.residual import Residual  # noqa: E402
from foundation_model.architecture.model.output_head import LMHead, soft_cap  # noqa: E402
from foundation_model.architecture.normalization.layernorm import LayerNorm  # noqa: E402
from foundation_model.architecture.normalization.rmsnorm import RMSNorm  # noqa: E402
from foundation_model.architecture.positional.rope import (  # noqa: E402
    RotaryEmbedding,
    apply_rotary_embedding,
)
from foundation_model.architecture.positional.rope_scaling import compute_inv_freq  # noqa: E402
from foundation_model.core.config import RoPEScalingConfig  # noqa: E402
from foundation_model.core.errors import ConfigError, ShapeError, TokenizerInputError  # noqa: E402


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------- RMSNorm
def test_rmsnorm_matches_its_definition() -> None:
    x = torch.randn(3, 5, 16, generator=_gen(), dtype=torch.float64)
    norm = RMSNorm(16, eps=1e-6).double()
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, 16, dtype=torch.float64))
    expected = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm.weight
    torch.testing.assert_close(norm(x), expected)
    # unit RMS when the gain is one, and invariance to rescaling the input
    plain = RMSNorm(16).double()
    out = plain(x)
    torch.testing.assert_close(out.pow(2).mean(dim=-1), torch.ones(3, 5, dtype=torch.float64), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(plain(7.5 * x), out, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_rmsnorm_is_stable_in_half_precision(dtype: str) -> None:
    half = getattr(torch, dtype)
    # x^2 would overflow float16 (max ~65504) if the statistic were computed natively.
    x32 = 1000.0 * torch.randn(4, 64, generator=_gen(1))
    norm = RMSNorm(64)
    out = norm(x32.to(half))
    assert out.dtype == half
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), norm(x32.to(half).float()), rtol=2e-2, atol=2e-2)


def test_rmsnorm_rejects_wrong_feature_size() -> None:
    with pytest.raises(ShapeError):
        RMSNorm(8)(torch.zeros(2, 9))
    with pytest.raises(ValueError):
        RMSNorm(8, eps=0.0)


@pytest.mark.parametrize("bias", [True, False])
def test_layernorm_matches_torch(bias: bool) -> None:
    x = torch.randn(2, 3, 12, generator=_gen(2), dtype=torch.float64)
    norm = LayerNorm(12, eps=1e-5, bias=bias).double()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5, generator=_gen(3))
        if norm.bias is not None:
            norm.bias.uniform_(-0.5, 0.5, generator=_gen(4))
    expected = F.layer_norm(x, (12,), norm.weight, norm.bias, 1e-5)
    torch.testing.assert_close(norm(x), expected)


# --------------------------------------------------------------------------- feed-forward
def test_swiglu_matches_its_definition() -> None:
    torch.manual_seed(0)
    hidden, inter = 8, 12
    ffn = SwiGLU(hidden, inter).double()
    x = torch.randn(2, 3, hidden, generator=_gen(5), dtype=torch.float64)
    w = ffn.gate_up_proj.weight  # (2 * inter, hidden): gate rows first, then up rows
    gate = x @ w[:inter].T
    up = x @ w[inter:].T
    expected = (gate * torch.sigmoid(gate) * up) @ ffn.down_proj.weight.T  # silu(z) = z * sigmoid(z)
    torch.testing.assert_close(ffn(x), expected)
    assert ffn.activation_name == "silu"
    assert sum(p.numel() for p in ffn.parameters()) == 3 * hidden * inter


def test_gated_activation_choice_and_plain_mlp() -> None:
    torch.manual_seed(1)
    x = torch.randn(4, 8, generator=_gen(6))
    geglu = GatedMLP(8, 16, activation="gelu")
    swiglu = GatedMLP(8, 16, activation="silu")
    swiglu.load_state_dict(geglu.state_dict())
    assert not torch.allclose(geglu(x), swiglu(x))

    mlp = MLP(8, 16, activation="relu")
    expected = mlp.down_proj(torch.relu(mlp.up_proj(x)))
    torch.testing.assert_close(mlp(x), expected)
    with pytest.raises(ShapeError):
        mlp(torch.zeros(2, 9))
    with pytest.raises(ValueError):
        GatedMLP(8, 16, activation="not-an-activation")


# --------------------------------------------------------------------------- RoPE
def test_rope_inverse_frequencies_follow_the_standard_formula() -> None:
    rope = RotaryEmbedding(16, theta=10_000.0)
    expected = 1.0 / (10_000.0 ** (torch.arange(0, 16, 2, dtype=torch.float64) / 16))
    torch.testing.assert_close(rope.inv_freq.double(), expected, rtol=1e-6, atol=0.0)
    # the table is a float32 master copy that module dtype casts never touch
    rope.to(torch.bfloat16)
    assert rope.inv_freq.dtype == torch.float32
    assert list(rope.state_dict()) == []


def test_rope_is_identity_at_position_zero_and_preserves_norms() -> None:
    rope = RotaryEmbedding(16)
    x = torch.randn(2, 3, 5, 16, generator=_gen(7), dtype=torch.float64)
    cos0, sin0 = rope(torch.zeros(2, 5, dtype=torch.long))
    torch.testing.assert_close(apply_rotary_embedding(x, cos0, sin0), x)

    cos, sin = rope(torch.arange(100, 105).unsqueeze(0).expand(2, 5))
    out = apply_rotary_embedding(x, cos, sin)
    torch.testing.assert_close(out.norm(dim=-1), x.norm(dim=-1), rtol=1e-6, atol=1e-6)
    # each (i, i + d/2) pair is rotated rigidly, so pair norms are preserved too
    pair = lambda t: t[..., :8].pow(2) + t[..., 8:].pow(2)  # noqa: E731
    torch.testing.assert_close(pair(out), pair(x), rtol=1e-6, atol=1e-6)


def test_rope_attention_scores_depend_only_on_relative_position() -> None:
    rope = RotaryEmbedding(16)
    q = torch.randn(1, 1, 1, 16, generator=_gen(8), dtype=torch.float64)
    k = torch.randn(1, 1, 1, 16, generator=_gen(9), dtype=torch.float64)

    def rotated(t: torch.Tensor, position: int) -> torch.Tensor:
        cos, sin = rope(torch.tensor([[position]]))
        return apply_rotary_embedding(t, cos, sin)

    def score(m: int, n: int) -> float:
        return float((rotated(q, m) * rotated(k, n)).sum())

    reference = score(7, 3)
    for shift in (1, 10, 100):
        assert math.isclose(score(7 + shift, 3 + shift), reference, rel_tol=1e-5, abs_tol=1e-4)
    assert not math.isclose(score(7, 3), score(7, 4), rel_tol=1e-3, abs_tol=1e-3)


def test_interleaved_rope_is_a_feature_permutation_of_half_split_rope() -> None:
    d = 16
    half, inter = RotaryEmbedding(d, interleaved=False), RotaryEmbedding(d, interleaved=True)
    positions = torch.arange(6).unsqueeze(0)
    x = torch.randn(1, 2, 6, d, generator=_gen(10), dtype=torch.float64)
    perm = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])  # pair (2i, 2i+1) -> (i, i + d/2)
    out_inter = apply_rotary_embedding(x, *inter(positions), interleaved=True)
    out_half = apply_rotary_embedding(x[..., perm], *half(positions), interleaved=False)
    torch.testing.assert_close(out_half, out_inter[..., perm])


def test_partial_rotary_leaves_the_remaining_features_untouched() -> None:
    rope = RotaryEmbedding(8)
    x = torch.randn(1, 2, 4, 16, generator=_gen(11), dtype=torch.float64)
    cos, sin = rope(torch.arange(3, 7).unsqueeze(0))
    out = apply_rotary_embedding(x, cos, sin)
    torch.testing.assert_close(out[..., 8:], x[..., 8:], rtol=0, atol=0)
    torch.testing.assert_close(out[..., :8], apply_rotary_embedding(x[..., :8].contiguous(), cos, sin))


def test_linear_rope_scaling_interpolates_positions() -> None:
    base = RotaryEmbedding(16)
    scaled = RotaryEmbedding(16, scaling=RoPEScalingConfig(type="linear", factor=4.0))
    cos_s, sin_s = scaled(torch.tensor([[8, 20, 400]]))
    cos_b, sin_b = base(torch.tensor([[2, 5, 100]]))
    torch.testing.assert_close(cos_s, cos_b)
    torch.testing.assert_close(sin_s, sin_b)


def _base_inv_freq(d: int, theta: float) -> torch.Tensor:
    return 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d)


def _rotations_in(context: int, inv_freq: torch.Tensor) -> torch.Tensor:
    """How many full turns each frequency pair makes over ``context`` positions."""
    return context * inv_freq / (2 * math.pi)


def test_ntk_rope_scaling_raises_the_base() -> None:
    d, theta, s = 64, 10_000.0, 8.0
    inv, attention = compute_inv_freq(d, theta, RoPEScalingConfig(type="ntk", factor=s))
    torch.testing.assert_close(inv.double(), _base_inv_freq(d, theta * s ** (d / (d - 2))), rtol=1e-6, atol=0)
    base = _base_inv_freq(d, theta)
    assert attention == 1.0
    assert inv[0].item() == base[0].item() == 1.0  # the highest frequency is kept
    assert math.isclose(inv[-1].item(), base[-1].item() / s, rel_tol=1e-6)  # the lowest is interpolated by s


def test_yarn_keeps_fast_dims_interpolates_slow_dims_and_scales_attention() -> None:
    d, theta, s, original = 64, 10_000.0, 8.0, 4096
    cfg = RoPEScalingConfig(type="yarn", factor=s, original_max_seq_len=original)  # beta_fast 32, beta_slow 1
    inv, attention = compute_inv_freq(d, theta, cfg)
    base = _base_inv_freq(d, theta)
    turns = _rotations_in(original, base)
    ratio = inv.double() / base
    fast, slow = turns >= cfg.beta_fast, turns <= cfg.beta_slow
    assert fast.any() and slow.any() and (~fast & ~slow).any()
    torch.testing.assert_close(ratio[fast], torch.ones_like(ratio[fast]), rtol=1e-6, atol=0)
    torch.testing.assert_close(ratio[slow], torch.full_like(ratio[slow], 1 / s), rtol=1e-6, atol=0)
    assert ((ratio[1:] - ratio[:-1]) <= 1e-7).all()  # a monotone ramp from 1 down to 1/s in between
    assert math.isclose(attention, 0.1 * math.log(s) + 1.0)
    rope = RotaryEmbedding(d, theta, scaling=cfg)
    cos, sin = rope(torch.arange(5).unsqueeze(0))
    torch.testing.assert_close(cos**2 + sin**2, torch.full_like(cos, attention**2))  # cos/sin carry the scale
    _, explicit = compute_inv_freq(d, theta, RoPEScalingConfig(type="yarn", factor=s, original_max_seq_len=original,
                                                                attention_factor=1.25))
    assert explicit == 1.25


def test_llama3_scaling_keeps_short_wavelengths_and_smooths_the_middle() -> None:
    d, theta, s, original = 128, 500_000.0, 8.0, 8192
    cfg = RoPEScalingConfig(type="llama3", factor=s, original_max_seq_len=original,
                            low_freq_factor=1.0, high_freq_factor=4.0)
    inv, attention = compute_inv_freq(d, theta, cfg)
    base = _base_inv_freq(d, theta)
    wavelength = 2 * math.pi / base
    ratio = inv.double() / base
    short = wavelength < original / cfg.high_freq_factor
    long = wavelength > original / cfg.low_freq_factor
    middle = ~short & ~long
    assert short.any() and long.any() and middle.any() and attention == 1.0
    torch.testing.assert_close(ratio[short], torch.ones_like(ratio[short]), rtol=1e-6, atol=0)
    torch.testing.assert_close(ratio[long], torch.full_like(ratio[long], 1 / s), rtol=1e-6, atol=0)
    smooth = (original / wavelength[middle] - cfg.low_freq_factor) / (cfg.high_freq_factor - cfg.low_freq_factor)
    torch.testing.assert_close(ratio[middle], (1 - smooth) / s + smooth, rtol=1e-6, atol=0)
    assert ((ratio[1:] - ratio[:-1]) <= 1e-7).all()


@pytest.mark.parametrize("cfg", [
    RoPEScalingConfig(type="linear", factor=0.5),
    RoPEScalingConfig(type="yarn", factor=4.0),  # needs original_max_seq_len
    RoPEScalingConfig(type="yarn", factor=4.0, original_max_seq_len=512, beta_fast=1.0, beta_slow=32.0),
    RoPEScalingConfig(type="llama3", factor=4.0, original_max_seq_len=512, low_freq_factor=4.0, high_freq_factor=1.0),
])
def test_rope_scaling_rejects_invalid_settings(cfg: RoPEScalingConfig) -> None:
    with pytest.raises(ConfigError):
        compute_inv_freq(64, 10_000.0, cfg)


def test_rope_input_validation() -> None:
    rope = RotaryEmbedding(16)
    with pytest.raises(ShapeError):
        rope(torch.zeros(4, dtype=torch.long))
    with pytest.raises(ShapeError):
        rope(torch.zeros(1, 4))  # float positions
    cos, sin = rope(torch.arange(4).unsqueeze(0))
    with pytest.raises(ShapeError):
        apply_rotary_embedding(torch.zeros(1, 4, 16), cos, sin)  # not 4-D
    with pytest.raises(ShapeError):
        apply_rotary_embedding(torch.zeros(1, 1, 5, 16), cos, sin)  # length mismatch


# --------------------------------------------------------------------------- residual / head / embedding
def test_residual_adds_scaled_update_and_checks_shapes() -> None:
    r = torch.randn(2, 3, 4, generator=_gen(12))
    u = torch.randn(2, 3, 4, generator=_gen(13))
    torch.testing.assert_close(Residual()(r, u), r + u)
    torch.testing.assert_close(Residual(scale=0.5)(r, u), r + 0.5 * u)
    with pytest.raises(ShapeError):
        Residual()(r, u[:, :2])
    with pytest.raises(ValueError):
        Residual(dropout=1.0)


def test_soft_cap_bounds_logits_and_is_near_identity_for_small_values() -> None:
    x = torch.linspace(-1000, 1000, 101)
    capped = soft_cap(x, 30.0)
    assert capped.abs().max() <= 30.0
    small = torch.linspace(-0.1, 0.1, 11)
    torch.testing.assert_close(soft_cap(small, 30.0), small, rtol=1e-4, atol=1e-6)


def test_lm_head_tied_untied_scaling_and_dtype() -> None:
    torch.manual_seed(2)
    hidden = torch.randn(2, 3, 8, generator=_gen(14))
    embedding = torch.randn(11, 8, generator=_gen(15))
    tied = LMHead(8, 11, tied=True)
    assert tied.proj is None and list(tied.parameters()) == []
    torch.testing.assert_close(tied(hidden, embedding), hidden @ embedding.T)
    with pytest.raises(ValueError):
        tied(hidden)
    with pytest.raises(ShapeError):
        tied(hidden, embedding[:10])

    untied = LMHead(8, 11, tied=False, logit_scale=0.5, softcap=2.0)
    assert untied.proj is not None
    expected = 2.0 * torch.tanh((hidden @ untied.proj.weight.T) * 0.5 / 2.0)
    torch.testing.assert_close(untied(hidden), expected)
    # half-precision activations still produce float32 logits
    assert tied(hidden.bfloat16(), embedding.bfloat16()).dtype == torch.float32


def test_token_embedding_validates_ids() -> None:
    emb = TokenEmbedding(10, 4, multiplier=2.0)
    ids = torch.tensor([[0, 9, 3]])
    torch.testing.assert_close(emb(ids), 2.0 * emb.embedding(ids))
    with pytest.raises(TokenizerInputError):
        emb(torch.tensor([[0, 10]]))
    with pytest.raises(TokenizerInputError):
        emb(torch.tensor([[-1, 0]]))
    with pytest.raises(ShapeError):
        emb(torch.tensor([1, 2]))
    with pytest.raises(ShapeError):
        emb(torch.tensor([[1.0, 2.0]]))
