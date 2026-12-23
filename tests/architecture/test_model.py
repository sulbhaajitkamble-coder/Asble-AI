"""Whole-model tests: construction, parameter counts, KV caching, gradients and dtypes.

Large profiles are only ever built on the ``meta`` device (no memory is allocated).  The
gradient test runs one backward pass on synthetic tokens; no optimizer exists and no
weights are updated (``tests/conftest.py`` makes optimizer steps raise).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from foundation_model.architecture.attention.causal_attention import build_attention_mask  # noqa: E402
from foundation_model.architecture.attention.kv_cache import DynamicKVCache, StaticKVCache  # noqa: E402
from foundation_model.architecture.model import language_model  # noqa: E402
from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import ContextLengthError, ResourceLimitError, ShapeError  # noqa: E402
from foundation_model.core.estimates import count_parameters  # noqa: E402
from foundation_model.core.initialization import base_std, residual_std  # noqa: E402
from foundation_model.core.metadata import WeightsStatus  # noqa: E402

PROFILES = ["debug", "debug_moe", "research", "research_moe", "scalable", "scalable_moe"]


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _ids(batch: int, seq: int, seed: int = 0) -> torch.Tensor:
    return torch.randint(0, 320, (batch, seq), generator=_gen(seed))


@pytest.fixture(scope="module")
def debug_model() -> FoundationLM:
    return FoundationLM(load_model_config("debug"), seed=0).eval()


# --------------------------------------------------------------------------- construction
@pytest.mark.parametrize("profile", PROFILES)
def test_meta_device_parameter_count_matches_the_analytic_count(profile: str) -> None:
    config = load_model_config(profile)
    with torch.device("meta"):
        model = FoundationLM(config, init_weights=False)
    assert next(model.parameters()).is_meta  # nothing was allocated
    assert model.num_parameters() == count_parameters(config).total
    assert model.weights_status is WeightsStatus.RANDOM_INIT


def test_debug_profile_parameter_count(debug_model: FoundationLM) -> None:
    assert debug_model.num_parameters() == 779_648
    embedding = debug_model.get_input_embeddings().weight.numel()
    assert debug_model.num_parameters(exclude_embeddings=True) == 779_648 - embedding


def test_large_profile_is_refused_before_any_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_build(*args, **kwargs):  # pragma: no cover - only runs if the guard fails
        raise AssertionError("the backbone was constructed: the size guard did not run first")

    monkeypatch.setattr(language_model, "TransformerBackbone", must_not_build)
    with pytest.raises(ResourceLimitError, match="Refusing to allocate"):
        FoundationLM(load_model_config("scalable"))


def test_initialization_follows_the_config(debug_model: FoundationLM) -> None:
    config = debug_model.config
    std, res = base_std(config), residual_std(config)
    assert res == pytest.approx(std / (2 * config.num_layers) ** 0.5)
    layer = debug_model.model.layers[0]
    for weight, target in (
        (debug_model.get_input_embeddings().weight, std),
        (layer.attention.qkv_proj.weight, std),
        (layer.ffn.gate_up_proj.weight, std),
        (layer.attention.o_proj.weight, res),
        (layer.ffn.down_proj.weight, res),
    ):
        values = weight.detach()
        assert float(values.std()) == pytest.approx(target, rel=0.05)
        assert float(values.abs().max()) <= config.init.truncation * target + 1e-7
    assert torch.equal(layer.attention_norm.weight, torch.ones_like(layer.attention_norm.weight))


def test_seeded_initialization_is_reproducible_and_leaves_global_rng_alone() -> None:
    config = load_model_config("debug")
    rng_before = torch.get_rng_state()
    a = FoundationLM(config, seed=123)
    b = FoundationLM(config, seed=123)
    c = FoundationLM(config, seed=124)
    assert torch.equal(torch.get_rng_state(), rng_before)
    for (name, pa), pb in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        assert torch.equal(pa, pb), name
    assert not torch.equal(a.get_input_embeddings().weight, c.get_input_embeddings().weight)


def test_random_weights_are_labelled_as_untrained(debug_model: FoundationLM) -> None:
    assert debug_model.weights_status is WeightsStatus.RANDOM_INIT
    assert not debug_model.is_trained
    assert debug_model.weights_warning and "random" in debug_model.weights_warning.lower()
    summary = debug_model.describe()
    assert summary["weights_trained"] is False and summary["parameters"] == 779_648


def test_tied_and_untied_output_heads() -> None:
    tied = FoundationLM(load_model_config("debug"), seed=0)
    assert tied.lm_head.proj is None
    assert tied.output_weight() is tied.get_input_embeddings().weight
    assert not any(key.startswith("lm_head") for key in tied.state_dict())

    config = load_model_config("debug", ["output.tie_word_embeddings=false"])
    untied = FoundationLM(config, seed=0)
    assert untied.lm_head.proj is not None
    assert untied.num_parameters() == count_parameters(config).total == 779_648 + 320 * 128


# --------------------------------------------------------------------------- forward pass
def test_forward_shapes_and_logit_selection(debug_model: FoundationLM) -> None:
    ids = _ids(2, 11)
    with torch.no_grad():
        out = debug_model(ids, output_hidden_states=True)
        last = debug_model(ids, logits_to_keep=1)
        from_embeds = debug_model(inputs_embeds=debug_model.get_input_embeddings()(ids))
    assert out.logits.shape == (2, 11, 320) and out.logits.dtype == torch.float32
    assert out.aux_loss is None and out.moe_aux == []
    assert out.hidden_states is not None and len(out.hidden_states) == 4 + 1
    assert last.logits.shape == (2, 1, 320)
    torch.testing.assert_close(last.logits, out.logits[:, -1:])
    torch.testing.assert_close(from_embeds.logits, out.logits)


def test_forward_input_validation(debug_model: FoundationLM) -> None:
    with pytest.raises(ValueError):
        debug_model()
    with pytest.raises(ShapeError):
        debug_model(_ids(1, 4), attention_mask=torch.ones(1, 5))
    with pytest.raises(ValueError):
        debug_model(_ids(1, 4), logits_to_keep=-1)
    short = FoundationLM(load_model_config("debug", ["max_seq_len=16"]), seed=0)
    with pytest.raises(ContextLengthError):
        short(_ids(1, 17))


@pytest.mark.parametrize("cache_kind", ["dynamic", "static"])
@pytest.mark.parametrize("window", [64, 4])
def test_incremental_decoding_with_kv_cache_matches_full_forward(cache_kind: str, window: int) -> None:
    config = load_model_config("debug", [f"attention.sliding_window={window}"])
    model = FoundationLM(config, seed=0).eval()
    ids = _ids(2, 12, seed=1)
    if cache_kind == "dynamic":
        cache = DynamicKVCache(config.num_layers)
    else:
        cache = StaticKVCache(config.num_layers, 2, config.num_kv_heads, config.head_dim, 12)
    with torch.no_grad():
        full = model(ids).logits
        pieces = [model(ids[:, :7], kv_cache=cache).logits]
        for t in range(7, 12):
            pieces.append(model(ids[:, t : t + 1], kv_cache=cache).logits)
    assert cache.get_seq_length() == 12
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=1e-4, atol=1e-5)
    if cache_kind == "static":
        with pytest.raises(ResourceLimitError), torch.no_grad():
            model(ids[:, :1], kv_cache=cache)  # capacity exhausted


def test_use_cache_creates_a_dynamic_cache(debug_model: FoundationLM) -> None:
    with torch.no_grad():
        out = debug_model(_ids(1, 5), use_cache=True)
    assert isinstance(out.kv_cache, DynamicKVCache) and out.kv_cache.get_seq_length() == 5


def test_residual_stream_passes_through_when_block_outputs_are_zero() -> None:
    model = FoundationLM(load_model_config("debug"), seed=0).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.attention.o_proj.weight.zero_()
            layer.ffn.down_proj.weight.zero_()
        out = model.model(_ids(2, 6), output_hidden_states=True)
    states = out.hidden_states
    assert states is not None
    for layer_input in states[1:-1]:
        assert torch.equal(layer_input, states[0])  # every block is exactly the identity
    torch.testing.assert_close(states[-1], model.model.final_norm(states[0]))


def test_decoder_block_uses_pre_norm_residual_wiring(debug_model: FoundationLM) -> None:
    block = debug_model.model.layers[1]
    x = torch.randn(2, 6, 128, generator=_gen(2))
    cos, sin = debug_model.model.rotary(torch.arange(6).unsqueeze(0).expand(2, 6))
    mask = build_attention_mask(2, 6, 6, device=x.device, sliding_window=block.attention.sliding_window)
    with torch.no_grad():
        out, aux = block(x, cos, sin, mask)
        h = x + block.attention(block.attention_norm(x), cos, sin, mask)
        expected = h + block.ffn(block.ffn_norm(h))
    assert aux is None
    torch.testing.assert_close(out, expected)


def test_one_backward_pass_reaches_every_parameter() -> None:
    model = FoundationLM(load_model_config("debug"), seed=0)
    ids = _ids(2, 16, seed=3)
    logits = model(ids[:, :-1]).logits
    loss = F.cross_entropy(logits.reshape(-1, 320), ids[:, 1:].reshape(-1))
    loss.backward()  # gradients only: no optimizer exists and nothing is updated
    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert float(param.grad.abs().sum()) > 0, name


def test_bfloat16_forward_is_finite_and_keeps_float32_logits() -> None:
    model = FoundationLM(load_model_config("debug"), seed=0).eval().to(torch.bfloat16)
    with torch.no_grad():
        logits = model(_ids(2, 9)).logits
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
    assert model.model.rotary.inv_freq.dtype == torch.float32
