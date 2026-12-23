"""Configuration options beyond the stock profiles, on tiny random-weight models.

Each option is built on the meta device (its parameter count must equal the analytic count)
and then for real at ``debug`` size, where one synthetic forward pass must give finite
logits of the right shape.  KV-cache cropping and reordering, the layer schedules and
gradient checkpointing are checked against direct recomputation.  Nothing is trained.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.attention.kv_cache import DynamicKVCache, StaticKVCache  # noqa: E402
from foundation_model.architecture.experts.moe import MoEFeedForward  # noqa: E402
from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import ResourceLimitError  # noqa: E402
from foundation_model.core.estimates import count_parameters  # noqa: E402

DENSE_OPTIONS = {
    "sandwich_norm": ["norm.placement=sandwich"],
    "layernorm_with_bias": ["norm.type=layernorm", "norm.bias=true"],
    "geglu": ["ffn.type=geglu"],
    "reglu_explicit_size": ["ffn.type=reglu", "ffn.intermediate_size=200"],
    "plain_mlp": ["ffn.type=mlp", "ffn.activation=gelu_tanh"],
    "attention_bias_and_softcap": ["attention.bias=true", "attention.softcap=30.0"],
    "multi_head": ["attention.num_kv_heads=4"],
    "multi_query": ["attention.num_kv_heads=1"],
    "partial_interleaved_rotary": ["rope.rotary_fraction=0.5", "rope.interleaved=true"],
    "yarn_scaling": ["rope.scaling.type=yarn", "rope.scaling.factor=4.0", "rope.scaling.original_max_seq_len=128"],
    "untied_softcapped_head": ["output.tie_word_embeddings=false", "output.final_logit_softcap=15.0"],
    "small_init_scaled_embeddings": ["init.method=small_init", "embedding_multiplier=2.0"],
}
MOE_OPTIONS = {
    "shared_expert_and_interval": ["moe.num_shared_experts=1", "moe.first_dense_layers=1", "moe.layer_interval=2"],
    "sigmoid_router_aux_free": ["moe.scoring=sigmoid", "moe.balancing=aux_free"],
    "jitter_and_tight_capacity": ["moe.router_jitter=0.1", "moe.capacity_factor=1.0"],
}
CASES = [("debug", o) for o in DENSE_OPTIONS.values()] + [("debug_moe", o) for o in MOE_OPTIONS.values()]
IDS = [*DENSE_OPTIONS, *MOE_OPTIONS]


@pytest.mark.parametrize(("profile", "overrides"), CASES, ids=IDS)
def test_option_builds_counts_and_runs(profile: str, overrides: list[str]) -> None:
    config = load_model_config(profile, overrides)
    with torch.device("meta"):
        meta = FoundationLM(config, init_weights=False)
    assert meta.num_parameters() == count_parameters(config).total

    model = FoundationLM(config, seed=0)
    ids = torch.randint(64, config.vocab_size, (2, 12), generator=torch.Generator().manual_seed(1))
    for training in (False, True):  # train mode exercises router jitter and capacity limits
        model.train(training)
        with torch.no_grad():
            logits = model(ids).logits
        assert logits.shape == (2, 12, config.vocab_size)
        assert torch.isfinite(logits).all()


def test_layer_schedules() -> None:
    alternating = load_model_config("debug", ["num_layers=6", "attention.pattern=alternating", "attention.global_every=3"])
    assert alternating.layer_attention_types() == ["local", "local", "global", "local", "local", "global"]
    explicit = load_model_config("debug", ["attention.layer_types=[global, local, local, global]"])
    assert explicit.layer_attention_types() == ["global", "local", "local", "global"]
    moe = load_model_config("debug_moe", ["moe.first_dense_layers=1", "moe.layer_interval=2"])
    assert moe.moe_layer_flags() == [False, True, False, True]
    model = FoundationLM(moe, seed=0)
    blocks = model.model.layers
    assert [isinstance(b.ffn, MoEFeedForward) for b in blocks] == moe.moe_layer_flags()
    assert [b.attention.attention_type for b in blocks] == moe.layer_attention_types()


def test_gradient_checkpointing_gives_identical_gradients() -> None:
    ids = torch.randint(64, 320, (2, 16), generator=torch.Generator().manual_seed(0))
    gradients = []
    for enabled in ("false", "true"):
        model = FoundationLM(load_model_config("debug", [f"gradient_checkpointing={enabled}"]), seed=0).train()
        model(ids).logits.logsumexp(-1).mean().backward()  # any scalar; no optimizer, no update
        gradients.append({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})
    assert gradients[0].keys() == gradients[1].keys() and gradients[0]
    for name, grad in gradients[0].items():
        torch.testing.assert_close(gradients[1][name], grad, msg=name)


@pytest.fixture(scope="module")
def debug_model() -> FoundationLM:
    return FoundationLM(load_model_config("debug"), seed=0).eval()


@pytest.mark.parametrize("kind", ["dynamic", "static"])
def test_cropping_the_cache_rewinds_decoding(debug_model: FoundationLM, kind: str) -> None:
    config = debug_model.config
    ids = torch.randint(64, 320, (1, 6), generator=torch.Generator().manual_seed(2))
    new = torch.tensor([[100]])
    cache = (DynamicKVCache(config.num_layers) if kind == "dynamic" else
             StaticKVCache(config.num_layers, 1, config.num_kv_heads, config.head_dim, 16))
    with torch.no_grad():
        debug_model(ids, kv_cache=cache)
        cache.crop(4)
        assert cache.get_seq_length() == 4
        step = debug_model(new, kv_cache=cache).logits[:, -1]
        full = debug_model(torch.cat([ids[:, :4], new], dim=1)).logits[:, -1]
    torch.testing.assert_close(step, full, rtol=1e-4, atol=1e-5)


def test_reordering_the_cache_follows_the_batch(debug_model: FoundationLM) -> None:
    ids = torch.randint(64, 320, (2, 5), generator=torch.Generator().manual_seed(3))
    nxt = torch.tensor([[90], [91]])
    cache = DynamicKVCache(debug_model.config.num_layers)
    with torch.no_grad():
        debug_model(ids, kv_cache=cache)
        cache.reorder(torch.tensor([1, 0]))
        step = debug_model(nxt, kv_cache=cache).logits[:, -1]
        full = debug_model(torch.cat([ids.flip(0), nxt], dim=1)).logits[:, -1]
    torch.testing.assert_close(step, full, rtol=1e-4, atol=1e-5)


def test_static_cache_refuses_to_overflow() -> None:
    cache = StaticKVCache(1, 1, 2, 4, 3)
    kv = torch.zeros(1, 2, 2, 4)
    cache.update(0, kv, kv)
    with pytest.raises(ResourceLimitError, match="overflow"):
        cache.update(0, kv, kv)
    assert cache.memory_bytes() == 2 * 1 * 2 * 3 * 4 * 4  # keys + values, float32
