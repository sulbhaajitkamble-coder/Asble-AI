"""Optional performance helpers and analytic estimates (tiny sizes; nothing is trained).

The throughput helper measures how fast the decoding loop runs on random weights.  It is a
software check, not a benchmark of model quality, and the sizes here are a few tokens.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.estimates import (  # noqa: E402
    _mean_attended_context,
    count_parameters,
    forward_flops_per_token,
    training_flops_per_token,
    training_memory_estimate,
)
from foundation_model.generation.engine import GenerationEngine  # noqa: E402
from foundation_model.runtime.optimization import (  # noqa: E402
    maybe_compile,
    measure_decode_throughput,
    memory_report,
    module_memory_bytes,
    profile_forward,
)
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def model() -> FoundationLM:
    return FoundationLM(load_model_config("debug"), seed=0).eval()


def test_memory_report_counts_tied_weights_once(model: FoundationLM) -> None:
    sizes = module_memory_bytes(model)
    assert sizes["parameters"] == 779_648 * 4  # float32, tied embedding/head counted once
    assert "model" in memory_report(model)
    assert maybe_compile(model, enabled=False) is model  # compilation is opt-in


def test_profile_forward_returns_a_table(model: FoundationLM) -> None:
    table = profile_forward(model, torch.randint(64, 320, (1, 8)), steps=1, row_limit=5)
    assert "CPU" in table


def test_decode_throughput_is_labelled_as_software_only(model: FoundationLM) -> None:
    engine = GenerationEngine(model, load_tokenizer("byte_level"))
    result = measure_decode_throughput(engine, batch_size=1, prompt_tokens=4, new_tokens=3).to_dict()
    assert result["weights_status"] == "random_init" and "says nothing about output quality" in result["note"]
    assert result["new_tokens"] == 3 and result["decode_seconds"] >= 0
    with pytest.raises(ValueError, match="small micro-benchmarks"):
        measure_decode_throughput(engine, batch_size=64, prompt_tokens=1024, new_tokens=1024)


@pytest.mark.parametrize(("seq_len", "window"), [(1, None), (10, None), (10, 4), (10, 10), (7, 3), (512, 64)])
def test_mean_attended_context_matches_brute_force(seq_len: int, window: int | None) -> None:
    brute = sum(min(i + 1, window or seq_len) for i in range(seq_len)) / seq_len
    assert _mean_attended_context(seq_len, window) == pytest.approx(brute)


def test_flop_and_memory_estimates_are_consistent() -> None:
    dense, moe = load_model_config("research"), load_model_config("research_moe")
    n = count_parameters(dense).total
    assert forward_flops_per_token(dense, 1024) > 2 * count_parameters(dense).non_embedding
    assert forward_flops_per_token(dense, 4096) > forward_flops_per_token(dense, 1024)  # attention grows with context
    assert training_flops_per_token(dense, 1024) == pytest.approx(3 * forward_flops_per_token(dense, 1024))
    # MoE: compute follows the active parameters, not the total
    moe_counts = count_parameters(moe)
    assert forward_flops_per_token(moe, 1024) < 2 * moe_counts.total
    est = training_memory_estimate(dense, 4, 1024)
    assert (est.parameters, est.gradients, est.optimizer_states) == (4 * n, 4 * n, 8 * n)
    assert training_memory_estimate(dense, 4, 1024, activation_checkpointing=True).activations < est.activations
    assert est.total == est.parameters + est.gradients + est.optimizer_states + est.activations + est.logits
