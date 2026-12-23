"""Mixture-of-experts routing, combination, capacity and balancing (synthetic tensors only)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.experts.load_balancing import (  # noqa: E402
    AuxLossFreeBalancer,
    expert_utilization,
    load_balancing_loss,
    router_z_loss,
    tokens_per_expert,
)
from foundation_model.architecture.experts.moe import MoEFeedForward  # noqa: E402
from foundation_model.architecture.experts.router import TopKRouter  # noqa: E402
from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import ShapeError  # noqa: E402


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _moe(seed: int = 0, *overrides: str) -> MoEFeedForward:
    torch.manual_seed(seed)
    return MoEFeedForward(load_model_config("debug_moe", list(overrides)), layer_idx=1).double()


def _manual_moe(moe: MoEFeedForward, flat: torch.Tensor, keep=None) -> torch.Tensor:
    """Reference: sum_j w_j * expert_{e_j}(x) per token, plus the shared experts."""
    route = moe.router(flat)
    expected = torch.zeros_like(flat)
    for t in range(flat.shape[0]):
        for j in range(moe.top_k):
            if keep is not None and not keep(t, j):
                continue
            expert = int(route.expert_indices[t, j])
            expected[t] += route.expert_weights[t, j] * moe.experts[expert](flat[t : t + 1])[0]
    if moe.shared_experts is not None:
        expected += moe.shared_experts(flat)
    return expected


# --------------------------------------------------------------------------- router
def test_router_selects_top_k_and_normalizes_weights() -> None:
    torch.manual_seed(0)
    router = TopKRouter(8, 4, 2).double()
    x = torch.randn(10, 8, generator=_gen(1), dtype=torch.float64)
    out = router(x)
    probs = torch.softmax(x @ router.gate.weight.T, dim=-1)
    torch.testing.assert_close(out.router_probs, probs)
    assert torch.equal(out.expert_indices, torch.topk(probs, 2, dim=-1).indices)
    torch.testing.assert_close(out.expert_weights.sum(dim=-1), torch.ones(10, dtype=torch.float64))
    expected_weights = probs.gather(-1, out.expert_indices)
    torch.testing.assert_close(out.expert_weights, expected_weights / expected_weights.sum(-1, keepdim=True))
    with pytest.raises(ShapeError):
        router(torch.zeros(2, 3, 8))
    with pytest.raises(ValueError):
        TopKRouter(8, 4, 5)


def test_selection_bias_changes_which_experts_but_not_their_weights() -> None:
    torch.manual_seed(1)
    router = TopKRouter(8, 4, 2).double()
    x = torch.randn(12, 8, generator=_gen(2), dtype=torch.float64)
    with torch.no_grad():
        router.selection_bias[3] = 10.0  # force expert 3 into every token's selection
    out = router(x)
    assert bool((out.expert_indices == 3).any(dim=-1).all())
    chosen = out.router_probs.gather(-1, out.expert_indices)  # unbiased probabilities
    torch.testing.assert_close(out.expert_weights, chosen / chosen.sum(-1, keepdim=True))
    assert not router.selection_bias.requires_grad


def test_selection_bias_stays_float32_when_the_router_is_cast() -> None:
    router = TopKRouter(8, 4, 2)
    with torch.no_grad():
        router.selection_bias.fill_(1e-4)
    router.to(torch.bfloat16)
    assert router.gate.weight.dtype == torch.bfloat16
    assert router.selection_bias.dtype == torch.float32
    assert float(router.selection_bias[0]) == pytest.approx(1e-4)


# --------------------------------------------------------------------------- layer
def test_dropless_moe_output_equals_the_per_token_reference() -> None:
    moe = _moe(0).eval()  # eval_capacity_factor is null in debug_moe -> dropless
    x = torch.randn(2, 5, 128, generator=_gen(3), dtype=torch.float64)
    out, aux = moe(x)
    flat = x.reshape(-1, 128)
    torch.testing.assert_close(out.reshape(-1, 128), _manual_moe(moe, flat))
    assert aux.capacity == 10 * moe.top_k and aux.dropped_fraction == 0.0
    assert int(aux.tokens_per_expert.sum()) == 10 * moe.top_k


def test_capacity_limit_drops_overflowing_assignments_in_priority_order() -> None:
    moe = _moe(1).train()  # capacity_factor 1.25 applies in training mode
    with torch.no_grad():
        moe.router.selection_bias[0] = 10.0  # every token's first choice becomes expert 0
    n_tokens = 10
    x = torch.randn(1, n_tokens, 128, generator=_gen(4), dtype=torch.float64)
    capacity = moe.capacity(n_tokens)
    assert capacity == max(moe.min_capacity, math.ceil(1.25 * n_tokens * moe.top_k / moe.num_experts)) == 7
    out, aux = moe(x)
    flat = x.reshape(-1, 128)
    load = aux.tokens_per_expert
    kept = int(torch.clamp(load, max=capacity).sum())
    assert int(load[0]) == n_tokens  # expert 0 is oversubscribed
    assert aux.dropped_fraction == pytest.approx(1.0 - kept / (n_tokens * moe.top_k))

    # first-choice assignments are served in token order: tokens >= capacity lose expert 0
    route = moe.router(flat)
    assert bool((route.expert_indices[:, 0] == 0).all())
    keep = lambda t, j: not (j == 0 and t >= capacity)  # noqa: E731
    torch.testing.assert_close(out.reshape(-1, 128), _manual_moe(moe, flat, keep))


def test_balancing_losses_take_their_reference_values() -> None:
    n_tokens, experts, top_k = 8, 4, 2
    uniform = torch.full((n_tokens, experts), 1.0 / experts)
    round_robin = torch.arange(n_tokens * top_k).reshape(n_tokens, top_k) % experts
    assert float(load_balancing_loss(uniform, round_robin, experts)) == pytest.approx(1.0)
    collapsed = torch.zeros(n_tokens, experts)
    collapsed[:, 0] = 1.0
    to_zero = torch.zeros(n_tokens, 1, dtype=torch.long)
    assert float(load_balancing_loss(collapsed, to_zero, experts)) == pytest.approx(experts)
    assert float(router_z_loss(torch.zeros(n_tokens, experts))) == pytest.approx(math.log(experts) ** 2)
    assert torch.equal(tokens_per_expert(round_robin, experts), torch.full((experts,), 4))


def test_expert_utilization_summary() -> None:
    balanced = expert_utilization(torch.tensor([5, 5, 5, 5]))
    assert balanced == {"max_over_mean": 1.0, "normalized_entropy": pytest.approx(1.0), "unused_experts": 0.0}
    collapsed = expert_utilization(torch.tensor([12, 0, 0, 0]))
    assert collapsed == {"max_over_mean": 4.0, "normalized_entropy": 0.0, "unused_experts": 3.0}


def test_aux_loss_free_balancer_nudges_bias_towards_balance() -> None:
    router = TopKRouter(8, 4, 2)
    AuxLossFreeBalancer(update_rate=0.01).update(router, torch.tensor([10, 2, 2, 2]))
    torch.testing.assert_close(router.selection_bias, torch.tensor([-0.01, 0.01, 0.01, 0.01]))
    with pytest.raises(ValueError):
        AuxLossFreeBalancer(update_rate=-1.0)


def test_moe_model_forward_reports_aux_losses_and_router_gradients() -> None:
    config = load_model_config("debug_moe")
    model = FoundationLM(config, seed=0)
    assert config.moe_layer_flags() == [False, True, True, True]
    ids = torch.randint(0, 320, (2, 12), generator=_gen(5))
    out = model(ids)
    assert len(out.moe_aux) == 3 and out.aux_loss is not None and out.aux_loss.dim() == 0
    assert float(out.aux_loss.detach()) > 0
    (out.logits.mean() + out.aux_loss).backward()  # one backward pass; no optimizer step
    for layer in model.model.layers[1:]:
        grad = layer.ffn.router.gate.weight.grad
        assert grad is not None and float(grad.abs().sum()) > 0
