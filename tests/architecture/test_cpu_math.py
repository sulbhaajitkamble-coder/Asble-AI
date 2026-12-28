"""bf16 products by float32 blocks on CPUs without native bf16 math (architecture/cpu_math.py).

Each test sets ``FM_BF16_MATH`` itself, so it means the same on every CPU: ``fp32`` makes long
bf16 products use the blocks, ``native`` keeps ``F.linear``.  Small block sizes make the tests
cross several blocks and chunks with small tensors."""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn.functional as F

from foundation_model.adapters.config import LoRAConfig
from foundation_model.adapters.lora import attach_lora
from foundation_model.architecture import cpu_math as M
from foundation_model.architecture import quantization as Q
from foundation_model.architecture.model.language_model import FoundationLM
from foundation_model.core.config import load_model_config

BF16 = torch.bfloat16


@pytest.fixture(autouse=True)
def _fresh_choice(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Small blocks, and the choice read again in each test."""
    monkeypatch.setattr(M, "BLOCK_WEIGHTS", 64 * 48)
    monkeypatch.setattr(M, "BLOCK_RESULTS", 64 * 40)
    monkeypatch.setattr(M, "CHUNK_VALUES", 48 * 70)
    M._native.cache_clear()
    yield
    M._native.cache_clear()


def _data(tokens: int, in_features: int = 48, out_features: int = 200, seed: int = 0) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, in_features, generator=g).to(BF16)
    w = (torch.randn(out_features, in_features, generator=g) * 0.1).to(BF16)
    b = (torch.randn(out_features, generator=g) * 0.1).to(BF16)
    return x, w, b


def _rounded_once(got: torch.Tensor, exact: torch.Tensor) -> None:
    """``got`` is ``exact`` rounded to bf16: within one bf16 step (2**-7 relative), elementwise."""
    assert got.dtype == BF16
    assert torch.all((got.float() - exact).abs() <= exact.abs() * 2.0 ** -7 + 1e-6)


@pytest.mark.parametrize("tokens", [32, 70, 300])
@pytest.mark.parametrize("with_bias", [False, True])
def test_long_products_are_the_exact_product_rounded_once(monkeypatch: pytest.MonkeyPatch, tokens: int,
                                                          with_bias: bool) -> None:
    monkeypatch.setenv("FM_BF16_MATH", "fp32")
    x, w, b = _data(tokens)
    bias = b if with_bias else None
    assert M.uses_blocks(x, w)
    got = M.linear(x, w, bias)
    _rounded_once(got, F.linear(x.float(), w.float(), None if bias is None else bias.float()))
    got3 = M.linear(x.reshape(2, tokens // 2, -1), w, bias)  # leading dimensions are kept
    assert got3.shape == (2, tokens // 2, 200) and torch.equal(got3.reshape(tokens, 200), got)


def test_short_products_and_the_native_choice_are_plain_f_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FM_BF16_MATH", "fp32")
    x, w, b = _data(M.MIN_TOKENS - 1)
    assert not M.uses_blocks(x, w) and torch.equal(M.linear(x, w, b), F.linear(x, w, b))
    xf, wf = x.float(), w.float()  # float32 values are never re-blocked
    assert not M.uses_blocks(torch.randn(100, 48), wf) and torch.equal(M.linear(xf, wf), F.linear(xf, wf))
    monkeypatch.setenv("FM_BF16_MATH", "native")
    x, w, b = _data(300)
    assert not M.uses_blocks(x, w) and torch.equal(M.linear(x, w, b), F.linear(x, w, b))


def test_auto_asks_the_cpu_and_unknown_choices_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    x, w, _b = _data(100)
    monkeypatch.delenv("FM_BF16_MATH", raising=False)
    for native in (True, False):
        monkeypatch.setattr(M, "cpu_has_native_bf16", lambda native=native: native)
        M._native.cache_clear()
        assert M.native_bf16_math() is native and M.uses_blocks(x, w) is (not native)
        assert M.work_dtype(BF16) == (BF16 if native else torch.float32) and M.work_dtype(torch.float32) == torch.float32
    monkeypatch.setenv("FM_BF16_MATH", "fp23")
    with pytest.raises(ValueError, match="FM_BF16_MATH"):
        M.native_bf16_math()


def test_reports_record_how_bf16_products_are_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    for choice, math in (("fp32", "fp32"), ("native", "native")):
        monkeypatch.setenv("FM_BF16_MATH", choice)
        env = M.math_environment()
        assert env["bf16_math"] == math and env["bf16_math_reason"] == f"FM_BF16_MATH={choice}"
    assert env["threads"] == torch.get_num_threads() and env["torch"] == torch.__version__
    assert env["cpu"] and env["cpu_capability"] == torch.backends.cpu.get_cpu_capability()
    if os.name == "posix":  # the process's peak memory so far, next to the results; at least what torch holds
        assert isinstance(env["peak_memory_bytes"], int) and env["peak_memory_bytes"] > 50 * 2**20
    monkeypatch.delenv("FM_BF16_MATH")
    for native, reason in ((False, "this CPU has neither AMX nor AVX-512 BF16"), (True, "this CPU has AMX")):
        monkeypatch.setattr(M, "_cpu_bf16", lambda native=native, reason=reason: (native, reason))
        M._native.cache_clear()
        env = M.math_environment()
        assert env["bf16_math"] == ("native" if native else "fp32") and env["bf16_math_reason"] == reason
    M._native.cache_clear()


def test_the_input_gradient_is_computed_by_blocks_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FM_BF16_MATH", "fp32")
    x, w, b = _data(150)
    grad_out = torch.randn(150, 200, generator=torch.Generator().manual_seed(3)).to(BF16)
    xg = x.clone().requires_grad_(True)
    y = M.linear(xg, w, b)
    nodes, seen = [y.grad_fn], []
    while nodes:  # the names of the backward graph's nodes
        node = nodes.pop()
        if node is not None:
            seen.append(type(node).__name__)
            nodes.extend(n for n, _i in node.next_functions)
    assert any("FrozenWeightProduct" in name for name in seen), seen
    y.backward(grad_out)
    assert xg.grad is not None
    _rounded_once(xg.grad, grad_out.float() @ w.float())


def test_a_weight_that_needs_a_gradient_is_left_to_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FM_BF16_MATH", "fp32")
    x, w, b = _data(100)
    grads = []
    for product in (M.linear, F.linear):
        wg = w.clone().requires_grad_(True)
        product(x, wg, b).float().sum().backward()
        grads.append(wg.grad)
    assert torch.equal(grads[0], grads[1])


@pytest.mark.parametrize("first", ["inference_mode", "no_grad"])
def test_buffers_serve_calls_in_and_out_of_inference_mode(monkeypatch: pytest.MonkeyPatch, first: str) -> None:
    monkeypatch.setenv("FM_BF16_MATH", "fp32")
    M.SCRATCH.buffers.clear()  # this thread's buffers are made by the first call below
    x, w, b = _data(100)
    modes = {"inference_mode": torch.inference_mode, "no_grad": torch.no_grad}
    results = []
    for name in (first, *(m for m in modes if m != first)):
        with modes[name]():
            results.append(M.linear(x, w, b).clone())
    assert torch.equal(results[0], results[1])


def test_threads_share_layers_without_sharing_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FM_BF16_MATH", "fp32")
    _x, w, b = _data(1)
    inputs = [_data(60 + 17 * i, seed=i)[0] for i in range(8)]
    expected = [M.linear(x, w, b) for x in inputs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda x: M.linear(x, w, b), inputs * 3))
    for i, y in enumerate(got):
        assert torch.equal(y, expected[i % len(inputs)])


def _bf16_model() -> FoundationLM:
    return FoundationLM(load_model_config("debug"), seed=0).to(BF16)


def test_a_bf16_model_reads_a_prompt_the_same_by_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = torch.randint(0, 200, (2, 40), generator=torch.Generator().manual_seed(5))
    results = {}
    for choice in ("native", "fp32"):
        monkeypatch.setenv("FM_BF16_MATH", choice)
        model = _bf16_model().eval()
        with torch.no_grad():
            results[choice] = model(ids).logits.float()
    native, blocks = results["native"], results["fp32"]
    assert ((blocks - native).norm() / native.norm()).item() < 0.02  # bf16 rounding of each layer, nothing more
    assert (blocks.argmax(-1) == native.argmax(-1)).float().mean().item() > 0.9


def test_lora_training_gets_the_same_gradients_by_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = torch.randint(0, 200, (2, 40), generator=torch.Generator().manual_seed(6))
    grads = {}
    for choice in ("native", "fp32"):
        monkeypatch.setenv("FM_BF16_MATH", choice)
        model = _bf16_model()
        adapters = attach_lora(model, LoRAConfig(rank=4, alpha=8.0))
        with torch.no_grad():
            for _name, adapter in adapters.items():
                adapter.lora_B.copy_(torch.randn(adapter.lora_B.shape, generator=torch.Generator().manual_seed(1)) * 0.05)
        model.train()
        model(ids).logits.float().logsumexp(-1).mean().backward()
        assert all(p.grad is None for p in model.parameters())  # the base stays frozen
        grads[choice] = {k: v.grad.float() for k, v in adapters.named_parameters() if v.grad is not None}
    assert grads["native"].keys() == grads["fp32"].keys() and grads["native"]
    for key, native in grads["native"].items():
        blocks = grads["fp32"][key]
        assert ((blocks - native).norm() / native.norm().clamp_min(1e-12)).item() < 0.05, key


@pytest.mark.parametrize("spec", [Q.QuantSpec("int8"), Q.QuantSpec("int4", 32)], ids=["int8", "int4"])
def test_quantized_blocks_are_float32_where_bf16_is_slow(monkeypatch: pytest.MonkeyPatch, spec: Q.QuantSpec) -> None:
    w = torch.randn(96, 64, generator=torch.Generator().manual_seed(4)) * 0.02
    group = Q.int4_group_size_for(64, spec.group_size) if spec.method == "int4" else 0
    layer = Q.QuantizedLinear(64, 96, bias=False, method=spec.method, group_size=group)
    for suffix, tensor in Q.quantize_weight(w, spec).items():
        getattr(layer, suffix).copy_(tensor)
    x = torch.randn(130, 64, generator=torch.Generator().manual_seed(2)).to(BF16)
    exact = F.linear(x.float(), layer.dequantized_weight(torch.float32))
    for choice, dtype in (("native", BF16), ("fp32", torch.float32)):
        monkeypatch.setenv("FM_BF16_MATH", choice)
        M._native.cache_clear()
        M.SCRATCH.buffers.pop("block", None)
        with torch.no_grad():
            got = layer(x)
        assert M.SCRATCH.buffers["block"].dtype == dtype
        assert ((got.float() - exact).norm() / exact.norm()).item() < 0.01


def test_peak_memory_is_none_where_the_system_does_not_say(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import sys

    from foundation_model.core import device

    monkeypatch.setattr(device, "_PROC_STATUS", tmp_path / "no-proc" / "status")  # as on Windows: no /proc
    monkeypatch.setitem(sys.modules, "resource", None)  # and import resource fails
    assert device.peak_memory_bytes() is None
    assert device.reset_peak_memory() is False and device.peak_memory_since_reset() is None
