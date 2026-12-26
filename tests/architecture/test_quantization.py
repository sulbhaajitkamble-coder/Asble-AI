"""Weight-only int8 / int4 quantization: storage format, kernels, model surgery and loading.

Every check compares against an independent reference: the dequantized weight applied with
an ordinary matrix product, or the floating-point model.  Nothing here downloads anything.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from foundation_model.architecture import quantization as Q  # noqa: E402
from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import CheckpointError, ConfigError  # noqa: E402
from foundation_model.core.metadata import WeightsStatus  # noqa: E402
from foundation_model.runtime.model_loader import load_checkpoint, write_checkpoint  # noqa: E402


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def _weight(rows: int, cols: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)) * 0.02


def test_int8_round_trip_is_close_and_symmetric() -> None:
    w = _weight(48, 64)
    q, s = Q.quantize_int8(w)
    assert q.dtype == torch.int8 and s.dtype == torch.bfloat16 and q.shape == w.shape and s.shape == (48,)
    assert int(q.abs().max()) <= 127
    assert _rel(Q.dequantize_int8(q, s), w) < 0.01
    # each row's largest weight maps to +-127
    assert bool((q.abs().amax(dim=1) >= 126).all())


def test_int4_packing_order_and_parameters() -> None:
    # one row, one group of 32: values 0..31 spread evenly -> codes 0..15 in pairs
    w = torch.linspace(-1.0, 1.0, 32).unsqueeze(0)
    packed, params = Q.quantize_int4(w, 32)
    assert packed.shape == (1, 16) and packed.dtype == torch.uint8 and params.shape == (1, 1, 2)
    codes = Q._int4_codes(packed)[0]
    assert codes.tolist() == sorted(codes.tolist())  # monotone input -> monotone codes
    low, high = int(packed[0, 0]) & 0x0F, int(packed[0, 0]) >> 4
    assert (low, high) == (int(codes[0]), int(codes[1]))  # low nibble = even column
    assert _rel(Q.dequantize_int4(packed, params), w) < 0.07  # 32 even steps on 16 levels: ~0.06


@pytest.mark.parametrize("group", [32, 64, 128])
def test_int4_round_trip_error_is_bounded(group: int) -> None:
    w = _weight(64, 256, seed=group)
    packed, params = Q.quantize_int4(w, group)
    assert params.shape == (256 // group, 64, 2)
    assert _rel(Q.dequantize_int4(packed, params), w) < 0.11  # Gaussian weights: ~0.08-0.10


def test_group_size_falls_back_to_a_divisor() -> None:
    assert Q.int4_group_size_for(576, 128) == 64
    assert Q.int4_group_size_for(1536, 128) == 128
    with pytest.raises(ConfigError):
        Q.int4_group_size_for(100, 128)


def _quantized_linear(w: torch.Tensor, bias: torch.Tensor | None, spec: Q.QuantSpec) -> Q.QuantizedLinear:
    rows, cols = w.shape
    group = Q.int4_group_size_for(cols, spec.group_size) if spec.method == "int4" else 0
    layer = Q.QuantizedLinear(cols, rows, bias=bias is not None, method=spec.method, group_size=group)
    for suffix, tensor in Q.quantize_weight(w, spec).items():
        getattr(layer, suffix).copy_(tensor)
    if bias is not None:
        with torch.no_grad():
            layer.bias.copy_(bias)
    return layer


@pytest.mark.parametrize("spec", [Q.QuantSpec("int8"), Q.QuantSpec("int4", 64), Q.QuantSpec("int4", 128)],
                         ids=["int8", "int4-g64", "int4-g128"])
@pytest.mark.parametrize("rows", [96, 100])  # 100 is not a multiple of 16: int4 falls back to dequantizing
@pytest.mark.parametrize("tokens", [1, 3, 9, 30])  # 2, 6, 18 and 60 rows: kernels up to 16 (int8) or 48 (int4)
def test_quantized_linear_matches_its_dequantized_weight(spec: Q.QuantSpec, rows: int, tokens: int) -> None:
    w, bias = _weight(rows, 256, seed=rows), torch.randn(rows) * 0.01
    layer = _quantized_linear(w, bias.to(torch.bfloat16), spec)
    x = torch.randn(2, tokens, 256, dtype=torch.bfloat16)
    reference = F.linear(x.float(), layer.dequantized_weight(), bias.to(torch.bfloat16).float())
    out = layer(x)
    assert out.shape == (2, tokens, rows) and out.dtype == torch.bfloat16
    assert _rel(out, reference) < 0.01
    assert layer.uses_int4_kernel == (spec.method == "int4" and rows % 16 == 0)


def test_quantized_linear_keeps_a_float32_caller_in_float32() -> None:
    layer = _quantized_linear(_weight(32, 64), None, Q.QuantSpec("int8"))
    out = layer(torch.randn(1, 64))
    assert out.dtype == torch.float32


_SPECS = [Q.QuantSpec("int8"), Q.QuantSpec("int4", 32), Q.QuantSpec("int4", 64)]
_SPEC_IDS = ["int8", "int4-g32", "int4-g64"]


@pytest.fixture
def small_blocks(monkeypatch):  # type: ignore[no-untyped-def]
    """Blocks of 64 rows for 256 inputs and int4 steps of 24 rows, so a layer spans several, the last partial."""
    monkeypatch.setattr(Q, "_BLOCK_WEIGHTS", 64 * 256)
    monkeypatch.setattr(Q, "_INT4_STEP_WEIGHTS", 24 * 256)


@pytest.mark.parametrize("spec", _SPECS, ids=_SPEC_IDS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_blocks_hold_exactly_the_dequantized_weight(spec: Q.QuantSpec, dtype: torch.dtype, small_blocks) -> None:  # type: ignore[no-untyped-def]
    layer = _quantized_linear(_weight(200, 256, seed=3), None, spec)  # 200 rows: blocks of 64, 64, 64 and 8
    assert Q._block_rows(200, 256) == 64
    rows = torch.full((200, 256), float("nan"), dtype=dtype)
    for start in range(0, 200, 64):
        layer._dequantize_rows(start, min(200, start + 64), rows[start:start + 64])
    assert torch.equal(rows, layer.dequantized_weight(dtype))


@pytest.mark.parametrize("spec", _SPECS, ids=_SPEC_IDS)
@pytest.mark.parametrize("rows", [200, 96, 100])  # several blocks, one block, and no int4 kernel
@pytest.mark.parametrize("tokens", [17, 49, 130])
def test_block_product_matches_the_dequantized_product(spec: Q.QuantSpec, rows: int, tokens: int,
                                                       small_blocks) -> None:  # type: ignore[no-untyped-def]
    w, bias = _weight(rows, 256, seed=rows + tokens), (torch.randn(rows) * 0.01).to(torch.bfloat16)
    layer = _quantized_linear(w, bias, spec)
    x = torch.randn(tokens, 256, dtype=torch.bfloat16)
    reference = F.linear(x.float(), layer.dequantized_weight(), bias.float())
    out = layer(x)
    assert out.shape == (tokens, rows) and out.dtype == torch.bfloat16
    assert _rel(out, reference) < 0.01  # bf16 inputs and outputs: about 0.003


@pytest.mark.parametrize("spec", _SPECS, ids=_SPEC_IDS)
def test_float32_compute_matches_the_dequantized_product_closely(spec: Q.QuantSpec, small_blocks) -> None:  # type: ignore[no-untyped-def]
    w = _weight(200, 256, seed=11)
    group = Q.int4_group_size_for(256, spec.group_size) if spec.method == "int4" else 0
    layer = Q.QuantizedLinear(256, 200, bias=True, method=spec.method, group_size=group, dtype=torch.float32)
    for suffix, tensor in Q.quantize_weight(w, spec).items():
        getattr(layer, suffix).copy_(tensor)
    with torch.no_grad():
        layer.bias.copy_(torch.randn(200) * 0.01)
    x = torch.randn(3, 40, 256)
    out = layer(x)
    reference = F.linear(x, layer.dequantized_weight(), layer.bias)
    assert out.dtype == torch.float32 and _rel(out, reference) < 1e-5


@pytest.mark.parametrize("spec, kernel_rows", [(Q.QuantSpec("int8"), Q._INT8_KERNEL_ROWS),
                                               (Q.QuantSpec("int4", 64), Q._INT4_KERNEL_ROWS)], ids=["int8", "int4"])
def test_kernels_serve_few_tokens_and_blocks_serve_many(spec: Q.QuantSpec, kernel_rows: int, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    layer = _quantized_linear(_weight(96, 256), None, spec)
    calls: list[int] = []
    real = Q.QuantizedLinear._block_product

    def counted(self, x2):  # type: ignore[no-untyped-def]
        calls.append(x2.shape[0])
        return real(self, x2)

    monkeypatch.setattr(Q.QuantizedLinear, "_block_product", counted)
    for tokens in (1, kernel_rows, kernel_rows + 1, 200):
        layer(torch.randn(tokens, 256, dtype=torch.bfloat16))
    assert calls == [kernel_rows + 1, 200]
    no_kernel = _quantized_linear(_weight(100, 256), None, Q.QuantSpec("int4", 64))  # 100 rows: no int4 kernel
    no_kernel(torch.randn(1, 256, dtype=torch.bfloat16))
    assert calls[-1] == 1


@pytest.mark.parametrize("spec", _SPECS, ids=_SPEC_IDS)
@pytest.mark.parametrize("tokens", [2, 60])
def test_gradients_flow_to_the_input(spec: Q.QuantSpec, tokens: int) -> None:
    layer = _quantized_linear(_weight(96, 256, seed=5), None, spec)
    x = torch.randn(tokens, 256, dtype=torch.bfloat16, requires_grad=True)
    layer(x).float().square().sum().backward()
    xr = x.detach().clone().requires_grad_(True)
    F.linear(xr, layer.dequantized_weight(torch.bfloat16)).float().square().sum().backward()
    assert x.grad is not None and xr.grad is not None and _rel(x.grad, xr.grad) < 0.01


def test_threads_share_a_layer_without_sharing_buffers(small_blocks) -> None:  # type: ignore[no-untyped-def]
    from concurrent.futures import ThreadPoolExecutor

    layers = [_quantized_linear(_weight(200, 256, seed=7), None, spec) for spec in _SPECS]
    inputs = [torch.randn(40 + i, 256, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(i))
              for i in range(12)]
    expected = [[F.linear(x.float(), layer.dequantized_weight()) for x in inputs] for layer in layers]

    def run(i: int) -> list[torch.Tensor]:
        return [layer(inputs[i]) for layer in layers]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(len(inputs))))
    for i, outs in enumerate(results):
        for j, out in enumerate(outs):
            assert out.shape == (40 + i, 200) and _rel(out, expected[j][i]) < 0.01


def test_spec_validation_and_records() -> None:
    with pytest.raises(ConfigError):
        Q.QuantSpec("int3").validate()
    with pytest.raises(ConfigError):
        Q.QuantSpec("int4", 100).validate()
    with pytest.raises(ConfigError):
        Q.QuantSpec("int8", 64).validate()
    spec = Q.QuantSpec("int4", 64)
    assert Q.QuantSpec.from_dict(spec.to_dict()) == spec
    with pytest.raises(CheckpointError):
        Q.QuantSpec.from_dict({"method": "int2"})


@pytest.fixture(scope="module")
def float_model() -> FoundationLM:
    return FoundationLM(load_model_config("debug"), seed=0).eval()


def _quantized_copy(model: FoundationLM, spec: Q.QuantSpec) -> tuple[FoundationLM, dict[str, torch.Tensor]]:
    with torch.device("meta"):
        probe = FoundationLM(model.config, init_weights=False)
    names = Q.quantized_module_names(probe, spec)
    state = Q.quantize_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()}, names, spec)
    with torch.device("meta"):
        quantized = FoundationLM(model.config, init_weights=False)
        assert Q.apply_quantization(quantized, spec) == names
    quantized.load_state_dict(state, strict=True, assign=True)
    Q.prepare_quantized(quantized)
    return quantized.eval(), state


@pytest.mark.parametrize("spec", [Q.QuantSpec("int8"), Q.QuantSpec("int4", 32)], ids=["int8", "int4"])
def test_quantized_model_tracks_the_float_model(float_model: FoundationLM, spec: Q.QuantSpec) -> None:
    quantized, _ = _quantized_copy(float_model, spec)
    assert quantized.config.num_layers >= 1
    assert any(isinstance(m, Q.QuantizedLinear) for m in quantized.modules())
    assert not any(isinstance(m, torch.nn.Linear) for n, m in quantized.named_modules() if n.startswith("model.layers."))
    ids = torch.randint(0, 300, (2, 12), generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        ref = float_model(ids).logits
        out = quantized(ids).logits  # 12 tokens: prompt path
        step = quantized(ids[:, :1]).logits  # 1 token: generation kernels
    assert _rel(out, ref) < (0.02 if spec.method == "int8" else 0.2)
    assert torch.allclose(step[:, -1], out[:, 0], atol=0.05, rtol=0.05)


def test_quantized_checkpoint_round_trip(tmp_path, float_model: FoundationLM) -> None:  # type: ignore[no-untyped-def]
    spec = Q.QuantSpec("int4", 32)
    quantized, state = _quantized_copy(float_model, spec)
    write_checkpoint(float_model.config, state, tmp_path / "ckpt", num_parameters=float_model.num_parameters(),
                     weights_status=WeightsStatus.RANDOM_INIT, use_safetensors=True,
                     extras={"quantization": spec.to_dict()})
    loaded = load_checkpoint(tmp_path / "ckpt")
    ids = torch.randint(0, 300, (1, 7), generator=torch.Generator().manual_seed(2))
    with torch.inference_mode():
        assert torch.equal(loaded.model(ids).logits, quantized(ids).logits)
    with pytest.raises(CheckpointError, match="bfloat16"):
        load_checkpoint(tmp_path / "ckpt", dtype="float32")


_MISALIGNED_CASE = r"""
import sys
import torch
import torch.nn.functional as F
from foundation_model.architecture import quantization as Q

def placed(t, offset):
    raw = torch.zeros(t.numel() * t.element_size() + 192, dtype=torch.uint8)
    start = (-raw.data_ptr()) % 64 + offset
    view = raw[start:start + t.numel() * t.element_size()].view(t.dtype).view(t.shape)
    view.copy_(t)
    return view

w = torch.randn(128, 64, generator=torch.Generator().manual_seed(1)) * 0.02
layer = Q.QuantizedLinear(64, 128, bias=False, method="int8")
q, s = Q.quantize_int8(w)
layer.qweight = placed(q, 8)  # as a tensor mapped from an older checkpoint file can be
layer.scales = placed(s, 2)
assert layer.qweight.data_ptr() % 16 == 8
for tokens in (1, 3, 4, 7, 16, 17):
    for x_offset in (0, 16):
        x = placed(torch.randn(tokens, 64, dtype=torch.bfloat16), x_offset)
        out = layer(x)
        ref = F.linear(x.float(), layer.dequantized_weight())
        assert float((out.float() - ref).norm() / ref.norm()) < 0.01, (tokens, x_offset)
print("ok")
"""


def test_int8_layers_never_feed_the_kernel_misaligned_memory() -> None:
    """On AVX-512 the kernel crashes on a weight off a 16-byte boundary (4+ tokens) or an input off a
    32-byte one, so this runs in a separate process: a crash fails the test instead of the run."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    src = str(Path(Q.__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-c", _MISALIGNED_CASE], env=env, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0 and result.stdout.strip() == "ok", (result.returncode, result.stderr[-2000:])


@pytest.mark.parametrize("first", ["inference_mode", "no_grad"])
def test_block_buffers_serve_calls_in_and_out_of_inference_mode(first: str) -> None:
    layers = [_quantized_linear(_weight(96, 256, seed=9), None, spec) for spec in _SPECS]
    x = torch.randn(70, 256, dtype=torch.bfloat16)
    modes = [torch.inference_mode, torch.no_grad]
    if first == "no_grad":
        modes.reverse()
    Q._SCRATCH.buffers.clear()  # this thread's buffers are made by the first call below
    for mode in modes:
        with mode():
            for layer in layers:
                assert _rel(layer(x), F.linear(x.float(), layer.dequantized_weight())) < 0.01


# ---------------------------------------------------------------------------------- one int4 copy in memory
def _known_int4_layout() -> bool:
    """x86 CPUs with AVX2 or AVX-512, whose packed layouts were found and are in ``_INT4_LAYOUTS``."""
    return torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512")


@pytest.mark.parametrize("math", ["fp32", "native"])
@pytest.mark.parametrize("group", [32, 64])
@pytest.mark.parametrize("sizes", [(64 * 256, 24 * 256), (256 * 256, 128 * 256)],
                         ids=["blocks-of-64-rows", "two-steps-per-block"])
def test_int4_block_products_read_only_the_packed_copy(group: int, sizes: tuple[int, int], math: str,  # type: ignore[no-untyped-def]
                                                       monkeypatch) -> None:
    monkeypatch.setenv("FM_BF16_MATH", math)  # float32 blocks, as on CPUs without native bf16, or bf16 ones
    monkeypatch.setattr(Q, "_BLOCK_WEIGHTS", sizes[0])
    monkeypatch.setattr(Q, "_INT4_STEP_WEIGHTS", sizes[1])
    layer = _quantized_linear(_weight(320, 256, seed=group), None, Q.QuantSpec("int4", group))
    reference_weight = Q.dequantize_int4(layer.qweight, layer.qparams)
    assert layer.prepare() == 0  # nothing given back unless asked: these weights are ordinary memory
    if not _known_int4_layout():
        pytest.skip("this CPU's int4 kernel layout is not one of the known ones")
    assert layer.reads_packed_copy
    x = torch.randn(70, 256, dtype=torch.bfloat16)
    expected = layer._block_product(x)
    assert _rel(expected, F.linear(x.float(), reference_weight)) < 0.01
    layer.qweight = torch.zeros_like(layer.qweight)  # the stored copy is no longer read at all
    assert torch.equal(layer.dequantized_weight(), reference_weight)
    assert torch.equal(layer._block_product(x), expected)
    few, many = layer(x[:5]), layer(x)[:5]  # the kernel for few tokens, blocks for many
    if math == "fp32":
        assert torch.equal(few, many)  # both sum in float32 and round once
    else:
        assert _rel(few, many) < 0.01  # bf16 blocks round their own way (AMX, for one)


def test_int4_layers_with_an_unknown_layout_keep_reading_the_stored_copy(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(Q, "_INT4_LAYOUTS", ())
    monkeypatch.setattr(Q, "_int4_layout_seen", [])
    layer = _quantized_linear(_weight(128, 256, seed=4), None, Q.QuantSpec("int4", 64))
    layer.prepare()
    assert layer._kernel_weight is not None and not layer.reads_packed_copy
    x = torch.randn(70, 256, dtype=torch.bfloat16)
    assert _rel(layer(x), F.linear(x.float(), Q.dequantize_int4(layer.qweight, layer.qparams))) < 0.01


def test_a_layer_reads_the_packed_copy_only_if_every_row_block_matched(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(Q, "_ROW_BLOCK", 64)  # three row blocks
    real = Q._int4_kernel_layout
    calls: list[tuple[tuple[int, str], ...]] = []

    def second_block_differs(packed, codes, candidates):  # type: ignore[no-untyped-def]
        calls.append(candidates)
        return real(packed, codes, candidates) if len(calls) == 1 else None

    monkeypatch.setattr(Q, "_int4_kernel_layout", second_block_differs)
    layer = _quantized_linear(_weight(192, 256, seed=5), None, Q.QuantSpec("int4", 64))
    layer.prepare()
    assert not layer.reads_packed_copy
    assert len(calls) == 2  # the third block is not checked once one failed
    if _known_int4_layout():
        assert len(calls[1]) == 1  # later blocks are checked against the first block's layout only


def test_a_loaded_int4_checkpoint_holds_its_weights_once(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from foundation_model.core.file_pages import resident_bytes

    config = load_model_config("debug", ["hidden_size=256", "attention.head_dim=64", "ffn.intermediate_size=1024"])
    model = FoundationLM(config, seed=0).eval()
    spec = Q.QuantSpec("int4", 64)
    quantized, state = _quantized_copy(model, spec)
    write_checkpoint(config, state, tmp_path / "ckpt", num_parameters=model.num_parameters(),
                     weights_status=WeightsStatus.RANDOM_INIT, use_safetensors=True,
                     extras={"quantization": spec.to_dict()})
    loaded = load_checkpoint(tmp_path / "ckpt").model
    layers = [m for m in loaded.modules() if isinstance(m, Q.QuantizedLinear)]
    assert layers and all(m.uses_int4_kernel and m.qweight.numel() >= 8 * 4096 for m in layers)
    if not _known_int4_layout() or resident_bytes(layers[0].qweight) is None:
        pytest.skip("needs a known int4 kernel layout and a readable page map")
    assert all(m.reads_packed_copy for m in layers)
    for m in layers:  # at most the two pages the stored copy shares with its neighbours stay
        assert resident_bytes(m.qweight) <= 2 * 4096
    ids = torch.randint(0, 300, (1, 70), generator=torch.Generator().manual_seed(3))
    with torch.inference_mode():
        assert torch.equal(loaded(ids).logits, quantized(ids).logits)  # 70 tokens: block products
        assert torch.equal(loaded(ids[:, :3]).logits, quantized(ids[:, :3]).logits)  # 3 tokens: the kernel
    for m in layers:
        assert resident_bytes(m.qweight) <= 2 * 4096  # reading prompts did not read the stored copy
    saved = loaded.state_dict()
    assert all(torch.equal(saved[name], tensor) for name, tensor in state.items())  # read back from the file


def test_preparing_reports_the_layers_holding_one_copy() -> None:
    layers = torch.nn.Sequential(
        _quantized_linear(_weight(128, 256, seed=6), None, Q.QuantSpec("int4", 64)),
        _quantized_linear(_weight(100, 256, seed=7), None, Q.QuantSpec("int4", 64)),  # no kernel: one copy anyway
        _quantized_linear(_weight(128, 256, seed=8), None, Q.QuantSpec("int8")))
    report = Q.prepare_quantized(layers, release_stored=True)
    assert report.packed_layers == 1 and report.released_bytes == 0  # ordinary memory is never given back
    assert report.single_copy_layers == (1 if _known_int4_layout() else 0)
