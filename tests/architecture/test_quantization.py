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
@pytest.mark.parametrize("tokens", [1, 3, 9])  # int8: <= 4 tokens use the int8 kernel, more dequantize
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
