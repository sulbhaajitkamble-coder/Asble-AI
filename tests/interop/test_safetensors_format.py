"""The from-scratch safetensors reader/writer: round trips, the published byte layout, validation."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from foundation_model.core.errors import CheckpointError
from foundation_model.interop.safetensors_format import load_file, read_header, save_file


def _raw_file(path: Path, header: dict, data: bytes) -> Path:
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)
    return path


def test_round_trip_all_dtypes(tmp_path: Path) -> None:
    tensors = {
        "f32": torch.randn(3, 4), "f16": torch.randn(5).half(), "bf16": torch.randn(2, 3).bfloat16(),
        "f64": torch.randn(2).double(), "i64": torch.arange(6).reshape(2, 3), "i8": torch.tensor([-3, 4], dtype=torch.int8),
        "u8": torch.tensor([0, 255], dtype=torch.uint8), "bool": torch.tensor([True, False, True]),
        "scalar": torch.tensor(2.5), "empty": torch.zeros(0, 4),
    }
    path = save_file(tensors, tmp_path / "t.safetensors", metadata={"format": "pt", "note": "x"})
    header = read_header(path)
    assert header.metadata == {"format": "pt", "note": "x"}
    assert header.data_start % 64 == 0  # the header is padded so the data section is aligned (int8 data: 64)
    loaded = load_file(path)
    assert set(loaded) == set(tensors)
    for name, tensor in tensors.items():
        assert loaded[name].dtype == tensor.dtype and loaded[name].shape == tensor.shape
        assert torch.equal(loaded[name], tensor), name


def test_reads_a_file_written_to_the_published_layout(tmp_path: Path) -> None:
    # Built by hand from the specification: u64 header length, JSON header, little-endian data.
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="<f4").tobytes()
    b = np.array([7, -8, 9], dtype="<i8").tobytes()
    header = {"__metadata__": {"k": "v"},
              "b": {"dtype": "I64", "shape": [3], "data_offsets": [len(a), len(a) + len(b)]},
              "a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, len(a)]}}
    path = _raw_file(tmp_path / "spec.safetensors", header, a + b)
    loaded = load_file(path)
    assert loaded["a"].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert loaded["b"].tolist() == [7, -8, 9]
    assert read_header(path).metadata == {"k": "v"}


def test_bfloat16_bits_are_preserved(tmp_path: Path) -> None:
    bits = torch.tensor([0x3F80, 0xC000 - 0x10000, 0x7F80, 0x0001], dtype=torch.int16)  # 1.0, -2.0, inf, tiny subnormal
    value = bits.view(torch.bfloat16)
    loaded = load_file(save_file({"x": value}, tmp_path / "bf.safetensors"))["x"]
    assert torch.equal(loaded.view(torch.int16), bits)


def test_loads_a_subset_and_rejects_unknown_names(tmp_path: Path) -> None:
    path = save_file({"a": torch.ones(2), "b": torch.zeros(3)}, tmp_path / "s.safetensors")
    assert list(load_file(path, names=["b"])) == ["b"]
    with pytest.raises(CheckpointError, match="no tensors named"):
        load_file(path, names=["missing"])


def test_loaded_tensors_are_copy_on_write(tmp_path: Path) -> None:
    path = save_file({"a": torch.ones(4)}, tmp_path / "c.safetensors")
    before = path.read_bytes()
    tensor = load_file(path)["a"]
    tensor.add_(5)  # writing to the mapped tensor must never modify the file
    assert path.read_bytes() == before
    assert load_file(path)["a"].tolist() == [1.0] * 4


@pytest.mark.parametrize(
    ("header", "data", "message"),
    [
        ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"\0" * 4, "do not match shape"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
          "b": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]}}, b"\0" * 6, "overlaps"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}, b"\0" * 8, "gap"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"\0" * 8, "data section has 8"),
        ({"a": {"dtype": "C64", "shape": [1], "data_offsets": [0, 8]}}, b"\0" * 8, "unsupported dtype"),
        ({"a": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}}, b"\0" * 4, "invalid shape"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 400]}}, b"\0" * 4, "outside the data section"),
        ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4], "extra": 1}}, b"\0" * 4, "exactly dtype"),
        ({"__metadata__": {"k": 1}}, b"", "strings to strings"),
        (["not", "an", "object"], b"", "not a JSON object"),
    ],
)
def test_invalid_headers_are_rejected(tmp_path: Path, header: object, data: bytes, message: str) -> None:
    path = _raw_file(tmp_path / "bad.safetensors", header, data)  # type: ignore[arg-type]
    with pytest.raises(CheckpointError, match=message):
        read_header(path)


def test_truncated_and_oversized_headers_are_rejected(tmp_path: Path) -> None:
    short = tmp_path / "short.safetensors"
    short.write_bytes(b"\x01\x02")
    with pytest.raises(CheckpointError, match="shorter than"):
        read_header(short)
    huge = tmp_path / "huge.safetensors"
    huge.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(CheckpointError, match="outside"):
        read_header(huge)
    past_end = tmp_path / "past.safetensors"
    past_end.write_bytes(struct.pack("<Q", 100) + b"{}")
    with pytest.raises(CheckpointError, match="past the end"):
        read_header(past_end)
    not_json = tmp_path / "nj.safetensors"
    not_json.write_bytes(struct.pack("<Q", 4) + b"\xff\xfe{}")
    with pytest.raises(CheckpointError, match="UTF-8 JSON"):
        read_header(not_json)


def test_writer_rejects_reserved_names_and_bad_metadata(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="reserved"):
        save_file({"__metadata__": torch.ones(1)}, tmp_path / "x.safetensors")
    with pytest.raises(CheckpointError, match="strings"):
        save_file({"a": torch.ones(1)}, tmp_path / "y.safetensors", metadata={"k": 1})  # type: ignore[dict-item]
    assert not (tmp_path / "x.safetensors").exists()


def test_writes_are_deterministic(tmp_path: Path) -> None:
    tensors = {"b": torch.arange(3.0), "a": torch.ones(2, 2)}
    first = save_file(tensors, tmp_path / "1.safetensors").read_bytes()
    second = save_file(dict(reversed(list(tensors.items()))), tmp_path / "2.safetensors").read_bytes()
    assert first == second


def test_tensors_of_whole_64_byte_multiples_start_aligned_in_the_file_and_in_memory(tmp_path: Path) -> None:
    tensors = {"a_odd": torch.ones(3, dtype=torch.int8), "b_weight": torch.ones(128, 32, dtype=torch.int8),
               "c_odd": torch.ones(5, dtype=torch.bfloat16), "d_scales": torch.ones(128, dtype=torch.bfloat16),
               "e_norm": torch.ones(32, dtype=torch.bfloat16)}
    path = save_file(tensors, tmp_path / "aligned.safetensors")
    header = read_header(path)
    loaded = load_file(path)
    for name in ("b_weight", "d_scales", "e_norm"):
        assert (header.data_start + header.tensors[name].begin) % 64 == 0, name
        assert loaded[name].data_ptr() % 64 == 0, name
    raw = json.loads(path.read_bytes()[8:header.data_start])  # the padding is plain spaces after the JSON
    assert raw["b_weight"]["data_offsets"][0] == 0
    for name, tensor in tensors.items():
        assert torch.equal(loaded[name], tensor), name


def test_a_file_without_quantized_weights_keeps_the_earlier_byte_layout(tmp_path: Path) -> None:
    """bf16 imports must stay byte-identical across versions: adapters recognise their base by its SHA-256."""
    tensors = {"z.weight": torch.randn(4, 8).to(torch.bfloat16), "a.bias": torch.randn(3).to(torch.bfloat16),
               "m.norm": torch.ones(8, dtype=torch.float32)}
    path = save_file(tensors, tmp_path / "plain.safetensors", metadata={"format": "pt"})
    entries: dict = {"__metadata__": {"format": "pt"}}  # the earlier writer: names sorted, header padded to 8
    offset, data = 0, b""
    for name in sorted(tensors):
        blob = tensors[name].contiguous().view(torch.uint8).numpy().tobytes() if tensors[name].dtype == torch.bfloat16 \
            else tensors[name].numpy().tobytes()
        entries[name] = {"dtype": {torch.bfloat16: "BF16", torch.float32: "F32"}[tensors[name].dtype],
                         "shape": list(tensors[name].shape), "data_offsets": [offset, offset + len(blob)]}
        offset, data = offset + len(blob), data + blob
    header = json.dumps(entries, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    assert path.read_bytes() == struct.pack("<Q", len(header)) + header + data
