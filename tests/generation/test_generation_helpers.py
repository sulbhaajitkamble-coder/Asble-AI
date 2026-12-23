"""Torch-free generation helpers: config validation, batching keys, stop handling, text accumulation."""

from __future__ import annotations

import pytest

from foundation_model.core.errors import ConfigError
from foundation_model.generation import FinishReason, GenerationConfig, TextAccumulator, find_stop, stop_prefix_overlap
from foundation_model.tokenizer import ByteLevelTokenizer


def test_generation_config_validation() -> None:
    GenerationConfig().validate()
    assert GenerationConfig(temperature=0).greedy and GenerationConfig(do_sample=False).greedy
    for bad in ({"temperature": -1}, {"top_p": 0}, {"top_p": 1.5}, {"top_k": -1}, {"min_p": 1.0},
                {"repetition_penalty": 0}, {"presence_penalty": 3}, {"stop_sequences": [""]},
                {"max_new_tokens": -1}, {"seed": -1}, {"max_time_seconds": 0}):
        with pytest.raises(ConfigError):
            GenerationConfig(**bad).validate()
    with pytest.raises(ConfigError):
        GenerationConfig.from_dict({"temperature": 0.5, "unknown": 1})


def test_batch_key_ignores_per_row_fields() -> None:
    a = GenerationConfig(temperature=0.7, seed=1, max_new_tokens=5, stop_sequences=["x"])
    b = GenerationConfig(temperature=0.7, seed=2, max_new_tokens=9)
    assert a.batch_key() == b.batch_key()
    assert a.batch_key() != GenerationConfig(temperature=0.8).batch_key()
    assert GenerationConfig(do_sample=False, temperature=0.3).batch_key() == GenerationConfig(temperature=0).batch_key()


def test_stop_helpers() -> None:
    assert find_stop("abc END def", ["END", "def"]) == 4
    assert find_stop("abc", ["x"]) is None
    assert stop_prefix_overlap("hello EN", ["END"]) == 2
    assert stop_prefix_overlap("hello", ["END"]) == 0
    assert FinishReason.LENGTH.value == "length"


@pytest.mark.parametrize("stops", [[], ["STOP"], ["\n\n", "Ω"]])
def test_text_accumulator_invariants(stops: list[str]) -> None:
    tok = ByteLevelTokenizer()
    text = "नमस्ते 🎉 world\nST" + "OP after Ω tail"
    acc = TextAccumulator(tok, stops)
    deltas = [acc.push(i) for i in tok.encode(text, add_bos=False)]
    deltas.append(acc.finish())
    joined = "".join(deltas)
    assert joined == acc.text
    expected = text
    for stop in stops:
        index = text.find(stop)
        if index != -1:
            expected = expected[: min(len(expected), index)]
    assert joined == expected
    for delta in deltas:
        assert "\ufffd" not in delta
        for stop in stops:
            assert stop not in delta
