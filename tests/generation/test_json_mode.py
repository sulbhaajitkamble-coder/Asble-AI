"""JSON output mode: the checker against Python's own JSON parser, the token choice, and the engine.

The engine tests use the randomly initialized ``debug`` model.  Where a test needs particular output,
a forward hook on the LM head ranks the tokens (nothing is trained): an always-invalid byte first and
the wanted byte second shows that JSON mode, and only JSON mode, steers the answer to valid JSON.
"""

from __future__ import annotations

import json
import random
from typing import Any, ClassVar

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.generation.config import GenerationConfig  # noqa: E402
from foundation_model.generation.engine import GenerationEngine  # noqa: E402
from foundation_model.generation.json_mode import (  # noqa: E402
    CANDIDATES,
    MAX_DEPTH,
    START,
    WHITESPACE_PER_LEVEL,
    WHITESPACE_RUN,
    JsonConstraint,
    TokenBytes,
    feed,
    is_complete,
)
from foundation_model.generation.stopping import FinishReason  # noqa: E402
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer  # noqa: E402

VALID = [
    "{}", '{"a": 1}', '{"a":-0.5e+10,"b":[],"c":{}}', ' \n{"k": "v"}', '{"a": [1, 2.5, -3, 0, 1e5, 2E-3]}',
    '{"t": true, "f": false, "n": null}', '{"s": "quote \\" slash \\\\ \\/ \\b\\f\\n\\r\\t \\u00e9\\uD83D\\uDE00"}',
    '{"emoji": "😀", "accents": "café", "cjk": "漢字"}', '{"nested": {"deep": [[[{"x": [null]}]]]}}',
    json.dumps({"pretty": [1, {"two": [3, "four"]}], "five": None}, indent=2), '{"a": 1} \n',
]
INVALID = [
    "[1]", '"top"', "1", "{a: 1}", '{"a" 1}', '{"a": 01}', '{"a": 1.}', '{"a": .5}', '{"a": +1}', '{"a": 1,}',
    '{"a": trux}', '{"a": nul}x', '{"a": "\x01"}', '{"a": "\\q"}', '{"a": "\\u12g4"}', '{"a": [1 2]}', "{} {}",
    '{"a": NaN}', '{"a": -}', '{"a": 1e}', '{"a": [}', '{"a": ]}', '{"a": 1}}', "{,}", '{"a":1 "b":2}', "}",
]


def parses(text: str) -> bool:
    """True when ``text`` is one JSON object by Python's parser, without its NaN/Infinity extension."""
    def refuse(name: str) -> Any:
        raise ValueError(name)
    try:
        return isinstance(json.loads(text, parse_constant=refuse), dict)
    except ValueError:
        return False


# ------------------------------------------------------------------------------------------- the checker
@pytest.mark.parametrize("text", VALID)
def test_every_prefix_of_a_json_object_is_accepted_and_only_the_whole_is_complete(text: str) -> None:
    data = text.encode("utf-8")
    assert parses(text)
    for cut in range(len(data)):
        state = feed(START, data[:cut])
        assert state is not None, data[:cut]
        if data[:cut].rstrip() != data.rstrip():
            assert not is_complete(state), data[:cut]
    final = feed(START, data)
    assert final is not None and is_complete(final)


@pytest.mark.parametrize("text", INVALID)
def test_text_that_is_not_the_start_of_a_json_object_is_refused(text: str) -> None:
    assert not parses(text)
    assert feed(START, text.encode("utf-8")) is None


def test_bytes_that_are_not_utf8_are_refused_inside_strings() -> None:
    bad = [b"\xff", b"\xc0\xaf", b"\x80", b'\xe2\x82"', b"\xe0\x80\x80",  # stray, overlong, cut short
           b"\xed\xa0\x80", b"\xf0\x80\x80\x80", b"\xf4\x90\x80\x80", b"\xf5\x80\x80\x80"]  # surrogate, > U+10FFFF
    for data in bad:
        assert feed(START, b'{"a": "' + data) is None, data
        with pytest.raises(UnicodeDecodeError):
            data.decode("utf-8")
    for char in ("\u0080", "\u07ff", "\u0800", "\ud7ff", "\ue000", "\uffff", "\U00010000", "\U0010ffff", "é😀"):
        assert feed(START, b'{"a": "' + char.encode("utf-8") + b'"}') is not None, char
    assert feed(START, b'{"a": "\xe2\x82') is not None  # half a character: wait for the rest


def test_depth_and_whitespace_are_limited() -> None:
    deep = b'{"a": ' + b"[" * (MAX_DEPTH - 1)
    assert feed(START, deep) is not None and feed(START, deep + b"[") is None
    assert feed(START, b" " * WHITESPACE_RUN + b"{") is not None and feed(START, b" " * (WHITESPACE_RUN + 1)) is None
    inside = WHITESPACE_RUN + WHITESPACE_PER_LEVEL  # one bracket open: room for a line break and indentation
    assert feed(START, b"{" + b" " * inside) is not None and feed(START, b"{" + b" " * (inside + 1)) is None
    assert feed(START, b'{"a": [' + b"\n" + b" " * (inside + WHITESPACE_PER_LEVEL - 1)) is not None
    assert feed(START, b'{"a": "' + b" " * 1000 + b'"}') is not None  # spaces inside a string are text


def test_the_checker_agrees_with_pythons_parser_on_random_text() -> None:
    rng = random.Random(7)
    alphabet = '{}[]":,0123456789.eE+-tfnrulasx \n\\'
    complete = agree = 0
    for _ in range(40_000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 10)))
        state = feed(START, text.encode())
        done = state is not None and is_complete(state)
        assert done == parses(text), text
        complete += done
        agree += 1
    # and random objects built from the grammar, printed in different ways
    def value(depth: int) -> Any:
        kind = rng.randrange(7 if depth < 4 else 4)
        return [lambda: rng.choice([True, False, None]), lambda: rng.uniform(-1e6, 1e6),
                lambda: rng.randint(-10**12, 10**12), lambda: "".join(rng.choice('ab"\\\n\té😀 ') for _ in range(5)),
                lambda: [value(depth + 1) for _ in range(rng.randrange(4))],
                lambda: {f"k{i}": value(depth + 1) for i in range(rng.randrange(4))},
                lambda: {"": value(depth + 1)}][kind]()
    for _ in range(300):
        text = json.dumps({"root": value(0)}, indent=rng.choice([None, 1, 2]), ensure_ascii=rng.random() < 0.5,
                          separators=rng.choice([None, (",", ":"), (", ", ": ")]))
        data = text.encode("utf-8")
        assert all(feed(START, data[:cut]) is not None for cut in range(0, len(data), 3)), text
        assert is_complete(feed(START, data)), text  # type: ignore[arg-type]
    assert complete > 0 and agree == 40_000


# ------------------------------------------------------------------------------------------- choosing a token
class FakeTokenizer:
    vocab_size = 8
    pieces: ClassVar[dict[int, bytes]] = {0: b"{", 1: b"}", 2: b'"a"', 3: b":", 4: b"1", 5: b"x", 6: b"<eos>", 7: b' "'}

    def is_special(self, token_id: int) -> bool:
        return token_id == 6

    def id_to_bytes(self, token_id: int) -> bytes:
        return self.pieces[token_id]


def scores_of(**ranks: float) -> torch.Tensor:
    row = torch.full((8,), -5.0)
    for name, value in ranks.items():
        row[int(name[1:])] = value
    return row


def test_greedy_takes_the_most_likely_token_that_fits_and_sampling_keeps_all_that_fit() -> None:
    constraint = JsonConstraint(TokenBytes(FakeTokenizer()), stop_ids={6})
    row = scores_of(t5=9.0, t6=8.0, t0=7.0, t7=6.0)  # "x" and the stop token do not fit before "{"
    greedy = constraint.restrict(row, row, greedy=True)
    assert torch.isfinite(greedy).nonzero().flatten().tolist() == [0]
    sampled = constraint.restrict(row, row, greedy=False)
    assert torch.isfinite(sampled).nonzero().flatten().tolist() == [0] and sampled[0] == 7.0
    for token in (0, 2, 3, 4):  # {"a":1
        constraint.advance(token)
    after_value = scores_of(t1=5.0, t5=9.0, t6=8.0)  # "}" closes; another "1" would go on with the number
    assert torch.isfinite(constraint.restrict(after_value, after_value, greedy=False)).nonzero().flatten().tolist() == [1, 4]
    assert torch.isfinite(constraint.restrict(after_value, after_value, greedy=True)).nonzero().flatten().tolist() == [1]
    constraint.advance(1)
    assert constraint.complete


def test_when_the_filters_left_nothing_that_fits_the_models_own_ranking_decides() -> None:
    constraint = JsonConstraint(TokenBytes(FakeTokenizer()), stop_ids={6})
    filtered = torch.full((8,), float("-inf"))
    filtered[5] = 3.0  # top-k left only "x"
    raw = scores_of(t5=9.0, t7=4.0, t0=2.0)
    out = constraint.restrict(filtered, raw, greedy=False)
    assert torch.isfinite(out).nonzero().flatten().tolist() == [0]  # "{" ranks above nothing else that fits
    assert CANDIDATES >= 16


class Marker:
    def __init__(self, token_id: int) -> None:
        self.id = token_id


def test_special_added_stop_and_out_of_vocabulary_tokens_never_fit() -> None:
    tokens = TokenBytes(FakeTokenizer(), blocked={4})
    constraint = JsonConstraint(tokens, stop_ids={7})
    assert tokens(6) is None and tokens(4) is None and tokens(99) is None and tokens(0) == b"{"
    # A vocabulary's added tokens (here "x" stands for <think>, which Qwen does not mark special)
    with_markers = FakeTokenizer()
    with_markers.added_tokens = [Marker(5)]  # type: ignore[attr-defined]
    assert TokenBytes(with_markers)(5) is None and TokenBytes(FakeTokenizer())(5) == b"x"
    assert constraint.after(7) is None  # a stop token would end the answer unfinished
    with pytest.raises(Exception, match="does not continue the JSON answer"):
        constraint.advance(5)


# ------------------------------------------------------------------------------------------- the engine
@pytest.fixture(scope="module")
def tokenizer() -> Any:
    return load_tokenizer("byte_level")


@pytest.fixture(scope="module")
def model() -> FoundationLM:
    return FoundationLM(load_model_config("debug"), seed=0).eval()


@pytest.fixture(scope="module")
def engine(model: FoundationLM, tokenizer: Any) -> GenerationEngine:
    return GenerationEngine(model, tokenizer)


class Steer:
    """Rank the LM head's tokens per call: ``first`` above ``second`` above everything else."""

    def __init__(self, model: FoundationLM, first: list[list[int]], second: list[int]) -> None:
        self.model, self.first, self.second, self.calls = model, first, second, 0

    def __enter__(self) -> Steer:
        def hook(_module: Any, _inputs: Any, output: torch.Tensor) -> torch.Tensor:
            index, self.calls = self.calls, self.calls + 1
            forced = output.clone()
            if index < len(self.second):
                for rank, token in enumerate(self.first[index]):
                    forced[..., -1, token] = 3e4 - rank
                forced[..., -1, self.second[index]] = 2e4
            return forced
        self.handle = self.model.lm_head.register_forward_hook(hook)
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.handle.remove()


TARGET = '{"name": "Ada \\"A\\" café", "n": [1, -2.5e3, 0], "ok": true, "none": null}'


def test_json_mode_steers_the_answer_to_valid_json_and_ends_when_the_object_closes(
        model: FoundationLM, engine: GenerationEngine, tokenizer: Any) -> None:
    prompt = tokenizer.encode("Answer in JSON.")
    wanted = tokenizer.encode(TARGET, add_bos=False)
    control, eos = tokenizer.encode("\x01", add_bos=False)[0], tokenizer.eos_id
    tempting = [[control, eos]] * len(wanted)  # never valid in JSON: a raw control byte, the stop token
    config = GenerationConfig(max_new_tokens=len(wanted) + 20, do_sample=False, json_object=True)
    with Steer(model, tempting, wanted):
        result = engine.generate(prompt, config)
    assert result.text == TARGET and json.loads(result.text)["name"] == 'Ada "A" café'
    assert result.finish_reason is FinishReason.STOP and result.completion_tokens == len(wanted)
    with Steer(model, tempting, wanted):
        free = engine.generate(prompt, config.updated(json_object=False, max_new_tokens=2))
    assert free.token_ids[0] == control and not parses(free.text)  # the same model, without JSON mode


def test_a_sampled_answer_is_always_the_start_of_json_and_parses_when_it_ends(engine: GenerationEngine,
                                                                               tokenizer: Any) -> None:
    prompt = tokenizer.encode("{")
    texts, endings = set(), set()
    for seed in range(8):
        config = GenerationConfig(max_new_tokens=24, temperature=1.5, seed=seed, json_object=True,
                                  return_logprobs=True)
        result = engine.generate(prompt, config)
        assert feed(START, result.text.encode("utf-8")) is not None, result.text
        assert all(value == value and value != float("-inf") for value in result.logprobs)  # finite
        assert (result.finish_reason is FinishReason.STOP) == parses(result.text), result.text
        texts.add(result.text)
        endings.add(result.stop_detail)
    assert len(texts) >= 4 and endings == {"json_object_complete", None}  # varied answers, all held to JSON
    cut = engine.generate(prompt, GenerationConfig(max_new_tokens=1, do_sample=False, json_object=True))
    assert cut.finish_reason is FinishReason.LENGTH and not parses(cut.text)  # an unfinished answer says so
    assert feed(START, cut.text.encode("utf-8")) is not None


def test_rows_of_one_batch_can_differ_in_json_mode(model: FoundationLM, engine: GenerationEngine,
                                                   tokenizer: Any) -> None:
    prompts = [tokenizer.encode("a"), tokenizer.encode("b")]
    configs = [GenerationConfig(max_new_tokens=12, do_sample=False, stop_on_eos=False, json_object=True),
               GenerationConfig(max_new_tokens=12, do_sample=False, stop_on_eos=False)]
    json_row, free_row = engine.generate_batch(prompts, configs)
    assert feed(START, json_row.text.encode("utf-8")) is not None and json_row.text.lstrip().startswith("{")
    reference = engine.generate(prompts[1], configs[1])
    assert free_row.token_ids == reference.token_ids  # the other row is decoded as if alone


def test_the_token_bytes_table_is_built_once_per_engine(engine: GenerationEngine) -> None:
    assert engine.json_token_bytes() is engine.json_token_bytes()
    assert engine.json_token_bytes()(engine.tokenizer.eos_id) is None
