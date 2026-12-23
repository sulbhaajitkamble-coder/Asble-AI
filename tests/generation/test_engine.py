"""Generation engine: decoding correctness, stopping, batching, streaming and processors.

The model is the randomly initialized ``debug`` profile, so generated text is meaningless;
these tests check decoding *mechanics* only.  Where a test needs specific output it forces
tokens with a forward hook on the LM head (the ``force_tokens`` fixture in
``tests/conftest.py``), which keeps the test deterministic without any training.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import (  # noqa: E402
    ContextLengthError,
    GenerationError,
    ResourceLimitError,
)
from foundation_model.generation.config import GenerationConfig  # noqa: E402
from foundation_model.generation.engine import EngineOptions, GenerationEngine  # noqa: E402
from foundation_model.generation.processors import (  # noqa: E402
    DecodingState,
    MinNewTokensProcessor,
    PresenceFrequencyPenaltyProcessor,
    SuppressTokensProcessor,
)
from foundation_model.generation.repetition_penalty import RepetitionPenaltyProcessor  # noqa: E402
from foundation_model.generation.sampling import build_processors, sample_next_tokens  # noqa: E402
from foundation_model.generation.stopping import FinishReason  # noqa: E402
from foundation_model.generation.temperature import TemperatureProcessor  # noqa: E402
from foundation_model.generation.top_k import TopKProcessor  # noqa: E402
from foundation_model.generation.top_p import MinPProcessor, TopPProcessor  # noqa: E402
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer  # noqa: E402

GREEDY = GenerationConfig(max_new_tokens=8, do_sample=False, stop_on_eos=False)


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer("byte_level")


@pytest.fixture(scope="module")
def model() -> FoundationLM:
    return FoundationLM(load_model_config("debug"), seed=0).eval()


@pytest.fixture(scope="module")
def engine(model: FoundationLM, tokenizer) -> GenerationEngine:
    return GenerationEngine(model, tokenizer)


def _manual_greedy(model: FoundationLM, engine: GenerationEngine, prompt: list[int], steps: int) -> list[int]:
    """Reference decoder: full recomputation every step, no KV cache."""
    ids, out = list(prompt), []
    suppress = torch.tensor(engine.suppress_ids, dtype=torch.long)
    for _ in range(steps):
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0, -1].clone()
        logits[suppress] = float("-inf")
        token = int(logits.argmax())
        out.append(token)
        ids.append(token)
    return out


# --------------------------------------------------------------------------- core decoding
def test_greedy_decoding_matches_a_cache_free_reference(model, engine, tokenizer) -> None:
    prompt = tokenizer.encode("Hello")
    result = engine.generate(prompt, GREEDY)
    assert result.token_ids == _manual_greedy(model, engine, prompt, 8)
    assert result.finish_reason is FinishReason.LENGTH and result.completion_tokens == 8
    assert result.prompt_tokens == len(prompt)
    assert result.weights_status == "random_init" and result.warning
    assert engine.generate(prompt, GREEDY).token_ids == result.token_ids  # deterministic


def test_suppressed_ids_are_never_generated(engine, tokenizer) -> None:
    config = GenerationConfig(max_new_tokens=40, seed=3, stop_on_eos=False)
    result = engine.generate(tokenizer.encode("x"), config)
    assert not set(result.token_ids) & set(engine.suppress_ids)
    assert tokenizer.bos_id in engine.suppress_ids and tokenizer.pad_id in engine.suppress_ids


def test_sampling_is_controlled_by_the_seed(engine, tokenizer) -> None:
    prompt = tokenizer.encode("seed test")
    config = GenerationConfig(max_new_tokens=12, seed=7, stop_on_eos=False)
    first, again = engine.generate(prompt, config), engine.generate(prompt, config)
    other = engine.generate(prompt, config.updated(seed=8))
    assert first.token_ids == again.token_ids and first.seed == 7
    assert first.token_ids != other.token_ids


@pytest.mark.parametrize("config", [GREEDY, GenerationConfig(max_new_tokens=8, seed=11, top_k=50, stop_on_eos=False)])
def test_a_rows_output_does_not_depend_on_its_batch(engine, tokenizer, config) -> None:
    prompts = [tokenizer.encode(t) for t in ("Hi", "Hello there", "A considerably longer prompt")]
    batched = engine.generate_batch(prompts, config)
    for prompt, result in zip(prompts, batched, strict=True):
        assert result.token_ids == engine.generate(prompt, config).token_ids


def test_per_row_configs_in_one_batch(engine, tokenizer) -> None:
    prompts = [tokenizer.encode("one"), tokenizer.encode("two two")]
    configs = [GREEDY.updated(max_new_tokens=3), GREEDY.updated(max_new_tokens=6)]
    results = engine.generate_batch(prompts, configs)
    assert [len(r.token_ids) for r in results] == [3, 6]
    for prompt, cfg, result in zip(prompts, configs, results, strict=True):
        assert result.token_ids == engine.generate(prompt, cfg).token_ids
    with pytest.raises(GenerationError):
        engine.generate_batch(prompts, [GREEDY, GenerationConfig(seed=1)])  # greedy and sampled rows


def test_static_and_dynamic_caches_produce_identical_output(model, engine, tokenizer) -> None:
    static = GenerationEngine(model, tokenizer, EngineOptions(cache="static"))
    prompts = [tokenizer.encode("static"), tokenizer.encode("cache check, longer")]
    expected = [r.token_ids for r in engine.generate_batch(prompts, GREEDY)]
    assert [r.token_ids for r in static.generate_batch(prompts, GREEDY)] == expected


def test_logprobs_are_reported_per_generated_token(engine, tokenizer) -> None:
    result = engine.generate(tokenizer.encode("lp"), GREEDY.updated(return_logprobs=True))
    assert result.logprobs is not None and len(result.logprobs) == len(result.token_ids)
    assert all(lp <= 0.0 for lp in result.logprobs)


# --------------------------------------------------------------------------- stopping
def test_stop_token_ids_end_generation_at_the_first_occurrence(engine, tokenizer) -> None:
    prompt = tokenizer.encode("stop token")
    baseline = engine.generate(prompt, GREEDY.updated(max_new_tokens=10)).token_ids
    target = baseline[3]
    first = baseline.index(target)
    result = engine.generate(prompt, GREEDY.updated(max_new_tokens=10, stop_token_ids=[target]))
    assert result.token_ids == baseline[:first]
    assert result.finish_reason is FinishReason.STOP and result.stop_detail == f"stop_token:{target}"
    assert result.completion_tokens == first + 1  # the stop token was sampled but is not returned


def test_stop_sequences_cut_text_and_never_stream_partial_matches(model, engine, tokenizer, force_tokens) -> None:
    script = tokenizer.encode("The answer is 42. END extra", add_bos=False)
    config = GREEDY.updated(max_new_tokens=len(script), stop_sequences=["END"])
    with force_tokens(model, script):
        result = engine.generate(tokenizer.encode("Q"), config)
    with force_tokens(model, script):
        chunks = list(engine.stream(tokenizer.encode("Q"), config))
    assert result.text == "The answer is 42. "
    assert result.finish_reason is FinishReason.STOP and result.stop_detail == "stop_sequence"
    assert tokenizer.decode(result.token_ids) == "The answer is 42. END"
    assert "".join(c.text for c in chunks) == result.text  # the held-back "E" never leaked
    assert chunks[-1].finish_reason == "stop"


def test_eos_handling(model, engine, tokenizer, force_tokens) -> None:
    eos = tokenizer.eos_id
    with force_tokens(model, [eos]):
        stopped = engine.generate(tokenizer.encode("a"), GenerationConfig(max_new_tokens=5, do_sample=False))
    assert stopped.token_ids == [] and stopped.text == ""
    assert stopped.finish_reason is FinishReason.STOP and stopped.stop_detail == f"stop_token:{eos}"
    assert stopped.completion_tokens == 1

    with force_tokens(model, [eos]):
        kept = engine.generate(tokenizer.encode("a"), GREEDY.updated(max_new_tokens=1))
    assert kept.token_ids == [eos] and kept.text == ""  # special tokens are hidden from text

    with force_tokens(model, [eos] * 10):  # the "model" wants EOS every step
        delayed = engine.generate(tokenizer.encode("a"), GenerationConfig(max_new_tokens=8, min_new_tokens=3, do_sample=False))
    assert len(delayed.token_ids) == 3 and eos not in delayed.token_ids
    assert delayed.finish_reason is FinishReason.STOP and delayed.completion_tokens == 4


def test_context_window_ends_generation(tokenizer) -> None:
    small = FoundationLM(load_model_config("debug", ["max_seq_len=32"]), seed=0)
    engine = GenerationEngine(small, tokenizer)
    prompt = tokenizer.encode("x" * 29)  # BOS + 29 bytes = 30 tokens
    result = engine.generate(prompt, GREEDY.updated(max_new_tokens=10))
    assert result.finish_reason is FinishReason.CONTEXT_LENGTH
    assert result.completion_tokens == 32 - 30 + 1  # the last token is sampled from position 32
    with pytest.raises(ContextLengthError):
        engine.generate(tokenizer.encode("x" * 40), GREEDY)


def test_zero_tokens_and_time_limit(engine, tokenizer) -> None:
    prompt = tokenizer.encode("t")
    nothing = engine.generate(prompt, GREEDY.updated(max_new_tokens=0))
    assert nothing.token_ids == [] and nothing.finish_reason is FinishReason.LENGTH
    timed = engine.generate(prompt, GREEDY.updated(max_new_tokens=50, max_time_seconds=1e-9))
    assert timed.finish_reason is FinishReason.TIME_LIMIT and timed.completion_tokens == 0


# --------------------------------------------------------------------------- streaming
def test_stream_matches_generate_and_leads_with_the_weights_warning(engine, tokenizer) -> None:
    prompt = tokenizer.encode("stream")
    config = GenerationConfig(max_new_tokens=16, seed=5, stop_on_eos=False)
    result = engine.generate(prompt, config)
    chunks = list(engine.stream(prompt, config))
    assert chunks[0].warning and "random" in chunks[0].warning.lower() and chunks[0].text == ""
    assert "".join(c.text for c in chunks) == result.text
    assert [t for c in chunks for t in c.token_ids] == result.token_ids
    assert chunks[-1].finish_reason == result.finish_reason.value
    assert chunks[-1].completion_tokens == result.completion_tokens


def test_streaming_multibyte_text_never_emits_replacement_characters(model, engine, tokenizer, force_tokens) -> None:
    text = "héllo wörld ✓ 你好"
    script = tokenizer.encode(text, add_bos=False)
    config = GREEDY.updated(max_new_tokens=len(script))
    with force_tokens(model, script):
        chunks = list(engine.stream(tokenizer.encode("u"), config))
    assert "".join(c.text for c in chunks) == text
    assert not any("\ufffd" in c.text for c in chunks)
    assert [t for c in chunks for t in c.token_ids] == script  # tokens held back with partial bytes still arrive


# --------------------------------------------------------------------------- validation
def test_engine_input_validation(model, engine, tokenizer) -> None:
    with pytest.raises(GenerationError):
        engine.generate([], GREEDY)
    with pytest.raises(GenerationError):
        engine.generate(tokenizer.encode("a"), GREEDY.updated(stop_token_ids=[10_000]))
    small_batch = GenerationEngine(model, tokenizer, EngineOptions(max_batch_size=2))
    with pytest.raises(ResourceLimitError):
        small_batch.generate_batch([tokenizer.encode("a")] * 3, GREEDY)
    with pytest.raises(GenerationError):
        EngineOptions(cache="paged").validate()
    with torch.device("meta"):
        meta_model = FoundationLM(load_model_config("debug"), init_weights=False)
    with pytest.raises(GenerationError, match="meta"):
        GenerationEngine(meta_model, tokenizer)


# --------------------------------------------------------------------------- processors
def _state(seen: list[list[bool]] | None = None, counts: list[list[int]] | None = None) -> DecodingState:
    return DecodingState(
        seen=torch.tensor(seen) if seen is not None else None,
        generated_counts=torch.tensor(counts, dtype=torch.int32) if counts is not None else None,
    )


def test_filtering_processors() -> None:
    inf = float("-inf")
    scores = torch.tensor([[1.0, 5.0, 3.0, 4.0]])
    assert torch.equal(TopKProcessor(2)(scores, _state()), torch.tensor([[inf, 5.0, inf, 4.0]]))

    probs = torch.tensor([[0.5, 0.3, 0.2]]).log()
    assert torch.isinf(TopPProcessor(0.5)(probs, _state())[0, 1:]).all()  # the top token alone has 0.5
    kept = TopPProcessor(0.6)(probs, _state())
    assert torch.isfinite(kept[0, :2]).all() and torch.isinf(kept[0, 2])

    minp = MinPProcessor(0.5)(torch.tensor([[0.6, 0.35, 0.05]]).log(), _state())
    assert torch.isfinite(minp[0, :2]).all() and torch.isinf(minp[0, 2])
    torch.testing.assert_close(TemperatureProcessor(2.0)(scores, _state()), scores / 2.0)

    suppress = SuppressTokensProcessor([1, 3], 4, torch.device("cpu"))
    assert torch.equal(suppress(scores, _state()), torch.tensor([[1.0, inf, 3.0, inf]]))
    min_new = MinNewTokensProcessor(2, [0], 4, torch.device("cpu"))
    early = _state()
    assert torch.isinf(min_new(scores, early)[0, 0])
    early.num_generated = 2
    assert torch.equal(min_new(scores, early), scores)


def test_penalty_processors() -> None:
    scores = torch.tensor([[2.0, -2.0, 3.0]])
    penalized = RepetitionPenaltyProcessor(2.0)(scores, _state(seen=[[True, True, False]]))
    torch.testing.assert_close(penalized, torch.tensor([[1.0, -4.0, 3.0]]))
    additive = PresenceFrequencyPenaltyProcessor(0.5, 0.1)(scores, _state(counts=[[2, 0, 1]]))
    torch.testing.assert_close(additive, torch.tensor([[2.0 - 0.5 - 0.2, -2.0, 3.0 - 0.5 - 0.1]]))


def test_processor_pipeline_and_sampler() -> None:
    greedy = build_processors(GenerationConfig(do_sample=False, top_k=5, temperature=0.5), vocab_size=8,
                              device=torch.device("cpu"), suppress_ids=[0], stop_ids=[1])
    assert [type(p).__name__ for p in greedy] == ["SuppressTokensProcessor"]  # no sampling filters
    sampled = build_processors(GenerationConfig(top_k=5, top_p=0.9, temperature=0.5, repetition_penalty=1.2,
                                                min_new_tokens=1), vocab_size=8, device=torch.device("cpu"),
                               suppress_ids=[0], stop_ids=[1])
    assert [type(p).__name__ for p in sampled] == [
        "RepetitionPenaltyProcessor", "SuppressTokensProcessor", "MinNewTokensProcessor",
        "TemperatureProcessor", "TopKProcessor", "TopPProcessor",
    ]
    scores = torch.tensor([[0.0, 3.0, 1.0], [2.0, 0.0, 1.0]])
    assert sample_next_tokens(scores, greedy=True).tolist() == [1, 0]
    gens = [torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)]
    assert sample_next_tokens(scores, greedy=False, generators=gens).shape == (2,)
    with pytest.raises(GenerationError):
        sample_next_tokens(torch.full((1, 3), float("-inf")), greedy=True)
