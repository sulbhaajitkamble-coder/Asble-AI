"""Reusing a conversation's KV cache between requests, and reading a prompt in chunks.

Both are speed-ups only: with greedy decoding they must give exactly the tokens a fresh,
one-shot prompt gives.  The model is the random-weights ``debug`` profile (mechanics only).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import GenerationError  # noqa: E402
from foundation_model.generation.config import GenerationConfig  # noqa: E402
from foundation_model.generation.engine import EngineOptions, GenerationEngine, PromptCache  # noqa: E402
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer  # noqa: E402

GREEDY = GenerationConfig(max_new_tokens=6, do_sample=False, stop_on_eos=False)


@pytest.fixture(scope="module")
def engine() -> GenerationEngine:
    model = FoundationLM(load_model_config("debug"), seed=0)
    return GenerationEngine(model, load_tokenizer("byte_level"))


def _prompt(engine: GenerationEngine, text: str) -> list[int]:
    return engine.tokenizer.encode(text, add_bos=True)


def _generate(engine: GenerationEngine, ids: list[int], **kw) -> list[int]:  # type: ignore[no-untyped-def]
    session = engine.start([ids], GREEDY, **kw)
    try:
        return session.run()[0].token_ids
    finally:
        session.close()


def test_second_turn_reuses_the_first_and_matches_a_fresh_prompt(engine: GenerationEngine) -> None:
    held = PromptCache()
    first = _prompt(engine, "user: hello there\nassistant:")
    reply = _generate(engine, first, prompt_cache=held)
    assert held.cache is not None and held.token_ids == first + reply[:-1]  # the last token was never fed
    second = first + reply + engine.tokenizer.encode("\nuser: and then?\nassistant:")
    reused = _generate(engine, second, prompt_cache=held)
    assert held.reused_tokens == len(first) + len(reply) - 1
    assert reused == _generate(engine, second)  # same tokens as reading everything again
    assert held.token_ids[:len(second)] == second


def test_an_edited_history_reuses_only_the_common_prefix(engine: GenerationEngine) -> None:
    held = PromptCache()
    a = _prompt(engine, "user: tell me about cats\nassistant:")
    _generate(engine, a, prompt_cache=held)
    b = _prompt(engine, "user: tell me about dogs\nassistant:")
    out = _generate(engine, b, prompt_cache=held)
    common = len(_prompt(engine, "user: tell me about "))
    assert held.reused_tokens == common
    assert out == _generate(engine, b)


def test_identical_prompt_reads_at_least_one_token(engine: GenerationEngine) -> None:
    held = PromptCache()
    ids = _prompt(engine, "same prompt twice")
    once = _generate(engine, ids, prompt_cache=held)
    again = _generate(engine, ids, prompt_cache=held)
    assert held.reused_tokens == len(ids) - 1
    assert once == again


@pytest.mark.parametrize("chunk", [1, 3, 7, 1000])
def test_chunked_prompt_reading_matches_one_shot(engine: GenerationEngine, chunk: int) -> None:
    ids = _prompt(engine, "a somewhat longer prompt to read in pieces")
    seen: list[tuple[int, int]] = []
    out = _generate(engine, ids, prefill_chunk=chunk, on_prefill=lambda done, total: seen.append((done, total)))
    assert out == _generate(engine, ids)
    assert seen[-1] == (len(ids), len(ids))
    assert len(seen) == -(-len(ids) // chunk)


def test_interrupt_between_chunks_keeps_exactly_what_was_read(engine: GenerationEngine) -> None:
    held = PromptCache()
    ids = _prompt(engine, "first request, then more text")

    def stop(done: int, total: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        engine.start([ids], GREEDY, prompt_cache=held, prefill_chunk=4, on_prefill=stop)
    assert held.cache is not None and held.token_ids == ids[:4] and held.cache.get_seq_length() == 4
    assert _generate(engine, ids, prompt_cache=held) == _generate(engine, ids)
    assert held.reused_tokens == 4


def test_failure_inside_a_model_call_discards_the_cache(engine: GenerationEngine,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    held = PromptCache()
    ids = _prompt(engine, "first request")
    _generate(engine, ids, prompt_cache=held)
    real_forward, calls = engine.forward, []

    def flaky(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated failure mid-call")
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(engine, "forward", flaky)
    with pytest.raises(RuntimeError):
        engine.start([ids + [70, 71, 72, 73]], GREEDY, prompt_cache=held, prefill_chunk=2)
    assert held.cache is None and held.token_ids == []


def test_prompt_cache_needs_one_prompt_and_the_dynamic_cache(engine: GenerationEngine) -> None:
    with pytest.raises(GenerationError):
        engine.start([[1, 2], [3, 4]], GREEDY, prompt_cache=PromptCache())
    static = GenerationEngine(engine.model, engine.tokenizer, EngineOptions(cache="static"))
    with pytest.raises(GenerationError):
        static.start([[1, 2]], GREEDY, prompt_cache=PromptCache())


def test_streaming_with_a_prompt_cache(engine: GenerationEngine) -> None:
    held = PromptCache()
    ids = _prompt(engine, "stream this")
    tokens: list[int] = []
    for chunk in engine.stream(ids, GREEDY, prompt_cache=held):
        tokens.extend(chunk.token_ids)
    assert tokens == _generate(engine, ids)
    assert held.cache is not None
