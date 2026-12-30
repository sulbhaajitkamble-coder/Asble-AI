"""Lookahead by copying: proposals from the token history, checked in one model call.

Greedy decoding must give exactly the tokens it gives without lookahead; sampling must keep the
model's distribution.  Two kinds of model: the random-weights ``debug`` profile (a real
transformer with a KV cache that lookahead crops), and small table models whose next-token
scores depend only on the current token, so the expected output is known exactly.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from foundation_model.architecture.model.language_model import FoundationLM
from foundation_model.core.config import load_model_config
from foundation_model.core.errors import GenerationError
from foundation_model.generation.config import GenerationConfig
from foundation_model.generation.engine import EngineOptions, GenerationEngine, PromptCache
from foundation_model.generation.lookahead import LookaheadStats, PromptLookup
from foundation_model.generation.stopping import FinishReason
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

TOKENIZER = load_tokenizer("byte_level")
A, B, C, D, E = TOKENIZER.encode("abcde", add_bos=False)


def greedy(n: int, **kw: Any) -> GenerationConfig:
    return GenerationConfig(max_new_tokens=n, do_sample=False, stop_on_eos=False, **kw)


def ids(text: str) -> list[int]:
    return TOKENIZER.encode(text, add_bos=True)


# --- PromptLookup ------------------------------------------------------------------------------
def test_proposes_what_followed_the_latest_earlier_occurrence() -> None:
    lookup = PromptLookup([1, 2, 3, 9, 1, 2, 3, 7, 8, 1, 2, 3])
    assert lookup.propose(3) == [7, 8, 1]  # the later "1 2 3" was followed by 7 8, not 9
    assert lookup.propose(1) == [7]
    assert lookup.propose(0) == []


def test_prefers_the_longest_match_and_needs_at_least_min_ngram() -> None:
    lookup = PromptLookup([5, 6, 7, 1, 6, 7, 2, 8, 7, 3, 5, 6, 7], max_ngram=3, min_ngram=2)
    assert lookup.propose(2) == [1, 6]  # "5 6 7" matched, not the newer "6 7" or "7"
    lone = PromptLookup([4, 1, 5, 1], max_ngram=3, min_ngram=2)
    assert lone.propose(4) == []  # only one token in common: below min_ngram
    assert PromptLookup([4, 1, 5, 1], max_ngram=3, min_ngram=1).propose(4) == [5, 1]


def test_the_newest_tokens_never_match_themselves() -> None:
    assert PromptLookup([1, 2, 3]).propose(5) == []
    assert PromptLookup([]).propose(5) == []
    assert PromptLookup([7]).propose(5) == []


def test_appended_tokens_become_history() -> None:
    lookup = PromptLookup([1, 2, 3])
    for token in (4, 1, 2):
        lookup.append(token)
    assert lookup.propose(4) == [3, 4, 1, 2]
    lookup.append(3)
    assert lookup.propose(2) == [4, 1]
    lookup.append(9)  # "2 3 9": new; "3 9": new
    assert lookup.propose(2) == []


def test_a_repeated_token_proposes_only_what_is_known() -> None:
    assert PromptLookup([8, 8, 8, 8]).propose(10) == [8]


@pytest.mark.parametrize(("max_ngram", "min_ngram"), [(2, 3), (0, 0), (3, 0)])
def test_bad_ngram_sizes_are_refused(max_ngram: int, min_ngram: int) -> None:
    with pytest.raises(ValueError, match="min_ngram"):
        PromptLookup([1, 2], max_ngram=max_ngram, min_ngram=min_ngram)


def test_stats_as_a_dict() -> None:
    assert LookaheadStats(2, 7, 5).to_dict() == {"calls": 2, "proposed": 7, "accepted": 5}


# --- a real transformer with a KV cache ---------------------------------------------------------
@pytest.fixture(scope="module")
def engine() -> GenerationEngine:
    return GenerationEngine(FoundationLM(load_model_config("debug"), seed=0), TOKENIZER)


def _run(engine: GenerationEngine, prompt: list[int], config: GenerationConfig, **kw: Any) -> Any:
    session = engine.start([prompt], config, **kw)
    try:
        return session.run()[0]
    finally:
        session.close()


PROMPTS = [
    "the cat sat on the mat. the cat sat on the",
    "abcabcabcabcabcabc",
    "def add(a, b):\n    return a + b\n\ndef add(a, b):\n",
    "nothing here repeats",
]


@pytest.mark.parametrize("text", PROMPTS)
@pytest.mark.parametrize("lookahead", [1, 4, 16])
def test_greedy_tokens_match_decoding_without_lookahead(engine: GenerationEngine, text: str, lookahead: int) -> None:
    prompt = ids(text)
    plain = _run(engine, prompt, greedy(40))
    ahead = _run(engine, prompt, greedy(40), lookahead=lookahead)
    assert ahead.token_ids == plain.token_ids
    assert ahead.text == plain.text
    assert ahead.finish_reason is plain.finish_reason is FinishReason.LENGTH
    assert ahead.completion_tokens == plain.completion_tokens == 40
    assert plain.lookahead is None
    assert ahead.lookahead is not None and ahead.lookahead["accepted"] <= ahead.lookahead["proposed"]


def test_the_debug_model_does_get_proposals_checked_and_kept(engine: GenerationEngine) -> None:
    stats = [_run(engine, ids(text), greedy(40), lookahead=8).lookahead for text in PROMPTS]
    assert sum(s["calls"] for s in stats) > 0
    assert sum(s["accepted"] for s in stats) > 0


def test_static_cache_gives_the_same_tokens() -> None:
    model = FoundationLM(load_model_config("debug"), seed=0)
    static = GenerationEngine(model, TOKENIZER, EngineOptions(cache="static", lookahead_tokens=8))
    dynamic = GenerationEngine(model, TOKENIZER)
    for text in PROMPTS[:3]:
        assert _run(static, ids(text), greedy(30)).token_ids == _run(dynamic, ids(text), greedy(30)).token_ids


def test_engine_option_turns_it_on_and_lookahead_zero_turns_it_off() -> None:
    model = FoundationLM(load_model_config("debug"), seed=0)
    on = GenerationEngine(model, TOKENIZER, EngineOptions(lookahead_tokens=6))
    assert _run(on, ids(PROMPTS[1]), greedy(20)).lookahead is not None
    assert _run(on, ids(PROMPTS[1]), greedy(20), lookahead=0).lookahead is None


def test_prompt_cache_holds_exactly_the_tokens_that_were_read(engine: GenerationEngine) -> None:
    held = PromptCache()
    first = ids("user: abcabcabcabc\nassistant: abcabc")
    reply = _run(engine, first, greedy(12), prompt_cache=held, lookahead=8).token_ids
    assert held.token_ids == first + reply[:-1]  # the last token was never read
    assert held.cache is not None and held.cache.get_seq_length() == len(held.token_ids)
    second = first + reply + TOKENIZER.encode("\nuser: again abcabc\nassistant:")
    reused = _run(engine, second, greedy(12), prompt_cache=held, lookahead=8).token_ids
    assert held.reused_tokens == len(first) + len(reply) - 1
    assert reused == _run(engine, second, greedy(12)).token_ids


def test_batches_json_mode_and_logprobs_decode_without_lookahead(engine: GenerationEngine) -> None:
    session = engine.start([ids(PROMPTS[1]), ids(PROMPTS[0])], greedy(10), lookahead=8)
    try:
        assert all(r.lookahead is None for r in session.run())
    finally:
        session.close()
    assert _run(engine, ids(PROMPTS[1]), greedy(10, return_logprobs=True), lookahead=8).lookahead is None
    assert _run(engine, ids(PROMPTS[1]), greedy(10, json_object=True), lookahead=8).lookahead is None


def test_sampling_with_the_debug_model_still_writes_every_token(engine: GenerationEngine) -> None:
    config = GenerationConfig(max_new_tokens=25, do_sample=True, temperature=0.8, top_k=20, seed=7, stop_on_eos=False)
    result = _run(engine, ids(PROMPTS[1]), config, lookahead=8)
    assert len(result.token_ids) == result.completion_tokens == 25
    assert result.text == TOKENIZER.decode(result.token_ids, skip_special=True)


@pytest.mark.parametrize("bad", [-1, 33])
def test_out_of_range_lookahead_is_refused(engine: GenerationEngine, bad: int) -> None:
    with pytest.raises(GenerationError, match="lookahead"):
        engine.start([ids("hi")], greedy(3), lookahead=bad)
    with pytest.raises(GenerationError, match="lookahead_tokens"):
        GenerationEngine(engine.model, TOKENIZER, EngineOptions(lookahead_tokens=bad))


# --- table models: the next token's scores depend only on the current token -----------------------
class TableModel(torch.nn.Module):
    """Row ``t`` of ``table`` scores the token after ``t``.  Counts its calls; keeps no cache."""

    def __init__(self, table: torch.Tensor, **config_changes: Any) -> None:
        super().__init__()
        self.config = dataclasses.replace(load_model_config("debug"), **config_changes)
        self.table = torch.nn.Parameter(table, requires_grad=False)
        self.calls = 0

    def forward(self, input_ids: torch.Tensor, attention_mask: Any = None, kv_cache: Any = None,
                logits_to_keep: int = 0) -> SimpleNamespace:
        self.calls += 1
        logits = self.table[input_ids]
        return SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)


def cycle_table(order: list[int], vocab: int = 320) -> torch.Tensor:
    """Each token of ``order`` is followed by the next (the last by the first); others by the first."""
    table = torch.zeros(vocab, vocab)
    table[:, order[0]] = 10.0
    for token, after in zip(order, order[1:] + order[:1], strict=True):
        table[token] = 0.0
        table[token, after] = 10.0
    return table


def test_a_reply_that_copies_needs_far_fewer_model_calls() -> None:
    model = TableModel(cycle_table([A, B, C, D, E]))
    eng = GenerationEngine(model, TOKENIZER)
    prompt = ids("abcdeabcde")
    plain = _run(eng, prompt, greedy(40))
    plain_calls, model.calls = model.calls, 0
    ahead = _run(eng, prompt, greedy(40), lookahead=8)
    assert ahead.token_ids == plain.token_ids == [A, B, C, D, E] * 8
    assert plain_calls == 40  # the prompt, then one call per token but the last
    assert model.calls < 12
    assert ahead.lookahead["accepted"] == ahead.lookahead["proposed"] >= 30


@pytest.mark.parametrize("limit", [1, 2, 7, 13])
def test_a_length_limit_inside_the_proposals_ends_where_it_would(limit: int) -> None:
    eng = GenerationEngine(TableModel(cycle_table([A, B, C, D, E])), TOKENIZER)
    prompt = ids("abcdeabcde")
    ahead = _run(eng, prompt, greedy(limit), lookahead=16)
    assert ahead.token_ids == _run(eng, prompt, greedy(limit)).token_ids
    assert len(ahead.token_ids) == ahead.completion_tokens == limit
    assert ahead.finish_reason is FinishReason.LENGTH


def test_a_stop_token_proposed_and_kept_ends_the_reply() -> None:
    eos = TOKENIZER.eos_id
    eng = GenerationEngine(TableModel(cycle_table([A, B, C, eos])), TOKENIZER)
    prompt = ids("abc") + [eos] + TOKENIZER.encode("abc", add_bos=False) + [eos] + [A]
    config = GenerationConfig(max_new_tokens=30, do_sample=False, stop_on_eos=True)
    plain, ahead = _run(eng, prompt, config), _run(eng, prompt, config, lookahead=8)
    assert ahead.token_ids == plain.token_ids == [B, C]
    assert ahead.finish_reason is plain.finish_reason is FinishReason.STOP
    assert ahead.completion_tokens == plain.completion_tokens == 3  # the stop token counts as sampled
    assert ahead.lookahead["accepted"] >= 2


def test_a_stop_sequence_inside_the_proposals_ends_where_it_would() -> None:
    eng = GenerationEngine(TableModel(cycle_table([A, B, C, D, E])), TOKENIZER)
    prompt = ids("abcdeabcde")
    config = greedy(40, stop_sequences=["cdea"])
    plain, ahead = _run(eng, prompt, config), _run(eng, prompt, config, lookahead=16)
    assert ahead.text == plain.text == "ab"
    assert ahead.token_ids == plain.token_ids
    assert ahead.finish_reason is FinishReason.STOP and ahead.stop_detail == plain.stop_detail == "stop_sequence"


def test_the_context_window_ends_the_reply_where_it_would() -> None:
    eng = GenerationEngine(TableModel(cycle_table([A, B, C, D, E]), max_seq_len=24), TOKENIZER)
    prompt = ids("abcdeabcde")
    plain, ahead = _run(eng, prompt, greedy(40)), _run(eng, prompt, greedy(40), lookahead=16)
    assert ahead.token_ids == plain.token_ids
    assert ahead.finish_reason is plain.finish_reason is FinishReason.CONTEXT_LENGTH
    assert len(prompt) + len(ahead.token_ids) == 25  # the last token needs no room in the cache


def test_a_refused_proposal_is_dropped_and_decoding_goes_on() -> None:
    eng = GenerationEngine(TableModel(cycle_table([A, B, C])), TOKENIZER)
    prompt = ids("abxa")  # the model writes b; the history says x came after "a b", the model says c
    session = eng.start([prompt], greedy(15), lookahead=8)
    try:
        session.step()  # b, then x is proposed and refused
        assert session.lookahead_stats is not None and session.lookahead_stats.to_dict() == {
            "calls": 1, "proposed": 3, "accepted": 0}
        assert session._lookahead_size == 3  # fewer next time
        result = session.run()[0]
    finally:
        session.close()
    assert result.token_ids == _run(eng, prompt, greedy(15)).token_ids == [B, C, A] * 5


def markov_table(p_stay_a: float, p_stay_b: float, vocab: int = 320) -> torch.Tensor:
    table = torch.full((vocab, vocab), -1e9)
    table[:, A] = table[:, B] = 0.0  # any other token: a or b, evenly
    table[A, A], table[A, B] = math.log(p_stay_a), math.log(1 - p_stay_a)
    table[B, A], table[B, B] = math.log(1 - p_stay_b), math.log(p_stay_b)
    return table


def _transitions(sequences: list[list[int]]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for seq in sequences:
        counts.update(pairwise(seq))
    return counts


def test_sampling_keeps_the_models_distribution() -> None:
    """Accepting a proposal with the model's probability, and drawing from the rest when it is
    refused, leaves each next token distributed as the model says.  A sampler that drew from the
    full distribution again after a refusal would favour proposed tokens (an "a" proposed after
    an "a" would follow with probability 0.99, not 0.9)."""
    eng = GenerationEngine(TableModel(markov_table(0.9, 0.7)), TOKENIZER)
    prompt = ids("ab") + [A, A, A, B, B, A, A, A, A, B, B, B, A, A]
    sequences, proposed, accepted = [], 0, 0
    for seed in range(300):
        config = GenerationConfig(max_new_tokens=12, do_sample=True, seed=seed, stop_on_eos=False)
        result = _run(eng, prompt, config, lookahead=6)
        sequences.append([prompt[-1], *result.token_ids])
        proposed += result.lookahead["proposed"]
        accepted += result.lookahead["accepted"]
    assert 0 < accepted < proposed  # proposals were kept and refused
    counts = _transitions(sequences)
    from_a = counts[(A, A)] + counts[(A, B)]
    from_b = counts[(B, A)] + counts[(B, B)]
    assert abs(counts[(A, A)] / from_a - 0.9) < 0.03
    assert abs(counts[(B, B)] / from_b - 0.7) < 0.06
