"""Batched autoregressive decoding with a KV cache.

Flow for a batch of prompts::

    left-pad prompts -> prefill (one forward pass over every prompt token; logits are
    projected for the last position only) -> loop: process scores -> sample -> stop
    checks -> drop finished rows from the batch -> one-token forward pass with the cache

Each call returns per-row :class:`GenerationResult` objects that carry the model's weights
status, and an explicit warning whenever the weights are not trained, so output from a
random-weight network can never pass for an assistant's answer.

Design notes
------------
* **Batching** — prompts are left-padded; positions are derived from the padding mask, so
  a row produces the same logits as it would alone (up to floating-point rounding).
* **Row compaction** — when rows finish, they are removed from the cache and from every
  per-row tensor, so finished rows cost nothing.
* **Reproducibility** — every row has its own RNG seeded from its config's ``seed`` (or
  from the OS entropy pool when no seed is given; the seed used is reported), so a row's
  samples never depend on its batch neighbours.
* **Context limit** — evaluated on the padded batch length.  The batch scheduler groups
  prompts of similar length, which keeps padding small.
* **Memory** — the KV-cache size is estimated before allocation and refused if it would
  exceed the free memory; an out-of-memory error during decoding frees the cache and is
  re-raised as :class:`GenerationMemoryError`.
* **Lookahead** — one prompt at a time can propose the tokens that followed the reply's last
  few tokens earlier on and check them in one call (:mod:`~foundation_model.generation.lookahead`).
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from foundation_model.architecture.attention.kv_cache import DynamicKVCache, KVCache, StaticKVCache
from foundation_model.core.device import available_device_memory
from foundation_model.core.errors import ContextLengthError, GenerationError, GenerationMemoryError, ResourceLimitError
from foundation_model.core.estimates import format_bytes, kv_cache_bytes
from foundation_model.core.metadata import WeightsStatus
from foundation_model.core.precision import dtype_name
from foundation_model.generation.config import GenerationConfig
from foundation_model.generation.json_mode import JsonConstraint, TokenBytes
from foundation_model.generation.lookahead import LookaheadStats, PromptLookup
from foundation_model.generation.processors import DecodingState
from foundation_model.generation.sampling import build_processors, make_generators, sample_next_tokens
from foundation_model.generation.stopping import FinishReason
from foundation_model.generation.streaming import StreamChunk, TextAccumulator
from foundation_model.tokenizer.interface import BaseTokenizer

_SEED_SOURCE = random.SystemRandom()
MAX_LOOKAHEAD = 32
_OOM_TYPES: tuple[type[BaseException], ...] = tuple(
    t for t in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)) if t is not None
)
_OOM_MESSAGES = ("out of memory", "can't allocate memory", "not enough memory")


def is_out_of_memory(exc: BaseException) -> bool:
    """True for accelerator OOM errors, Python ``MemoryError`` and allocator failures."""
    if _OOM_TYPES and isinstance(exc, _OOM_TYPES):
        return True
    if isinstance(exc, MemoryError):
        return True
    return isinstance(exc, RuntimeError) and any(m in str(exc).lower() for m in _OOM_MESSAGES)


@dataclass
class EngineOptions:
    """Engine-level settings (independent of per-request sampling settings)."""

    cache: str = "dynamic"  # "dynamic" (grows) or "static" (pre-allocated)
    max_batch_size: int = 32
    memory_safety_fraction: float = 0.9
    lookahead_tokens: int = 0  # most tokens proposed by copying and checked in one call (0: off; one prompt only)

    def validate(self) -> EngineOptions:
        if self.cache not in ("dynamic", "static"):
            raise GenerationError("EngineOptions.cache must be 'dynamic' or 'static'")
        if not 0 <= self.lookahead_tokens <= MAX_LOOKAHEAD:
            raise GenerationError(f"lookahead_tokens must be between 0 and {MAX_LOOKAHEAD}")
        if self.max_batch_size < 1:
            raise GenerationError("max_batch_size must be >= 1")
        if not 0.0 < self.memory_safety_fraction <= 1.0:
            raise GenerationError("memory_safety_fraction must be in (0, 1]")
        return self


@dataclass
class GenerationResult:
    """Output of one sequence.

    ``token_ids`` are the generated tokens, excluding a terminating stop token;
    ``completion_tokens`` counts every sampled token (including that stop token).
    ``text`` is the decoded output, cut before the first stop sequence.
    ``logprobs`` are log-probabilities of the chosen tokens under the final (processed)
    sampling distribution.
    """

    token_ids: list[int]
    text: str
    finish_reason: FinishReason
    prompt_tokens: int
    completion_tokens: int
    seed: int
    weights_status: str
    warning: str | None = None
    stop_detail: str | None = None
    logprobs: list[float] | None = None
    elapsed_seconds: float = 0.0
    lookahead: dict[str, int] | None = None  # calls, tokens proposed and kept, when lookahead was on

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["finish_reason"] = self.finish_reason.value
        return data


@dataclass
class TokenEvent:
    """One sampled token for one row.

    ``is_stop_token`` marks a terminating stop token: it ends the row and, like in
    :class:`GenerationResult`, is not part of the generated ``token_ids``.  ``token_id`` is
    ``-1`` for events that carry no token (e.g. a time limit ending every row).
    """

    row: int
    token_id: int
    text_delta: str
    finish_reason: FinishReason | None = None
    logprob: float | None = None
    is_stop_token: bool = False


@dataclass
class _Row:
    index: int
    prompt_len: int
    seed: int
    text: TextAccumulator
    tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    sampled: int = 0
    finish_reason: FinishReason | None = None
    stop_detail: str | None = None


@dataclass
class PromptCache:
    """The KV cache of one conversation, kept between requests (one prompt at a time).

    A chat re-sends the whole conversation every turn.  Passed to :meth:`GenerationEngine.start`,
    this keeps the keys and values computed for the previous request and reuses the longest
    common prefix with the new prompt, so only the new tokens are read.  Results are the
    same as without it, up to floating-point rounding.
    """

    cache: KVCache | None = None
    token_ids: list[int] = field(default_factory=list)  # tokens whose keys/values ``cache`` holds
    reused_tokens: int = 0  # prompt tokens the last request did not have to read again

    def clear(self) -> None:
        if self.cache is not None:
            self.cache.reset()
        self.cache = None
        self.token_ids = []

    def memory_bytes(self) -> int:
        return self.cache.memory_bytes() if self.cache is not None else 0


def _common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class DecodeSession:
    """State of one batched decoding run.  Advance with :meth:`step` until :attr:`done`."""

    def __init__(
        self,
        engine: GenerationEngine,
        prompts: Sequence[Sequence[int]],
        configs: Sequence[GenerationConfig],
        *,
        prompt_cache: PromptCache | None = None,
        prefill_chunk: int | None = None,
        on_prefill: Callable[[int, int], None] | None = None,
        lookahead: int | None = None,
    ) -> None:
        if len(configs) != len(prompts):
            raise GenerationError("need exactly one GenerationConfig per prompt")
        want_lookahead = engine.options.lookahead_tokens if lookahead is None else lookahead
        if not 0 <= want_lookahead <= MAX_LOOKAHEAD:
            raise GenerationError(f"lookahead must be between 0 and {MAX_LOOKAHEAD}")
        if prompt_cache is not None and (len(prompts) != 1 or engine.options.cache != "dynamic"):
            raise GenerationError("a PromptCache works with one prompt at a time and the dynamic KV cache")
        if prefill_chunk is not None and prefill_chunk < 1:
            raise GenerationError("prefill_chunk must be >= 1")
        self.engine = engine
        self._prompt_cache = prompt_cache
        self._fed: list[int] | None = None  # every token whose keys/values are in the cache (one prompt only)
        self._consistent = True  # False while a model call is in flight (an interrupted call leaves a bad cache)
        self.configs = list(configs)
        self.config = self.configs[0]  # shared (batch-key) settings
        self.started = time.monotonic()
        self._stop_ids = engine.stop_token_ids(self.config)
        self._want_logprobs = any(c.return_logprobs for c in self.configs)
        seeds = [c.seed if c.seed is not None else _SEED_SOURCE.getrandbits(63) for c in self.configs]
        self.rows = [
            _Row(i, len(p), seeds[i], TextAccumulator(engine.tokenizer, c.stop_sequences, skip_special=c.skip_special_tokens))
            for i, (p, c) in enumerate(zip(prompts, self.configs, strict=True))
        ]
        for row, cfg in zip(self.rows, self.configs, strict=True):
            if cfg.max_new_tokens == 0:
                row.finish_reason = FinishReason.LENGTH
        # Batch positions map to self._active[pos]; rows with nothing to generate never enter.
        self._active = [row.index for row in self.rows if row.finish_reason is None]
        self._cache: KVCache | None = None
        self._next_logits: torch.Tensor | None = None
        self._generators: list[torch.Generator] | None = None
        self._cache_len = 0
        self._proposer: PromptLookup | None = None  # lookahead (one prompt only)
        self._lookahead_max = self._lookahead_size = 0
        self._banned: int | None = None  # a proposed token the model did not keep: not drawn next
        self.lookahead_stats: LookaheadStats | None = None
        if not self._active:
            return

        live_prompts = [prompts[i] for i in self._active]
        device = engine.device
        if not self.config.greedy:
            self._generators = make_generators([seeds[i] for i in self._active], device)
        self._processors = build_processors(
            self.config,
            vocab_size=engine.vocab_size,
            device=device,
            suppress_ids=engine.suppress_ids,
            stop_ids=self._stop_ids,
        )
        self._state = DecodingState.create(
            live_prompts,
            engine.vocab_size,
            device,
            track_seen=self.config.repetition_penalty != 1.0,
            track_counts=bool(self.config.presence_penalty or self.config.frequency_penalty),
        )
        # JSON output mode (by row index): only tokens that keep the answer a JSON object.
        self._json: list[JsonConstraint | None] | None = None
        if any(self.configs[i].json_object for i in self._active):
            token_bytes = engine.json_token_bytes()
            self._json = [JsonConstraint(token_bytes, stop_ids=self._stop_ids) if c.json_object else None
                          for c in self.configs]
        batch = len(live_prompts)
        if want_lookahead and batch == 1 and self._json is None and not self._want_logprobs:
            self._proposer = PromptLookup(live_prompts[0])
            self._lookahead_max = want_lookahead
            self._lookahead_size = min(want_lookahead, 4)
            self.lookahead_stats = LookaheadStats()
        max_prompt = max(len(p) for p in live_prompts)
        self._cache_len = max_prompt
        capacity = min(engine.max_seq_len, max_prompt + max(self.configs[i].max_new_tokens for i in self._active))
        reuse = 0
        held = self._prompt_cache
        if held is not None:
            prompt = live_prompts[0]
            if held.cache is not None:
                reuse = min(_common_prefix(held.token_ids, prompt), len(prompt) - 1)  # read >= 1 token for logits
            if reuse > 0:
                assert held.cache is not None
                held.cache.crop(reuse)
                self._cache = held.cache
            else:
                held.clear()
                self._cache = engine.allocate_cache(batch, capacity)
            held.cache, held.token_ids, held.reused_tokens = None, [], reuse  # this session owns it until close()
            self._fed = list(prompt[:reuse])  # grows as the rest of the prompt is read
        else:
            self._cache = engine.allocate_cache(batch, capacity)
        ids = torch.full((batch, max_prompt), engine.tokenizer.pad_id, dtype=torch.long)
        mask = torch.zeros((batch, max_prompt), dtype=torch.long)
        for i, prompt in enumerate(live_prompts):
            ids[i, max_prompt - len(prompt) :] = torch.tensor(list(prompt), dtype=torch.long)
            mask[i, max_prompt - len(prompt) :] = 1
        self._mask = mask.to(device)
        # One prompt is read in chunks (with progress); a padded batch is read in one call.
        chunk = (prefill_chunk or max_prompt) if batch == 1 else max_prompt
        total = max_prompt - reuse
        try:
            start = reuse
            while start < max_prompt:
                end = min(max_prompt, start + chunk)
                self._consistent = False
                self._next_logits = engine.forward(ids[:, start:end].to(device), self._mask[:, :end], self._cache, self)
                self._consistent = True
                if self._fed is not None:
                    self._fed.extend(live_prompts[0][start:end])
                start = end
                if on_prefill is not None:
                    on_prefill(end - reuse, total)
        except BaseException:
            self.close()
            raise

    # ----------------------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return not self._active

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def step(self) -> list[TokenEvent]:
        """Sample one token for every active row and advance the model by one position."""
        if self.done:
            return []
        if self.config.max_time_seconds is not None and self.elapsed() > self.config.max_time_seconds:
            return self._finish_all(FinishReason.TIME_LIMIT)
        assert self._next_logits is not None
        scores = plain = self._processors(self._next_logits, self._state)
        if self._banned is not None:  # drawn from what is left once the token the model did not keep is out
            scores = scores.clone()
            scores[0, self._banned] = float("-inf")
            self._banned = None
        if self._json is not None:
            scores = plain.clone()
            for pos, row_index in enumerate(self._active):
                constraint = self._json[row_index]
                if constraint is not None:
                    scores[pos] = constraint.restrict(plain[pos], self._next_logits[pos], greedy=self.config.greedy,
                                                      temperature=self.config.temperature)
        tokens = sample_next_tokens(scores, greedy=self.config.greedy, generators=self._generators)
        chosen_logprobs: list[float] | None = None
        if self._want_logprobs:  # by the model's own distribution, not the one JSON mode narrowed
            chosen = torch.log_softmax(plain, dim=-1).gather(1, tokens[:, None]).squeeze(1)
            if self._json is not None and not torch.isfinite(chosen).all():  # a token the filters had removed
                raw = torch.log_softmax(self._next_logits.float(), dim=-1).gather(1, tokens[:, None]).squeeze(1)
                chosen = torch.where(torch.isfinite(chosen), chosen, raw)
            chosen_logprobs = chosen.tolist()
        self._state.update(tokens)

        events: list[TokenEvent] = []
        keep: list[int] = []
        context_full = self._cache_len + 1 > self.engine.max_seq_len
        for pos, (row_index, token) in enumerate(zip(self._active, tokens.tolist(), strict=True)):
            logprob = chosen_logprobs[pos] if chosen_logprobs is not None and self.configs[row_index].return_logprobs \
                else None
            events.append(self._emit(row_index, token, logprob, context_full))
            if self.rows[row_index].finish_reason is None:
                keep.append(pos)

        if not keep:
            self._active = []
            self.close()
            return events

        if self._proposer is not None:  # one row, still going: check the tokens that followed last time
            token = int(tokens[0])
            self._proposer.append(token)
            proposals = self._proposals(self.rows[self._active[0]])
            if proposals:
                return self._check_proposals(token, proposals, events)

        if len(keep) < len(self._active):
            # Drop finished rows from the cache and from every per-row tensor.
            keep_idx = torch.tensor(keep, dtype=torch.long, device=self.engine.device)
            assert self._cache is not None
            self._cache.reorder(keep_idx)
            self._mask = self._mask.index_select(0, keep_idx)
            if self._state.seen is not None:
                self._state.seen = self._state.seen.index_select(0, keep_idx)
            if self._state.generated_counts is not None:
                self._state.generated_counts = self._state.generated_counts.index_select(0, keep_idx)
            if self._generators is not None:
                self._generators = [self._generators[p] for p in keep]
            tokens = tokens.index_select(0, keep_idx)
            self._active = [self._active[p] for p in keep]
        self._mask = torch.cat([self._mask, torch.ones_like(self._mask[:, :1])], dim=1)
        self._consistent = False
        self._next_logits = self.engine.forward(tokens.view(-1, 1), self._mask, self._cache, self)
        self._consistent = True
        if self._fed is not None:
            self._fed.append(int(tokens[0]))
        self._cache_len += 1
        return events

    def _emit(self, row_index: int, token: int, logprob: float | None, context_full: bool) -> TokenEvent:
        """Add one chosen token to its row: text, stop checks, length limits.  Sets the row's
        ``finish_reason`` when the token ends it."""
        row = self.rows[row_index]
        row_config = self.configs[row_index]
        row.sampled += 1
        finish: FinishReason | None = None
        if token in self._stop_ids:
            finish = FinishReason.STOP
            row.stop_detail = f"stop_token:{token}"
            delta = row.text.finish()
        else:
            row.tokens.append(token)
            if logprob is not None:
                row.logprobs.append(logprob)
            delta = row.text.push(token)
            constraint = self._json[row_index] if self._json is not None else None
            if constraint is not None:
                constraint.advance(token)
            if row.text.stopped:
                finish = FinishReason.STOP
                row.stop_detail = "stop_sequence"
            elif constraint is not None and constraint.complete:  # the JSON object is closed: the answer ends
                finish = FinishReason.STOP
                row.stop_detail = "json_object_complete"
                delta += row.text.finish()
            elif row.sampled >= row_config.max_new_tokens:
                finish = FinishReason.LENGTH
            elif context_full:
                finish = FinishReason.CONTEXT_LENGTH
            if finish is not None and finish is not FinishReason.STOP:
                delta += row.text.finish()
        if finish is not None:
            row.finish_reason = finish
        return TokenEvent(row_index, token, delta, finish, logprob, is_stop_token=token in self._stop_ids)

    def _proposals(self, row: _Row) -> list[int]:
        """Tokens to check after the one just chosen: no more than the row may still write, and
        no more than fit in the context window with it."""
        assert self._proposer is not None
        room = min(self._lookahead_size, self.configs[row.index].max_new_tokens - row.sampled,
                   self.engine.max_seq_len - self._cache_len - 1)
        return self._proposer.propose(room)

    def _check_proposals(self, token: int, proposals: list[int], events: list[TokenEvent]) -> list[TokenEvent]:
        """Read ``token`` and the proposals in one call, keep the proposals the model would have
        chosen itself (greedy) or keeps by its own probability (sampling), and drop the rest
        from the cache.  The scores after the last kept token pick the next token."""
        assert self._proposer is not None and self._cache is not None and self.lookahead_stats is not None
        row_index = self._active[0]
        row = self.rows[row_index]
        device = self.engine.device
        base = self._cache_len  # positions held before ``token``
        ids = torch.tensor([[token, *proposals]], dtype=torch.long, device=device)
        mask = torch.cat([self._mask, torch.ones((1, len(proposals) + 1), dtype=self._mask.dtype,
                                                 device=self._mask.device)], dim=1)
        self._consistent = False
        logits = self.engine.forward(ids, mask, self._cache, self, keep=len(proposals) + 1)
        self._consistent = True
        if self._fed is not None:
            self._fed.append(token)
        kept = 0
        for i, proposed in enumerate(proposals):
            scores = self._processors(logits[:, i, :], self._state)
            if self.config.greedy:
                agreed = int(scores[0].argmax()) == proposed
            else:
                assert self._generators is not None
                generator = self._generators[0]
                draw = float(torch.rand(1, generator=generator, device=generator.device))
                agreed = draw < float(torch.softmax(scores[0], dim=-1)[proposed])
                if not agreed:
                    self._banned = proposed
            if not agreed:
                break
            kept += 1
            self._state.update(torch.tensor([proposed], dtype=torch.long, device=device))
            self._proposer.append(proposed)
            events.append(self._emit(row_index, proposed, None, context_full=False))  # _proposals left room
            if row.finish_reason is not None:
                break
            if self._fed is not None:
                self._fed.append(proposed)
        stats = self.lookahead_stats
        stats.calls += 1
        stats.proposed += len(proposals)
        stats.accepted += kept
        self._lookahead_size = (min(self._lookahead_max, self._lookahead_size + 2) if kept == len(proposals)
                                else max(1, self._lookahead_size - 1))
        if row.finish_reason is not None:  # the token that ended the row is not kept in the cache
            self._cache.crop(base + kept)
            self._cache_len = base + kept
            self._active = []
            self.close()
            return events
        self._cache.crop(base + 1 + kept)
        self._cache_len = base + 1 + kept
        self._mask = mask[:, : self._cache_len]
        self._next_logits = logits[:, kept, :]
        return events

    def _finish_all(self, reason: FinishReason) -> list[TokenEvent]:
        events = []
        for row_index in self._active:
            row = self.rows[row_index]
            row.finish_reason = reason
            events.append(TokenEvent(row_index, -1, row.text.finish(), reason))
        self._active = []
        self.close()
        return events

    def run(self) -> list[GenerationResult]:
        while not self.done:
            self.step()
        return self.results()

    def results(self) -> list[GenerationResult]:
        if not self.done:
            raise GenerationError("results() called before decoding finished")
        status = self.engine.weights_status
        elapsed = self.elapsed()
        out = []
        for row in self.rows:
            row.text.finish()
            out.append(
                GenerationResult(
                    token_ids=list(row.tokens),
                    text=row.text.text,
                    finish_reason=row.finish_reason or FinishReason.LENGTH,
                    prompt_tokens=row.prompt_len,
                    completion_tokens=row.sampled,
                    seed=row.seed,
                    weights_status=status.value,
                    warning=status.warning,
                    stop_detail=row.stop_detail,
                    logprobs=list(row.logprobs) if self.configs[row.index].return_logprobs else None,
                    elapsed_seconds=elapsed,
                    lookahead=self.lookahead_stats.to_dict() if self.lookahead_stats is not None else None,
                )
            )
        return out

    def close(self) -> None:
        """Release the KV cache (or hand it back to the :class:`PromptCache`, when one was given)."""
        if self._cache is not None:
            held = self._prompt_cache
            if held is not None and self._consistent and self._fed is not None:
                held.cache, held.token_ids = self._cache, list(self._fed)
            else:
                self._cache.reset()
                if held is not None:
                    held.clear()
            self._cache = None


class GenerationEngine:
    """Text generation over a causal LM and a tokenizer.

    The model must expose ``.config`` (:class:`~foundation_model.core.config.ModelConfig`),
    accept ``(input_ids, attention_mask=, kv_cache=, logits_to_keep=)`` and return an object
    with ``.logits``.  :class:`~foundation_model.architecture.FoundationLM` satisfies this.
    The engine puts the model in eval mode.
    """

    def __init__(self, model: torch.nn.Module, tokenizer: BaseTokenizer, options: EngineOptions | None = None) -> None:
        config = getattr(model, "config", None)
        if config is None:
            raise GenerationError("the model must expose a .config attribute")
        if tokenizer.vocab_size > config.vocab_size:
            raise GenerationError(
                f"tokenizer vocabulary ({tokenizer.vocab_size}) is larger than the model's embedding table "
                f"({config.vocab_size}); they are incompatible"
            )
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.options = (options or EngineOptions()).validate()
        self.model_config = config
        self.vocab_size = int(config.vocab_size)
        self.max_seq_len = int(config.max_seq_len)
        try:
            parameter = next(model.parameters())
            self.device, self.dtype = parameter.device, parameter.dtype
        except StopIteration as exc:
            raise GenerationError("the model has no parameters") from exc
        if self.device.type == "meta":
            raise GenerationError("the model is on the meta device (no weights); load or initialize it first")
        # Padded vocabulary rows (ids the tokenizer cannot decode) and non-generatable
        # special tokens can never be sampled.
        self.suppress_ids = sorted(set(tokenizer.non_generatable_ids()) | set(range(tokenizer.vocab_size, self.vocab_size)))
        self._json_token_bytes: TokenBytes | None = None

    def json_token_bytes(self) -> TokenBytes:
        """The bytes of each token, for JSON output mode (looked up as needed and kept)."""
        if self._json_token_bytes is None:
            self._json_token_bytes = TokenBytes(self.tokenizer, blocked=self.suppress_ids)
        return self._json_token_bytes

    # ----------------------------------------------------------------------------------
    @property
    def weights_status(self) -> WeightsStatus:
        return WeightsStatus.parse(getattr(self.model, "weights_status", None))

    def stop_token_ids(self, config: GenerationConfig) -> frozenset[int]:
        ids = set(config.stop_token_ids)
        if config.stop_on_eos:
            ids.add(self.tokenizer.eos_id)
        bad = [i for i in ids if i >= self.tokenizer.vocab_size]
        if bad:
            raise GenerationError(f"stop_token_ids outside the vocabulary: {bad}")
        return frozenset(ids)

    def validate_prompts(self, prompts: Sequence[Sequence[int]]) -> list[list[int]]:
        if not prompts:
            raise GenerationError("no prompts given")
        if len(prompts) > self.options.max_batch_size:
            raise ResourceLimitError(f"batch of {len(prompts)} exceeds max_batch_size={self.options.max_batch_size}")
        checked = []
        for i, prompt in enumerate(prompts):
            ids = self.tokenizer.validate_ids(prompt)
            if not ids:
                raise GenerationError(f"prompt {i} is empty; encode it with a BOS token")
            if len(ids) > self.max_seq_len:
                raise ContextLengthError(
                    f"prompt {i} has {len(ids)} tokens; the model's context window is {self.max_seq_len}"
                )
            checked.append(ids)
        return checked

    def estimate_cache_bytes(self, batch_size: int, length: int) -> int:
        return kv_cache_bytes(self.model_config, batch_size, length, dtype_name(self.dtype))

    def allocate_cache(self, batch_size: int, capacity: int) -> KVCache:
        needed = self.estimate_cache_bytes(batch_size, capacity)
        free = available_device_memory(self.device)
        if free is not None and needed > free * self.options.memory_safety_fraction:
            raise ResourceLimitError(
                f"KV cache for batch {batch_size} x {capacity} positions needs {format_bytes(needed)}, "
                f"but only {format_bytes(free)} is free; reduce the batch size or max_new_tokens"
            )
        cfg = self.model_config
        if self.options.cache == "static":
            return StaticKVCache(
                cfg.num_layers, batch_size, cfg.num_kv_heads, cfg.head_dim, capacity, dtype=self.dtype, device=self.device
            )
        return DynamicKVCache(cfg.num_layers)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, cache: KVCache | None, session: DecodeSession,
        keep: int = 1,
    ) -> torch.Tensor:
        """One model call; returns float32 logits ``(B, V)`` for the last position, or
        ``(B, keep, V)`` for the last ``keep`` positions when ``keep > 1``."""
        try:
            with torch.inference_mode():
                out = self.model(input_ids, attention_mask=attention_mask, kv_cache=cache, logits_to_keep=keep)
        except BaseException as exc:
            if is_out_of_memory(exc):
                session.close()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                raise GenerationMemoryError(
                    f"out of memory during generation (batch {input_ids.shape[0]}, cached {session._cache_len}); "
                    "reduce the batch size, prompt length or max_new_tokens"
                ) from exc
            raise
        if keep > 1:
            return out.logits[:, -keep:, :].float()
        return out.logits[:, -1, :].float()

    # ----------------------------------------------------------------------------------
    def start(
        self,
        prompts: Sequence[Sequence[int]],
        config: GenerationConfig | Sequence[GenerationConfig] | None = None,
        *,
        prompt_cache: PromptCache | None = None,
        prefill_chunk: int | None = None,
        on_prefill: Callable[[int, int], None] | None = None,
        lookahead: int | None = None,
    ) -> DecodeSession:
        """Begin decoding ``prompts``.

        ``config`` is one config shared by every row, or one per row.  Per-row configs must
        agree on :meth:`GenerationConfig.batch_key`; length limits, stop sequences, seeds,
        logprobs and special-token display may differ.  A row's output depends only on
        its own prompt and config, never on the other rows of the batch.

        ``lookahead`` (default: :attr:`EngineOptions.lookahead_tokens`) is the most tokens to
        propose by copying and check in one call; it applies to one prompt without JSON mode
        or logprobs, and is ignored otherwise.
        """
        checked = self.validate_prompts(prompts)
        if config is None or isinstance(config, GenerationConfig):
            configs = [(config or GenerationConfig()).validate()] * len(checked)
        else:
            configs = [c.validate() for c in config]
            if len(configs) != len(checked):
                raise GenerationError("need exactly one GenerationConfig per prompt")
            if len({c.batch_key() for c in configs}) > 1:
                raise GenerationError("rows with different sampling settings cannot share a batch")
        return DecodeSession(self, checked, configs, prompt_cache=prompt_cache, prefill_chunk=prefill_chunk,
                             on_prefill=on_prefill, lookahead=lookahead)

    def generate_batch(
        self,
        prompts: Sequence[Sequence[int]],
        config: GenerationConfig | Sequence[GenerationConfig] | None = None,
    ) -> list[GenerationResult]:
        session = self.start(prompts, config)
        try:
            return session.run()
        finally:
            session.close()

    def generate(self, prompt_ids: Sequence[int], config: GenerationConfig | None = None) -> GenerationResult:
        return self.generate_batch([prompt_ids], config)[0]

    def generate_text(self, prompt: str, config: GenerationConfig | None = None, *, add_bos: bool | None = None) -> GenerationResult:
        return self.generate(self.tokenizer.encode(prompt, add_bos=add_bos), config)

    def stream(
        self,
        prompt_ids: Sequence[int],
        config: GenerationConfig | None = None,
        *,
        prompt_cache: PromptCache | None = None,
        prefill_chunk: int | None = None,
        on_prefill: Callable[[int, int], None] | None = None,
        lookahead: int | None = None,
    ) -> Iterator[StreamChunk]:
        """Yield text deltas for one prompt as tokens are generated.

        The first chunk carries the weights-status warning when the model is untrained;
        the last chunk carries the finish reason and token counts.  A token that completes
        no visible text yet (e.g. the first byte of a multi-byte character) is carried by
        the next chunk, so the chunks' ``token_ids`` concatenate to exactly the
        ``token_ids`` that :meth:`generate` returns (terminating stop tokens excluded).
        """
        session = self.start([prompt_ids], config, prompt_cache=prompt_cache, prefill_chunk=prefill_chunk,
                             on_prefill=on_prefill, lookahead=lookahead)
        warning = self.weights_status.warning
        row = session.rows[0]
        pending: list[int] = []
        try:
            if warning:
                yield StreamChunk(text="", warning=warning, prompt_tokens=row.prompt_len)
            while not session.done:
                for event in session.step():
                    if event.token_id >= 0 and not event.is_stop_token:
                        pending.append(event.token_id)
                    if event.text_delta or event.finish_reason is not None:
                        yield StreamChunk(
                            text=event.text_delta,
                            token_ids=pending,
                            finish_reason=event.finish_reason.value if event.finish_reason else None,
                            prompt_tokens=row.prompt_len,
                            completion_tokens=row.sampled,
                        )
                        pending = []
            if row.sampled == 0 and row.finish_reason is FinishReason.LENGTH:
                yield StreamChunk(text="", finish_reason=FinishReason.LENGTH.value, prompt_tokens=row.prompt_len)
        finally:
            session.close()
