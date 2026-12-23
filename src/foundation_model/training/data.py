"""Training batch construction (used only by an approved trainer run).

Every example becomes ``tokens`` plus a ``loss_mask`` of the same length (1 = this token is
a prediction target).  Collation right-pads, builds ``input_ids = tokens[:-1]`` and
``labels = tokens[1:]`` (with :data:`IGNORE_INDEX` where the mask is 0 or on padding).
Right padding needs no attention mask: causal attention never lets a real position see the
padding that follows it, and padded positions are excluded from the loss.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import torch

from foundation_model.conversation.messages import Message
from foundation_model.conversation.templates import ConversationTemplate
from foundation_model.core.errors import DatasetError
from foundation_model.data.manifests import DatasetManifest
from foundation_model.data.packing import TokenShard, pack_documents
from foundation_model.data.readers import iter_manifest
from foundation_model.data.validation import validate_conversation_record, validate_preference_record
from foundation_model.tokenizer.interface import BaseTokenizer
from foundation_model.training.loss import IGNORE_INDEX

T = TypeVar("T")


@dataclass
class Example:
    tokens: list[int]
    loss_mask: list[int]


@dataclass
class PreferenceExample:
    chosen: Example
    rejected: Example


def collate(examples: Sequence[Example], pad_id: int, *, pad_to_multiple_of: int | None = None) -> dict[str, torch.Tensor]:
    """Right-pad a batch: inputs with ``pad_id``, labels with ``IGNORE_INDEX`` (never trained on).

    The width is the longest example's, rounded up to ``pad_to_multiple_of`` when given.  The
    padding comes after every real token, so with causal attention it changes no real token's
    output and the loss stays the same.
    """
    if not examples:
        raise ValueError("empty batch")
    width = max(len(e.tokens) for e in examples) - 1
    if width < 1:
        raise DatasetError("every example needs at least 2 tokens")
    if pad_to_multiple_of is not None and pad_to_multiple_of > 1:
        width = -(-width // pad_to_multiple_of) * pad_to_multiple_of
    inputs = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), IGNORE_INDEX, dtype=torch.long)
    for row, ex in enumerate(examples):
        n = len(ex.tokens) - 1
        toks = torch.tensor(ex.tokens, dtype=torch.long)
        mask = torch.tensor(ex.loss_mask[1:], dtype=torch.bool)
        inputs[row, :n] = toks[:-1]
        labels[row, :n] = torch.where(mask, toks[1:], torch.full_like(toks[1:], IGNORE_INDEX))
    return {"input_ids": inputs, "labels": labels}


# --------------------------------------------------------------------------------------
# Pre-training
# --------------------------------------------------------------------------------------


def shard_windows(shards: Sequence[TokenShard], seq_len: int, *, seed: int, rank: int = 0, world_size: int = 1) -> Iterator[Example]:
    """Infinite, epoch-shuffled stream of ``seq_len + 1`` windows (deterministic per seed/epoch)."""
    index = [(s, w) for s, shard in enumerate(shards) for w in range(shard.num_windows(seq_len))]
    if len(index) < world_size:
        raise DatasetError("not enough token windows for the requested world size")
    epoch = 0
    while True:
        order = np.random.default_rng([seed, epoch]).permutation(len(index))
        for position in order[rank::world_size]:
            s, w = index[position]
            window = shards[s].window(w, seq_len).tolist()
            yield Example(window, [1] * len(window))
        epoch += 1


def packed_text_windows(texts: Iterable[str], tokenizer: BaseTokenizer, seq_len: int, *, rank: int = 0, world_size: int = 1) -> Iterator[Example]:
    """Tokenize documents on the fly and pack them into windows (single pass)."""
    docs = (tokenizer.encode(t, add_bos=False, add_eos=False) for t in texts)
    for i, window in enumerate(pack_documents(docs, seq_len=seq_len, eos_id=tokenizer.eos_id)):
        if i % world_size == rank:
            yield Example(window, [1] * len(window))


# --------------------------------------------------------------------------------------
# Supervised fine-tuning
# --------------------------------------------------------------------------------------


def conversation_example(record: dict, template: ConversationTemplate, max_tokens: int) -> Example | None:
    """Render a conversation; learn only assistant tokens.  Over-long examples are skipped."""
    problems = validate_conversation_record(record)
    if problems:
        raise DatasetError("invalid conversation record: " + "; ".join(problems))
    rendered = template.render([Message.from_dict(m) for m in record["messages"]], add_generation_prompt=False)
    if len(rendered.input_ids) > max_tokens:
        return None
    return Example(list(rendered.input_ids), [int(m) for m in rendered.assistant_mask])


def preference_example(record: dict, template: ConversationTemplate, max_tokens: int) -> PreferenceExample | None:
    problems = validate_preference_record(record)
    if problems:
        raise DatasetError("invalid preference record: " + "; ".join(problems))
    prompt = record["prompt"]
    messages = [Message.from_dict(m) for m in prompt] if isinstance(prompt, list) else [Message("user", prompt)]
    prefix = template.render(messages, add_generation_prompt=True).input_ids
    out = []
    for key in ("chosen", "rejected"):
        reply = template.render(messages + [Message("assistant", record[key])], add_generation_prompt=False)
        if reply.input_ids[: len(prefix)] != prefix:
            raise DatasetError("chat template prefix mismatch while building a preference pair")
        if len(reply.input_ids) > max_tokens:
            return None
        out.append(Example(list(reply.input_ids), [int(m) for m in reply.assistant_mask]))
    return PreferenceExample(out[0], out[1])


def record_stream(manifest: DatasetManifest, *, rank: int, world_size: int, max_records: int | None) -> Iterator[dict]:
    for i, record in enumerate(iter_manifest(manifest, max_records=max_records)):
        if i % world_size == rank:
            yield record.data if record.data else {"text": record.text}


def buffer_shuffle(items: Iterable[T], buffer_size: int, *, seed: int | Sequence[int]) -> Iterator[T]:
    """Shuffle a stream with a bounded buffer; the order is fixed by ``seed``.

    Each output is drawn uniformly from the buffer, which the next input refills.  With
    ``buffer_size`` >= the stream length this is a full uniform shuffle.
    """
    if buffer_size <= 1:
        yield from items
        return
    rng = np.random.default_rng(seed)
    buffer: list[T] = []
    for item in items:
        if len(buffer) < buffer_size:
            buffer.append(item)
            continue
        j = int(rng.integers(buffer_size))
        yield buffer[j]
        buffer[j] = item
    order = rng.permutation(len(buffer))
    for j in order:
        yield buffer[int(j)]


def interleave_by_weight(streams: Sequence[Iterator[T]], weights: Sequence[float], *, seed: int | Sequence[int],
                         names: Sequence[str] | None = None) -> Iterator[T]:
    """Weighted mixture: each item comes from stream ``i`` with probability ``w_i / sum(w)``.

    The streams should be infinite (epoch loops); one that runs out raises
    :class:`DatasetError` instead of silently changing the mixture.
    """
    if len(streams) != len(weights) or not streams:
        raise ValueError("need one weight per stream")
    probs = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(probs)) or np.any(probs <= 0):
        raise ValueError("mixture weights must be positive")
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    while True:
        for i in rng.choice(len(streams), size=1024, p=probs):
            try:
                yield next(streams[int(i)])
            except StopIteration:
                label = names[int(i)] if names else f"#{int(i)}"
                raise DatasetError(f"mixture component {label} ran out of examples") from None


def batches(examples: Iterable, micro_batch_size: int, *, drop_last: bool = True) -> Iterator[list]:
    """Group examples (skipping ``None``: over-long examples) into micro-batches."""
    batch: list = []
    for example in examples:
        if example is None:
            continue
        batch.append(example)
        if len(batch) == micro_batch_size:
            yield batch
            batch = []
    if batch and not drop_last:
        yield batch
