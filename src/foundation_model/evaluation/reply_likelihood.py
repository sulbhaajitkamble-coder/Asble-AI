"""How likely a model finds recorded assistant replies (teacher forcing): a drift measure.

Given conversations whose last turn is an assistant reply (for example the base model's own
replies to held-out general prompts, written by ``scripts/generate_replay.py``), compute the
mean negative log-likelihood per reply token.  Comparing the fine-tuned model with the base
model on the *same* held-out replies shows how far fine-tuning moved its behaviour on general
requests: an increase means the fine-tuned model has drifted from what the base model would say.
Nothing is generated and nothing is executed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from foundation_model.conversation.messages import Message


def load_conversations(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def reply_nll(model: Any, template: Any, records: Sequence[dict[str, Any]], *, max_tokens: int = 4096) -> dict[str, Any]:
    """Mean NLL (nats per token) of the assistant tokens of each record, and overall."""
    per_record = []
    total_nll, total_tokens = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i, rec in enumerate(records):
            rendered = template.render([Message.from_dict(m) for m in rec["messages"]], add_generation_prompt=False)
            ids, mask = rendered.input_ids[:max_tokens], rendered.assistant_mask[:max_tokens]
            tokens = torch.tensor([ids], dtype=torch.long)
            logits = model(tokens).logits[0, :-1].float()
            targets = tokens[0, 1:]
            keep = torch.tensor(mask[1:], dtype=torch.bool)
            if not bool(keep.any()):
                continue
            nll = F.cross_entropy(logits[keep], targets[keep], reduction="sum").item()
            count = int(keep.sum())
            total_nll += nll
            total_tokens += count
            per_record.append({"index": i, "tokens": count, "nll_per_token": round(nll / count, 5)})
    mean = total_nll / total_tokens if total_tokens else float("nan")
    return {"records": len(per_record), "reply_tokens": total_tokens, "nll_per_token": round(mean, 5),
            "perplexity": round(math.exp(mean), 4) if total_tokens else None, "per_record": per_record}


__all__ = ["load_conversations", "reply_nll"]
