"""Evaluation on synthetic verifiable tasks with independently recomputed answers.

For every test question the model generates an answer with **greedy decoding** (deterministic)
until a newline; the answer is correct only if it equals the answer recomputed by the task's
verifier from the question text (:func:`foundation_model.data.synthetic.check_answer`).  No
answer string from the dataset is trusted and no generated text is executed.

The report shows, per task: accuracy with a 95% Wilson interval, accuracy per difficulty level,
and the **majority-answer baseline** (the accuracy of always giving the most common answer),
so that skewed answer distributions are not mistaken for skill.  Run it on the untrained
(``original``) checkpoint too: the trained model's numbers mean something only next to that
baseline.

Chat models (an imported instruction-tuned model, or an adapter on one) are asked the same
questions as chat turns instead (:func:`evaluate_chat_records`), in one of two modes:

* ``direct``: the user turn asks for the final answer only;
* ``reasoning``: the user turn asks for step-by-step working that ends with ``Answer: ...``.

A chat reply is scored twice.  **Strict** compares the whole reply (direct) or the text after
the last ``Answer:`` (reasoning), stripped of surrounding whitespace.  **Normalized** first
removes formatting (markdown, quotes, a trailing full stop, thousands separators) and accepts
an answer embedded in a sentence only when the reply contains exactly one candidate of the
right kind (one integer, one ``True``/``False``, ...), so that no answer is credited by luck.
Both rules are applied identically to every model, and the verifier still decides.
"""

from __future__ import annotations

import json
import platform
import re
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from foundation_model.core.config import sha256_file
from foundation_model.core.metadata import utc_now_iso
from foundation_model.data.chat_format import CHAT_INSTRUCTIONS, CHAT_MODES, chat_question
from foundation_model.data.synthetic import check_answer, eval_prompt
from foundation_model.evaluation.statistics import wilson_interval
from foundation_model.generation.config import GenerationConfig
from foundation_model.generation.engine import GenerationEngine

DEFAULT_MAX_NEW_TOKENS = 48


def load_records(path: str | Path, *, limit_per_task: int | None = None) -> list[dict[str, Any]]:
    records, per_task = [], Counter[str]()
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if limit_per_task is not None and per_task[rec["task"]] >= limit_per_task:
                continue
            per_task[rec["task"]] += 1
            records.append(rec)
    return records


def evaluate_records(model: Any, tokenizer: Any, records: Sequence[dict[str, Any]], *, batch_size: int = 32,
                     max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> dict[str, Any]:
    engine = GenerationEngine(model, tokenizer)
    config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, stop_sequences=["\n"], stop_on_eos=True)
    outputs: list[str] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start:start + batch_size]
            prompts = [[tokenizer.eos_id, *tokenizer.encode(eval_prompt(r["question"]), add_bos=False)] for r in chunk]
            outputs.extend(res.text for res in engine.generate_batch(prompts, config))
    by_task: dict[str, list[tuple[dict[str, Any], bool]]] = defaultdict(list)
    samples: list[dict[str, Any]] = []
    for rec, out in zip(records, outputs, strict=True):
        ok = check_answer(rec["task"], rec["question"], out.split("\n")[0])
        by_task[rec["task"]].append((rec, ok))
        if len(samples) < 40 and len(by_task[rec["task"]]) <= 3:
            samples.append({"task": rec["task"], "question": rec["question"], "expected": rec["answer"],
                            "output": out, "correct": ok})
    tasks: dict[str, Any] = {}
    for task, items in sorted(by_task.items()):
        n, correct = len(items), sum(ok for _r, ok in items)
        low, high = wilson_interval(correct, n)
        majority_answer, majority_count = Counter(r["answer"] for r, _ok in items).most_common(1)[0]
        levels: dict[int, list[bool]] = defaultdict(list)
        for r, ok in items:
            levels[int(r.get("level", 0))].append(ok)
        tasks[task] = {
            "category": items[0][0].get("category"), "n": n, "correct": correct, "accuracy": correct / n,
            "ci95": [round(low, 4), round(high, 4)],
            "majority_baseline": {"answer": majority_answer, "accuracy": majority_count / n},
            "accuracy_by_level": {str(k): round(sum(v) / len(v), 4) for k, v in sorted(levels.items())},
        }
    total = sum(t["n"] for t in tasks.values())
    correct_total = sum(t["correct"] for t in tasks.values())
    low, high = wilson_interval(correct_total, total) if total else (0.0, 0.0)
    return {
        "overall": {"n": total, "correct": correct_total, "accuracy": correct_total / total if total else 0.0,
                    "ci95": [round(low, 4), round(high, 4)],
                    "macro_accuracy": sum(t["accuracy"] for t in tasks.values()) / len(tasks) if tasks else 0.0,
                    "macro_majority_baseline": (sum(t["majority_baseline"]["accuracy"] for t in tasks.values()) / len(tasks))
                    if tasks else 0.0},
        "tasks": tasks,
        "samples": samples,
    }


def evaluation_report(model: Any, tokenizer: Any, test_file: str | Path, *, model_label: dict[str, Any],
                      limit_per_task: int | None = None, batch_size: int = 32) -> dict[str, Any]:
    records = load_records(test_file, limit_per_task=limit_per_task)
    results = evaluate_records(model, tokenizer, records, batch_size=batch_size)
    return {
        "report": "verified-answer evaluation on synthetic tasks",
        "created_at": utc_now_iso(),
        "model": model_label,
        "test_file": {"path": str(test_file), "sha256": sha256_file(test_file), "records_used": len(records),
                      "limit_per_task": limit_per_task},
        "decoding": {"strategy": "greedy", "max_new_tokens": DEFAULT_MAX_NEW_TOKENS, "stop": "newline",
                     "prompt": "<eos> + 'Q: {question}\\nA:'"},
        "environment": {"torch": torch.__version__, "python": platform.python_version(), "threads": torch.get_num_threads()},
        "notes": "Answers are recomputed from each question by an independent verifier; generated text is never executed. "
                 "Compare with the majority baseline and with the untrained checkpoint.",
        **results,
    }


# --------------------------------------------------------------------------- chat models
CHAT_MAX_NEW_TOKENS = {"direct": 48, "reasoning": 512}
NUMERIC_TASKS = frozenset({"addition", "subtraction", "multiplication", "modulo", "comparison", "count_letter",
                           "json_lookup", "linear_equation", "program_trace", "sequence_next"})
_ANSWER_MARK = re.compile(r"answer\s*(?:is)?\s*[:：]", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_INTEGER = re.compile(r"(?<![\w.])[-−]?\d+(?![\w.]*\d)")
_DEVANAGARI_RUN = re.compile(r"[०-९]+")


def strict_answer(reply: str, mode: str) -> str:
    """The reply itself (direct) or what follows the last ``Answer:`` (reasoning)."""
    if mode == "direct":
        return reply.strip()
    marks = list(_ANSWER_MARK.finditer(reply))
    return reply[marks[-1].end():].strip() if marks else ""


def _unformat(text: str) -> str:
    boxed = _BOXED.findall(text)
    if len(boxed) == 1:
        text = boxed[0]
    text = text.replace("**", "").replace("`", "").replace("$", "").strip()
    text = text.strip("\"'“”‘’*_ ").rstrip(".。").strip()
    return text


def normalized_answer(task: str, reply: str, mode: str) -> str:
    """The answer after the documented normalization (see the module docstring)."""
    marks = list(_ANSWER_MARK.finditer(reply))
    if marks:
        candidate = reply[marks[-1].end():]
    elif mode == "reasoning":
        return ""
    else:
        candidate = reply
    lines = [line for line in candidate.strip().splitlines() if line.strip()]
    candidate = _unformat(lines[0] if lines else "")
    if task in NUMERIC_TASKS:
        cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", candidate).replace("−", "-")
        if "=" in cleaned:
            cleaned = cleaned.rsplit("=", 1)[1].strip()
        found = _INTEGER.findall(cleaned)
        return found[0].replace("−", "-") if len(found) == 1 else cleaned
    if task == "sorting":
        return " ".join(_INTEGER.findall(candidate.replace("−", "-")))
    if task == "boolean_logic":
        words = set(re.findall(r"\b(true|false)\b", candidate.lower()))
        return words.pop().capitalize() if len(words) == 1 else candidate
    if task == "parity":
        words = set(re.findall(r"\b(odd|even)\b", candidate.lower()))
        return words.pop() if len(words) == 1 else candidate
    if task == "devanagari_digits":
        runs = _DEVANAGARI_RUN.findall(candidate)
        return runs[0] if len(runs) == 1 else candidate
    return candidate



def plain_reply_answer(reply: str) -> str:
    """The number a free-form reply gives as its result (for a question asked with no instruction).

    The first integer after the last ``Answer:`` if the reply has one, otherwise the last
    integer in the reply; thousands separators are dropped and a Unicode minus becomes ``-``.
    A reply that ends by checking its result ("... 391 / 17 = 23") is read as its last number,
    so this rule can mark a right answer wrong: read the samples alongside the score.
    """
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", reply).replace("−", "-")
    marks = list(_ANSWER_MARK.finditer(text))
    if marks:
        found = _INTEGER.findall(text[marks[-1].end():])
        return found[0] if found else ""
    found = _INTEGER.findall(text)
    return found[-1] if found else ""

def chat_prompt_ids(template: Any, question: str, mode: str, system: str | None) -> list[int]:
    from foundation_model.conversation.messages import Message

    messages = ([Message("system", system)] if system else []) + [Message("user", chat_question(question, mode))]
    return list(template.render(messages, add_generation_prompt=True).input_ids)


def evaluate_chat_records(model: Any, tokenizer: Any, template: Any, records: Sequence[dict[str, Any]], *,
                          mode: str = "direct", system: str | None = None, batch_size: int = 8,
                          max_new_tokens: int | None = None, progress: Any = None) -> dict[str, Any]:
    """Ask every question as a chat turn (greedy decoding) and score the replies (strict and normalized)."""
    engine = GenerationEngine(model, tokenizer)
    limit = max_new_tokens or CHAT_MAX_NEW_TOKENS[mode]
    config = GenerationConfig(max_new_tokens=limit, do_sample=False, stop_on_eos=True,
                              stop_token_ids=list(template.stop_token_ids), skip_special_tokens=False)
    replies: list[str] = []
    generated_tokens, truncated = 0, 0
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start:start + batch_size]
            prompts = [chat_prompt_ids(template, r["question"], mode, system) for r in chunk]
            for res in engine.generate_batch(prompts, config):
                replies.append(template.parse_assistant_output(res.token_ids).content)
                generated_tokens += len(res.token_ids)
                truncated += int(getattr(res.finish_reason, "value", res.finish_reason) == "length")
            if progress is not None:
                progress(len(replies), len(records), time.perf_counter() - started)
    elapsed = time.perf_counter() - started
    by_task: dict[str, list[tuple[dict[str, Any], bool, bool]]] = defaultdict(list)
    samples: list[dict[str, Any]] = []
    for rec, reply in zip(records, replies, strict=True):
        strict_ok = check_answer(rec["task"], rec["question"], strict_answer(reply, mode))
        normalized_ok = check_answer(rec["task"], rec["question"], normalized_answer(rec["task"], reply, mode))
        by_task[rec["task"]].append((rec, strict_ok, normalized_ok))
        if len(by_task[rec["task"]]) <= 3:
            samples.append({"task": rec["task"], "question": rec["question"], "expected": rec["answer"],
                            "reply": reply, "strict_correct": strict_ok, "normalized_correct": normalized_ok})
    tasks: dict[str, Any] = {}
    for task, items in sorted(by_task.items()):
        n = len(items)
        strict_n, norm_n = sum(s for _r, s, _n in items), sum(x for _r, _s, x in items)
        low, high = wilson_interval(norm_n, n)
        majority_answer, majority_count = Counter(r["answer"] for r, _s, _n in items).most_common(1)[0]
        tasks[task] = {"category": items[0][0].get("category"), "n": n,
                       "strict_correct": strict_n, "strict_accuracy": strict_n / n,
                       "correct": norm_n, "accuracy": norm_n / n, "ci95": [round(low, 4), round(high, 4)],
                       "majority_baseline": {"answer": majority_answer, "accuracy": majority_count / n}}
    total = sum(t["n"] for t in tasks.values())
    correct = sum(t["correct"] for t in tasks.values())
    strict_total = sum(t["strict_correct"] for t in tasks.values())
    low, high = wilson_interval(correct, total) if total else (0.0, 0.0)
    return {
        "overall": {"n": total, "correct": correct, "accuracy": correct / total if total else 0.0,
                    "ci95": [round(low, 4), round(high, 4)],
                    "strict_correct": strict_total, "strict_accuracy": strict_total / total if total else 0.0,
                    "macro_accuracy": sum(t["accuracy"] for t in tasks.values()) / len(tasks) if tasks else 0.0,
                    "macro_majority_baseline": (sum(t["majority_baseline"]["accuracy"] for t in tasks.values())
                                                / len(tasks)) if tasks else 0.0},
        "tasks": tasks,
        "generation": {"seconds": round(elapsed, 1), "generated_tokens": generated_tokens,
                       "tokens_per_second": round(generated_tokens / elapsed, 2) if elapsed else 0.0,
                       "replies_cut_at_max_new_tokens": truncated, "max_new_tokens": limit, "batch_size": batch_size},
        "samples": samples,
    }


def chat_evaluation_report(model: Any, tokenizer: Any, template: Any, test_file: str | Path, *,
                           model_label: dict[str, Any], mode: str = "direct", system: str | None = None,
                           limit_per_task: int | None = None, batch_size: int = 8, progress: Any = None,
                           max_new_tokens: int | None = None) -> dict[str, Any]:
    records = load_records(test_file, limit_per_task=limit_per_task)
    results = evaluate_chat_records(model, tokenizer, template, records, mode=mode, system=system,
                                    batch_size=batch_size, progress=progress, max_new_tokens=max_new_tokens)
    return {
        "report": f"verified-answer evaluation on synthetic tasks (chat, {mode} mode)",
        "created_at": utc_now_iso(),
        "model": model_label,
        "test_file": {"path": str(test_file), "sha256": sha256_file(test_file), "records_used": len(records),
                      "limit_per_task": limit_per_task},
        "decoding": {"strategy": "greedy", "mode": mode, "instruction": CHAT_INSTRUCTIONS[mode],
                     "system_prompt": system, "max_new_tokens": results["generation"]["max_new_tokens"]},
        "scoring": {"strict": "reply stripped (direct) / text after the last 'Answer:' (reasoning)",
                    "normalized": "formatting removed; an embedded answer counts only if it is the reply's single "
                                  "candidate of the right kind (see foundation_model.evaluation.verified_tasks)",
                    "accuracy": "the headline accuracy and ci95 use the normalized score"},
        "environment": {"torch": torch.__version__, "python": platform.python_version(), "threads": torch.get_num_threads()},
        "notes": "Answers are recomputed from each question by an independent verifier; generated text is never executed.",
        **results,
    }


__all__ = ["CHAT_INSTRUCTIONS", "CHAT_MODES", "chat_evaluation_report", "chat_prompt_ids", "chat_question",
           "evaluate_chat_records", "evaluate_records", "evaluation_report", "load_records", "normalized_answer",
           "plain_reply_answer", "strict_answer"]
