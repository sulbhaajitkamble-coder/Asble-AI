"""Evaluation code paths, exercised on a random-weights model (no benchmark data, no training).

These tests check that the *measurement machinery* is correct (perplexity windows, choice
scoring, answer matching).  They do not and cannot say anything about model quality.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import UnsafeOperationError  # noqa: E402
from foundation_model.evaluation.benchmarks import (  # noqa: E402
    extract_final_number,
    normalize_answer,
    run_code_execution_task,
    run_generation_task,
    run_multiple_choice,
    score_continuations,
)
from foundation_model.evaluation.perplexity import evaluate_perplexity, sequence_nll  # noqa: E402
from foundation_model.evaluation.report import COMPLETED  # noqa: E402
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer  # noqa: E402
from foundation_model.training.loss import causal_lm_loss  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def model() -> FoundationLM:
    return FoundationLM(load_model_config("debug"), seed=0).eval()


@pytest.fixture(scope="module")
def uniform_model() -> FoundationLM:
    """Untied head with zero weights: every next-token distribution is exactly uniform."""
    lm = FoundationLM(load_model_config("debug", ["output.tie_word_embeddings=false"]), seed=0).eval()
    with torch.no_grad():
        lm.lm_head.proj.weight.zero_()
    return lm


def _ids(n: int, seed: int = 0) -> list[int]:
    return torch.randint(64, 320, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def test_uniform_predictions_have_perplexity_equal_to_vocab_size(uniform_model: FoundationLM) -> None:
    result = evaluate_perplexity(uniform_model, [_ids(40, 1), _ids(25, 2)], window=16, stride=8)
    assert result.num_tokens == 39 + 24
    assert result.perplexity == pytest.approx(320.0, rel=1e-5)
    assert result.nll_per_token == pytest.approx(math.log(320.0), rel=1e-6)


@pytest.mark.parametrize("window,stride", [(4, 1), (4, 3), (8, 5), (16, 15), (64, 32)])
def test_every_token_after_the_first_is_scored_exactly_once(uniform_model, window: int, stride: int) -> None:
    ids = _ids(37, 3)
    total, scored = sequence_nll(uniform_model, ids, window=window, stride=stride, device=CPU)
    assert scored == len(ids) - 1
    assert total == pytest.approx((len(ids) - 1) * math.log(320.0), rel=1e-5)


def test_non_overlapping_windows_are_rejected(uniform_model: FoundationLM) -> None:
    with pytest.raises(ValueError, match="stride < window"):
        sequence_nll(uniform_model, _ids(10), window=4, stride=4, device=CPU)
    with pytest.raises(ValueError):
        evaluate_perplexity(uniform_model, [_ids(10)], window=1)


def test_single_window_nll_matches_the_training_loss(model: FoundationLM) -> None:
    ids = _ids(30, 4)
    total, scored = sequence_nll(model, ids, window=64, stride=32, device=CPU)
    with torch.no_grad():
        tensor = torch.tensor([ids])
        loss = causal_lm_loss(model(tensor).logits, tensor)
    assert scored == loss.num_tokens == 29
    assert total == pytest.approx(float(loss.loss) * 29, rel=1e-5)


def test_strided_nll_equals_manual_windows(model: FoundationLM) -> None:
    ids = _ids(20, 5)
    total, scored = sequence_nll(model, ids, window=8, stride=6, device=CPU)
    expected = 0.0
    with torch.no_grad():
        # windows [0,8) [6,14) [12,20): targets 1..7, then 8..13, then 14..19
        for begin, first_target in ((0, 1), (6, 8), (12, 14)):
            chunk = torch.tensor([ids[begin:begin + 8]])
            logprobs = torch.log_softmax(model(chunk).logits[0, :-1].float(), dim=-1)
            for target in range(first_target, begin + chunk.shape[1]):
                expected -= float(logprobs[target - begin - 1, ids[target]])
    assert scored == 19
    assert total == pytest.approx(expected, rel=1e-5)


def test_continuation_scores_match_a_manual_computation(model: FoundationLM) -> None:
    tokenizer = load_tokenizer("byte_level")
    (score,) = score_continuations(model, tokenizer, "Q: 2+2?", [" A: 4"])
    context = tokenizer.encode("Q: 2+2?")
    continuation = tokenizer.encode(" A: 4", add_bos=False)
    with torch.no_grad():
        logits = model(torch.tensor([context + continuation])).logits[0].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    manual = sum(float(logprobs[len(context) - 1 + i, tok]) for i, tok in enumerate(continuation))
    assert score == pytest.approx(manual, rel=1e-5)


def test_multiple_choice_reports_what_was_actually_predicted(model: FoundationLM) -> None:
    tokenizer = load_tokenizer("byte_level")
    favoured = tokenizer.encode("b", add_bos=False)[0]

    def prefer_b(_module, _inputs, output):  # a scripted preference, not a trained one
        biased = output.clone()
        biased[..., favoured] += 50.0
        return biased

    handle = model.lm_head.register_forward_hook(prefer_b)
    try:
        examples = [{"question": "Pick:", "choices": ["a", "b"], "answer": 1},
                    {"question": "Pick:", "choices": ["b", "a"], "answer": 1}]
        outcome = run_multiple_choice(model, tokenizer, examples)
    finally:
        handle.remove()
    assert (outcome.correct, outcome.total) == (1, 2)
    assert [p["prediction"] for p in outcome.predictions] == [1, 0]
    metric = outcome.to_metric("toy-choice", "accuracy", {"length_normalize": True})
    assert metric.status == COMPLETED and metric.value == 0.5 and metric.num_examples == 2
    assert metric.ci_low < 0.5 < metric.ci_high


def test_answer_matching_helpers() -> None:
    assert normalize_answer("  The   Answer, is: PARIS! ") == "the answer is paris"
    assert extract_final_number("so 3 apples and 1,234.5 pears") == Fraction("1234.5")
    assert extract_final_number("ratio 7/8") == Fraction(7, 8)
    assert extract_final_number("no digits here") is None
    outcome = run_generation_task(lambda prompt: "I think it is 42.", [
        {"prompt": "6*7?", "answer": "42"}, {"prompt": "6*8?", "answer": "48"}], mode="numeric")
    assert (outcome.correct, outcome.total) == (1, 2)
    examples = [{"prompt": "def add(a, b):\n", "tests": "assert add(2, 3) == 5"}]
    with pytest.raises(UnsafeOperationError, match="allow_code_execution"):
        run_code_execution_task(lambda prompt: "    return a + b", examples)


@pytest.mark.skipif(sys.platform != "linux", reason="the code sandbox is Linux-only")
def test_code_execution_task_scores_pass_at_1_in_the_sandbox():
    examples = [{"prompt": "def add(a, b):\n", "tests": "assert add(2, 3) == 5"}] * 2
    answers = iter(["    return a + b", "    return a - b"])
    outcome = run_code_execution_task(lambda prompt: next(answers), examples, allow_code_execution=True,
                                      timeout_seconds=5)
    assert (outcome.correct, outcome.total) == (1, 2)
    assert [p["passed"] for p in outcome.predictions] == [True, False]
