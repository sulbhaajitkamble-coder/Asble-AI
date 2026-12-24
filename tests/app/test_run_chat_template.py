"""A run writes its conversations in its base model's thinking mode (tiny random-weight imports)."""

from __future__ import annotations

from pathlib import Path

from foundation_model.conversation.messages import Message
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer
from foundation_model.training.trainer import run_chat_template


def test_a_run_uses_the_thinking_mode_recorded_in_its_base_checkpoint(tmp_path: Path,
                                                                      tiny_checkpoints: dict[str, Path]) -> None:
    thinker = tiny_checkpoints["qwen3-1.7b"]
    plain = next(p for name, p in tiny_checkpoints.items() if name != "qwen3-1.7b")
    tok = load_tokenizer(thinker / "tokenizer")
    template = run_chat_template(tok, thinker)
    assert template.thinking == "hybrid"
    example = template.render([Message("user", "hi"), Message("assistant", "hello")], add_generation_prompt=False)
    assert "<think>\n\n</think>\n\nhello" in tok.decode(example.input_ids)  # the light profile's format
    for base in (plain, None, tmp_path / "not-a-checkpoint"):  # no thinking: rendered as before
        assert run_chat_template(tok, base).thinking == "none"
