"""Training building blocks, tested in isolation — WITHOUT training.

Losses and schedules are checked on synthetic tensors; optimizers may be *constructed*
but every ``step()`` raises (see ``tests/conftest.py``); the trainer is shown to refuse
before it builds a model, reads data, creates an optimizer or touches a device.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.conversation.messages import Message  # noqa: E402
from foundation_model.conversation.templates import ChatTemplate  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import DatasetError, TrainingLockedError  # noqa: E402
from foundation_model.core.metadata import WeightsStatus  # noqa: E402
from foundation_model.data.packing import TokenShard, write_token_shard  # noqa: E402
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer  # noqa: E402
from foundation_model.training import checkpointing  # noqa: E402
from foundation_model.training import trainer as trainer_module  # noqa: E402
from foundation_model.training.approval import Stage, TrainingRequest, training_runs_started  # noqa: E402
from foundation_model.training.checkpointing import (  # noqa: E402
    TrainingProgress,
    load_training_checkpoint,
    restore_rng_state,
    rng_state,
    save_training_checkpoint,
)
from foundation_model.training.config import OptimizerConfig, SchedulerConfig, TrainingConfig  # noqa: E402
from foundation_model.training.data import (  # noqa: E402
    Example,
    batches,
    collate,
    conversation_example,
    packed_text_windows,
    preference_example,
    shard_windows,
)
from foundation_model.training.distributed import DistributedContext  # noqa: E402
from foundation_model.training.loss import (  # noqa: E402
    IGNORE_INDEX,
    causal_lm_loss,
    clipped_policy_loss,
    dpo_loss,
    sequence_logprobs,
    sft_labels,
)
from foundation_model.training.mixed_precision import make_grad_scaler, make_precision_plan  # noqa: E402
from foundation_model.training.optimizer import build_optimizer, parameter_groups  # noqa: E402
from foundation_model.training.scheduler import build_scheduler, lr_multiplier  # noqa: E402
from foundation_model.training.trainer import Trainer  # noqa: E402


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------- losses
def test_causal_lm_loss_matches_shifted_cross_entropy() -> None:
    logits = torch.randn(2, 6, 11, generator=_gen(0))
    labels = torch.randint(0, 11, (2, 6), generator=_gen(1))
    labels[0, 3] = IGNORE_INDEX
    out = causal_lm_loss(logits, labels)
    reference = F.cross_entropy(logits[:, :-1].reshape(-1, 11), labels[:, 1:].reshape(-1), ignore_index=IGNORE_INDEX)
    torch.testing.assert_close(out.loss, reference)
    assert out.num_tokens == 2 * 5 - 1 and out.z_loss is None

    aligned = causal_lm_loss(logits[:, :-1], labels[:, 1:], shift=False)
    torch.testing.assert_close(aligned.loss, reference)

    with_z = causal_lm_loss(logits, labels, z_loss_weight=1e-2)
    valid = labels[:, 1:].reshape(-1) != IGNORE_INDEX
    z = 1e-2 * torch.logsumexp(logits[:, :-1].reshape(-1, 11)[valid], dim=-1).pow(2).mean()
    torch.testing.assert_close(with_z.loss, reference + z)


def test_fully_masked_batch_gives_a_connected_zero_loss() -> None:
    logits = torch.randn(1, 4, 5, generator=_gen(2)).requires_grad_()
    out = causal_lm_loss(logits, torch.full((1, 4), IGNORE_INDEX))
    assert out.num_tokens == 0 and float(out.loss.detach()) == 0.0 and out.loss.requires_grad


def test_sft_labels_keep_only_assistant_tokens() -> None:
    ids = torch.tensor([[5, 6, 7, 8]])
    labels = sft_labels(ids, torch.tensor([[0, 0, 1, 1]]))
    assert labels.tolist() == [[IGNORE_INDEX, IGNORE_INDEX, 7, 8]]


def test_sequence_logprobs_and_collate_alignment() -> None:
    examples = [Example([1, 2, 3, 4], [0, 0, 1, 1]), Example([1, 9, 8], [1, 1, 1])]
    batch = collate(examples, pad_id=0)
    assert batch["input_ids"].tolist() == [[1, 2, 3], [1, 9, 0]]
    assert batch["labels"].tolist() == [[IGNORE_INDEX, 3, 4], [9, 8, IGNORE_INDEX]]

    logits = torch.randn(2, 3, 12, generator=_gen(3))
    logps = sequence_logprobs(logits, batch["labels"], shift=False)
    log_softmax = torch.log_softmax(logits, dim=-1)
    expected = torch.stack([log_softmax[0, 1, 3] + log_softmax[0, 2, 4], log_softmax[1, 0, 9] + log_softmax[1, 1, 8]])
    torch.testing.assert_close(logps, expected)


def test_padding_to_a_multiple_leaves_the_loss_unchanged() -> None:
    examples = [Example([1, 2, 3, 4, 5], [0, 0, 1, 1, 1]), Example([1, 9, 8], [1, 1, 1])]
    plain = collate(examples, pad_id=0)
    padded = collate(examples, pad_id=0, pad_to_multiple_of=8)
    assert plain["input_ids"].shape == (2, 4) and padded["input_ids"].shape == (2, 8)
    assert padded["input_ids"][:, :4].tolist() == plain["input_ids"].tolist()
    assert padded["input_ids"][:, 4:].eq(0).all() and padded["labels"][:, 4:].eq(IGNORE_INDEX).all()
    assert collate(examples, pad_id=0, pad_to_multiple_of=4)["input_ids"].shape == (2, 4)  # already a multiple
    # Right padding comes after every real token: with causal attention the loss is the same.
    model = FoundationLM(load_model_config("debug"), seed=0).eval()
    with torch.no_grad():
        a = causal_lm_loss(model(plain["input_ids"]).logits, plain["labels"], shift=False)
        b = causal_lm_loss(model(padded["input_ids"]).logits, padded["labels"], shift=False)
    assert a.num_tokens == b.num_tokens == 5
    torch.testing.assert_close(a.loss, b.loss)


def test_pad_to_multiple_of_is_checked_and_keeps_existing_config_hashes() -> None:
    cfg = TrainingConfig(run_id="r", stage="sft", seq_len=1024)
    before = cfg.sha256()
    cfg.data.pad_to_multiple_of = 32
    assert cfg.sha256() != before
    assert not [p for p in cfg.structural_problems() if "pad_to_multiple_of" in p]
    cfg.seq_len = 1000  # 1000 is not a multiple of 32: a padded batch could exceed seq_len
    assert any("must divide seq_len" in p for p in cfg.structural_problems())
    cfg.seq_len = 1024
    cfg.data.pad_to_multiple_of = 0
    assert any("pad_to_multiple_of" in p for p in cfg.structural_problems())
    cfg.data.pad_to_multiple_of = None
    assert cfg.sha256() == before  # unset: left out of the hash, so older approval records stay valid


def test_micro_batches_are_weighted_by_their_target_tokens() -> None:
    from foundation_model.training.trainer import micro_batch_weights

    short = collate([Example([1, 2, 3], [0, 0, 1])], pad_id=0)  # 1 target token
    long = collate([Example([1, 4, 5, 6, 7, 8], [0, 1, 1, 1, 1, 1])], pad_id=0)  # 5 target tokens
    weights = micro_batch_weights([short, long], per_token=True)
    assert weights == pytest.approx([1 / 6, 5 / 6])
    # Equal counts (pre-training windows) and preference pairs keep plain averaging.
    assert micro_batch_weights([long, long], per_token=True) is None
    assert micro_batch_weights([short, long], per_token=False) is None
    empty = collate([Example([1, 2, 3], [0, 0, 0])], pad_id=0)
    assert micro_batch_weights([empty, empty], per_token=True) is None

    # The weighted sum of the two micro-batch means is the mean over all six target tokens.
    logits_s = torch.randn(1, short["input_ids"].shape[1], 12, generator=_gen(1))
    logits_l = torch.randn(1, long["input_ids"].shape[1], 12, generator=_gen(2))

    def token_losses(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        keep = labels[0] != IGNORE_INDEX
        return F.cross_entropy(logits[0][keep], labels[0][keep], reduction="none")

    expected = torch.cat([token_losses(logits_s, short["labels"]), token_losses(logits_l, long["labels"])]).mean()
    got = (causal_lm_loss(logits_s, short["labels"], shift=False).loss * weights[0]
           + causal_lm_loss(logits_l, long["labels"], shift=False).loss * weights[1])
    torch.testing.assert_close(got, expected)


def test_dpo_loss_reference_values() -> None:
    same = torch.tensor([-3.0, -5.0])
    loss, margins = dpo_loss(same, same - 1.0, same, same - 1.0, beta=0.5)
    assert float(loss) == pytest.approx(math.log(2.0))  # policy == reference -> log 2
    assert margins.tolist() == [0.0, 0.0]
    better, _ = dpo_loss(same + 1.0, same - 1.0, same, same, beta=0.5)
    assert float(better) < math.log(2.0)
    smoothed, _ = dpo_loss(same, same, same, same, beta=0.5, label_smoothing=0.1)
    assert float(smoothed) == pytest.approx(math.log(2.0))
    with pytest.raises(ValueError):
        dpo_loss(same, same, same, same, beta=0.0)


def test_clipped_policy_loss() -> None:
    zeros, mask = torch.zeros(1, 2), torch.ones(1, 2)
    advantages = torch.tensor([[1.0, -1.0]])
    assert float(clipped_policy_loss(zeros, zeros, advantages, mask)) == pytest.approx(0.0)
    doubled = torch.full((1, 2), math.log(2.0))  # probability ratio 2
    # positive advantage is clipped at 1.2; negative advantage keeps the pessimistic 2.0
    expected = -((1.2 * 1.0) + (2.0 * -1.0)) / 2
    assert float(clipped_policy_loss(doubled, zeros, advantages, mask, clip=0.2)) == pytest.approx(expected)


# --------------------------------------------------------------------------- optimizer / schedule
def test_parameter_groups_cover_each_parameter_once() -> None:
    model = FoundationLM(load_model_config("debug"), seed=0)
    groups = parameter_groups(model, weight_decay=0.1)
    params = [p for g in groups for p in g["params"]]
    assert len({id(p) for p in params}) == len(params) == len(list(model.parameters()))
    decay = next(g for g in groups if g["group"] == "decay")
    assert all(p.dim() >= 2 for p in decay["params"]) and decay["weight_decay"] == 0.1
    no_decay = next(g for g in groups if g["group"] == "no_decay")
    assert all(p.dim() < 2 for p in no_decay["params"]) and no_decay["weight_decay"] == 0.0


def test_optimizer_can_be_built_but_never_stepped_in_tests() -> None:
    model = FoundationLM(load_model_config("debug"), seed=0)
    optimizer = build_optimizer(model, OptimizerConfig(learning_rate=1e-3))
    scheduler = build_scheduler(optimizer, SchedulerConfig(warmup_steps=2), total_steps=10)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3 * 0.5)  # warm-up step 0 of 2
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(RuntimeError, match="forbidden"):
        optimizer.step()
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    assert scheduler.last_epoch == 0


@pytest.mark.parametrize("kind,step,expected", [
    ("cosine", 0, 0.1), ("cosine", 9, 1.0), ("cosine", 10, 1.0), ("cosine", 55, 0.55), ("cosine", 100, 0.1),
    ("linear", 55, 0.55), ("linear", 100, 0.1), ("constant", 70, 1.0),
    ("wsd", 79, 1.0), ("wsd", 90, 0.55), ("wsd", 100, 0.1),
])
def test_learning_rate_schedules(kind: str, step: int, expected: float) -> None:
    config = SchedulerConfig(type=kind, warmup_steps=10, min_lr_ratio=0.1, decay_fraction=0.2)
    assert lr_multiplier(step, 100, config) == pytest.approx(expected)


# --------------------------------------------------------------------------- precision / distributed / data
def test_precision_plans() -> None:
    cpu = torch.device("cpu")
    fp32 = make_precision_plan("fp32", cpu)
    assert not fp32.autocast_enabled and make_grad_scaler(fp32, cpu) is None
    assert make_precision_plan("bf16", cpu).compute_dtype == torch.bfloat16
    with pytest.raises(RuntimeError, match="requires CUDA"):
        make_precision_plan("fp16", cpu)
    with pytest.raises(ValueError):
        make_precision_plan("fp8", cpu)


def test_distributed_context_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    single = DistributedContext.from_env()
    assert (single.rank, single.world_size, single.enabled, single.is_main) == (0, 1, False, True)
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    multi = DistributedContext.from_env()
    assert multi.enabled and not multi.is_main


def test_packed_text_windows() -> None:
    tokenizer = load_tokenizer("byte_level")
    windows = list(packed_text_windows(["abc", "defgh"], tokenizer, seq_len=3))
    assert all(len(w.tokens) == 4 for w in windows)
    flat = [t for w in windows for t in w.tokens]
    assert flat[:4] == tokenizer.encode("abc", add_bos=False) + [tokenizer.eos_id]


def test_conversation_examples_learn_only_assistant_tokens() -> None:
    tokenizer = load_tokenizer("byte_level")
    template = ChatTemplate(tokenizer)
    record = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
    example = conversation_example(record, template, max_tokens=256)
    assert example is not None and len(example.tokens) == len(example.loss_mask)
    learned = b"".join(tokenizer.id_to_bytes(t) for t, m in zip(example.tokens, example.loss_mask, strict=True)
                       if m and not tokenizer.is_special(t))
    assert learned == b"Hello!"  # the user's text is never a training target
    assert conversation_example(record, template, max_tokens=5) is None  # over-long examples are skipped
    with pytest.raises(DatasetError, match="no assistant message"):
        conversation_example({"messages": [{"role": "user", "content": "Hi"}]}, template, max_tokens=256)


def test_preference_examples_share_the_prompt_prefix() -> None:
    tokenizer = load_tokenizer("byte_level")
    template = ChatTemplate(tokenizer)
    pair = preference_example({"prompt": "2+2?", "chosen": "4", "rejected": "5"}, template, max_tokens=256)
    assert pair is not None
    prefix = template.render([Message("user", "2+2?")], add_generation_prompt=True).input_ids
    assert pair.chosen.tokens[: len(prefix)] == pair.rejected.tokens[: len(prefix)] == prefix
    assert pair.chosen.tokens != pair.rejected.tokens
    with pytest.raises(DatasetError):
        preference_example({"prompt": "2+2?", "chosen": "", "rejected": "5"}, template, max_tokens=256)


def test_shard_windows_and_batches(tmp_path: Path) -> None:
    write_token_shard(tmp_path / "a.bin", list(range(1, 42)), vocab_size=320)
    shard = TokenShard(tmp_path / "a.bin")
    stream = shard_windows([shard], seq_len=8, seed=0)
    first_epoch = [tuple(next(stream).tokens) for _ in range(shard.num_windows(8))]
    assert sorted(first_epoch) == [tuple(range(1 + 8 * i, 10 + 8 * i)) for i in range(5)]  # each window once
    rank0 = [tuple(e.tokens) for e, _ in zip(shard_windows([shard], 8, seed=0, rank=0, world_size=2), range(2), strict=False)]
    rank1 = [tuple(e.tokens) for e, _ in zip(shard_windows([shard], 8, seed=0, rank=1, world_size=2), range(2), strict=False)]
    assert not set(rank0) & set(rank1)  # ranks see disjoint windows
    grouped = list(batches([Example([1, 2], [1, 1]), None, Example([3, 4], [1, 1]), Example([5, 6], [1, 1])], 2))
    # None entries (over-long examples) are skipped; a trailing partial batch is dropped (fixed batch shapes)
    assert [[e.tokens for e in b] for b in grouped] == [[[1, 2], [3, 4]]]


# --------------------------------------------------------------------------- checkpoints
def test_step_zero_training_checkpoint_stays_labelled_random(tmp_path: Path) -> None:
    model = FoundationLM(load_model_config("debug"), seed=0)
    optimizer = build_optimizer(model, OptimizerConfig())
    progress = TrainingProgress(run_id="unit", stage="pretraining", step=0, tokens_seen=0, config_sha256="0" * 64)
    path = save_training_checkpoint(tmp_path, model=model, progress=progress, optimizer=optimizer, scheduler=None)
    loaded, state, restored = load_training_checkpoint(path)
    assert loaded.metadata.weights_status == "random_init"
    assert loaded.model.weights_status is WeightsStatus.RANDOM_INIT
    assert restored == progress and state["step"] == 0 and "optimizer" in state


def test_training_checkpoint_labels_trained_only_after_updates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_save(model, directory, **kwargs):  # records the label instead of writing weights
        captured.update(kwargs)
        Path(directory).mkdir(parents=True)

    monkeypatch.setattr(checkpointing, "save_checkpoint", fake_save)
    model = FoundationLM(load_model_config("debug"), seed=0)
    progress = TrainingProgress(run_id="unit", stage="pretraining", step=3, tokens_seen=96, config_sha256="0" * 64)
    save_training_checkpoint(tmp_path, model=model, progress=progress, optimizer=None, scheduler=None)
    assert captured["weights_status"] is WeightsStatus.TRAINED
    assert captured["training"]["step"] == 3


def test_rng_state_round_trip_uses_only_safe_types() -> None:
    state = rng_state()
    expected = (random.random(), float(np.random.rand()), float(torch.rand(())))
    restore_rng_state(state)
    assert (random.random(), float(np.random.rand()), float(torch.rand(()))) == expected

    import io

    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    torch.load(buffer, weights_only=True)  # no arbitrary objects are needed to read it back


# --------------------------------------------------------------------------- the locked trainer
def _request(config: TrainingConfig) -> TrainingRequest:
    return TrainingRequest(stage=Stage(config.stage), run_id=config.run_id, config_sha256=config.sha256(),
                           readiness_problems=[], dataset_manifest=None)


def test_trainer_refuses_before_building_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_args, **_kwargs):  # pragma: no cover - only runs if the gate failed
        raise AssertionError("the trainer started setting up a run")

    for name in ("FoundationLM", "load_tokenizer", "build_optimizer", "build_scheduler", "make_precision_plan",
                 "init_process_group", "wrap_model"):
        monkeypatch.setattr(trainer_module, name, forbidden)
    monkeypatch.setattr(Trainer, "_run_approved", forbidden)

    config = TrainingConfig(run_id="unit-run", stage="pretraining")
    trainer = Trainer(config, _request(config))  # construction has no side effects
    with pytest.raises(TrainingLockedError):
        trainer.run()
    assert training_runs_started() == 0


def test_trainer_rejects_mismatched_requests_and_interface_only_stages() -> None:
    config = TrainingConfig(run_id="unit-run", stage="pretraining")
    other = TrainingConfig(run_id="unit-run", stage="pretraining", seed=99)
    with pytest.raises(Exception, match="different configuration"):
        Trainer(config, _request(other)).run()
    rl = TrainingConfig(run_id="unit-run", stage="rl")
    with pytest.raises(NotImplementedError, match="INTERFACE ONLY"):
        Trainer(rl, _request(rl)).run()
    assert training_runs_started() == 0
