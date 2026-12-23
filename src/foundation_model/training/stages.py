"""Training stages and their honest implementation status (torch-free)."""

from __future__ import annotations

from dataclasses import dataclass

from foundation_model.core.flags import RL_ENABLED, TOKENIZER_TRAINING_ENABLED, TRAINING_ENABLED
from foundation_model.training.approval import Stage

UNVERIFIED = "PARTIALLY IMPLEMENTED: code complete but NOT EXECUTED (locked; components unit-tested, never run end to end)"


@dataclass(frozen=True)
class StageSpec:
    stage: Stage
    title: str
    objective: str
    data_formats: tuple[str, ...]
    status: str
    required_flags: tuple[str, ...]
    notes: str


STAGES: dict[Stage, StageSpec] = {
    Stage.TOKENIZER: StageSpec(
        Stage.TOKENIZER,
        "Tokenizer training",
        "Byte-level BPE merges learned with HF Tokenizers' BpeTrainer",
        ("text", "jsonl"),
        UNVERIFIED,
        (TOKENIZER_TRAINING_ENABLED,),
        "`fm tokenizer train`; IDs 0-63 specials, 64-319 bytes, merges from 320.",
    ),
    Stage.PRETRAINING: StageSpec(
        Stage.PRETRAINING,
        "Pre-training",
        "Next-token cross-entropy on packed documents (optional z-loss, MoE aux loss)",
        ("packed", "jsonl", "text"),
        UNVERIFIED,
        (TRAINING_ENABLED,),
        "Also covers continued pre-training / long-context extension via resume_from + a new model profile.",
    ),
    Stage.SFT: StageSpec(
        Stage.SFT,
        "Supervised fine-tuning",
        "Cross-entropy on assistant tokens only (chat-template assistant mask)",
        ("conversations",),
        UNVERIFIED,
        (TRAINING_ENABLED,),
        "Instruction following, tool-call format and refusals are learned only from data the owner supplies.",
    ),
    Stage.PREFERENCE: StageSpec(
        Stage.PREFERENCE,
        "Preference optimization (DPO)",
        "Direct Preference Optimization against a frozen reference copy of the starting policy",
        ("preferences",),
        UNVERIFIED,
        (TRAINING_ENABLED, RL_ENABLED),
        "Requires resume_from (an SFT checkpoint) as the starting policy and reference.",
    ),
    Stage.RL: StageSpec(
        Stage.RL,
        "Reinforcement learning (online)",
        "PPO-style clipped surrogate loss exists; rollouts, rewards and value models do not",
        ("conversations",),
        "INTERFACE ONLY",
        (TRAINING_ENABLED, RL_ENABLED),
        "The trainer refuses this stage: there is no rollout engine, reward model or verifier yet.",
    ),
}
