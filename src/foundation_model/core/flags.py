"""Process-level safety flags.

Five environment variables gate every compute- or data-intensive capability.  All default to
``false``.  Parsing is deliberately strict: only the case-insensitive literal ``"true"``
enables a flag; ``"1"``, ``"yes"``, ``"on"`` and typos all leave the flag disabled.

The flags are read only from the real process environment.  This project intentionally does
**not** auto-load ``.env`` files, so a stray file can never switch training on.

A flag is necessary but never sufficient: training additionally requires an explicit owner
approval record, a CLI approval flag, a dedicated training configuration, a hardware budget, a
dataset configuration and a passing pre-training validation report (see
``foundation_model.training.approval``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

TRAINING_ENABLED = "TRAINING_ENABLED"
TOKENIZER_TRAINING_ENABLED = "TOKENIZER_TRAINING_ENABLED"
DATASET_DOWNLOAD_ENABLED = "DATASET_DOWNLOAD_ENABLED"
RL_ENABLED = "RL_ENABLED"
DISTRIBUTED_TRAINING_ENABLED = "DISTRIBUTED_TRAINING_ENABLED"

FLAG_NAMES: tuple[str, ...] = (
    TRAINING_ENABLED,
    TOKENIZER_TRAINING_ENABLED,
    DATASET_DOWNLOAD_ENABLED,
    RL_ENABLED,
    DISTRIBUTED_TRAINING_ENABLED,
)


def parse_flag(raw: str | None) -> bool:
    """Return ``True`` only for the case-insensitive literal string ``"true"``."""
    return raw is not None and raw.strip().lower() == "true"


@dataclass(frozen=True)
class SafetyFlags:
    """Immutable snapshot of the five safety flags."""

    training_enabled: bool = False
    tokenizer_training_enabled: bool = False
    dataset_download_enabled: bool = False
    rl_enabled: bool = False
    distributed_training_enabled: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> SafetyFlags:
        """Read the flags from ``env`` (defaults to ``os.environ``)."""
        source = os.environ if env is None else env
        return cls(
            training_enabled=parse_flag(source.get(TRAINING_ENABLED)),
            tokenizer_training_enabled=parse_flag(source.get(TOKENIZER_TRAINING_ENABLED)),
            dataset_download_enabled=parse_flag(source.get(DATASET_DOWNLOAD_ENABLED)),
            rl_enabled=parse_flag(source.get(RL_ENABLED)),
            distributed_training_enabled=parse_flag(source.get(DISTRIBUTED_TRAINING_ENABLED)),
        )

    def as_env_dict(self) -> dict[str, bool]:
        """Return the flags keyed by their environment-variable names."""
        return {
            TRAINING_ENABLED: self.training_enabled,
            TOKENIZER_TRAINING_ENABLED: self.tokenizer_training_enabled,
            DATASET_DOWNLOAD_ENABLED: self.dataset_download_enabled,
            RL_ENABLED: self.rl_enabled,
            DISTRIBUTED_TRAINING_ENABLED: self.distributed_training_enabled,
        }

    def is_enabled(self, flag_name: str) -> bool:
        """Look a flag up by environment-variable name."""
        values = self.as_env_dict()
        if flag_name not in values:
            raise KeyError(f"Unknown safety flag {flag_name!r}; known flags: {list(values)}")
        return values[flag_name]

    @property
    def all_disabled(self) -> bool:
        """``True`` when every flag is off (the default, locked state)."""
        return not any(self.as_env_dict().values())
