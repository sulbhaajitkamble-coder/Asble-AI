"""Weights-status tracking and checkpoint metadata.

Every model instance and every checkpoint carries a :class:`WeightsStatus`.  The inference
engine, the API and the evaluation reports surface it so that a randomly initialised network
can never be mistaken for a trained assistant.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from foundation_model import __version__

RANDOM_WEIGHTS_WARNING = (
    "UNTRAINED MODEL: the weights are randomly initialized and have never been trained. "
    "Generated text is statistically meaningless noise and must not be presented as the "
    "answer of an AI assistant."
)
UNKNOWN_WEIGHTS_WARNING = (
    "UNVERIFIED WEIGHTS: the checkpoint has no trustworthy training provenance. Treat its "
    "output as unvalidated."
)
SYNTHETIC_WEIGHTS_WARNING = (
    "SYNTHETIC TEST WEIGHTS: the weights were constructed for software testing only."
)


class WeightsStatus(str, Enum):
    """Provenance of a model's parameters."""

    RANDOM_INIT = "random_init"
    SYNTHETIC_TEST = "synthetic_test"
    TRAINED = "trained"
    UNKNOWN = "unknown"

    @property
    def is_trained(self) -> bool:
        return self is WeightsStatus.TRAINED

    @property
    def warning(self) -> str | None:
        """Human-readable warning, or ``None`` for trained weights."""
        return {
            WeightsStatus.RANDOM_INIT: RANDOM_WEIGHTS_WARNING,
            WeightsStatus.SYNTHETIC_TEST: SYNTHETIC_WEIGHTS_WARNING,
            WeightsStatus.UNKNOWN: UNKNOWN_WEIGHTS_WARNING,
            WeightsStatus.TRAINED: None,
        }[self]

    @classmethod
    def parse(cls, value: str | WeightsStatus | None) -> WeightsStatus:
        if isinstance(value, WeightsStatus):
            return value
        if value is None:
            return cls.UNKNOWN
        try:
            return cls(str(value))
        except ValueError:
            return cls.UNKNOWN


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string with timezone."""
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds")


def framework_info() -> dict[str, str]:
    """Versions of the runtime stack (torch is optional)."""
    info = {
        "foundation_model": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:  # pragma: no cover - depends on environment
        import torch

        info["torch"] = str(torch.__version__)
    except ImportError:  # pragma: no cover
        info["torch"] = "not-installed"
    return info


@dataclass
class CheckpointMetadata:
    """Sidecar metadata stored as ``metadata.json`` next to model weights."""

    weights_status: str = WeightsStatus.RANDOM_INIT.value
    model_config_name: str = "unnamed"
    model_config_sha256: str = ""
    num_parameters: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    framework: dict[str, str] = field(default_factory=framework_info)
    weights_file: str = "model.pt"
    weights_sha256: str | None = None
    tokenizer_fingerprint: str | None = None
    training: dict[str, Any] | None = None
    notes: str = ""
    format_version: int = 1
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> WeightsStatus:
        return WeightsStatus.parse(self.weights_status)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointMetadata:
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known}
        extras = {k: v for k, v in data.items() if k not in known}
        obj = cls(**kwargs)
        obj.extras.update(extras)
        return obj

    @classmethod
    def load(cls, path: str | Path) -> CheckpointMetadata:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
