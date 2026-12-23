"""The training approval gate.

Every training-class operation (pre-training, fine-tuning, preference optimization,
reinforcement learning, tokenizer training) passes through :func:`require_approval`.
The gate refuses unless **all** of the following hold:

1. the stage's safety flags are ``true`` in the process environment
   (``TRAINING_ENABLED``, plus ``RL_ENABLED`` for preference/RL stages,
   ``TOKENIZER_TRAINING_ENABLED`` for tokenizer training, and
   ``DISTRIBUTED_TRAINING_ENABLED`` when more than one process is requested);
2. the process is not running under a test harness and no hard lock is set;
3. a dedicated (non-template) training configuration with a run ID;
4. a complete hardware budget;
5. a dataset configuration pointing to an existing local manifest;
6. the explicit command-line approval flag **and** a ``--confirm-run-id`` matching the run;
7. an owner-written approval record that is ``approved: true``, unexpired, bound to this
   run ID, stage and exact configuration hash, and contains the exact approval statement;
8. a passing, fresh pre-training validation report for the same configuration hash.

Nothing in this module starts training.  :func:`evaluate_gate` is a pure decision
function; :func:`require_approval` raises :class:`TrainingLockedError` unless every check
passes.  No ordinary instruction, default, import or test can satisfy these conditions
implicitly.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from foundation_model.core.errors import TrainingLockedError
from foundation_model.core.flags import (
    DISTRIBUTED_TRAINING_ENABLED,
    RL_ENABLED,
    TOKENIZER_TRAINING_ENABLED,
    TRAINING_ENABLED,
    SafetyFlags,
)

LOCKED_MESSAGE = "TRAINING LOCKED: Explicit owner approval is required. No training has been started."
HARD_LOCK_ENV = "FM_TRAINING_HARD_LOCK"
MAX_APPROVAL_VALIDITY = timedelta(days=30)
MAX_REPORT_AGE = timedelta(days=7)
APPROVAL_FORMAT_VERSION = 1


class Stage(str, Enum):
    PRETRAINING = "pretraining"
    SFT = "sft"
    PREFERENCE = "preference"
    RL = "rl"
    TOKENIZER = "tokenizer"


STAGE_FLAGS: dict[Stage, tuple[str, ...]] = {
    Stage.PRETRAINING: (TRAINING_ENABLED,),
    Stage.SFT: (TRAINING_ENABLED,),
    Stage.PREFERENCE: (TRAINING_ENABLED, RL_ENABLED),
    Stage.RL: (TRAINING_ENABLED, RL_ENABLED),
    Stage.TOKENIZER: (TOKENIZER_TRAINING_ENABLED,),
}


def required_statement(run_id: str, stage: str, config_sha256: str) -> str:
    """The exact sentence the owner must place in the approval record."""
    return f"I approve {stage} run {run_id} with configuration sha256 {config_sha256}."


def running_under_test_harness() -> bool:
    """True inside pytest (or when FM_TEST_MODE=1): training is always locked there."""
    return "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules or os.environ.get("FM_TEST_MODE") == "1"


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GateEnvironment:
    """Process state relevant to the gate.  Real entry points always use :meth:`capture`."""

    flags: SafetyFlags
    under_test_harness: bool
    hard_lock: bool
    now: datetime

    @classmethod
    def capture(cls) -> GateEnvironment:
        return cls(
            flags=SafetyFlags.from_env(),
            under_test_harness=running_under_test_harness(),
            hard_lock=bool(os.environ.get(HARD_LOCK_ENV)),
            now=datetime.now(timezone.utc),
        )


@dataclass
class TrainingRequest:
    """Everything the gate needs to know about a requested run."""

    stage: Stage
    run_id: str
    config_sha256: str
    readiness_problems: list[str]
    dataset_manifest: Path | None
    world_size: int = 1
    num_nodes: int = 1
    cli_approval_flag: bool = False
    cli_confirmed_run_id: str | None = None
    approval_path: Path | None = None
    validation_report_path: Path | None = None
    require_validation_report: bool = True


@dataclass
class ApprovalRecord:
    """Owner-written approval (YAML).  Created as a template with ``approved: false``."""

    format_version: int
    approved: bool
    approved_by: str
    approved_at: str
    expires_at: str
    stage: str
    run_id: str
    config_sha256: str
    hardware_budget_acknowledged: bool
    dataset_license_acknowledged: bool
    statement: str

    @classmethod
    def load(cls, path: Path) -> ApprovalRecord:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("approval record must be a YAML mapping")
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        missing = allowed - set(data)
        if unknown or missing:
            raise ValueError(f"approval record keys: unknown={sorted(unknown)} missing={sorted(missing)}")
        return cls(**data)

    @staticmethod
    def template(run_id: str, stage: str, config_sha256: str) -> dict[str, Any]:
        """A *non-approving* template the owner must review and edit by hand."""
        return {
            "format_version": APPROVAL_FORMAT_VERSION,
            "approved": False,
            "approved_by": "",
            "approved_at": "",
            "expires_at": "",
            "stage": stage,
            "run_id": run_id,
            "config_sha256": config_sha256,
            "hardware_budget_acknowledged": False,
            "dataset_license_acknowledged": False,
            "statement": "",
        }


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps must include a timezone (e.g. 2027-01-01T12:00:00+00:00)")
    return parsed


# --------------------------------------------------------------------------------------
# Decision
# --------------------------------------------------------------------------------------


@dataclass
class GateCheck:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class GateDecision:
    stage: Stage
    run_id: str
    checks: list[GateCheck] = field(default_factory=list)

    @property
    def granted(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def failed(self) -> list[GateCheck]:
        return [c for c in self.checks if not c.passed]

    def report(self) -> str:
        lines = [LOCKED_MESSAGE if not self.granted else f"Training gate passed for {self.stage.value} run {self.run_id}."]
        for check in self.checks:
            mark = "PASS" if check.passed else "FAIL"
            lines.append(f"  [{mark}] {check.name}" + (f": {check.detail}" if check.detail else ""))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "run_id": self.run_id,
            "granted": self.granted,
            "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in self.checks],
        }


def _check_approval_record(request: TrainingRequest, env: GateEnvironment) -> GateCheck:
    name = "owner approval record"
    if request.approval_path is None:
        return GateCheck(name, False, "no approval record given (--approval <file>)")
    path = Path(request.approval_path)
    if not path.is_file():
        return GateCheck(name, False, f"{path} does not exist")
    try:
        record = ApprovalRecord.load(path)
        approved_at, expires_at = _parse_time(record.approved_at), _parse_time(record.expires_at)
    except Exception as exc:  # noqa: BLE001 - a malformed record of any kind is a refusal
        return GateCheck(name, False, f"invalid approval record: {exc}")
    problems = []
    if record.format_version != APPROVAL_FORMAT_VERSION:
        problems.append("unsupported format_version")
    if record.approved is not True:
        problems.append("approved is not true")
    if not str(record.approved_by).strip():
        problems.append("approved_by is empty")
    if record.stage != request.stage.value:
        problems.append(f"stage {record.stage!r} != requested {request.stage.value!r}")
    if record.run_id != request.run_id:
        problems.append("run_id does not match")
    if record.config_sha256 != request.config_sha256:
        problems.append("config_sha256 does not match this exact configuration")
    if record.hardware_budget_acknowledged is not True:
        problems.append("hardware budget not acknowledged")
    if record.dataset_license_acknowledged is not True:
        problems.append("dataset licensing not acknowledged")
    if record.statement != required_statement(request.run_id, request.stage.value, request.config_sha256):
        problems.append("statement does not match the required approval sentence")
    if approved_at > env.now:
        problems.append("approved_at is in the future")
    if expires_at <= env.now:
        problems.append("approval has expired")
    if expires_at - approved_at > MAX_APPROVAL_VALIDITY:
        problems.append(f"approval validity exceeds {MAX_APPROVAL_VALIDITY.days} days")
    return GateCheck(name, not problems, "; ".join(problems) if problems else f"approved by {record.approved_by}")


def _check_validation_report(request: TrainingRequest, env: GateEnvironment) -> GateCheck:
    name = "pre-training validation report"
    if not request.require_validation_report:
        return GateCheck(name, True, "not required for this stage")
    if request.validation_report_path is None:
        return GateCheck(name, False, "no validation report given (run `fm train validate` first)")
    path = Path(request.validation_report_path)
    if not path.is_file():
        return GateCheck(name, False, f"{path} does not exist")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        created = _parse_time(report["created_at"])
    except Exception as exc:  # noqa: BLE001 - an unreadable report of any kind is a refusal
        return GateCheck(name, False, f"invalid validation report: {exc}")
    problems = []
    if report.get("passed") is not True:
        problems.append("report did not pass")
    if report.get("config_sha256") != request.config_sha256:
        problems.append("report was produced for a different configuration")
    if report.get("run_id") != request.run_id:
        problems.append("report run_id does not match")
    if env.now - created > MAX_REPORT_AGE:
        problems.append(f"report is older than {MAX_REPORT_AGE.days} days")
    if created > env.now:
        problems.append("report timestamp is in the future")
    return GateCheck(name, not problems, "; ".join(problems))


def evaluate_gate(request: TrainingRequest, env: GateEnvironment | None = None) -> GateDecision:
    """Evaluate every approval condition.  Pure: never starts, schedules or prepares a run."""
    env = env or GateEnvironment.capture()
    decision = GateDecision(stage=request.stage, run_id=request.run_id)
    add = decision.checks.append

    add(GateCheck("no hard lock", not env.hard_lock, f"{HARD_LOCK_ENV} is set" if env.hard_lock else ""))
    add(GateCheck(
        "not under a test harness",
        not env.under_test_harness,
        "training is always locked during tests" if env.under_test_harness else "",
    ))
    for flag in STAGE_FLAGS[request.stage]:
        enabled = env.flags.is_enabled(flag)
        add(GateCheck(f"{flag}=true", enabled, "" if enabled else f"{flag} is false (default)"))
    if request.world_size > 1 or request.num_nodes > 1:
        enabled = env.flags.is_enabled(DISTRIBUTED_TRAINING_ENABLED)
        add(GateCheck(f"{DISTRIBUTED_TRAINING_ENABLED}=true", enabled, "" if enabled else "multi-process run requested"))

    add(GateCheck(
        "dedicated, complete training configuration",
        not request.readiness_problems,
        "; ".join(request.readiness_problems),
    ))
    manifest_ok = request.dataset_manifest is not None and Path(request.dataset_manifest).is_file()
    add(GateCheck(
        "dataset manifest exists locally",
        manifest_ok,
        "" if manifest_ok else f"missing dataset manifest: {request.dataset_manifest}",
    ))
    add(GateCheck(
        "command-line approval flag",
        request.cli_approval_flag,
        "" if request.cli_approval_flag else "pass --i-approve-training",
    ))
    confirmed = request.cli_confirmed_run_id is not None and request.cli_confirmed_run_id == request.run_id and bool(request.run_id)
    add(GateCheck("run ID confirmed on the command line", confirmed, "" if confirmed else "pass --confirm-run-id <run_id>"))
    add(_check_approval_record(request, env))
    add(_check_validation_report(request, env))
    return decision


def require_approval(request: TrainingRequest) -> GateDecision:
    """Return the granted decision or raise :class:`TrainingLockedError`.

    Always evaluates against the *real* process environment.
    """
    decision = evaluate_gate(request, GateEnvironment.capture())
    if not decision.granted:
        raise TrainingLockedError(decision.report())
    return decision


# --------------------------------------------------------------------------------------
# Accounting (asserted by the test suite: must stay zero during development)
# --------------------------------------------------------------------------------------

_training_runs_started = 0


def begin_training_run(request: TrainingRequest) -> GateDecision:
    """The single entry point every trainer calls before its first optimization step.

    Re-evaluates the gate against the real environment (a decision object can never be
    reused or forged into a start) and counts started runs.
    """
    global _training_runs_started
    decision = require_approval(request)
    _training_runs_started += 1
    return decision


def training_runs_started() -> int:
    """Number of training runs started in this process (0 throughout development)."""
    return _training_runs_started
