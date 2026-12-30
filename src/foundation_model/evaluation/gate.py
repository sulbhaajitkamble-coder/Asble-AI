"""Release gates: block a release when a measured result drops beyond a margin set in advance.

A gate file (YAML) lists checks.  Each check compares a candidate's saved report with a
baseline's (the model or adapter it would replace) under one rule, written down before the
candidate was measured, as the run plans write them.  ``fm eval gate GATE.yaml`` reads the
reports, checks that each pair was measured the same way, applies the rules and exits with 1 when
any check fails: that blocks the release.  Nothing here runs a model; it reads reports.

Kinds of check, and the value each compares:

* ``tasks``: accuracy in an ``fm eval tasks`` report (``overall``, or one ``task``'s);
* ``plain_arithmetic``: accuracy on the plain-worded arithmetic of a chat checks report;
* ``replies``: likelihood of recorded replies, as negative log-likelihood per token, in an
  ``fm eval replies`` report (the drift check: lower is closer to the replies);
* ``count``: a count that a person made, such as replies with false claims, written in the gate
  file with ``counted_by`` (who counted, and where the count is written down).  The gate takes
  such a count as given, and says so.

Rules: ``higher``, ``not_lower`` and ``drop_at_most: X`` (X in accuracy, 0.02 for 2 points) for
accuracy; ``not_higher`` and ``rise_at_most: X`` (relative, 0.05 for 5%) for replies; ``fewer``
and ``not_more`` for counts.

Two reports are compared only if they were measured the same way: the same test or records
file, decoding, base weights, precision, thinking mode and bf16 math, wherever both reports
record them.  A setting that both record with different values fails the check as not
comparable, unless the gate file allows that difference and says why (``allow_different``).  A
setting that only one of the two reports records is listed as a note.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from foundation_model.core.config import sha256_file
from foundation_model.core.errors import ConfigError
from foundation_model.core.metadata import utc_now_iso

__all__ = ["KINDS", "SETTINGS", "VERDICTS_DIR", "Check", "CheckResult", "Gate", "GateResult", "load_gate",
           "release_problems", "render", "run_gate", "verdict_path"]

VERDICTS_DIR = "docs/evidence/gates"  # a gate's saved verdict: <gate file stem>.json, from fm eval gate --out

# kind -> the rules it takes (a higher accuracy is better; lower likelihood loss and counts are better)
KINDS: dict[str, tuple[str, ...]] = {
    "tasks": ("higher", "not_lower", "drop_at_most"),
    "plain_arithmetic": ("higher", "not_lower", "drop_at_most"),
    "replies": ("not_higher", "rise_at_most"),
    "count": ("fewer", "not_more"),
}
_MARGIN_RULES = ("drop_at_most", "rise_at_most")
_TITLES = {"tasks": "verified-answer evaluation", "plain_arithmetic": "chat checks",
           "replies": "likelihood of recorded assistant replies"}
_REPORT_KINDS = {"tasks": "fm eval tasks", "plain_arithmetic": "chat checks (scripts/eval_chat_checks.py)",
                 "replies": "fm eval replies"}

# The settings two reports of a kind must share: name -> where the reports record it.
SETTINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "tasks": {
        "test file": ("test_file", "sha256"),
        "questions": ("test_file", "records_used"),
        "questions per task": ("test_file", "limit_per_task"),
        "decoding": ("decoding", "strategy"),
        "answer format": ("decoding", "mode"),
        "instruction": ("decoding", "instruction"),
        "system prompt": ("decoding", "system_prompt"),
        "reply length limit": ("generation", "max_new_tokens"),
        "base weights": ("model", "weights_sha256"),
        "dtype": ("model", "dtype"),
        "precision": ("model", "quantization"),
        "thinking": ("thinking",),
        "bf16 math": ("environment", "bf16_math"),
    },
    "plain_arithmetic": {
        "test file": ("plain_arithmetic_test", "test_file", "sha256"),
        "questions per task": ("plain_arithmetic_test", "per_task"),
        "scoring": ("plain_arithmetic_test", "scoring"),
        "reply length limit": ("plain_arithmetic_test", "generation", "max_new_tokens"),
        "system prompt": ("system_prompt",),
        "base model": ("model", "checkpoint"),
        "precision": ("model", "quantization"),
        "thinking": ("thinking",),
        "bf16 math": ("environment", "bf16_math"),
    },
    "replies": {
        "records file": ("records_file", "sha256"),
        "records": ("records",),
        "reply tokens": ("reply_tokens",),
        "base model": ("model", "checkpoint"),
        "dtype": ("model", "dtype"),
        "precision": ("model", "quantization"),
        "bf16 math": ("environment", "bf16_math"),
    },
    "count": {},
}
_MISSING = object()


@dataclass(frozen=True)
class Check:
    name: str
    kind: str
    rule: str
    candidate: str | int
    baseline: str | int
    margin: float | None = None
    task: str | None = None
    counted_by: str = ""
    allow_different: dict[str, str] = field(default_factory=dict)  # setting -> why the difference is acceptable

    def rule_text(self) -> str:
        if self.rule == "drop_at_most":
            return f"at most {_g((self.margin or 0) * 100)} points below"
        if self.rule == "rise_at_most":
            return f"at most {_g((self.margin or 0) * 100)}% above"
        return self.rule.replace("_", " ")


@dataclass(frozen=True)
class Gate:
    name: str
    path: str
    rules_from: str
    checks: tuple[Check, ...]


@dataclass
class CheckResult:
    check: Check
    passed: bool = False
    candidate: str = ""
    baseline: str = ""
    change: str = ""
    problems: list[str] = field(default_factory=list)  # why it cannot pass, apart from the rule itself
    notes: list[str] = field(default_factory=list)
    files: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        check = self.check
        return {"name": check.name, "kind": check.kind, "rule": check.rule_text(), "task": check.task,
                "passed": self.passed, "candidate": self.candidate, "baseline": self.baseline, "change": self.change,
                "problems": list(self.problems), "notes": list(self.notes), "files": dict(self.files),
                **({"counted_by": check.counted_by} if check.kind == "count" else {}),
                **({"allowed_differences": dict(check.allow_different)} if check.allow_different else {})}


@dataclass
class GateResult:
    gate: Gate
    results: list[CheckResult]
    checked_at: str

    @property
    def passed(self) -> bool:
        return bool(self.results) and all(result.passed for result in self.results)

    def to_dict(self) -> dict[str, Any]:
        return {"report": "release gate", "gate": self.gate.name, "gate_file": self.gate.path,
                "gate_sha256": sha256_file(self.gate.path), "rules_from": self.gate.rules_from,
                "checked_at": self.checked_at, "passed": self.passed,
                "failed": [r.check.name for r in self.results if not r.passed],
                "checks": [result.to_dict() for result in self.results]}


def _g(value: float) -> str:
    return f"{value:g}"


# ---------------------------------------------------------------------------------------- loading
def _rule(raw: Any, kind: str, where: str) -> tuple[str, float | None]:
    allowed = KINDS[kind]
    if isinstance(raw, str) and raw in allowed and raw not in _MARGIN_RULES:
        return raw, None
    if isinstance(raw, dict) and len(raw) == 1:
        ((rule, margin),) = raw.items()
        if (rule in allowed and rule in _MARGIN_RULES and isinstance(margin, int | float)
                and not isinstance(margin, bool) and 0 <= margin < 1):
            return str(rule), float(margin)
    choices = ", ".join(f"{r}: X (0 <= X < 1)" if r in _MARGIN_RULES else r for r in allowed)
    raise ConfigError(f"{where}: the rule of a {kind} check must be one of {choices}")


def _check(raw: Any, where: str) -> Check:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} is not a mapping")
    name = str(raw.get("name") or "").strip()
    if not name:
        raise ConfigError(f"{where} has no name")
    where = f"{where} ({name})"
    kind = raw.get("kind")
    if kind not in KINDS:
        raise ConfigError(f"{where}: kind must be one of {', '.join(KINDS)}")
    rule, margin = _rule(raw.get("rule"), kind, where)
    candidate, baseline = raw.get("candidate"), raw.get("baseline")
    for side, value in (("candidate", candidate), ("baseline", baseline)):
        if kind == "count":
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigError(f"{where}: {side} must be a count (a whole number, 0 or more)")
        elif not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{where}: {side} must be the path of a saved report of {_REPORT_KINDS[kind]}")
    counted_by = str(raw.get("counted_by") or "").strip()
    if kind == "count" and not counted_by:
        raise ConfigError(f"{where}: a count needs counted_by: who counted, and where the count is written down")
    task = raw.get("task")
    if task is not None and (kind not in ("tasks", "plain_arithmetic") or not isinstance(task, str) or not task):
        raise ConfigError(f"{where}: task names one task of a tasks or plain_arithmetic report")
    allow = raw.get("allow_different") or {}
    if not isinstance(allow, dict) or not all(isinstance(v, str) and v.strip() for v in allow.values()):
        raise ConfigError(f"{where}: allow_different maps a setting to the reason its difference is acceptable")
    unknown = sorted(set(allow) - set(SETTINGS[kind]))
    if unknown:
        known = ", ".join(SETTINGS[kind]) or "none"
        raise ConfigError(f"{where}: allow_different names unknown settings {unknown} (settings: {known})")
    return Check(name=name, kind=kind, rule=rule, margin=margin, candidate=cast("str | int", candidate),
                 baseline=cast("str | int", baseline), task=task, counted_by=counted_by,
                 allow_different={str(k): str(v).strip() for k, v in allow.items()})


def load_gate(path: str | Path) -> Gate:
    """The gate of a YAML file, checked: a name, and checks with unique names, known kinds and rules."""
    import yaml

    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: cannot read the gate file ({exc})") from exc
    if not isinstance(data, dict) or not str(data.get("name") or "").strip():
        raise ConfigError(f"{path}: a gate needs a name and a list of checks")
    raw_checks = data.get("checks")
    if not isinstance(raw_checks, list) or not raw_checks:
        raise ConfigError(f"{path}: a gate needs a list of checks")
    checks = [_check(raw, f"{path}: check {i}") for i, raw in enumerate(raw_checks, 1)]
    names = [check.name for check in checks]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ConfigError(f"{path}: check names must be unique; used twice: {', '.join(twice)}")
    return Gate(name=str(data["name"]).strip(), path=str(path), rules_from=str(data.get("rules_from") or "").strip(),
                checks=tuple(checks))


# ---------------------------------------------------------------------------------------- checking
def _get(report: Any, keys: tuple[str, ...]) -> Any:
    value = report
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return _MISSING
        value = value[key]
    return value


def _shown(value: Any) -> str:
    if value is None:
        return "none"
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return text if len(text) <= 60 else text[:57] + "..."


def _read(path: str, kind: str) -> tuple[dict[str, Any] | None, str]:
    file = Path(path)
    if not file.is_file():
        return None, f"report not found: {path}"
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"{path} cannot be read as JSON ({exc})"
    if not isinstance(data, dict) or not str(data.get("report", "")).startswith(_TITLES[kind]):
        return None, f"{path} is not a report of {_REPORT_KINDS[kind]}"
    return data, ""


def _accuracy(report: dict[str, Any], check: Check) -> tuple[int, int] | str:
    base: tuple[str, ...] = ("plain_arithmetic_test",) if check.kind == "plain_arithmetic" else ()
    keys = (*base, "tasks", check.task) if check.task else (*base, "overall")
    section = _get(report, keys)
    correct, n = _get(section, ("correct",)), _get(section, ("n",))
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (correct, n)) or n <= 0 or not 0 <= correct <= n:
        return f"no result at {'.'.join(keys)}"
    return correct, n


def _compare_settings(check: Check, candidate: dict[str, Any], baseline: dict[str, Any], result: CheckResult) -> None:
    for setting, keys in SETTINGS[check.kind].items():
        ours, theirs = _get(candidate, keys), _get(baseline, keys)
        if ours is _MISSING and theirs is _MISSING:
            continue
        if ours is _MISSING or theirs is _MISSING:
            side = "the candidate's" if ours is _MISSING else "the baseline's"
            result.notes.append(f"{setting}: not recorded in {side} report")
            continue
        if ours == theirs:
            continue
        difference = f"{setting} differs: {_shown(ours)} against {_shown(theirs)}"
        if setting in check.allow_different:
            result.notes.append(f"{difference}; allowed: {check.allow_different[setting]}")
        else:
            result.problems.append(f"not comparable: {difference}")


def _holds(check: Check, ours: float, theirs: float) -> bool:
    margin = check.margin or 0.0
    return {
        "higher": ours > theirs,
        "not_lower": ours >= theirs,
        "drop_at_most": ours >= theirs - margin - 1e-12,
        "not_higher": ours <= theirs,
        "rise_at_most": ours <= theirs * (1 + margin) + 1e-12,
        "fewer": ours < theirs,
        "not_more": ours <= theirs,
    }[check.rule]


def _run_check(check: Check) -> CheckResult:
    result = CheckResult(check)
    if check.kind == "count":
        counted, against = int(check.candidate), int(check.baseline)
        result.candidate, result.baseline, result.change = str(counted), str(against), f"{counted - against:+d}"
        result.notes.append(f"a person's count, as written in the gate file: {check.counted_by}")
        result.passed = _holds(check, counted, against)
        return result
    reports = {}
    for side, path in (("candidate", str(check.candidate)), ("baseline", str(check.baseline))):
        report, problem = _read(path, check.kind)
        if report is None:
            result.problems.append(problem)
            continue
        reports[side] = report
        result.files[side] = {"path": path, "sha256": sha256_file(path)}
    if len(reports) < 2:
        return result
    if result.files["candidate"]["sha256"] == result.files["baseline"]["sha256"]:
        result.problems.append("the candidate and the baseline are the same report")
        return result
    _compare_settings(check, reports["candidate"], reports["baseline"], result)
    if check.kind == "replies":
        values = [_get(reports[side], ("nll_per_token",)) for side in ("candidate", "baseline")]
        if not all(isinstance(v, int | float) and not isinstance(v, bool) and v > 0 for v in values):
            result.problems.append("no nll_per_token in both reports")
            return result
        ours, theirs = float(values[0]), float(values[1])
        result.candidate, result.baseline = f"{ours:.5f}", f"{theirs:.5f} nats per token"
        result.change = f"{(ours - theirs) / theirs * 100:+.1f}%"
    else:
        scores = [_accuracy(reports[side], check) for side in ("candidate", "baseline")]
        failed = [f"{side}: {score}" for side, score in zip(("candidate", "baseline"), scores, strict=True)
                  if isinstance(score, str)]
        if failed:
            result.problems.extend(failed)
            return result
        (c1, n1), (c2, n2) = [score for score in scores if not isinstance(score, str)]
        ours, theirs = c1 / n1, c2 / n2
        result.candidate, result.baseline = f"{ours * 100:.1f}% ({c1}/{n1})", f"{theirs * 100:.1f}% ({c2}/{n2})"
        result.change = f"{(ours - theirs) * 100:+.1f} points"
    result.passed = not result.problems and _holds(check, ours, theirs)
    return result


def run_gate(gate: Gate, *, now: str | None = None) -> GateResult:
    """Apply every check of the gate to its reports (it reads files only)."""
    return GateResult(gate=gate, results=[_run_check(check) for check in gate.checks], checked_at=now or utc_now_iso())


def verdict_path(gate_file: str | Path, root: str | Path = ".") -> Path:
    """Where the verdict of a gate file is kept in the repository."""
    return Path(root) / VERDICTS_DIR / f"{Path(gate_file).stem}.json"


def release_problems(gate_file: str, root: str | Path = ".") -> list[str]:
    """Why a release that names this gate may not go ahead; empty when it may.

    The gate's verdict, saved in the repository by ``fm eval gate GATE --out
    docs/evidence/gates/<gate>.json``, must exist, must have passed, and must come from the gate
    file as it is now (its SHA-256): a gate edited after its verdict needs a new verdict.
    """
    gate = Path(root) / gate_file
    if not gate.is_file():
        return [f"the gate file {gate_file} does not exist"]
    path = verdict_path(gate_file, root)
    try:
        verdict = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [f"no saved verdict of {gate_file} ({path.relative_to(root)} is missing or unreadable)"]
    problems = []
    if not isinstance(verdict, dict) or verdict.get("report") != "release gate":
        return [f"{path.relative_to(root)} is not a saved gate verdict"]
    if verdict.get("passed") is not True:
        failed = verdict.get("failed") or []
        problems.append(f"{gate_file} did not pass: {len(failed)} check(s) failed ({', '.join(map(str, failed))})")
    if verdict.get("gate_sha256") != sha256_file(gate):
        problems.append(f"{gate_file} changed after its verdict was saved; run the gate again")
    return problems


def render(result: GateResult) -> str:
    gate = result.gate
    lines = [f"Gate: {gate.name}"]
    if gate.rules_from:
        lines.append(f"Rules written down in: {gate.rules_from}")
    lines.append("")
    for r in result.results:
        check = r.check
        name = f"{check.name} ({check.task})" if check.task else check.name
        values = f"{r.candidate} against {r.baseline}" + (f" ({r.change})" if r.change else "") if r.candidate else ""
        lines.append(f"  {'PASS' if r.passed else 'FAIL'}  {name}: " + (f"{values}; " if values else "")
                     + f"rule: {check.rule_text()}")
        lines += [f"        {problem}" for problem in r.problems]
        lines += [f"        note: {note}" for note in r.notes]
    failed = [r.check.name for r in result.results if not r.passed]
    lines.append("")
    if failed:
        lines.append(f"BLOCKED: {len(failed)} of {len(result.results)} checks failed: {', '.join(failed)}.")
    else:
        lines.append(f"PASS: all {len(result.results)} checks hold.")
    return "\n".join(lines) + "\n"
