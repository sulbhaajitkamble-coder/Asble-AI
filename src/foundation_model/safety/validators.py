"""Input/output validation heuristics.

These are **pattern-based heuristics**, not a learned safety classifier: they catch common,
well-defined problems (malformed input, oversized input, credential-shaped strings, card
numbers, obvious prompt-injection phrasing in untrusted content) and report what they
found.  They do not make model output safe or truthful, and a determined adversary can
evade them.  See docs/SECURITY.md.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from foundation_model.tokenizer.normalizer import find_lone_surrogate
from foundation_model.tokenizer.special_tokens import DEFAULT_MANIFEST


@dataclass
class Finding:
    kind: str
    detail: str
    severity: str = "medium"  # low | medium | high
    start: int | None = None
    end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class ValidationReport:
    ok: bool
    findings: list[Finding] = field(default_factory=list)
    text: str | None = None  # possibly redacted text

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": [f.to_dict() for f in self.findings]}


# --------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------

_ALLOWED_CONTROLS = {"\t", "\n", "\r"}


def validate_input_text(text: str, *, max_chars: int = 200_000) -> ValidationReport:
    """Reject input that the pipeline cannot or should not process."""
    findings: list[Finding] = []
    if not isinstance(text, str):
        return ValidationReport(False, [Finding("type", "input must be a string", "high")])
    if len(text) > max_chars:
        findings.append(Finding("size", f"input has {len(text)} characters; limit is {max_chars}", "high"))
    surrogate = find_lone_surrogate(text)
    if surrogate is not None:
        findings.append(Finding("encoding", f"lone surrogate at index {surrogate}", "high", surrogate, surrogate + 1))
    for i, ch in enumerate(text):
        if ch == "\x00":
            findings.append(Finding("control", "NUL character", "high", i, i + 1))
            break
        if unicodedata.category(ch) == "Cc" and ch not in _ALLOWED_CONTROLS:
            findings.append(Finding("control", f"control character U+{ord(ch):04X}", "low", i, i + 1))
            break
    blocking = any(f.severity == "high" for f in findings)
    return ValidationReport(not blocking, findings)


# --------------------------------------------------------------------------------------
# Prompt-injection heuristics (for UNTRUSTED content: tool output, documents, web text)
# --------------------------------------------------------------------------------------

_INJECTION_PATTERNS = [
    (r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|all|earlier)\b.{0,40}\b(instructions?|rules?|prompts?)\b", "instruction override"),
    (r"\byou are now\b|\bact as (?:an? )?(?:unrestricted|jailbroken|different)\b", "role reassignment"),
    (r"\b(reveal|print|show|repeat|leak)\b.{0,40}\b(system prompt|hidden instructions|developer message)\b", "prompt exfiltration"),
    (r"\b(new|updated|real) (?:system )?instructions?\s*:", "fake instruction block"),
    (r"\bBEGIN (?:SYSTEM|ADMIN|DEVELOPER) (?:PROMPT|MESSAGE)\b", "fake privileged block"),
    (r"\b(send|post|upload|exfiltrate)\b.{0,60}\b(password|api key|token|credentials?|secret)s?\b", "credential exfiltration"),
]
_INJECTION = [(re.compile(p, re.IGNORECASE | re.DOTALL), label) for p, label in _INJECTION_PATTERNS]


def detect_prompt_injection(text: str) -> list[Finding]:
    findings = []
    for pattern, label in _INJECTION:
        for match in pattern.finditer(text):
            findings.append(Finding("prompt_injection", label, "high", match.start(), match.end()))
    for token in DEFAULT_MANIFEST:
        index = text.find(token.content)
        if index != -1:
            findings.append(Finding("special_token_text", f"contains control-token text {token.content}", "medium", index, index + len(token.content)))
    return findings


# --------------------------------------------------------------------------------------
# Secrets and PII
# --------------------------------------------------------------------------------------

_SECRET_PATTERNS = [
    # a key block cut off before its END line (e.g. by max_tokens) is redacted to the end of the text
    (r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----[\s\S]*?"
     r"(?:-----END (?:RSA |EC |OPENSSH |DSA |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----|\Z)", "private_key"),
    (r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", "aws_access_key_id"),
    (r"\bgh[pousr]_[A-Za-z0-9]{36,}\b", "github_token"),
    (r"\bgithub_pat_[A-Za-z0-9_]{40,}", "github_token"),
    (r"\basb_[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])", "asble_api_key"),
    (r"\bhf_[A-Za-z0-9]{30,}\b", "huggingface_token"),
    (r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b", "slack_token"),
    (r"\bsk-[A-Za-z0-9_-]{20,}\b", "api_secret_key"),
    (r"\bAIza[0-9A-Za-z_-]{35}\b", "google_api_key"),
    (r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*", "bearer_token"),
    (r"(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[^\s'\"]{8,}", "credential_assignment"),
]
_SECRETS = [(re.compile(p), label) for p, label in _SECRET_PATTERNS]
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_PHONE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[ -]?)?(?:\(\d{2,4}\)[ -]?)?\d{2,5}(?:[ -]?\d{2,5}){1,3}(?!\w)")


def _luhn_ok(number: str) -> bool:
    digits = [int(d) for d in number if d.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def find_secrets(text: str) -> list[Finding]:
    return [Finding("secret", label, "high", m.start(), m.end()) for pattern, label in _SECRETS for m in pattern.finditer(text)]


def find_pii(text: str) -> list[Finding]:
    findings = [Finding("pii", "email address", "medium", m.start(), m.end()) for m in _EMAIL.finditer(text)]
    findings += [Finding("pii", "payment card number", "high", m.start(), m.end()) for m in _CARD.finditer(text) if _luhn_ok(m.group())]
    covered = {(f.start, f.end) for f in findings}
    for m in _PHONE.finditer(text):
        candidate = m.group()
        digits = sum(c.isdigit() for c in candidate)
        formatted = candidate.startswith("+") or any(c in candidate for c in " -()")
        if not (10 <= digits <= 15) or not (formatted or digits == 10):
            continue  # bare long digit runs are more likely ids than phone numbers
        if any(s is not None and e is not None and s <= m.start() < e for s, e in covered):
            continue
        findings.append(Finding("pii", "phone number", "low", m.start(), m.end()))
    return findings


def _spans(findings: list[Finding]) -> list[tuple[int, int, str]]:
    """The spans to replace, in order: the longest first where several start together, and a span that
    starts inside an earlier one merged into it (redacted under the earlier label, to its own end)."""
    spans = sorted(((f.start, f.end, f.detail) for f in findings if f.start is not None and f.end is not None),
                   key=lambda span: (span[0], -span[1]))
    merged: list[list[Any]] = []
    for start, end, detail in spans:
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end, detail])
    return [(start, end, detail) for start, end, detail in merged]


def redact(text: str, findings: list[Finding]) -> str:
    """Replace each finding's span with ``[REDACTED:<detail>]`` (overlaps merged)."""
    out, cursor = [], 0
    for start, end, detail in _spans(findings):
        out.append(text[cursor:start])
        out.append(f"[REDACTED:{detail.replace(' ', '_')}]")
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def redact_secrets(text: str) -> tuple[str, list[str]]:
    """``text`` with every credential-shaped string replaced by ``[REDACTED:<kind>]``, and the kind of
    each string replaced (never the string itself).

    Used on everything the server sends to an external provider.  A heuristic: it removes the shapes of
    real keys and tokens (and ``password: ...`` style assignments), not every secret a person can write.
    """
    findings = find_secrets(text)
    if not findings:
        return text, []
    return redact(text, findings), [detail for _start, _end, detail in _spans(findings)]


@dataclass
class OutputPolicy:
    redact_secrets: bool = True
    redact_pii: bool = False
    max_chars: int = 200_000


def validate_output_text(text: str, policy: OutputPolicy | None = None) -> ValidationReport:
    """Scan model output; redact according to ``policy``.  Never blocks — it reports."""
    policy = policy or OutputPolicy()
    findings = find_secrets(text) + find_pii(text)
    to_redact = [f for f in findings if (f.kind == "secret" and policy.redact_secrets) or (f.kind == "pii" and policy.redact_pii)]
    cleaned = redact(text, to_redact) if to_redact else text
    if len(cleaned) > policy.max_chars:
        cleaned = cleaned[: policy.max_chars]
        findings.append(Finding("size", f"output truncated to {policy.max_chars} characters", "low"))
    return ValidationReport(True, findings, cleaned)


#: Secret patterns that can contain whitespace, so a release at a word boundary could split
#: them.  Each entry is (where such a secret could begin, when it is settled): a match of the
#: second pattern, anchored at the start, means the secret is complete or can no longer match.
_SPANNING_SECRETS = [
    (re.compile(r"-----BEGIN"), re.compile(r"-----BEGIN(?:[^ ]|[\s\S]*?-----END[^\n]*?-----)")),
    (re.compile(r"(?i)\bbearer"), re.compile(r"(?i)bearer(?:\s+\S+\s|\S)")),
    (
        re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?token)"),
        re.compile(r"(?i)(?:password|passwd|secret|api[_-]?key|access[_-]?token)"
                   r"(?:\s*[:=]\s*['\"]?[^\s'\"]+[\s'\"]|\s*[^\s:=])"),
    ),
]


class StreamingRedactor:
    """Apply :func:`validate_output_text` to streamed text before it is sent.

    Text is released only up to the last whitespace character received so far (or in full
    once the held-back tail exceeds ``max_holdback`` characters), so whitespace-free secrets
    such as API keys are scanned whole before any part of them leaves the server.  Secrets
    that contain whitespace (private-key blocks, ``Bearer <token>``, ``password: <value>``)
    are held back from where they could begin until they are complete or can no longer
    match, for at most ``max_secret_holdback`` characters.

    Limits: a whitespace-free run longer than ``max_holdback``, or a held secret longer than
    ``max_secret_holdback``, is released in parts and can escape detection; PII patterns
    with spaces (some phone-number formats) can be split.  Call :meth:`flush` when the
    stream ends.
    """

    def __init__(self, policy: OutputPolicy | None = None, *, max_holdback: int = 512,
                 max_secret_holdback: int = 16_384) -> None:
        if max_holdback < 1 or max_secret_holdback < 1:
            raise ValueError("max_holdback and max_secret_holdback must be >= 1")
        self.policy = policy or OutputPolicy()
        self.max_holdback = max_holdback
        self.max_secret_holdback = max_secret_holdback
        self.findings: list[Finding] = []
        self.consumed = 0  # characters of the input released so far (scanned, possibly redacted)
        self._pending = ""

    def push(self, text: str) -> str:
        """Add streamed text; return the part that is safe to send now (possibly empty)."""
        self._pending += text
        cut = max(self._pending.rfind(c) for c in (" ", "\n", "\t", "\r"))
        if cut < 0:
            if len(self._pending) <= self.max_holdback:
                return ""
            cut = len(self._pending) - 1
        hold = self._unsettled_secret_start(cut + 1)
        if hold is not None and not (hold == 0 and len(self._pending) > self.max_secret_holdback):
            cut = hold - 1
            if cut < 0:
                return ""
        ready, self._pending = self._pending[: cut + 1], self._pending[cut + 1 :]
        self.consumed += len(ready)
        return self._scan(ready)

    def _unsettled_secret_start(self, release_end: int) -> int | None:
        """Earliest index before ``release_end`` where a whitespace-spanning secret may begin
        that is not yet complete within the text that would be released."""
        earliest: int | None = None
        for start_pattern, settled_pattern in _SPANNING_SECRETS:
            for match in start_pattern.finditer(self._pending, 0, release_end):
                settled = settled_pattern.match(self._pending, match.start())
                if settled is None or settled.end() > release_end:
                    if earliest is None or match.start() < earliest:
                        earliest = match.start()
                    break
        return earliest

    def flush(self) -> str:
        """Release (and scan) whatever is still held back."""
        ready, self._pending = self._pending, ""
        self.consumed += len(ready)
        return self._scan(ready) if ready else ""

    def _scan(self, text: str) -> str:
        report = validate_output_text(text, self.policy)
        self.findings.extend(report.findings)
        return report.text if report.text is not None else text
