"""Output redaction for answers in JSON output mode: secrets are found inside the JSON's strings and
replaced there, so the answer stays valid JSON.

The redaction of plain answers (:class:`~foundation_model.safety.validators.StreamingRedactor`) works on
the raw text, which can break JSON: a private key cut off by the token limit is redacted to the end of
the text, closing quote and brace included, and a ``password: \\"...\\"`` match that ends before an
escaped quote takes its backslash, so the quote closes the string early.  It can also miss a key that
follows an escape such as ``\\n``: the ``n`` joins the key's first word, and the patterns need a word
boundary there.

Here each string is decoded (its escapes resolved) and scanned as the model meant it.  Where nothing is
found it is written back exactly as the model wrote it; where something is replaced, that part is written
with standard JSON escapes.  Text outside strings (brackets, commas, numbers, true, false, null) cannot
hold a secret and passes through unchanged.
"""

from __future__ import annotations

import json

from foundation_model.safety.validators import Finding, OutputPolicy, StreamingRedactor

__all__ = ["JsonStreamingRedactor", "redact_json_text"]

_ESCAPED = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_HEX = frozenset("0123456789abcdefABCDEF")


def _escape(text: str) -> str:
    """``text`` as the inside of a JSON string (a lone surrogate as ``\\uXXXX``, which UTF-8 cannot carry)."""
    escaped = json.dumps(text, ensure_ascii=False)[1:-1]
    return "".join(f"\\u{ord(c):04x}" if 0xD800 <= ord(c) <= 0xDFFF else c for c in escaped)


class JsonStreamingRedactor:
    """:class:`~foundation_model.safety.validators.StreamingRedactor` for a JSON answer, with the same
    ``push`` / ``flush`` / ``findings``: each string of the answer gets a redactor of its own, which holds
    back the string's text until a secret in it could be complete, as the plain redactor does."""

    def __init__(self, policy: OutputPolicy | None = None) -> None:
        self.policy = policy or OutputPolicy()
        self.findings: list[Finding] = []
        self._redactor: StreamingRedactor | None = None  # the open string's, or None outside strings
        self._escape = ""  # an escape sequence being read ("\\", "\\u0", ...)
        self._decoded = ""  # the open string's text given to its redactor and not yet released
        self._raw: list[str] = []  # how the model wrote each character of _decoded
        self._released = 0  # how much of the open string's text its redactor has released

    def push(self, text: str) -> str:
        """Add streamed text; return the part that is safe to send now (possibly empty)."""
        out: list[str] = []
        segment: list[tuple[str, str]] = []  # (character, as written) for the open string
        for char in text:
            if self._redactor is None:
                out.append(char)
                if char == '"':
                    self._redactor, self._released = StreamingRedactor(self.policy), 0
                continue
            if self._escape:
                self._escape += char
                kind = self._escape[1]
                if kind == "u":
                    if char not in _HEX and len(self._escape) > 2:  # not JSON: keep it as written
                        segment.append((self._escape, self._escape))
                        self._escape = ""
                    elif len(self._escape) == 6:
                        segment.append((chr(int(self._escape[2:], 16)), self._escape))
                        self._escape = ""
                    continue
                segment.append((_ESCAPED.get(kind, self._escape), self._escape))
                self._escape = ""
            elif char == "\\":
                self._escape = "\\"
            elif char == '"':
                out.append(self._feed(segment) + self._close())
                segment = []
                out.append('"')
            else:
                segment.append((char, char))
        if segment:
            out.append(self._feed(segment))
        return "".join(out)

    def flush(self) -> str:
        """Release whatever is still held back (the stream has ended, possibly inside a string)."""
        if self._redactor is None:
            return ""
        tail, self._escape = self._close() + self._escape, ""  # an escape the answer was cut off in, as written
        return tail

    def _feed(self, segment: list[tuple[str, str]]) -> str:
        if not segment:
            return ""
        assert self._redactor is not None
        decoded = "".join(char for char, _raw in segment)
        self._decoded += decoded
        self._raw.extend(raw for _char, raw in segment)
        return self._release(self._redactor.push(decoded))

    def _close(self) -> str:
        assert self._redactor is not None
        out = self._release(self._redactor.flush())
        self.findings.extend(self._redactor.findings)
        self._redactor, self._decoded, self._raw = None, "", []
        return out

    def _release(self, piece: str) -> str:
        """``piece``, which the string's redactor released for the next characters of its text: as the
        model wrote them where nothing was replaced, re-escaped where something was."""
        assert self._redactor is not None
        used = self._redactor.consumed - self._released
        self._released = self._redactor.consumed
        original, raw = self._decoded[:used], "".join(self._raw[:used])
        self._decoded, self._raw = self._decoded[used:], self._raw[used:]
        return raw if piece == original else _escape(piece)


def redact_json_text(text: str, policy: OutputPolicy | None = None) -> tuple[str, list[Finding]]:
    """A whole JSON answer redacted as :class:`JsonStreamingRedactor` does, and what was found."""
    redactor = JsonStreamingRedactor(policy)
    out = redactor.push(text) + redactor.flush()
    return out, redactor.findings
