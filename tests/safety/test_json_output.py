"""Redaction in JSON output mode: secrets found inside the JSON's strings, and the answer still JSON.

The secrets here are made-up strings shaped like real keys."""

from __future__ import annotations

import json

import pytest

from foundation_model.safety.json_output import JsonStreamingRedactor, redact_json_text
from foundation_model.safety.validators import StreamingRedactor, validate_output_text

KEY = "sk-" + "A1b2C3d4" * 3
AWS = "AKIA" + "QX7FIXTURE00EXMP"
BODY = "MIIEowIBAAKCAQEAsynthetic0123456789"
PEM = "-----BEGIN " + "PRIVATE KEY-----\n" + BODY + "\n-----END " + "PRIVATE KEY-----"  # made up


def streamed(text: str, size: int) -> str:
    redactor = JsonStreamingRedactor()
    return "".join(redactor.push(text[i:i + size]) for i in range(0, len(text), size)) + redactor.flush()


def test_an_answer_without_secrets_is_returned_exactly_as_written() -> None:
    text = '{"name": "Ada", "n": [1, -2.5e3, true, null], "u": "caf\\u00e9 \\ud83d\\ude00 \\/ \\"q\\" \\\\"}\n'
    assert redact_json_text(text) == (text, [])
    for size in (1, 2, 3, 7):  # pieces that split escapes such as \\u00e9
        assert streamed(text, size) == text


@pytest.mark.parametrize("value", [
    "first line\n" + KEY + " was used",  # after an escaped line break: the plain patterns miss it
    "tab\t" + AWS,
    'api_key: "abcdefghij12"',  # the match ends just before an escaped quote
    PEM,
    "quote \"" + KEY + "\" in quotes",
])
def test_secrets_in_strings_are_redacted_and_the_answer_stays_json(value: str) -> None:
    text = json.dumps({"log": value, "n": 1, value[:4]: "key position"}, ensure_ascii=False)
    out, findings = redact_json_text(text)
    parsed = json.loads(out)
    assert "[REDACTED:" in parsed["log"] and parsed["n"] == 1 and findings
    for secret in (KEY, AWS, "abcdefghij12", BODY):
        assert secret not in out
    for size in (1, 5, 16):
        assert streamed(text, size) == out


def test_keys_of_objects_are_scanned_too() -> None:
    out, findings = redact_json_text(json.dumps({KEY: 1}))
    assert json.loads(out) == {"[REDACTED:api_secret_key]": 1} and len(findings) == 1


def test_an_answer_cut_off_by_the_token_limit_stays_the_start_of_json() -> None:
    from foundation_model.generation.json_mode import START, feed

    for cut in ('{"k": "' + PEM.replace("\n", "\\n")[:40], '{"k": "' + KEY[:12], '{"a": "x\\', '{"a": "\\u00'):
        out, _findings = redact_json_text(cut)
        assert feed(START, out.encode("utf-8")) is not None, out
        assert "MIIE" not in out


def test_a_redacted_string_with_a_lone_surrogate_stays_sendable_as_utf8() -> None:
    out, _findings = redact_json_text('{"a": "\\ud800 ' + KEY + '"}')
    out.encode("utf-8")  # a raw lone surrogate could not be sent
    assert json.loads(out) == {"a": "\ud800 [REDACTED:api_secret_key]"}


def test_the_plain_redactor_counts_what_it_released() -> None:
    redactor = StreamingRedactor()
    sent = redactor.push("hello " + KEY + " world") + redactor.flush()
    assert redactor.consumed == len("hello " + KEY + " world") and KEY not in sent
    assert validate_output_text("x " + KEY).text == "x [REDACTED:api_secret_key]"
