"""Fixtures shared by the interoperability tests (helpers live in qwen_testkit.py)."""

from __future__ import annotations

import pytest
from qwen_testkit import build_tokenizer_json


@pytest.fixture(scope="session")
def tokenizer_json() -> bytes:
    return build_tokenizer_json()
