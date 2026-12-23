"""The model's name (Asble) and how served model ids are formed and matched."""

from __future__ import annotations

import pytest

from foundation_model.core.identity import MODEL_FAMILY, display_name, matches_served_model, served_model_id


def test_family_name_is_asble() -> None:
    assert MODEL_FAMILY == "Asble"


@pytest.mark.parametrize(("profile", "expected"), [
    ("small", "asble-small"), ("debug", "asble-debug"), ("research_moe", "asble-research_moe"),
    ("asble-small", "asble-small"), ("Asble-Small", "asble-small"), ("asble", "asble"), (" small ", "asble-small"),
])
def test_served_model_id_prefixes_the_family_name_once(profile: str, expected: str) -> None:
    assert served_model_id(profile) == expected
    assert served_model_id(served_model_id(profile)) == expected  # idempotent


def test_served_model_id_rejects_an_empty_profile() -> None:
    with pytest.raises(ValueError):
        served_model_id("  ")


def test_display_name() -> None:
    assert display_name("small") == "Asble (small)"


@pytest.mark.parametrize(("requested", "ok"), [
    ("asble-small", True), ("ASBLE-SMALL", True), (" Asble ", True), ("asble", True),
    ("small", False), ("asble-debug", False), ("gpt-x", False), ("", False),
])
def test_matches_served_model(requested: str, ok: bool) -> None:
    assert matches_served_model(requested, "asble-small") is ok
