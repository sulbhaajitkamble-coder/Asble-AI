"""docs/FEATURE_BACKLOG.md: generated from docs/backlog/features.txt, complete and current."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "build_feature_backlog.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_feature_backlog", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while the class is made
    spec.loader.exec_module(module)
    return module


backlog = _load()


@pytest.fixture(scope="module")
def categories() -> list:
    return backlog.parse(backlog.DATA.read_text(encoding="utf-8"))


def test_backlog_has_thirty_categories_and_at_least_five_hundred_features(categories: list) -> None:
    assert len(categories) == 30
    assert all(len(category.features) >= 10 for category in categories)
    assert sum(len(category.features) for category in categories) >= 500


def test_every_feature_fills_every_field_with_a_known_value(categories: list) -> None:
    ids, names = set(), set()
    for category in categories:
        for feature in category.features:
            for field in backlog.FIELDS:
                assert getattr(feature, field).strip(), f"{feature.id} has an empty {field}"
            assert feature.status in backlog.STATUSES.values()
            assert feature.priority in backlog.PRIORITIES
            assert feature.complexity in backlog.COMPLEXITIES
            assert feature.id.startswith(category.code + "-")
            ids.add(feature.id)
            names.add(feature.name.lower())
    total = sum(len(category.features) for category in categories)
    assert len(ids) == total and len(names) == total


def test_document_is_current(categories: list) -> None:
    """Run scripts/build_feature_backlog.py after editing docs/backlog/features.txt."""
    assert backlog.OUTPUT.read_text(encoding="utf-8") == backlog.render(categories)


def test_document_counts_match_the_data(categories: list) -> None:
    text = backlog.OUTPUT.read_text(encoding="utf-8")
    total = sum(len(category.features) for category in categories)
    assert f"**{total} features in 30 categories**" in text
    implemented = sum(f.status == "IMPLEMENTED" for c in categories for f in c.features)
    assert f"{implemented} are IMPLEMENTED" in text


@pytest.mark.parametrize("line, message", [
    ("only | three | fields", "fields"),
    ("a | b | c | d | Q | e | P1 | f | I", "complexity"),
    ("a | b | c | d | S | e | P9 | f | I", "priority"),
    ("a | b | c | d | S | e | P1 | f | DONE", "status"),
    ("a |  | c | d | S | e | P1 | f | I", "empty"),
])
def test_malformed_lines_are_refused(line: str, message: str) -> None:
    with pytest.raises(backlog.BacklogError, match=message):
        backlog.parse(f"== TEST: Test\n{line}\n")


def test_a_feature_needs_a_category_and_names_are_unique() -> None:
    with pytest.raises(backlog.BacklogError):
        backlog.parse("a | b | c | d | S | e | P1 | f | I\n")
    with pytest.raises(backlog.BacklogError, match="twice"):
        backlog.parse("== TEST: Test\nSame | b | c | d | S | e | P1 | f | I\nsame | b | c | d | S | e | P1 | f | I\n")


def test_empty_dependencies_and_security_take_the_category_defaults() -> None:
    (category,) = backlog.parse("== TEST: Test\ndeps: the default\nsecurity: none\na | b | c |  | S |  | P1 | f | I\n")
    (feature,) = category.features
    assert feature.dependencies == "the default" and feature.security == "none"
