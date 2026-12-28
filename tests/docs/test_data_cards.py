"""docs/data_cards: the index lists every card, and each committed card has its checks."""

from __future__ import annotations

import re
from pathlib import Path

CARDS = Path(__file__).resolve().parents[2] / "docs" / "data_cards"


def _cards() -> list[Path]:
    return sorted(p for p in CARDS.glob("*.md") if p.name != "README.md")


def test_the_index_links_every_card_and_nothing_else():
    index = (CARDS / "README.md").read_text(encoding="utf-8")
    links = set(re.findall(r"\]\(([^)#]+\.md)\)", index))
    assert _cards() and links == {p.name for p in _cards()}


def test_every_card_has_its_sections_and_matched_its_files():
    for card in _cards():
        text = card.read_text(encoding="utf-8")
        assert text.startswith("# Data card: "), card.name
        for heading in ("## Summary", "## Files", "## Contents", "## Problems"):
            assert f"\n{heading}\n" in text, (card.name, heading)
        # A card committed here was made from files that matched their manifest, with nothing flagged.
        assert "| Files match the SHA-256 in the manifest | yes |" in text, card.name
        assert re.search(r"the automatic scan flagged 0 of [\d,]+ records", text), card.name
