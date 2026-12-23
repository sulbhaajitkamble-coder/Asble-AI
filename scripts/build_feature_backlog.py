"""Build docs/FEATURE_BACKLOG.md from docs/backlog/features.txt.

    python scripts/build_feature_backlog.py           # write the document
    python scripts/build_feature_backlog.py --check   # exit 1 if the document is out of date

The data file holds one feature per line; its header explains the format.  This script changes
nothing in the product: the backlog is a plan, and each feature's status says what exists today.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "backlog" / "features.txt"
OUTPUT = ROOT / "docs" / "FEATURE_BACKLOG.md"

STATUSES = {
    "I": "IMPLEMENTED",
    "P": "PARTIALLY IMPLEMENTED",
    "IO": "INTERFACE ONLY",
    "N": "NOT IMPLEMENTED",
    "E": "EXPERIMENTAL",
}
PRIORITIES = {
    "P0": "needed before relying on the platform",
    "P1": "next",
    "P2": "later",
    "P3": "an idea, to be decided",
}
COMPLEXITIES = {
    "S": "small: hours to a day",
    "M": "medium: a few days",
    "L": "large: a week or more",
    "XL": "very large: several weeks, or outside help",
}
FIELDS = ("name", "purpose", "benefit", "dependencies", "complexity", "security", "priority",
          "acceptance", "status")


class BacklogError(ValueError):
    """The data file is malformed; the message names the line."""


@dataclass(frozen=True)
class Feature:
    id: str
    category: str
    name: str
    purpose: str
    benefit: str
    dependencies: str
    complexity: str
    security: str
    priority: str
    acceptance: str
    status: str


@dataclass
class Category:
    code: str
    title: str
    dependencies: str = ""
    security: str = ""
    features: list[Feature] = field(default_factory=list)


def parse(text: str) -> list[Category]:
    """Read the data file's text into categories of features, checking every field."""
    categories: list[Category] = []
    names: set[str] = set()
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("== "):
            code, colon, title = line[3:].partition(":")
            code, title = code.strip(), title.strip()
            if not colon or not code.isalpha() or not code.isupper() or not title:
                raise BacklogError(f"line {number}: a category is written '== CODE: Title'")
            if any(c.code == code for c in categories):
                raise BacklogError(f"line {number}: category {code} appears twice")
            categories.append(Category(code, title))
            continue
        if not categories:
            raise BacklogError(f"line {number}: a feature before the first category")
        category = categories[-1]
        if line.startswith("deps:"):
            category.dependencies = line[len("deps:"):].strip()
            continue
        if line.startswith("security:"):
            category.security = line[len("security:"):].strip()
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != len(FIELDS):
            raise BacklogError(f"line {number}: {len(parts)} fields, expected {len(FIELDS)} separated by '|' "
                               "(a field cannot contain '|')")
        name, purpose, benefit, deps, complexity, security, priority, acceptance, status = parts
        deps = deps or category.dependencies
        security = security or category.security
        values = {"name": name, "purpose": purpose, "benefit": benefit, "dependencies": deps,
                  "security": security, "acceptance": acceptance}
        empty = [key for key, value in values.items() if not value]
        if empty:
            raise BacklogError(f"line {number}: empty {', '.join(empty)} (and no category default)")
        if complexity not in COMPLEXITIES:
            raise BacklogError(f"line {number}: complexity {complexity!r} is not one of {', '.join(COMPLEXITIES)}")
        if priority not in PRIORITIES:
            raise BacklogError(f"line {number}: priority {priority!r} is not one of {', '.join(PRIORITIES)}")
        if status not in STATUSES:
            raise BacklogError(f"line {number}: status {status!r} is not one of {', '.join(STATUSES)}")
        if name.lower() in names:
            raise BacklogError(f"line {number}: the feature name {name!r} is used twice")
        names.add(name.lower())
        category.features.append(Feature(
            id=f"{category.code}-{len(category.features) + 1:03d}", category=category.title, name=name,
            purpose=purpose, benefit=benefit, dependencies=deps, complexity=complexity, security=security,
            priority=priority, acceptance=acceptance, status=STATUSES[status]))
    return categories


def _anchor(number: int, title: str) -> str:
    slug = "".join(ch if ch.isalnum() else "-" for ch in f"{number} {title}".lower())
    return "-".join(part for part in slug.split("-") if part)


def render(categories: list[Category]) -> str:
    """The Markdown document, the same for the same data."""
    features = [f for c in categories for f in c.features]
    labels = list(STATUSES.values())
    by_status = Counter(f.status for f in features)
    by_priority = Counter(f.priority for f in features)
    out = [
        "# Feature backlog",
        "",
        "<!-- Generated by scripts/build_feature_backlog.py from docs/backlog/features.txt. Edit those, "
        "then run the script; tests/docs/test_feature_backlog.py checks that this file is current. -->",
        "",
        f"The plan for ASBLE AI: **{len(features)} features in {len(categories)} categories**. Each one says "
        "what it is for, why it helps, what it depends on, how large it is, what it means for security, how "
        "urgent it is, when it counts as done, and its status today.",
        "",
        "The status uses the labels of [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md), which has the "
        "details and the tests behind them. Features that already exist are listed too, so that the plan is "
        f"complete: {by_status['IMPLEMENTED']} are IMPLEMENTED, {by_status['PARTIALLY IMPLEMENTED']} PARTIALLY "
        f"IMPLEMENTED, {by_status['EXPERIMENTAL']} EXPERIMENTAL, {by_status['INTERFACE ONLY']} INTERFACE ONLY "
        f"and {by_status['NOT IMPLEMENTED']} NOT IMPLEMENTED. The ones that are not done are a backlog, not a "
        "promise and not a description of the product. None of them is added to the `asble` commands as an "
        "empty menu; a command appears only when it works. Items that train models, download data or spend "
        "money still need the owner's approval when their turn comes.",
        "",
        "Priority: " + "; ".join(f"**{key}** {value}" for key, value in PRIORITIES.items()) + ".",
        "Complexity: " + "; ".join(f"**{key}** {value}" for key, value in COMPLEXITIES.items()) + ".",
        "",
        "## Summary",
        "",
        "| # | Category | Features | " + " | ".join(labels) + " |",
        "|---:|---|---:|" + "---:|" * len(labels),
    ]
    for number, category in enumerate(categories, 1):
        counts = Counter(f.status for f in category.features)
        out.append(f"| {number} | [{category.title}](#{_anchor(number, category.title)}) | {len(category.features)} | "
                   + " | ".join(str(counts.get(label, 0)) for label in labels) + " |")
    out.append("| | **All** | **" + str(len(features)) + "** | "
               + " | ".join(f"**{by_status.get(label, 0)}**" for label in labels) + " |")
    out += ["", "By priority: " + ", ".join(f"{key} {by_priority.get(key, 0)}" for key in PRIORITIES) + ".", ""]
    for number, category in enumerate(categories, 1):
        out += [f"## {number}. {category.title}", ""]
        for f in category.features:
            out += [
                f"- **{f.id} {f.name}**: {f.status} · {f.priority} · complexity {f.complexity}",
                f"  - Purpose: {f.purpose}",
                f"  - Benefit: {f.benefit}",
                f"  - Depends on: {f.dependencies}",
                f"  - Security: {f.security}",
                f"  - Done when: {f.acceptance}",
            ]
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only check that the document is current")
    args = parser.parse_args(argv)
    try:
        categories = parse(DATA.read_text(encoding="utf-8"))
    except BacklogError as exc:
        print(f"{DATA.relative_to(ROOT)}: {exc}", file=sys.stderr)
        return 2
    document = render(categories)
    current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
    count = sum(len(c.features) for c in categories)
    if args.check:
        if current != document:
            print(f"{OUTPUT.relative_to(ROOT)} is out of date: run python scripts/build_feature_backlog.py",
                  file=sys.stderr)
            return 1
        print(f"{OUTPUT.relative_to(ROOT)} is current ({count} features in {len(categories)} categories)")
        return 0
    OUTPUT.write_text(document, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)}: {count} features in {len(categories)} categories")
    return 0


if __name__ == "__main__":
    sys.exit(main())
