"""``asble security deps``: installed Python packages with known vulnerabilities.

For each package installed in this Python environment, PyPI's JSON API
(``https://pypi.org/pypi/<name>/<version>/json``) is asked which advisories it knows for that
release: its ``vulnerabilities`` field, taken from the OSV database.  Only package names and
versions are sent, only to pypi.org, and only when the owner runs the command.

Packages installed straight from a folder, a file or a URL (PEP 610: this project itself, an
editable install, a Git checkout) are not looked up: they did not come from PyPI, which could
hold an unrelated project of the same name.  A package PyPI does not
know is reported as such.  Advisories that PyPI marks withdrawn are left out, and the owner can
leave out others by id (``--ignore``) once they have decided that one does not apply.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

from foundation_model.services.paths import PlatformError

__all__ = ["PYPI", "DependencyAudit", "audit_packages", "installed_packages", "parse_package"]

PYPI = "https://pypi.org/pypi"
USER_AGENT = "asble-dependency-audit"
_NAME = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+!_-]*$")

Fetch = Callable[[str, float], "dict[str, Any] | None"]


def canonical(name: str) -> str:
    """PEP 503 normalised name: ``Foo_Bar.baz`` -> ``foo-bar-baz``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_package(spec: str) -> tuple[str, str]:
    """``name==version`` -> ``(name, version)``; anything else raises PlatformError."""
    name, sep, version = spec.partition("==")
    name, version = name.strip(), version.strip()
    if not sep or not _NAME.match(name) or not _VERSION.match(version):
        raise PlatformError(f"expected NAME==VERSION, not {spec!r}")
    return canonical(name), version


def _direct(dist: metadata.Distribution) -> bool:
    """Installed straight from a folder, a file or a URL rather than from an index: pip writes
    ``direct_url.json`` (PEP 610) for exactly those installs."""
    return dist.read_text("direct_url.json") is not None


def installed_packages() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(from an index, direct)`` lists of ``(name, version)`` for this Python environment."""
    index: dict[str, str] = {}
    direct: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        if not name or not dist.version:
            continue
        (direct if _direct(dist) else index).setdefault(canonical(name), dist.version)
    for name in direct:
        index.pop(name, None)
    return sorted(index.items()), sorted(direct.items())


def fetch_json(url: str, timeout: float) -> dict[str, Any] | None:
    """GET a PyPI JSON document; None when PyPI does not know the package or version (404)."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # a fixed https://pypi.org URL
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise PlatformError(f"PyPI answered HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise PlatformError(f"no usable answer from PyPI: {exc}") from exc
    if not isinstance(data, dict):
        raise PlatformError("PyPI's answer is not a JSON object")
    return data


@dataclass
class DependencyAudit:
    checked: int = 0
    vulnerable: list[dict[str, Any]] = field(default_factory=list)
    not_on_pypi: list[dict[str, str]] = field(default_factory=list)
    local: list[dict[str, str]] = field(default_factory=list)
    ignored: list[dict[str, str]] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)

    @property
    def advisories(self) -> int:
        return sum(len(p["vulnerabilities"]) for p in self.vulnerable)

    def exit_code(self) -> int:
        """0: nothing known; 1: known vulnerabilities; 2: some packages could not be checked."""
        return 1 if self.vulnerable else (2 if self.errors else 0)

    def to_dict(self) -> dict[str, Any]:
        return {"source": PYPI, "checked": self.checked, "advisories": self.advisories,
                "vulnerable": self.vulnerable, "not_on_pypi": self.not_on_pypi, "local": self.local,
                "ignored": self.ignored, "errors": self.errors}


def _summary(item: dict[str, Any], limit: int = 200) -> str:
    """One line from an advisory's summary or details (Markdown headings and emphasis removed)."""
    text = str(item.get("summary") or item.get("details") or "")
    lines = [line.strip() for line in text.splitlines()]
    text = " ".join(" ".join(line for line in lines if line and not line.startswith("#")).split()).replace("**", "")
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "\u2026"


def _advisories(data: dict[str, Any]) -> list[dict[str, Any]]:
    found = []
    for item in data.get("vulnerabilities") or ():
        if not isinstance(item, dict) or item.get("withdrawn") or not item.get("id"):
            continue
        found.append({"id": str(item["id"]), "aliases": [str(a) for a in item.get("aliases") or ()],
                      "fixed_in": [str(v) for v in item.get("fixed_in") or ()],
                      "summary": _summary(item),
                      "link": str(item.get("link") or "")})
    return found


def audit_packages(packages: Iterable[tuple[str, str]], *, local: Sequence[tuple[str, str]] = (),
                   ignore: Sequence[str] = (), fetch: Fetch | None = None, timeout: float = 15.0,
                   workers: int = 8) -> DependencyAudit:
    """Ask PyPI about each ``(name, version)``; ``ignore`` holds advisory ids or aliases to leave out."""
    fetch = fetch or fetch_json
    wanted = sorted({(canonical(n), v) for n, v in packages})
    skip = {i.strip().upper() for i in ignore if i.strip()}
    report = DependencyAudit(local=[{"name": n, "version": v} for n, v in local])

    def look(item: tuple[str, str]) -> tuple[tuple[str, str], dict[str, Any] | None, str]:
        name, version = item
        url = f"{PYPI}/{urllib.parse.quote(name)}/{urllib.parse.quote(version)}/json"
        try:
            return item, fetch(url, timeout), ""
        except PlatformError as exc:
            return item, None, str(exc)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        answers = list(pool.map(look, wanted))
    for (name, version), data, error in answers:
        if error:
            report.errors.append({"name": name, "version": version, "error": error})
            continue
        report.checked += 1
        if data is None:
            report.not_on_pypi.append({"name": name, "version": version})
            continue
        kept = []
        for advisory in _advisories(data):
            if {advisory["id"].upper(), *(a.upper() for a in advisory["aliases"])} & skip:
                report.ignored.append({"name": name, "version": version, "id": advisory["id"]})
            else:
                kept.append(advisory)
        if kept:
            report.vulnerable.append({"name": name, "version": version, "vulnerabilities": kept})
    return report
