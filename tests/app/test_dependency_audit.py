"""``asble security deps``: installed packages checked against PyPI's known vulnerabilities.

PyPI is answered by a fake here, in the form its JSON API uses (``vulnerabilities`` with OSV
ids, aliases, fixed versions and a withdrawn date); no request leaves the test."""

from __future__ import annotations

import json
from typing import Any

import pytest

from foundation_model.services import depaudit
from foundation_model.services.depaudit import PYPI, audit_packages, installed_packages, parse_package
from foundation_model.services.paths import PlatformError

ADVISORY = {"id": "PYSEC-2021-66", "aliases": ["CVE-2020-28493", "GHSA-g3rq-g295-4j3m"], "fixed_in": ["2.11.3"],
            "details": "ReDoS in the urlize filter.", "summary": None,
            "link": "https://osv.dev/vulnerability/PYSEC-2021-66", "source": "osv", "withdrawn": None}


def _pypi(answers: dict[str, Any]) -> tuple[Any, list[str]]:
    asked: list[str] = []

    def fetch(url: str, timeout: float) -> dict[str, Any] | None:
        asked.append(url)
        answer = answers[url]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return fetch, asked


def test_package_specs_are_name_and_exact_version() -> None:
    assert parse_package("Jinja2==2.11.0") == ("jinja2", "2.11.0")
    assert parse_package(" zope.interface == 6.1 ") == ("zope-interface", "6.1")
    for bad in ("jinja2", "jinja2>=2.0", "==1.0", "a b==1.0", "jinja2==", "jinja2==1.0; rm -rf /"):
        with pytest.raises(PlatformError, match="NAME==VERSION"):
            parse_package(bad)


def test_known_advisories_are_reported_and_withdrawn_or_ignored_ones_left_out() -> None:
    withdrawn = dict(ADVISORY, id="PYSEC-2000-1", aliases=[], withdrawn="2021-01-01T00:00:00Z")
    second = dict(ADVISORY, id="GHSA-h5c8-rqwp-cp95", aliases=["CVE-2024-22195"], fixed_in=["3.1.3"],
                  details="", summary="XSS in the xmlattr filter")
    long = dict(ADVISORY, id="GHSA-long", aliases=[], details="### Summary\n\nThe **xmlattr** filter " + "a" * 300)
    fetch, asked = _pypi({
        f"{PYPI}/jinja2/2.11.0/json": {"info": {}, "vulnerabilities": [ADVISORY, withdrawn, second]},
        f"{PYPI}/numpy/2.2.0/json": {"info": {}, "vulnerabilities": []},
        f"{PYPI}/markupsafe/1.0/json": {"info": {}, "vulnerabilities": [long]},
        f"{PYPI}/ghost-package/1.0/json": None,
        f"{PYPI}/flaky/0.1/json": PlatformError("PyPI answered HTTP 503"),
    })
    report = audit_packages([("Jinja2", "2.11.0"), ("numpy", "2.2.0"), ("ghost_package", "1.0"), ("flaky", "0.1")],
                            local=[("foundation-model", "0.1.0")], ignore=["cve-2024-22195"], fetch=fetch)
    assert sorted(asked) == sorted([f"{PYPI}/jinja2/2.11.0/json", f"{PYPI}/numpy/2.2.0/json",
                                    f"{PYPI}/ghost-package/1.0/json", f"{PYPI}/flaky/0.1/json"])
    assert report.checked == 3 and report.advisories == 1
    assert report.vulnerable == [{"name": "jinja2", "version": "2.11.0", "vulnerabilities": [
        {"id": "PYSEC-2021-66", "aliases": ["CVE-2020-28493", "GHSA-g3rq-g295-4j3m"], "fixed_in": ["2.11.3"],
         "summary": "ReDoS in the urlize filter.", "link": "https://osv.dev/vulnerability/PYSEC-2021-66"}]}]
    assert report.ignored == [{"name": "jinja2", "version": "2.11.0", "id": "GHSA-h5c8-rqwp-cp95"}]
    assert report.not_on_pypi == [{"name": "ghost-package", "version": "1.0"}]
    assert report.errors == [{"name": "flaky", "version": "0.1", "error": "PyPI answered HTTP 503"}]
    assert report.local == [{"name": "foundation-model", "version": "0.1.0"}]
    assert report.exit_code() == 1 and report.to_dict()["source"] == PYPI
    clean = audit_packages([("numpy", "2.2.0")], fetch=fetch)
    assert (clean.checked, clean.vulnerable, clean.exit_code()) == (1, [], 0)
    summary = audit_packages([("MarkupSafe", "1.0")], fetch=fetch).vulnerable[0]["vulnerabilities"][0]["summary"]
    assert summary.startswith("The xmlattr filter aaa") and len(summary) == 200 and summary.endswith("\u2026")
    unchecked = audit_packages([("flaky", "0.1")], fetch=fetch)
    assert unchecked.exit_code() == 2  # nothing known, but the answer is incomplete


class _Dist:
    def __init__(self, name: str, version: str, direct_url: str | None = None) -> None:
        self.metadata = {"Name": name}
        self.version = version
        self._direct_url = direct_url

    def read_text(self, filename: str) -> str | None:
        return self._direct_url if filename == "direct_url.json" else None


def test_packages_not_installed_from_an_index_are_not_looked_up(monkeypatch: pytest.MonkeyPatch) -> None:
    dists = [_Dist("PyYAML", "6.0.2"), _Dist("foundation-model", "0.1.0", '{"url": "file:///src", "dir_info": {}}'),
             _Dist("from-git", "0.3", '{"url": "https://github.com/x/y", "vcs_info": {"vcs": "git"}}'),
             _Dist("numpy", "2.2.0"), _Dist("numpy", "1.26.0"), _Dist("", "1.0")]
    monkeypatch.setattr(depaudit.metadata, "distributions", lambda: dists)
    index, direct = installed_packages()
    assert index == [("numpy", "2.2.0"), ("pyyaml", "6.0.2")]  # the first copy found on the path wins
    assert direct == [("foundation-model", "0.1.0"), ("from-git", "0.3")]


def test_the_command_reports_and_exits_by_what_it_found(monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    from foundation_model.app.groups import dispatch

    fetch, asked = _pypi({f"{PYPI}/jinja2/2.11.0/json": {"vulnerabilities": [ADVISORY]},
                          f"{PYPI}/jinja2/3.1.6/json": {"vulnerabilities": []}})
    monkeypatch.setattr(depaudit, "fetch_json", fetch)
    assert dispatch(["security", "deps", "--package", "jinja2==2.11.0"]) == 1
    captured = capsys.readouterr()
    assert "only their names and versions are sent" in captured.err
    assert "VULNERABLE   jinja2 2.11.0" in captured.out and "PYSEC-2021-66, CVE-2020-28493" in captured.out
    assert "fixed in 2.11.3" in captured.out and "1 known advisory(ies) in 1 package(s)" in captured.out
    assert dispatch(["security", "deps", "--package", "jinja2==2.11.0", "--ignore", "CVE-2020-28493",
                     "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["vulnerable"] == [] and data["ignored"][0]["id"] == "PYSEC-2021-66"
    assert dispatch(["security", "deps", "--package", "jinja2==3.1.6"]) == 0
    assert "1 package(s) checked against PyPI: no known vulnerabilities" in capsys.readouterr().out
    assert dispatch(["security", "deps", "--package", "jinja2>=3"]) == 1
    assert "NAME==VERSION" in capsys.readouterr().err
    assert dispatch(["security", "deps", "--package", "jinja2==3.1.6", "--timeout", "0"]) == 1
    assert len(asked) == 3  # the refused commands asked nothing
