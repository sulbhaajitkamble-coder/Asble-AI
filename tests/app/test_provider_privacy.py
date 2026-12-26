"""Each provider's data-use policy is shown before external routing is turned on (backlog: privacy
notice for providers).  Nothing here reaches a provider: the commands only read and write settings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.providers import (
    HF_DATA_USE,
    HF_PRIVACY_URL,
    ProviderStore,
    check_data_use,
    check_privacy_url,
)
from foundation_model.services.router import RouterStore


def _run(home: Home, capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = dispatch([*argv, "--home", str(home.root)])
    out, err = capsys.readouterr()
    return code, out, err


def test_turning_routing_on_shows_what_each_provider_says_first(tmp_path: Path,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    assert _run(home, capsys, "providers", "add", "office", "--url", "https://llm.example.org/v1", "--free",
                "--privacy-url", "https://llm.example.org/privacy",
                "--data-use", "keeps prompts 7 days, never trains on them")[0] == 0
    assert _run(home, capsys, "providers", "add", "spare", "--url", "https://spare.example.org/v1")[0] == 0
    assert _run(home, capsys, "providers", "add", "old", "--url", "https://old.example.org/v1", "--disable")[0] == 0
    code, out, _ = _run(home, capsys, "router", "external", "on")
    assert code == 0 and RouterStore(home).policy().external_enabled is True
    notice, switched = out.split("external routing is on.", 1)
    assert f"hf (router.huggingface.co), billed, price not set:\n  policy: {HF_PRIVACY_URL}\n  {HF_DATA_USE}" in notice
    assert ("office (llm.example.org), free (your own endpoint):\n  policy: https://llm.example.org/privacy\n"
            "  keeps prompts 7 days, never trains on them") in notice
    assert "spare (spare.example.org), billed, price not set:\n  no policy link recorded: add one with asble " \
           "providers add spare --privacy-url URL" in notice
    assert "old (" not in notice  # a disabled provider is sent nothing
    assert "the providers' own statements, which Asble cannot check" in notice
    assert "To turn it off again: asble router external off" in switched
    listed = {p["name"]: p for p in json.loads(_run(home, capsys, "providers", "list", "--json")[1])}
    assert listed["office"]["privacy_url"] == "https://llm.example.org/privacy" and listed["spare"]["privacy_url"] is None
    assert "not recorded" in _run(home, capsys, "providers", "list")[1]
    code, out, _ = _run(home, capsys, "router", "external", "off")
    assert code == 0 and "policy" not in out and RouterStore(home).policy().external_enabled is False


def test_policy_links_and_notes_are_checked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    code, _, err = _run(home, capsys, "providers", "add", "office", "--url", "https://llm.example.org/v1",
                        "--privacy-url", "http://llm.example.org/privacy")
    assert code == 1 and "a privacy policy link is an https:// address" in err
    assert check_privacy_url(" https://llm.example.org/privacy ") == "https://llm.example.org/privacy"
    for bad in ("ftp://llm.example.org/p", "https://user:pw@llm.example.org/p", "https:///p"):
        with pytest.raises(PlatformError):
            check_privacy_url(bad)
    assert check_data_use("keeps   prompts\n7 days") == "keeps prompts 7 days"
    for bad in ("", "x" * 401, "keeps \x1b[31mnothing\x1b[0m"):
        with pytest.raises(PlatformError):
            check_data_use(bad)


def test_hugging_faces_own_statement_is_not_frozen_into_the_settings(tmp_path: Path,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    assert _run(home, capsys, "providers", "add", "hf", "--price-in", "0.2", "--price-out", "0.6")[0] == 0
    stored = json.loads(home.providers_path.read_text(encoding="utf-8"))["providers"]["hf"]
    assert "privacy_url" not in stored and "data_use" not in stored  # a later release can update them
    hf = ProviderStore(home).get("hf")
    assert hf.price_in_per_mtok == 0.2 and hf.privacy_url == HF_PRIVACY_URL and hf.data_use == HF_DATA_USE
    assert _run(home, capsys, "providers", "add", "hf", "--data-use", "my own reading of it")[0] == 0
    assert ProviderStore(home).get("hf").data_use == "my own reading of it"  # the owner's own note is kept
