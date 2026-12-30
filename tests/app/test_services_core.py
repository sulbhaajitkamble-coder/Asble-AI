"""The server's building blocks: keys, usage, audit, rate limits, profiles, providers, router, manager.

Models here are the suite's tiny random-weight imports: they test the plumbing, never answers."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest

from foundation_model.services.audit import AuditLog, redact
from foundation_model.services.keys import KeyStore, hash_key, looks_like_key
from foundation_model.services.paths import Home, PlatformError, read_json, read_secret, write_json, write_secret
from foundation_model.services.profiles import BUILTIN, ProfileStore, parse_ref
from foundation_model.services.providers import (
    HF_ROUTER,
    OpenAICompatibleClient,
    ProviderConfig,
    ProviderError,
    ProviderStore,
    check_base_url,
    estimate_cost,
)
from foundation_model.services.ratelimit import RateLimiter
from foundation_model.services.router import Router, RouterStore, classify, kill_switch_active
from foundation_model.services.usage import UsageLedger, UsageRecord


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


# ---------------------------------------------------------------------------------- files
def test_state_files_are_private_and_json_errors_are_loud(tmp_path: Path) -> None:
    path = tmp_path / "state" / "x.json"
    write_json(path, {"a": 1}, private=True)
    assert read_json(path) == {"a": 1}
    if os.name == "posix":
        assert _mode(path) == 0o600
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(PlatformError, match="not valid JSON"):
        read_json(path)  # a broken policy file must never silently fall back to defaults
    assert read_json(tmp_path / "missing.json", {"d": 1}) == {"d": 1}


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_secrets_refuse_files_others_can_read(tmp_path: Path) -> None:
    secret = tmp_path / "credentials" / "t.secret"
    write_secret(secret, "s3cret-value")
    assert _mode(secret) == 0o600 and read_secret(secret) == "s3cret-value"
    os.chmod(secret, 0o644)
    with pytest.raises(PlatformError, match="read by other users"):
        read_secret(secret)


# ---------------------------------------------------------------------------------- keys
def test_keys_are_hashed_shown_once_verified_and_revoked(tmp_path: Path) -> None:
    keys = KeyStore(tmp_path / "server" / "keys.json")
    record, token = keys.create("laptop", ["chat"])
    assert looks_like_key(token) and token.startswith("asb_")
    stored = (tmp_path / "server" / "keys.json").read_text(encoding="utf-8")
    assert token not in stored and hash_key(token) in stored  # only the hash is kept
    if os.name == "posix":
        assert _mode(tmp_path / "server" / "keys.json") == 0o600
    assert "sha256" not in record.public()
    assert keys.verify(token) == record
    assert keys.verify(token[:-1] + ("A" if token[-1] != "A" else "B")) is None
    assert keys.verify("") is None and keys.verify("x" * 500) is None
    with pytest.raises(PlatformError, match="exists"):
        keys.create("laptop")
    admin, admin_token = keys.create("owner", ["admin"])
    assert admin.allows("chat") and admin.allows("admin") and not record.allows("admin")
    keys.revoke("laptop")
    assert keys.verify(token) is None and keys.verify(admin_token) == admin
    keys.create("laptop")  # the name is free again once revoked
    with pytest.raises(PlatformError):
        keys.create("bad name!")
    with pytest.raises(PlatformError):
        keys.create("x", ["root"])


# ---------------------------------------------------------------------------------- usage and audit
def test_usage_ledger_sums_by_month_key_and_location(tmp_path: Path) -> None:
    ledger = UsageLedger(tmp_path / "usage")
    ledger.record(UsageRecord(request_id="r1", key="a", model="m", location="vps", status=200, prompt_tokens=10,
                              completion_tokens=5))
    ledger.record(UsageRecord(request_id="r2", key="b", model="hf-x", location="external", status=200,
                              prompt_tokens=100, completion_tokens=50, cost_usd=0.002, provider="hf"))
    assert ledger.spent_usd() == pytest.approx(0.002)
    summary = ledger.summary()
    assert summary["requests"] == 2 and summary["by_location"]["external"]["cost_usd"] == pytest.approx(0.002)
    assert ledger.summary(key="a")["requests"] == 1
    files = list((tmp_path / "usage").glob("*.jsonl"))
    assert len(files) == 1 and (os.name != "posix" or _mode(files[0]) == 0o600)


def test_audit_log_never_records_secrets_or_conversations(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.event("auth_failed", client="127.0.0.1", token="asb_secret", content="hello there", messages=["x"],
              authorization="Bearer y", model="m")
    text = (tmp_path / "audit" / "audit.jsonl").read_text(encoding="utf-8")
    assert "asb_secret" not in text and "hello there" not in text and "Bearer y" not in text
    event = log.tail(1)[0]
    assert event["event"] == "auth_failed" and event["model"] == "m"
    assert redact({"prompt": "p", "ok": 1}) == {"ok": 1}


def test_rate_limiter_refills_over_time() -> None:
    now = [0.0]
    limiter = RateLimiter(60, burst=2, clock=lambda: now[0])
    assert limiter.take("k") == 0 and limiter.take("k") == 0
    wait = limiter.take("k")
    assert wait == pytest.approx(1.0) and limiter.blocked("k") > 0
    assert limiter.take("other") == 0  # buckets are per key
    now[0] += 1.0
    assert limiter.blocked("k") == 0 and limiter.take("k") == 0


# ---------------------------------------------------------------------------------- profiles
def test_builtin_profiles_and_selection(home: Home) -> None:
    profiles = ProfileStore(home)
    assert list(profiles.all())[:3] == ["light", "pro", "max"]
    assert profiles.selected_name() == "pro"
    assert profiles.get("asble-max").model == BUILTIN["max"].model
    profiles.use("light")
    assert profiles.selected().name == "light"
    changed = profiles.configure("light", context=4096, max_new_tokens=256)
    assert changed.context == 4096 and profiles.get("light").max_new_tokens == 256
    profiles.delete("light")  # a built-in profile goes back to its defaults
    assert profiles.get("light") == BUILTIN["light"]
    custom = profiles.create("notes", "qwen2.5-0.5b", title="Notes", fallbacks=["qwen3-0.6b"])
    assert custom.fallbacks == ("qwen3-0.6b",) and "notes" in profiles.all()
    with pytest.raises(PlatformError, match="exists"):
        profiles.create("notes", "qwen3-0.6b")
    with pytest.raises(PlatformError):
        profiles.create("Bad Name", "qwen3-0.6b")
    with pytest.raises(PlatformError, match="not a catalog model"):
        profiles.configure("pro", model="gpt-9")
    with pytest.raises(PlatformError, match="models on the server"):
        profiles.configure("pro", fallbacks=["hf:org/model"])  # external models go in external only


def test_model_references() -> None:
    assert parse_ref("medium") == ("catalog", "qwen2.5-1.5b")
    assert parse_ref("hf:Qwen/Qwen3-8B:novita") == ("hf", "Qwen/Qwen3-8B:novita")
    assert parse_ref("endpoint:office/qwen") == ("endpoint", "office/qwen")
    for bad in ("hf:noslash", "path:relative/dir", "unknown-model", "endpoint:"):
        with pytest.raises(PlatformError):
            parse_ref(bad)


# ---------------------------------------------------------------------------------- providers
def test_provider_urls_tokens_and_costs(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    assert check_base_url("https://api.example.org/v1/") == "https://api.example.org/v1"
    assert check_base_url("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080/v1"
    for bad in ("http://api.example.org/v1", "https://user:pw@example.org", "ftp://x"):
        with pytest.raises(PlatformError):
            check_base_url(bad)
    providers = ProviderStore(home)
    hf = providers.get("hf")
    assert hf.base_url == HF_ROUTER and hf.billable and providers.token(hf) is None
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    assert providers.token(hf) == "hf_from_env"
    assert "hf_from_env" not in json.dumps(hf.public(True))
    providers.save(ProviderConfig(name="office", base_url="https://llm.example.org/v1", default_model="m",
                                  price_in_per_mtok=1.0, price_out_per_mtok=2.0, token_env=None))
    providers.set_token("office", "tok-123")
    office = providers.get("office")
    assert providers.token(office) == "tok-123"
    assert estimate_cost(office, 1_000_000, 500_000) == pytest.approx(2.0)
    assert estimate_cost(hf, 10, 10) is None  # unknown prices stay unknown
    with pytest.raises(PlatformError):
        providers.save(ProviderConfig(name="x", base_url="https://e.org", headers={"Authorization": "a"}))
    providers.remove("office")
    with pytest.raises(PlatformError):
        providers.get("office")


def _mock_provider(handler: Any) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def test_openai_compatible_client_chat_stream_and_errors() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        if body.get("model") == "denied":
            return httpx.Response(401, json={"error": {"message": "bad token"}})
        if body.get("stream"):
            chunks = [{"choices": [{"delta": {"content": "Hel"}}]}, {"choices": [{"delta": {"content": "lo"}}]},
                      {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}]
            text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Hi"}}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    config = ProviderConfig(name="t", base_url="https://llm.example.org/v1")
    client = OpenAICompatibleClient(config, "tok-xyz", transport=_mock_provider(handler))
    assert client.chat({"model": "m", "messages": []})["choices"][0]["message"]["content"] == "Hi"
    assert seen[-1].headers["authorization"] == "Bearer tok-xyz" and seen[-1].url.host == "llm.example.org"
    chunks = list(client.stream_chat({"model": "m", "messages": []}))
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks if c["choices"]) == "Hello"
    with pytest.raises(ProviderError, match="token was refused"):
        client.chat({"model": "denied", "messages": []})


def test_a_local_provider_needs_no_certificate_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # http:// is allowed only for this machine and uses no TLS: an unreadable certificate setting must not stop it.
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "no-such-bundle.pem"))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    local = OpenAICompatibleClient(ProviderConfig(name="local", base_url="http://127.0.0.1:8080/v1"), None)
    local._client().close()
    remote = OpenAICompatibleClient(ProviderConfig(name="t", base_url="https://llm.example.org/v1"), "tok-xyz")
    with pytest.raises(ProviderError, match="cannot set up HTTPS"):
        remote._client()
    # Only plain http:// skips them: wss:// is TLS too, and providers.json is read back without check_base_url.
    tls = OpenAICompatibleClient(ProviderConfig(name="ws", base_url="wss://llm.example.org/v1"), "tok-xyz")
    with pytest.raises(ProviderError, match="cannot set up HTTPS"):
        tls._client()


# ---------------------------------------------------------------------------------- router
def test_task_rules_are_plain_keyword_rules() -> None:
    assert classify("```python\nprint(1)\n```")[0] == "code"
    assert classify("Why does my Python traceback say KeyError?")[0] == "code"
    assert classify("Solve x^2 = 4 step by step")[0] == "reasoning"
    task, rule = classify("Write a poem about rain")
    assert task == "chat" and "no code" in rule


def test_router_uses_the_profile_model_on_this_server(home: Home) -> None:
    decision = Router(home).decide(None, [{"role": "user", "content": "hello"}])
    assert decision.ok and decision.location == "server" and decision.model == "qwen2.5-1.5b"
    assert decision.profile == "pro" and not decision.fallback and decision.step == "profile"
    assert decision.adapter is False  # no adapter is installed in the test store
    public = decision.public(here="vps")
    assert public["location"] == "vps" and "installed" not in public


def test_router_falls_back_and_says_so(home: Home) -> None:
    ProfileStore(home).configure("pro", model="qwen3-0.6b", fallbacks=["qwen3-1.7b"])
    decision = Router(home).decide("asble-pro", [{"role": "user", "content": "hi"}])
    assert decision.ok and decision.model == "qwen3-1.7b" and decision.fallback
    assert any("not installed" in r for r in decision.reasons)
    assert any("not the first choice" in r for r in decision.reasons)


def test_a_named_model_is_never_swapped_silently(home: Home) -> None:
    decision = Router(home).decide("qwen3-8b", [{"role": "user", "content": "hi"}])
    assert not decision.ok and decision.status == 503
    assert "no other model was tried" in " ".join(decision.reasons)
    missing = Router(home).decide("asble-nope", [])
    assert not missing.ok and missing.status == 404


def test_router_refuses_a_model_that_does_not_fit(home: Home) -> None:
    router = Router(home, memory_check=lambda installed, context: (8 * 1024**3, 1 * 1024**3))
    decision = router.decide(None, [{"role": "user", "content": "hi"}])
    assert not decision.ok and "GiB is free" in " ".join(decision.reasons)


def test_code_questions_use_the_task_model_only_when_installed(home: Home) -> None:
    ProfileStore(home).configure("pro", task_models={"code": "qwen3-1.7b"})
    code = Router(home).decide(None, [{"role": "user", "content": "```js\nconsole.log(1)\n```"}])
    assert code.model == "qwen3-1.7b" and code.step == "task" and code.task == "code"
    chat = Router(home).decide(None, [{"role": "user", "content": "tell me a story"}])
    assert chat.model == "qwen2.5-1.5b" and chat.step == "profile"
    ProfileStore(home).configure("pro", task_models={"code": "qwen2.5-coder-1.5b"})  # not installed
    fallback = Router(home).decide(None, [{"role": "user", "content": "```js\nx\n```"}])
    assert fallback.model == "qwen2.5-1.5b" and any("not installed" in r for r in fallback.reasons)


def _external_profile(home: Home) -> None:
    ProfileStore(home).create("cloud", "qwen3-8b", external=["endpoint:office/big-model"])
    ProviderStore(home).save(ProviderConfig(name="office", base_url="https://llm.example.org/v1",
                                            price_in_per_mtok=1.0, price_out_per_mtok=1.0))


def test_external_routing_is_off_until_every_check_passes(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    _external_profile(home)
    messages = [{"role": "user", "content": "hi"}]
    router = Router(home)

    def reason() -> str:
        decision = router.decide("asble-cloud", messages, consent_external=True)
        assert not decision.ok
        return " ".join(decision.reasons)

    assert "external routing is off" in reason()  # the default
    RouterStore(home).update(external_enabled=True)
    assert "no token" in reason()
    ProviderStore(home).set_token("office", "tok")
    assert "monthly budget" in reason()  # the default budget is $0
    RouterStore(home).update(monthly_budget_usd=1.0)
    without_consent = router.decide("asble-cloud", messages, consent_external=False)
    assert not without_consent.ok and "did not allow" in " ".join(without_consent.reasons)
    decision = router.decide("asble-cloud", messages, consent_external=True)
    assert decision.ok and decision.location == "external" and decision.provider == "office"
    assert decision.model == "big-model" and decision.billable and decision.estimated_cost_usd is not None
    assert decision.fallback  # the profile's own model was not installed
    RouterStore(home).set_kill_switch(True)
    assert kill_switch_active(home) and "kill switch" in reason()
    RouterStore(home).set_kill_switch(False)
    monkeypatch.setenv("ASBLE_EXTERNAL_DISABLED", "1")
    assert "kill switch" in reason()
    monkeypatch.delenv("ASBLE_EXTERNAL_DISABLED")
    spent = Router(home, spent_usd=lambda: 0.9999)
    assert not spent.decide("asble-cloud", messages, consent_external=True).ok
    RouterStore(home).update(max_cost_per_request_usd=0.0000001)
    assert "per-request limit" in reason()


def test_unknown_prices_are_refused_by_default(home: Home) -> None:
    ProfileStore(home).create("hfp", "qwen3-8b", external=["hf:Qwen/Qwen3-8B"])
    RouterStore(home).update(external_enabled=True, monthly_budget_usd=5.0)
    os.environ["HF_TOKEN"] = "hf_test"
    try:
        decision = Router(home).decide("asble-hfp", [{"role": "user", "content": "x"}], consent_external=True)
        assert not decision.ok and "price" in " ".join(decision.reasons)
        RouterStore(home).update(allow_unknown_cost=True)
        allowed = Router(home).decide("asble-hfp", [{"role": "user", "content": "x"}], consent_external=True)
        assert allowed.ok and allowed.estimated_cost_usd is None and allowed.provider == "hf"
    finally:
        del os.environ["HF_TOKEN"]


def test_router_policy_rejects_bad_settings(home: Home) -> None:
    with pytest.raises(PlatformError):
        RouterStore(home).update(order=["profile", "profile"])
    with pytest.raises(PlatformError):
        RouterStore(home).update(monthly_budget_usd=-1)
    write_json(home.router_path, {"external_enabld": True})
    with pytest.raises(PlatformError, match="unknown"):
        RouterStore(home).policy()  # a misspelt setting is an error, not ignored


# ---------------------------------------------------------------------------------- manager
class _FakeRuntime:
    def __init__(self) -> None:
        self.max_seq_len = 2048


class _FakeModel:
    def __init__(self, name: str) -> None:
        self.name, self.adapter, self.precision, self.weights_bytes = name, None, "bf16", 1000
        self.runtime = _FakeRuntime()


def test_manager_holds_one_model_and_caps_the_context(tiny_store: Any) -> None:
    from foundation_model.services.manager import ModelManager, NotEnoughMemory

    loads: list[str] = []

    def loader(installed: Any, *, adapter: bool, context: int) -> _FakeModel:
        loads.append(installed.name)
        return _FakeModel(installed.name)

    manager = ModelManager(tiny_store, loader=loader)
    medium, think = tiny_store.get("qwen2.5-1.5b"), tiny_store.get("qwen3-1.7b")
    with manager.use(medium, adapter=False, context=8192) as model:
        assert model.name == "qwen2.5-1.5b" and model.runtime.max_seq_len == 2048  # never above the model's own
    with manager.use(medium, adapter=False, context=1024) as model:
        assert model.runtime.max_seq_len == 1024
    assert loads == ["qwen2.5-1.5b"]  # reused, not reloaded
    with manager.use(think, adapter=False, context=1024):
        pass
    assert loads == ["qwen2.5-1.5b", "qwen3-1.7b"] and manager.status()["model"] == "qwen3-1.7b"
    assert manager.unload() is True and manager.status()["loaded"] is False

    from foundation_model.app.system import Machine

    small = ModelManager(tiny_store, loader=loader, host=lambda: Machine(
        system="Linux", cpu="test", cores=1, memory_total=2 * 1024**3, memory_available=1024**2, features=[]))
    with pytest.raises(NotEnoughMemory), small.use(medium, adapter=False, context=1024):
        pass
