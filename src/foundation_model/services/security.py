"""``asble security audit``: checks of this installation's own settings, files and keys.

Every check reads local files only and changes nothing.  Each result is ``ok``, ``warn`` or
``fail``, with what was found and how to fix it.
"""

from __future__ import annotations

import datetime as _dt
import os
import stat
from pathlib import Path

from foundation_model.services.paths import Home, PlatformError

__all__ = ["audit"]

KEY_MAX_AGE_DAYS = 180
KEY_END_WARNING_DAYS = 7


def _check(name: str, status: str, detail: str, fix: str = "") -> dict[str, str]:
    return {"check": name, "status": status, "detail": detail, "fix": fix}


def _private(path: Path, *, directory: bool = False) -> bool:
    if os.name == "nt" or not path.exists():
        return True
    mode = stat.S_IMODE(path.stat().st_mode)
    return not mode & (stat.S_IRWXG | stat.S_IRWXO)


def audit(home: Home) -> list[dict[str, str]]:
    from foundation_model.services.api import load_settings
    from foundation_model.services.keys import KeyStore
    from foundation_model.services.router import RouterStore, kill_switch_active

    results: list[dict[str, str]] = []
    try:
        settings = load_settings(home)
    except PlatformError as exc:
        results.append(_check("server settings", "fail", str(exc), "fix or remove the settings file"))
        settings = None
    if settings is not None:
        if settings.is_loopback():
            results.append(_check("bind address", "ok", f"the server listens on {settings.host} only"))
        else:
            results.append(_check("bind address", "warn", f"the server listens on {settings.host}, beyond this machine",
                                  "use 127.0.0.1 with an SSH tunnel or a TLS reverse proxy"))
        if settings.trust_forwarded_for and not settings.is_loopback():
            results.append(_check("forwarded addresses", "fail", "X-Forwarded-For is trusted while the server is "
                                  "reachable directly, so clients can fake their address", "set trust_forwarded_for "
                                  "false, or bind to 127.0.0.1 behind the proxy"))
        results.append(_check("API documentation page", "warn" if settings.enable_docs else "ok",
                              "the /docs page is on" if settings.enable_docs else "the /docs page is off",
                              "asble server config --set enable_docs=false" if settings.enable_docs else ""))
        if settings.cors_origins:
            results.append(_check("browser access (CORS)", "warn", f"allowed origins: {', '.join(settings.cors_origins)}",
                                  "keep this to the web app's own origin"))
    keys = KeyStore(home.keys_path)
    try:
        active = keys.active()
    except PlatformError as exc:
        results.append(_check("API keys", "fail", str(exc)))
        active = []
    if not active:
        results.append(_check("API keys", "warn", "no active key: the server refuses to start without one",
                              "asble server keys create NAME --scope admin"))
    else:
        admins = [k for k in active if "admin" in k.scopes]
        results.append(_check("API keys", "ok", f"{len(active)} active ({len(admins)} with the admin scope)"))
        now = _dt.datetime.now(_dt.timezone.utc)
        old = []
        for record in active:
            try:
                created = _dt.datetime.strptime(record.created_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
            except ValueError:
                continue
            if (now - created).days > KEY_MAX_AGE_DAYS:
                old.append(record.name)
        if old:
            results.append(_check("key age", "warn", f"older than {KEY_MAX_AGE_DAYS} days: {', '.join(old)}",
                                  "replace each with: asble server keys rotate NAME"))
        soon = sorted((r.expires_at, r.name) for r in active
                      if r.expires_at and r.expires_at <= (now + _dt.timedelta(days=KEY_END_WARNING_DAYS))
                      .strftime("%Y-%m-%dT%H:%M:%SZ"))
        if soon:
            results.append(_check("key end dates", "warn", f"ending within {KEY_END_WARNING_DAYS} days: "
                                  + ", ".join(f"{name} ({when})" for when, name in soon),
                                  "renew with: asble server keys rotate NAME --expires 90d"))
    for label, path in (("key file", home.keys_path), ("credentials folder", home.credentials_dir)):
        if path.exists():
            ok = _private(path) and all(_private(p) for p in path.rglob("*")) if path.is_dir() else _private(path)
            results.append(_check(label, "ok" if ok else "fail", f"{path} is private to its owner" if ok else
                                  f"{path} can be read by other users", "" if ok else f"chmod -R go-rwx {path}"))
    try:
        policy = RouterStore(home).policy()
    except PlatformError as exc:
        results.append(_check("router policy", "fail", str(exc)))
        policy = None
    if policy is not None:
        if kill_switch_active(home):
            results.append(_check("external routing", "ok", "switched off by the kill switch"))
        elif not policy.external_enabled:
            results.append(_check("external routing", "ok", "off: every answer is written on this server"))
        else:
            consent = "each request must allow it" if policy.confirm_each_request else "no per-request consent"
            results.append(_check("external routing", "warn" if not policy.confirm_each_request else "ok",
                                  f"on, {consent}; budget ${policy.monthly_budget_usd:.2f} a month, at most "
                                  f"${policy.max_cost_per_request_usd:.4f} a request",
                                  "" if policy.confirm_each_request else "asble router set confirm_each_request=true"))
            if policy.allow_unknown_cost:
                results.append(_check("unknown prices", "warn", "requests to providers without a configured price "
                                      "are allowed, so their cost is not counted",
                                      "asble router set allow_unknown_cost=false"))
    unit = Path("/etc/systemd/system/asble-server.service")
    if unit.is_file():
        text = unit.read_text(encoding="utf-8", errors="replace")
        user = next((line.split("=", 1)[1].strip() for line in text.splitlines() if line.startswith("User=")), "root")
        results.append(_check("service user", "ok" if user != "root" else "fail", f"the service runs as {user}",
                              "" if user != "root" else "run the service as its own user (the installer creates asble)"))
    from foundation_model.services.plugins import PluginManager

    plugins = PluginManager(home).available()
    changed = [p["name"] for p in plugins if p["status"] == "changed since trusted"]
    if changed:
        results.append(_check("plugins", "fail", f"changed since you trusted them (not loaded): {', '.join(changed)}",
                              "review the code, then asble plugins trust NAME again"))
    elif plugins:
        from foundation_model.services import sandbox

        trusted = [p for p in plugins if p["status"] == "trusted"]
        unsandboxed = [p["name"] for p in trusted if p.get("sandbox") is False]
        status = sandbox.support()
        detail = f"{len(trusted)} trusted of {len(plugins)}; untrusted plugins are never loaded"
        if unsandboxed:
            results.append(_check("plugins", "warn", f"{detail}; without a sandbox, with all your rights: "
                                  f"{', '.join(unsandboxed)}", "trust them again without --no-sandbox, where they "
                                  "can work in a sandbox"))
        elif trusted and not status.available:
            results.append(_check("plugins", "warn", f"{detail}; they do not run here: {status.describe()}",
                                  "trust a plugin with --no-sandbox only if you would run its code as yourself"))
        else:
            results.append(_check("plugins", "ok", f"{detail}; trusted plugins run in a sandbox ("
                                  f"{status.describe()})" if trusted else detail))
    return results
