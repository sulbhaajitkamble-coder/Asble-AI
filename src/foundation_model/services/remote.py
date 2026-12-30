"""The remote client: use an Asble server (the VPS) from another computer.

``asble remote add vps https://asble.example.org`` (or ``http://127.0.0.1:8000`` through an SSH
tunnel) stores the URL in ``remotes.json`` and the API key in a 0600 file under ``credentials/``
(or reads it from an environment variable).  The key is sent only to that URL, in the
``Authorization`` header, and is never printed.

Every answer shown through this client is labelled REMOTE with the server's own report of where it
ran (``vps`` or ``external``) and which model wrote it, so a remote answer is never mistaken for one
from this computer.  Connections are retried a few times when they cannot be opened; a reply that
was cut off mid-stream is kept as it is and not sent again (that would run the question twice).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from foundation_model.services.paths import (
    Home,
    PlatformError,
    as_dict,
    as_list,
    read_json,
    read_secret,
    write_json,
    write_secret,
)
from foundation_model.services.tunnel import SshSettings

__all__ = ["RemoteClient", "RemoteConfig", "RemoteError", "RemoteStore", "StreamEvent", "check_remote_url", "fallback_note"]

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
RETRIES = 3


class RemoteError(PlatformError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def check_remote_url(url: str) -> str:
    value = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(value)
    if parsed.username or parsed.password or not parsed.hostname:
        raise PlatformError(f"{url!r} is not a usable server URL (no user names or passwords in it)")
    loopback = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and loopback):
        raise PlatformError("use https:// for a server on the network; http:// only for 127.0.0.1 (an SSH tunnel), "
                            "so the API key never crosses the network unencrypted")
    if parsed.path not in ("", "/") or parsed.query:
        raise PlatformError("give the server's base URL only, such as https://asble.example.org")
    return value


@dataclass
class RemoteConfig:
    name: str
    url: str
    key_env: str | None = None
    verify_tls: bool = True
    timeout_seconds: float = 900.0
    # A server that asble vps setup set up: it listens on 127.0.0.1 there, and is reached through an
    # SSH tunnel that client() opens by itself (services/tunnel.py); url is then where the tunnel ends.
    ssh: SshSettings | None = None

    @property
    def where(self) -> str:
        """Where the server is, in words: its URL, or the SSH tunnel to it."""
        if self.ssh is not None:
            return f"SSH tunnel to {self.ssh.label}, server port {self.ssh.remote_port}"
        return self.url


class RemoteStore:
    def __init__(self, home: Home) -> None:
        self.home = home

    def _data(self) -> dict[str, Any]:
        return as_dict(read_json(self.home.remotes_path, {}))

    def all(self) -> dict[str, RemoteConfig]:
        out: dict[str, RemoteConfig] = {}
        for name, values in as_dict(self._data().get("remotes")).items():
            if isinstance(values, dict) and values.get("url"):
                out[name] = RemoteConfig(name=name, url=str(values["url"]), key_env=values.get("key_env"),
                                         verify_tls=bool(values.get("verify_tls", True)),
                                         timeout_seconds=float(values.get("timeout_seconds", 900.0)),
                                         ssh=SshSettings.from_dict(values.get("ssh")))
        return out

    def selected_name(self) -> str | None:
        name = self._data().get("selected")
        remotes = self.all()
        if isinstance(name, str) and name in remotes:
            return name
        return next(iter(remotes), None)

    def get(self, name: str | None = None) -> RemoteConfig:
        remotes = self.all()
        chosen = name or self.selected_name()
        if not chosen or chosen not in remotes:
            if not remotes:
                raise PlatformError("no server is set up yet: asble remote add NAME URL")
            raise PlatformError(f"no server named {chosen!r}; servers: {', '.join(remotes)}")
        return remotes[chosen]

    def add(self, name: str, url: str, *, key: str | None = None, key_env: str | None = None,
            verify_tls: bool = True, ssh: SshSettings | None = None) -> RemoteConfig:
        if not _NAME.match(name):
            raise PlatformError("a server name is lower-case letters, digits and '-', starting with a letter")
        config = RemoteConfig(name=name, url=check_remote_url(url), key_env=key_env, verify_tls=verify_tls, ssh=ssh)
        if key is not None:
            if not key.strip() or any(c.isspace() for c in key.strip()):
                raise PlatformError("an API key is one word without spaces")
            write_secret(self.key_path(name), key.strip())
        data = self._data()
        entry: dict[str, Any] = {"url": config.url, "key_env": key_env, "verify_tls": verify_tls}
        if ssh is not None:
            entry["ssh"] = ssh.to_dict()
        data.setdefault("remotes", {})[name] = entry
        data.setdefault("selected", name)
        write_json(self.home.remotes_path, data)
        return config

    def use(self, name: str) -> RemoteConfig:
        config = self.get(name)
        data = self._data()
        data["selected"] = name
        write_json(self.home.remotes_path, data)
        return config

    def remove(self, name: str) -> None:
        config = self.get(name)
        data = self._data()
        del data["remotes"][name]
        if data.get("selected") == name:
            data.pop("selected")
        write_json(self.home.remotes_path, data)
        path = self.key_path(name)
        if path.exists():
            path.unlink()
        if config.ssh is not None:  # this computer's tunnel key for it, if asble made it (in <home>/ssh)
            identity = Path(config.ssh.identity)
            if identity.parent == self.home.root / "ssh" and identity.name.startswith("tunnel-"):
                for leftover in (identity, identity.with_name(identity.name + ".pub")):
                    if leftover.exists():
                        leftover.unlink()

    def key_path(self, name: str) -> Any:
        return self.home.credential_path(f"remote-{name}")

    def key(self, config: RemoteConfig) -> str | None:
        if config.key_env and os.environ.get(config.key_env, "").strip():
            return os.environ[config.key_env].strip()
        path = self.key_path(config.name)
        return read_secret(path) if path.exists() else None

    def client(self, name: str | None = None, *, transport: Any = None) -> RemoteClient:
        config = self.get(name)
        key = self.key(config)
        if not key:
            if config.ssh is not None:
                raise PlatformError(f"no API key is stored for {config.name}: run asble vps setup {config.ssh.host} "
                                    "again (it makes a new one)")
            raise PlatformError(f"no API key is stored for {config.name}: asble remote add {config.name} {config.url} "
                                "--key-stdin (or set the environment variable the server's settings name)")
        if config.ssh is not None and transport is None:
            from foundation_model.services.tunnel import shared_tunnel

            config = replace(config, url=shared_tunnel(config.ssh).url)
        return RemoteClient(config, key, transport=transport)


@dataclass
class StreamEvent:
    kind: str  # "route", "reasoning", "answer", "done", "error"
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class RemoteClient:
    def __init__(self, config: RemoteConfig, key: str, *, transport: Any = None) -> None:
        self.config = config
        self.key = key
        self.transport = transport

    def _client(self, timeout: float | None = None) -> Any:
        import httpx

        # http:// (allowed only for this machine: an SSH tunnel) uses no TLS, so it needs no certificate files.
        # With verify on, httpx reads the files SSL_CERT_FILE / SSL_CERT_DIR name as soon as the client is made.
        # Every other scheme keeps verify_tls: remotes.json is read back unchecked, and wss:// is TLS too.
        parsed = urllib.parse.urlparse(self.config.url)
        plain_http = parsed.scheme == "http"
        # http:// is this machine (an SSH tunnel): never through a proxy that HTTP_PROXY or ALL_PROXY may name
        local = plain_http and parsed.hostname in ("127.0.0.1", "localhost", "::1")
        try:
            return httpx.Client(base_url=self.config.url, transport=self.transport, trust_env=not local,
                                verify=False if plain_http else self.config.verify_tls,
                                follow_redirects=False, timeout=httpx.Timeout(timeout or self.config.timeout_seconds,
                                                                              connect=15.0),
                                headers={"authorization": f"Bearer {self.key}", "user-agent": "asble-remote/1.0"})
        except OSError as exc:  # setting up HTTPS reads the certificate files (SSL_CERT_FILE, SSL_CERT_DIR)
            raise RemoteError(f"cannot set up HTTPS ({exc}); check that SSL_CERT_FILE and SSL_CERT_DIR, if set, "
                              "name files this user can read") from exc

    @staticmethod
    def _error(response: Any) -> RemoteError:
        try:
            body = response.json()
            message = as_dict(body.get("error")).get("message") or body.get("detail")
        except (ValueError, AttributeError):
            message = None
        hint = {401: "the server refused the API key", 403: "this key may not do that",
                429: "the server is busy or rate-limiting this key"}.get(response.status_code, "")
        text = f"HTTP {response.status_code}" + (f": {message}" if message else "") + (f" ({hint})" if hint else "")
        return RemoteError(text, response.status_code)

    def _request(self, method: str, path: str, *, json_body: Any = None, timeout: float | None = None) -> Any:
        """A request with retries when the connection cannot be made (never after the server answered)."""
        import httpx

        last: Exception | None = None
        for attempt in range(RETRIES):
            try:
                with self._client(timeout) as client:
                    response = client.request(method, path, json=json_body)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last = exc
                time.sleep(min(4.0, 0.5 * 2**attempt))
                continue
            except httpx.HTTPError as exc:
                raise RemoteError(f"{self.config.url}: {exc.__class__.__name__}") from exc
            if response.status_code != 200:
                raise self._error(response)
            try:
                return response.json()
            except ValueError as exc:
                raise RemoteError(f"{self.config.url} answered something that is not JSON") from exc
        raise RemoteError(f"cannot connect to {self.config.url} after {RETRIES} tries ({last.__class__.__name__}); "
                          "is the server running, and the SSH tunnel open if you use one?")

    # ------------------------------------------------------------------ calls
    def health(self) -> dict[str, Any]:
        data = as_dict(self._request("GET", "/health", timeout=15))
        if data.get("service") != "asble-server":
            raise RemoteError(f"{self.config.url} answered, but it is not an Asble server")
        return data

    def status(self) -> dict[str, Any]:
        return as_dict(self._request("GET", "/api/v1/server/status", timeout=30))

    def metrics(self) -> dict[str, Any]:
        return as_dict(self._request("GET", "/api/v1/server/metrics", timeout=30))

    def models(self) -> list[dict[str, Any]]:
        data = as_dict(self._request("GET", "/v1/models", timeout=30)).get("data")
        return [m for m in data if isinstance(m, dict)] if isinstance(data, list) else []

    def profiles(self) -> dict[str, Any]:
        return as_dict(self._request("GET", "/api/v1/server/profiles", timeout=30))

    def usage(self) -> dict[str, Any]:
        return as_dict(self._request("GET", "/v1/usage", timeout=30))

    # ------------------------------------------------------------------ admin calls (a key with the admin scope)
    def select_profile(self, name: str) -> dict[str, Any]:
        """Make ``name`` the server's default profile."""
        return as_dict(self._request("POST", "/api/v1/server/profile", json_body={"profile": name}, timeout=30))

    def load(self, model: str, *, adapter: bool = True, context: int | None = None) -> dict[str, Any]:
        """Load a model (a profile or a model on the server) now, so the next answer does not wait for it."""
        body: dict[str, Any] = {"model": model, "adapter": adapter}
        if context:
            body["context"] = context
        return as_dict(self._request("POST", "/api/v1/server/models/load", json_body=body, timeout=900))

    def unload(self) -> dict[str, Any]:
        """Free the loaded model's memory."""
        return as_dict(self._request("POST", "/api/v1/server/models/unload", timeout=300))

    def audit(self, count: int = 50, *, kinds: Sequence[str] | None = None, since: str | None = None,
              key_name: str | None = None) -> list[dict[str, Any]]:
        """The server's latest audit events (never keys or conversations), optionally only those of some
        kinds, since a time (``1d``, ``2026-12-24``) or naming one key."""
        query: list[tuple[str, str]] = [("count", str(max(1, min(int(count), 500))))]
        query += [("kind", kind) for kind in kinds or ()]
        query += [("since", since)] if since else []
        query += [("key_name", key_name)] if key_name else []
        data = as_dict(self._request("GET", "/api/v1/server/audit?" + urllib.parse.urlencode(query), timeout=30))
        events = data.get("events")
        return [e for e in events if isinstance(e, dict)] if isinstance(events, list) else []

    def explain(self, model: str | None, text: str, *, allow_external: bool = False,
                private: bool = False) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": text}],
                                "allow_external": allow_external and not private}
        if private:
            body["private"] = True
        return as_dict(self._request("POST", "/api/v1/router/explain", timeout=30, json_body=body))

    def chat(self, messages: list[dict[str, Any]], *, model: str | None = None, max_tokens: int | None = None,
             think: bool | None = None, allow_external: bool = False, temperature: float | None = None,
             private: bool = False, json_object: bool = False, do_not_store: bool = False) -> dict[str, Any]:
        """One answer, not streamed.  ``json_object`` asks for JSON output mode: the answer can only be one
        JSON object (the messages must ask for JSON).  ``do_not_store`` asks the server to leave no line in
        its usage ledger (answered on the server only)."""
        body = self._body(messages, model, max_tokens, think, allow_external, temperature, stream=False,
                          private=private, do_not_store=do_not_store)
        if json_object:
            body["response_format"] = {"type": "json_object"}
        return as_dict(self._request("POST", "/v1/chat/completions", json_body=body))

    @staticmethod
    def _body(messages: list[dict[str, Any]], model: str | None, max_tokens: int | None, think: bool | None,
              allow_external: bool, temperature: float | None, *, stream: bool,
              private: bool = False, do_not_store: bool = False) -> dict[str, Any]:
        body: dict[str, Any] = {"messages": messages, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}

        if model:
            body["model"] = model
        if max_tokens:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        options: dict[str, Any] = {}
        if think is not None:
            options["think"] = think
        if do_not_store:  # answered on the server only; an older server refuses the field (422): fails closed
            options["do_not_store"] = True
        if private:  # an older server refuses the field (422) rather than ignore it: privacy fails closed
            options["private"] = True
        elif allow_external and not do_not_store:
            options["allow_external"] = True
        if options:
            body["asble"] = options
        return body

    def stream_chat(self, messages: list[dict[str, Any]], *, model: str | None = None, max_tokens: int | None = None,
                    think: bool | None = None, allow_external: bool = False,
                    temperature: float | None = None, private: bool = False,
                    do_not_store: bool = False) -> Iterator[StreamEvent]:
        """The answer as it is written.  Closing the iterator closes the connection, and the server
        stops writing after its current token."""
        import httpx

        body = self._body(messages, model, max_tokens, think, allow_external, temperature, stream=True,
                          private=private, do_not_store=do_not_store)
        for attempt in range(RETRIES):
            started = False
            try:
                with self._client() as client, client.stream("POST", "/v1/chat/completions", json=body) as response:
                    if response.status_code != 200:
                        response.read()
                        raise self._error(response)
                    for line in response.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:]
                        if payload == "[DONE]":
                            return
                        try:
                            event = json.loads(payload)
                        except ValueError:
                            continue
                        started = True
                        yield from self._events(event)
                return
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if started:
                    raise RemoteError("the connection was lost; the answer so far is kept") from exc
                if attempt == RETRIES - 1:
                    raise RemoteError(f"cannot connect to {self.config.url} after {RETRIES} tries") from exc
                time.sleep(min(4.0, 0.5 * 2**attempt))
            except httpx.HTTPError as exc:
                raise RemoteError("the connection was lost; the answer so far is kept" if started else
                                   f"{self.config.url}: {exc.__class__.__name__}") from exc

    @staticmethod
    def _events(event: dict[str, Any]) -> Iterator[StreamEvent]:
        if "error" in event:
            yield StreamEvent("error", str(as_dict(event["error"]).get("message") or event["error"]))
            return
        info = as_dict(event.get("asble"))
        choices = as_list(event.get("choices"))
        if info.get("route") and not any(as_dict(c).get("finish_reason") for c in choices) and "usage" not in event:
            yield StreamEvent("route", data=info)
        for choice in choices[:1]:
            delta = as_dict(as_dict(choice).get("delta"))
            if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                yield StreamEvent("reasoning", delta["reasoning_content"])
            if isinstance(delta.get("content"), str) and delta["content"]:
                yield StreamEvent("answer", delta["content"])
        if "usage" in event or any(as_dict(c).get("finish_reason") for c in choices):
            finish = next((as_dict(c).get("finish_reason") for c in choices if as_dict(c).get("finish_reason")), None)
            yield StreamEvent("done", data={"usage": as_dict(event.get("usage")), "asble": info, "finish_reason": finish})


def fallback_note(info: dict[str, Any]) -> str | None:
    """Why the server did not use the first choice, from its own reasons: ``None`` when it did."""
    route = as_dict(info.get("route"))
    if not route.get("fallback"):
        return None
    chosen = f"{route.get('step')}:"
    notes = (chosen, "this is not the first choice", "task rule:")  # not reasons a model was passed over
    skipped = [str(r) for r in as_list(route.get("reasons"))[1:] if not str(r).startswith(notes)]
    return "fallback, because " + "; ".join(skipped) if skipped else "fallback: the first choice could not be used"


def model_change_note(info: dict[str, Any], previous: dict[str, Any] | None) -> str | None:
    """A notice when another model answers than the conversation's previous answer, so that the model
    never changes silently; ``None`` when it is the same.  ``previous`` is that answer's route, as the
    conversation saved it; the reason comes from the server's own routing reasons."""
    route = as_dict(info.get("route"))
    before, now = as_dict(previous).get("model"), route.get("model")
    if not before or not now or before == now:
        return None
    previous = as_dict(previous)
    reasons = [str(r) for r in as_list(route.get("reasons"))]
    if route.get("step") == "task":
        why = next((r for r in reasons if r.startswith("task rule:")), "a task rule chose it")
    elif previous.get("step") == "task":
        why = "this question matched no task rule, so the profile's own model answers"
    elif route.get("fallback"):
        why = "the first choice could not be used"
    elif previous.get("fallback"):
        why = "the first choice can be used again"
    elif route.get("profile") != previous.get("profile"):
        why = f"the server now uses the {route.get('profile')} profile"
    else:
        why = "the server's routing chose it"
    return f"model changed: {now} answers this time, not {before} ({why})"


def privacy_note(info: dict[str, Any]) -> str | None:
    """For an answer from an external provider, the server's own words on where the conversation went
    (``this conversation was sent to office (llm.example.org), outside this server``), or the same
    built from the route when the server gave none; ``None`` for an answer of the server itself."""
    route = as_dict(info.get("route"))
    if route.get("location") != "external":
        return None
    said = info.get("privacy")
    if isinstance(said, str) and said.strip():
        return said.strip()
    return f"this conversation was sent to {route.get('provider') or 'an external provider'}, outside this server"


def route_label(info: dict[str, Any], server: str) -> str:
    """``REMOTE · vps · qwen2.5-1.5b (pro)`` or ``REMOTE · external: office/big-model (billable)``."""
    route = as_dict(info.get("route"))
    where = route.get("location") or "?"
    model = route.get("model") or "?"
    if where == "external":
        cost = info.get("cost_usd")
        extra = f", ${cost:.4f}" if isinstance(cost, (int, float)) else ""
        return f"REMOTE {server} · EXTERNAL {route.get('provider')}: {model} (billable{extra})"
    profile = f" ({route.get('profile')})" if route.get("profile") else ""
    fallback = " · fallback" if route.get("fallback") else ""
    return f"REMOTE {server} · {where} · {model}{profile}{fallback}"
