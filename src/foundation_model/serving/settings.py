"""Server settings.  Secure defaults: loopback binding, size limits, no CORS, Host checks.

The API key is never stored in configuration: ``api_key_env`` names the environment variable
that holds it.  Binding to a non-loopback address without an API key is refused.

``allowed_hosts`` limits the HTTP ``Host`` header.  While the server is bound to loopback
(where no key is required by default) only loopback names are accepted, so a web page
cannot reach the local API through a DNS-rebinding domain.
"""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path

from foundation_model.core.config import from_dict, load_yaml
from foundation_model.core.errors import ConfigError, UnsafeOperationError

LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1"}
LOOPBACK_HOST_HEADERS = ("localhost", "127.0.0.1", "[::1]")


@dataclass
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    api_key_env: str = "FM_API_KEY"
    require_auth: bool | None = None  # None: required beyond loopback; false is refused there
    max_request_bytes: int = 1_048_576
    max_prompt_chars: int = 100_000
    max_new_tokens_limit: int = 1024
    default_max_new_tokens: int = 128
    max_batch_prompts: int = 8
    max_messages: int = 256
    max_concurrent_requests: int = 8
    generation_time_limit_seconds: float = 120.0
    allowed_origins: list[str] = field(default_factory=list)  # CORS disabled when empty
    allowed_hosts: list[str] = field(default_factory=list)  # empty: loopback names (see effective_allowed_hosts)
    enable_docs: bool = True

    def is_loopback(self) -> bool:
        if self.host in LOOPBACK_NAMES:
            return True
        try:
            return ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            return False

    def api_key(self) -> str | None:
        value = os.environ.get(self.api_key_env, "")
        return value or None

    def effective_allowed_hosts(self) -> list[str]:
        """Host-header names the server answers (``["*"]`` = any).

        Explicit ``allowed_hosts`` win.  Otherwise a loopback server accepts only loopback
        names; a server bound beyond loopback accepts any name, because it always requires
        an API key, which a rebinding web page cannot supply.
        """
        if self.allowed_hosts:
            return [h.strip().lower() for h in self.allowed_hosts]
        if self.is_loopback():
            return list(LOOPBACK_HOST_HEADERS)
        return ["*"]

    @property
    def auth_required(self) -> bool:
        if self.require_auth is not None:
            return self.require_auth
        return not self.is_loopback() or self.api_key() is not None

    def validate(self) -> None:
        if not 0 < self.port < 65536:
            raise ConfigError("port must be in 1..65535")
        for name in ("max_request_bytes", "max_prompt_chars", "max_new_tokens_limit", "max_batch_prompts",
                     "max_messages", "max_concurrent_requests", "default_max_new_tokens"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be >= 1")
        if self.default_max_new_tokens > self.max_new_tokens_limit:
            raise ConfigError("default_max_new_tokens exceeds max_new_tokens_limit")
        if self.require_auth is False and not self.is_loopback():
            raise UnsafeOperationError(
                f"require_auth: false is only allowed on a loopback address, not {self.host!r}; "
                "a server reachable from the network always requires an API key"
            )
        if self.auth_required and self.api_key() is None:
            raise UnsafeOperationError(
                f"authentication is required (host {self.host!r}) but ${self.api_key_env} is empty; "
                "set the environment variable to a long random key (never commit it)"
            )
        for host in self.allowed_hosts:
            if not isinstance(host, str) or not host.strip() or any(c in host for c in " /\\@"):
                raise ConfigError(f"invalid allowed_hosts entry {host!r}: give a bare host name such as 'api.example.org'")
        if "*" in self.allowed_hosts and self.is_loopback() and not self.auth_required:
            raise UnsafeOperationError(
                "allowed_hosts '*' on an unauthenticated loopback server would allow DNS-rebinding access; "
                "set an API key or list the host names"
            )
        if "*" in self.allowed_origins and self.auth_required:
            raise UnsafeOperationError("wildcard CORS together with authentication is not allowed")


def load_server_settings(path: str | Path) -> ServerSettings:
    """Strictly load settings from YAML (unknown keys are rejected)."""
    return from_dict(ServerSettings, load_yaml(path))
