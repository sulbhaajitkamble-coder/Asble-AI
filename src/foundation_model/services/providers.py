"""External providers: Hugging Face Inference Providers and dedicated OpenAI-compatible endpoints.

Nothing here is used unless the owner turns external routing on (see :mod:`.router`).  A
provider is configuration in ``providers.json`` (no secrets) plus a token, from an environment
variable or a 0600 file in ``credentials/``.  Tokens are sent only to the provider's own host,
over HTTPS, and are never printed or logged.

* ``hf``: Hugging Face's router (``https://router.huggingface.co/v1``), OpenAI-compatible chat
  completions.  Models are ``ORG/MODEL`` or ``ORG/MODEL:PROVIDER``.  A model being *listed* for a
  provider says nothing about price or availability: requests are billed to the token's account.
* any ``openai-compatible`` endpoint: a Hugging Face Inference Endpoint, a vLLM or llama.cpp
  server, another Asble server, or a hosted API.

Prices are what the owner enters (US dollars per million tokens).  Unknown prices count as
billable with an unknown cost, and the router refuses such requests unless the owner allows it.

Each provider can also carry a link to its data-use policy (``privacy_url``) and a one-line note
of what that policy says (``data_use``), shown before external routing is turned on.  For ``hf``
they come from Hugging Face's own documentation; for an endpoint the owner adds, from the owner.
They are what a provider says it does, not something Asble can check.

A request the provider refuses for a moment (429 "too many requests", or 500, 502, 503, 504 or 529)
is sent once more, after the time the provider asks for (its ``Retry-After``; 2 s when it names
none), when that time is at most :data:`MAX_RETRY_WAIT` seconds.  The caller's ``before_retry`` can
refuse the second request: the server applies the router's rules again then, the month's budget
included, with what was spent meanwhile.  A 429 that says the account's quota is used up is not sent
again, and nothing is ever sent again once part of a streamed answer has arrived.

An error that shows the provider down (no answer, or an answer of 500, 502, 503, 504 or 529) carries a
short reason of Asble's own in :attr:`ProviderError.down`, which the server uses to pass the provider
over for a while (:mod:`.provider_health`).
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import time
import unicodedata
import urllib.parse
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from foundation_model.services.backoff import retry_after, wait_words
from foundation_model.services.paths import Home, PlatformError, read_json, read_secret, write_json, write_secret

__all__ = [
    "HF_DATA_USE",
    "HF_PRIVACY_URL",
    "HF_ROUTER",
    "MAX_RETRY_WAIT",
    "RETRY_STATUSES",
    "OpenAICompatibleClient",
    "ProviderConfig",
    "ProviderError",
    "ProviderStore",
    "check_base_url",
    "check_data_use",
    "check_prices_checked",
    "check_privacy_url",
    "data_use_notice",
    "estimate_cost",
    "price_note",
    "prices_age_days",
]

HF_ROUTER = "https://router.huggingface.co/v1"
# What Hugging Face's documentation says about requests sent through its router (read 2026-12-26).
HF_PRIVACY_URL = "https://huggingface.co/docs/inference-providers/security"
HF_DATA_USE = ("Hugging Face's documentation (read 2026-12-26): it stores no request or answer it routes and "
               "uses no user data for training, keeps debugging logs for up to 30 days, and the partner "
               "provider that serves the model has its own policy")
_NAME = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
DATA_USE_LIMIT = 400  # characters: a note, not the policy itself
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504, 529})  # refused for a moment: sent once more
DOWN_STATUSES = RETRY_STATUSES - {429}  # failing, not only busy: the provider is passed over for a while
DEFAULT_RETRY_WAIT = 2.0  # seconds, when the provider names no time
MAX_RETRY_WAIT = 20.0  # someone is waiting for the answer: a longer wait is reported, not waited for
MAX_BUDGET_USD = 1_000_000.0  # a provider's own monthly budget: a typing mistake beyond this is refused
PRICES_OLD_DAYS = 90  # prices entered or confirmed longer ago than this are called old: prices change


class ProviderError(PlatformError):
    """``down``: when the provider did not answer or answered 5xx, a short reason written here (the host and
    the kind of failure, never text from the provider); ``None`` when it answered, or nothing was sent."""

    def __init__(self, message: str, status: int = 502, *, down: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.down = down


def check_base_url(url: str) -> str:
    """An https:// base URL (http:// only for this machine itself), without a trailing slash."""
    value = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(value)
    loopback = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if not parsed.hostname or parsed.username or parsed.password:
        raise PlatformError(f"{url!r} is not a usable base URL (no user names or passwords in URLs)")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and loopback):
        raise PlatformError(f"{url!r}: external providers must use https:// (http:// is allowed only for localhost)")
    return value


def check_privacy_url(url: str) -> str:
    """A policy link: an https:// address, without user names or passwords."""
    value = url.strip()
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise PlatformError(f"{url!r}: a privacy policy link is an https:// address (no user names or passwords)")
    return value


def _today() -> datetime.date:
    return datetime.datetime.now(datetime.timezone.utc).date()


def check_prices_checked(value: str) -> str:
    """The day the owner read a provider's prices, as ``YYYY-MM-DD`` (``today`` is today, in UTC); not a
    day to come (one day of slack for a clock ahead of UTC) and not before 2000."""
    text = value.strip().lower()
    if text == "today":
        return _today().isoformat()
    try:
        day = datetime.date.fromisoformat(text)
    except ValueError:
        day = None
    if day is None or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise PlatformError(f"{value!r}: the day the prices were checked is YYYY-MM-DD, or today")
    if day > _today() + datetime.timedelta(days=1) or day.year < 2000:
        raise PlatformError(f"{value!r}: the day the prices were checked cannot be in the future (or before 2000)")
    return day.isoformat()


def prices_age_days(config: ProviderConfig, today: datetime.date | None = None) -> int | None:
    """Days since the provider's prices were entered or confirmed, or None when no day is recorded."""
    try:
        day = datetime.date.fromisoformat(str(config.prices_checked))
    except ValueError:
        return None
    return max(0, ((today or _today()) - day).days)


def price_note(config: ProviderConfig, today: datetime.date | None = None) -> str:
    """How current a billing provider's prices are, in a few words; empty when it does not bill or has no
    prices.  The day is the one the owner entered or confirmed them: Asble cannot read a provider's prices."""
    if not config.billable or config.price_in_per_mtok is None or config.price_out_per_mtok is None:
        return ""
    age = prices_age_days(config, today)
    if age is None:
        return "the day its prices were checked is not recorded"
    if age > PRICES_OLD_DAYS:
        return f"prices checked {config.prices_checked}, {age} days ago: they may have changed"
    return f"prices checked {config.prices_checked}"


def check_data_use(text: str) -> str:
    """A one-line note of what the provider's policy says, without control characters (it is printed)."""
    value = " ".join(text.split())
    if any(unicodedata.category(c) == "Cc" for c in text if c not in "\t\n\r"):
        raise PlatformError("a data-use note may not hold control characters")
    if not value or len(value) > DATA_USE_LIMIT:
        raise PlatformError(f"a data-use note is 1 to {DATA_USE_LIMIT} characters")
    return value


@dataclass
class ProviderConfig:
    name: str
    kind: str = "openai-compatible"  # or "hf"
    base_url: str = ""
    token_env: str | None = None
    default_model: str | None = None
    price_in_per_mtok: float | None = None
    price_out_per_mtok: float | None = None
    billable: bool = True
    timeout_seconds: float = 120.0
    enabled: bool = True
    headers: dict[str, str] = field(default_factory=dict)
    privacy_url: str | None = None  # the provider's own data-use policy
    data_use: str | None = None  # one line of what that policy says, as the owner (or Hugging Face) put it
    monthly_budget_usd: float | None = None  # this provider's own limit, within the router's monthly budget
    prices_checked: str | None = None  # YYYY-MM-DD: the day the owner entered or confirmed the prices

    @property
    def host(self) -> str:
        return urllib.parse.urlparse(self.base_url).hostname or ""

    def public(self, token_present: bool) -> dict[str, Any]:
        data = asdict(self)
        data["headers"] = sorted(self.headers)  # header names only: values may be secrets
        data["token"] = "set" if token_present else "not set"
        return data


def builtin_hf() -> ProviderConfig:
    return ProviderConfig(name="hf", kind="hf", base_url=HF_ROUTER, token_env="HF_TOKEN", billable=True,
                          privacy_url=HF_PRIVACY_URL, data_use=HF_DATA_USE)


_FIELDS = {f.name for f in fields(ProviderConfig)}


class ProviderStore:
    def __init__(self, home: Home) -> None:
        self.home = home

    def _data(self) -> dict[str, Any]:
        data = read_json(self.home.providers_path, {})
        if not isinstance(data, dict):
            raise PlatformError(f"{self.home.providers_path} is not a provider file")
        return data

    def all(self) -> dict[str, ProviderConfig]:
        stored = self._data().get("providers") or {}
        out = {"hf": builtin_hf()}
        for name, values in stored.items():
            if not isinstance(values, dict):
                continue
            base = out.get(name)
            known = {k: v for k, v in values.items() if k in _FIELDS and k != "name"}
            if base is not None:
                for key, value in known.items():
                    setattr(base, key, value)
            else:
                out[name] = ProviderConfig(name=name, **known)
        return out

    def get(self, name: str) -> ProviderConfig:
        providers = self.all()
        if name not in providers:
            raise PlatformError(f"no provider {name!r}; providers: {', '.join(providers)}")
        return providers[name]

    def save(self, config: ProviderConfig) -> ProviderConfig:
        if not _NAME.match(config.name):
            raise PlatformError("a provider name is lower-case letters, digits and '-', starting with a letter")
        if config.kind not in ("hf", "openai-compatible"):
            raise PlatformError("kind is hf or openai-compatible")
        config.base_url = check_base_url(config.base_url or (HF_ROUTER if config.kind == "hf" else ""))
        for header in config.headers:
            if header.lower() in ("authorization", "host", "content-length"):
                raise PlatformError(f"header {header!r} is set by Asble itself")
        if config.privacy_url:
            config.privacy_url = check_privacy_url(config.privacy_url)
        if config.data_use:
            config.data_use = check_data_use(config.data_use)
        if config.monthly_budget_usd is not None:
            try:
                budget = float(config.monthly_budget_usd)
            except (TypeError, ValueError):  # a value edited by hand into the settings file
                budget = math.nan
            if not math.isfinite(budget) or not 0 <= budget <= MAX_BUDGET_USD:
                raise PlatformError(f"a provider's monthly budget is from 0 to {MAX_BUDGET_USD:g} US dollars")
            config.monthly_budget_usd = budget
        if config.prices_checked is not None:
            config.prices_checked = check_prices_checked(str(config.prices_checked))
        data = self._data()
        values = {k: v for k, v in asdict(config).items() if k != "name"}
        if config.name == "hf":  # Hugging Face's own statement stays the built-in one unless the owner changes it
            builtin = builtin_hf()
            for key in ("privacy_url", "data_use"):
                if values.get(key) == getattr(builtin, key):
                    values.pop(key)
        data.setdefault("providers", {})[config.name] = values
        write_json(self.home.providers_path, data)
        return config

    def remove(self, name: str) -> None:
        data = self._data()
        if name not in (data.get("providers") or {}):
            raise PlatformError(f"no provider {name!r} was added (hf is built in; its settings can be changed)")
        del data["providers"][name]
        write_json(self.home.providers_path, data)

    # -- tokens
    def token_path(self, name: str) -> Any:
        return self.home.credential_path(f"provider-{name}")

    def set_token(self, name: str, token: str) -> None:
        self.get(name)
        if not token.strip() or any(c.isspace() for c in token.strip()):
            raise PlatformError("a token is one word without spaces")
        write_secret(self.token_path(name), token)

    def clear_token(self, name: str) -> bool:
        path = self.token_path(name)
        if path.exists():
            path.unlink()
            return True
        return False

    def token(self, config: ProviderConfig) -> str | None:
        """The token: the environment variable first, else the credentials file; None if neither."""
        if config.token_env and os.environ.get(config.token_env, "").strip():
            return os.environ[config.token_env].strip()
        path = self.token_path(config.name)
        if path.exists():
            return read_secret(path)
        return None


def data_use_notice(config: ProviderConfig) -> list[str]:
    """What is shown of one provider before external routing is turned on."""
    price = ("free (your own endpoint)" if not config.billable else
             "billed" + ("" if config.price_in_per_mtok is not None else ", price not set"))
    lines = [f"{config.name} ({config.host}), {price}:"]
    if config.privacy_url:
        lines.append(f"  policy: {config.privacy_url}")
    else:
        lines.append(f"  no policy link recorded: add one with asble providers add {config.name} --privacy-url URL")
    if config.data_use:
        lines.append(f"  {config.data_use}")
    return lines


def estimate_cost(config: ProviderConfig, prompt_tokens: int, completion_tokens: int) -> float | None:
    """US dollars, or None when the provider's prices are not known."""
    if not config.billable:
        return 0.0
    if config.price_in_per_mtok is None or config.price_out_per_mtok is None:
        return None
    return (prompt_tokens * config.price_in_per_mtok + completion_tokens * config.price_out_per_mtok) / 1e6


class OpenAICompatibleClient:
    """Chat completions against one provider.  ``transport`` lets tests supply an httpx transport.

    Before sending a refused request once more, the client waits with ``sleep(seconds)`` (a ``False``
    answer means the wait was cut short: nothing is sent again) and then asks ``before_retry(status,
    seconds)``, whose answer is the reason not to send it again, or ``None``."""

    def __init__(self, config: ProviderConfig, token: str | None, *, transport: Any = None,
                 sleep: Callable[[float], object] = time.sleep,
                 before_retry: Callable[[int, float], str | None] | None = None) -> None:
        self.config = config
        self.token = token
        self.transport = transport
        self.sleep = sleep
        self.before_retry = before_retry

    def _client(self) -> Any:
        import httpx

        headers = {"content-type": "application/json", "user-agent": "asble/1.0", **self.config.headers}
        if self.token:
            headers["authorization"] = f"Bearer {self.token}"
        timeout = httpx.Timeout(self.config.timeout_seconds, connect=15.0)
        # http:// (allowed only for this machine) uses no TLS, so it needs no certificate files: with verify on,
        # httpx reads the files SSL_CERT_FILE / SSL_CERT_DIR name as soon as the client is made, whatever the URL.
        # Every other scheme keeps verifying: providers.json is read back unchecked, and wss:// is TLS too.
        plain_http = urllib.parse.urlparse(self.config.base_url).scheme == "http"
        try:
            return httpx.Client(base_url=self.config.base_url, headers=headers, timeout=timeout,
                                transport=self.transport, follow_redirects=False, verify=not plain_http)
        except OSError as exc:
            raise ProviderError(f"cannot set up HTTPS ({exc}); check that SSL_CERT_FILE and SSL_CERT_DIR, if set, "
                                "name files this user can read") from exc

    @staticmethod
    def _error_body(response: Any) -> dict[str, Any]:
        """The ``error`` object of an error response, when it has one."""
        try:
            body = response.json()
        except ValueError:
            return {}
        error = body.get("error") if isinstance(body, dict) else None
        return error if isinstance(error, dict) else {"message": error} if error else {}

    def _error(self, response: Any, note: str = "") -> ProviderError:
        message = str(self._error_body(response).get("message") or response.text[:300] or response.reason_phrase)
        status = response.status_code
        hint = {401: "the token was refused", 403: "the token may not use this model or provider",
                402: "the account has no credit left", 404: "the model is not available from this provider",
                429: "the provider is rate-limiting this account", 503: "the provider is unavailable for now",
                504: "the provider took too long"}.get(status, "the provider returned an error")
        return ProviderError(f"{hint} (HTTP {status}): {message}" + (f"; {note}" if note else ""),
                             502 if status >= 500 or status in (401, 403) else status,
                             down=f"HTTP {status} from {self.config.host}" if status in DOWN_STATUSES else None)

    def _no_answer(self, exc: Exception, message: str) -> ProviderError:
        """No answer came: no connection, a timeout, or a connection that broke."""
        return ProviderError(message, down=f"no answer from {self.config.host} ({exc.__class__.__name__})")

    def _wait_to_retry(self, response: Any, attempt: int, waited: float) -> float:
        """After an answer other than 200: wait and return the seconds waited, so that the request is sent
        once more, or raise the error when it is not to be sent again."""
        status = response.status_code
        error = self._error_body(response)
        if status not in RETRY_STATUSES or "insufficient_quota" in (error.get("code"), error.get("type")):
            raise self._error(response)
        if attempt > 1:
            raise self._error(response, f"it was sent again after {wait_words(waited)} and failed again")
        wait = retry_after(response.headers, default=DEFAULT_RETRY_WAIT)
        if wait > MAX_RETRY_WAIT:
            raise self._error(response, f"the provider asks to wait {wait_words(wait)}, so it was not sent again")
        if self.sleep(wait) is False:
            raise self._error(response, "it was not sent again: the request was stopped")
        reason = self.before_retry(status, wait) if self.before_retry else None
        if reason:
            raise self._error(response, f"it was not sent again: {reason}")
        return wait

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        import httpx

        body = {**payload, "stream": False}
        try:
            with self._client() as client:
                waited = 0.0
                for attempt in (1, 2):
                    response = client.post("/chat/completions", json=body)
                    if response.status_code == 200:
                        break
                    waited = self._wait_to_retry(response, attempt, waited)
        except httpx.HTTPError as exc:
            raise self._no_answer(exc, f"could not reach {self.config.host}: {exc.__class__.__name__}") from exc
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.config.host} returned something that is not JSON") from exc
        if not isinstance(data, dict) or not data.get("choices"):
            raise ProviderError(f"{self.config.host} returned no choices")
        return data

    def stream_chat(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """The provider's stream chunks, parsed; stops at ``[DONE]``."""
        import httpx

        body = {**payload, "stream": True, "stream_options": {"include_usage": True}}
        try:
            with self._client() as client:
                waited = 0.0
                for attempt in (1, 2):
                    with client.stream("POST", "/chat/completions", json=body) as response:
                        if response.status_code == 200:
                            yield from self._chunks(response)
                            return
                        response.read()
                    # refused before any of the answer arrived: it may be sent once more
                    waited = self._wait_to_retry(response, attempt, waited)
        except httpx.HTTPError as exc:
            raise self._no_answer(exc, f"connection to {self.config.host} failed: {exc.__class__.__name__}") from exc

    def _chunks(self, response: Any) -> Iterator[dict[str, Any]]:
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if isinstance(chunk, dict):
                if "error" in chunk:
                    raise ProviderError(f"{self.config.host}: {chunk['error']}")
                yield chunk

    def models(self) -> list[dict[str, Any]]:
        """The provider's model list (``GET /models``), when it has one."""
        import httpx

        try:
            with self._client() as client:
                waited = 0.0
                for attempt in (1, 2):
                    response = client.get("/models")
                    if response.status_code == 200:
                        break
                    waited = self._wait_to_retry(response, attempt, waited)
        except httpx.HTTPError as exc:
            raise self._no_answer(exc, f"could not reach {self.config.host}: {exc.__class__.__name__}") from exc
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.config.host} returned something that is not JSON") from exc
        items = data.get("data") if isinstance(data, dict) else None
        return [item for item in items or [] if isinstance(item, dict)]
