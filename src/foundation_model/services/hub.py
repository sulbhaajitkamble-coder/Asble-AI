"""Model discovery on the Hugging Face Hub, through its public REST API.

``search``, ``trending``, ``popular`` and ``recent`` list models one page at a time (the Hub's
own cursor pagination: never thousands of records at once); ``inspect`` reads one model's card
data and files; ``providers`` lists the Inference Providers the Hub shows for a model; and
``collections`` lists curated collections.  Answers are cached under ``cache/hub`` for an hour.

A list can keep to one licence (``license``) and to models no larger than a size or a parameter count
(``max_bytes``, ``max_params``).  The Hub itself filters by licence tag and by parameter count; every
model on the page it sends is then checked again here, against the licence tag and the Hub's summary of
the model's safetensors files (their total size and parameter count).  The size has no Hub filter, so
it is checked here only.  A model without that summary (a GGUF-only repository, for example, which
Asble cannot import) is left out by a size or parameter filter, and the page says how many models were
left out and why.  When the Hub answers 429 (too many requests), the request is sent once more after the
time the Hub asks for, if that is at most :data:`MAX_RETRY_WAIT` seconds.

What the Hub says is reported as the Hub's data, with the original URL.  Two things are never
assumed from it: that a model can be loaded by Asble (only the reviewed catalog can be installed;
:func:`compatibility` says why a model is or is not), and that a provider listed for a model is
free or available (requests through providers are billed to the token's account).
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import math
import re
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from foundation_model.app.catalog import CATALOG, hf_endpoint
from foundation_model.services.paths import Home, PlatformError, as_dict, read_json, write_json

__all__ = ["CATEGORIES", "MAX_RETRY_WAIT", "Favorites", "HubClient", "HubPage", "check_license", "check_model_id",
           "compatibility", "parse_count", "parse_size", "retry_after"]

USER_AGENT = "asble-hub/1.0"
DEFAULT_TTL = 3600.0
MAX_LIMIT = 100
MAX_RETRY_WAIT = 60.0  # a longer wait is reported instead of waited for
DEFAULT_RETRY_WAIT = 5.0  # when a 429 names no time
_MODEL_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
_LICENSE = re.compile(r"^[a-z0-9][a-z0-9.+-]{0,63}$")
_AMOUNT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-z]*)\s*$", re.IGNORECASE)
_BYTES = {"": 1, "b": 1, "kb": 10**3, "k": 10**3, "mb": 10**6, "m": 10**6, "gb": 10**9, "g": 10**9, "tb": 10**12,
          "t": 10**12, "kib": 2**10, "mib": 2**20, "gib": 2**30, "tib": 2**40}
_COUNTS = {"": 1, "k": 10**3, "m": 10**6, "b": 10**9, "t": 10**12}
# The fields a model list asks for (the Hub then sends only these, with each model's id): what a row shows,
# the tags (licence) and the safetensors summary (parameters and file size).
EXPAND = ("downloads", "likes", "trendingScore", "pipeline_tag", "lastModified", "createdAt", "gated",
          "library_name", "tags", "safetensors")
SUPPORTED_ARCHITECTURES = {"qwen2": "Qwen2 importer", "qwen3": "Qwen3 importer", "llama": "Llama importer"}

# What each category asks the Hub.  These are plain queries on the Hub's own fields; a model
# that is not tagged or named this way is not found, and some that are found will not fit.
CATEGORIES: dict[str, dict[str, str]] = {
    "chat": {"pipeline_tag": "text-generation", "filter": "conversational"},
    "coding": {"pipeline_tag": "text-generation", "search": "code"},
    "reasoning": {"pipeline_tag": "text-generation", "search": "reason"},
    "multilingual": {"pipeline_tag": "text-generation", "filter": "multilingual"},
}
SORTS = {"trending": "trendingScore", "popular": "downloads", "recent": "lastModified", "likes": "likes"}


def check_model_id(model_id: str) -> str:
    value = model_id.strip().removeprefix("hf:").removeprefix("https://huggingface.co/")
    if not _MODEL_ID.match(value):
        raise PlatformError(f"{model_id!r} is not a Hugging Face model id (ORG/NAME)")
    return value


def check_license(value: str) -> str:
    """A licence id as the Hub writes it in its ``license:`` tags (``apache-2.0``, ``mit``, ``llama3.1``)."""
    licence = value.strip().lower().removeprefix("license:")
    if not _LICENSE.match(licence):
        raise PlatformError(f"{value!r} is not a licence id as the Hub writes it (for example apache-2.0, mit or "
                            "llama3.1)")
    return licence


def parse_size(text: str) -> int:
    """Bytes from ``4GB``, ``500 MB``, ``1.5G`` (decimal units, as Asble prints sizes) or ``4GiB``."""
    match = _AMOUNT.match(text)
    unit = match.group(2).lower() if match else ""
    if not match or unit not in _BYTES:
        raise PlatformError(f"{text!r} is not a size: write it like 4GB, 500MB or 1.5GB")
    return int(float(match.group(1)) * _BYTES[unit])


def parse_count(text: str) -> int:
    """A parameter count from ``3B``, ``1.5b``, ``500M`` or a plain number."""
    match = _AMOUNT.match(text)
    unit = match.group(2).lower() if match else ""
    if not match or unit not in _COUNTS:
        raise PlatformError(f"{text!r} is not a parameter count: write it like 3B, 1.5B or 500M")
    return int(float(match.group(1)) * _COUNTS[unit])


def retry_after(headers: Any, *, now: float | None = None) -> float:
    """How long a 429 asks to wait, in seconds: its ``Retry-After`` (seconds or a date), else the reset time in
    its ``RateLimit`` header (``"api";r=0;t=55``), else :data:`DEFAULT_RETRY_WAIT`; at least one second."""
    value = str(headers.get("retry-after") or "").strip()
    wait: float | None = None
    if value:
        try:
            wait = float(value)
        except ValueError:
            try:
                wait = email.utils.parsedate_to_datetime(value).timestamp() - (now if now is not None else time.time())
            except (TypeError, ValueError, IndexError):
                wait = None
    if wait is None:
        found = re.search(r"\bt=(\d+(?:\.\d+)?)", str(headers.get("ratelimit") or ""))
        wait = float(found.group(1)) if found else DEFAULT_RETRY_WAIT
    return max(1.0, wait) if math.isfinite(wait) else DEFAULT_RETRY_WAIT


def _wait_words(seconds: float) -> str:
    return f"{math.ceil(seconds)} s" if seconds < 90 else f"{math.ceil(seconds / 60)} min"


@dataclass
class HubPage:
    items: list[dict[str, Any]]
    next_cursor: str | None
    query: dict[str, str]
    source_url: str
    cached: bool
    fetched_at: float
    filters: dict[str, Any] = field(default_factory=dict)  # what was checked here: license, max_bytes, max_params
    left_out: dict[str, int] = field(default_factory=dict)  # models of the Hub's page that the filters left out

    def to_dict(self) -> dict[str, Any]:
        return {"items": self.items, "next_cursor": self.next_cursor, "query": self.query, "source_url": self.source_url,
                "cached": self.cached, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.fetched_at)),
                "filters": self.filters, "left_out": self.left_out}


def _summary(item: dict[str, Any], base: str) -> dict[str, Any]:
    model_id = str(item.get("id") or item.get("modelId") or "")
    raw_tags = item.get("tags")
    tags: list[Any] = raw_tags if isinstance(raw_tags, list) else []
    licence = next((str(t)[8:] for t in tags if str(t).startswith("license:")), None)
    safetensors = as_dict(item.get("safetensors"))
    size, parameters = safetensors.get("totalFileSize"), safetensors.get("total")
    return {"id": model_id, "url": f"{base}/{model_id}", "downloads": item.get("downloads"), "likes": item.get("likes"),
            "trending_score": item.get("trendingScore"), "pipeline": item.get("pipeline_tag"),
            "last_modified": item.get("lastModified") or item.get("createdAt"), "gated": item.get("gated") or False,
            "library": item.get("library_name"), "license": licence,
            "parameters": parameters if isinstance(parameters, int) and not isinstance(parameters, bool) else None,
            "size_bytes": size if isinstance(size, int) and not isinstance(size, bool) else None,
            "in_asble_catalog": _catalog_name(model_id)}


def _query_of(params: list[tuple[str, str]]) -> dict[str, str]:
    """What a model list asked the Hub, for reading: repeated keys joined with commas, the field list left out."""
    query: dict[str, str] = {}
    for key, value in params:
        if key not in ("expand", "expand[]"):
            query[key] = f"{query[key]},{value}" if key in query else value
    return query


def _keep(items: list[dict[str, Any]], filters: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The items that pass ``filters``, and how many were left out for each reason."""
    left_out: dict[str, int] = {}
    kept = []
    for item in items:
        reason = None
        if filters.get("license") and item["license"] != filters["license"]:
            reason = "another licence" if item["license"] else "no licence given"
        elif filters.get("max_bytes") is not None and item["size_bytes"] is None:
            reason = "no safetensors files listed"
        elif filters.get("max_bytes") is not None and item["size_bytes"] > filters["max_bytes"]:
            reason = "too large"
        if reason is None and filters.get("max_params") is not None:
            if item["parameters"] is None:
                reason = "no safetensors files listed"
            elif item["parameters"] > filters["max_params"]:
                reason = "too many parameters"
        if reason:
            left_out[reason] = left_out.get(reason, 0) + 1
        else:
            kept.append(item)
    return kept, left_out


def _catalog_name(model_id: str) -> str | None:
    for entry in CATALOG:
        if entry.repo.lower() == model_id.lower():
            return entry.name
    return None


def compatibility(model_id: str, info: dict[str, Any]) -> dict[str, Any]:
    """Whether Asble can run this model, and why.  Only the reviewed catalog is installable."""
    name = _catalog_name(model_id)
    config = as_dict(info.get("config"))
    model_type = str(config.get("model_type") or "")
    if name:
        return {"status": "installable", "catalog_name": name,
                "detail": f"in Asble's reviewed catalog: asble pull {name} downloads, verifies and converts it"}
    if model_type in SUPPORTED_ARCHITECTURES:
        return {"status": "architecture supported, not reviewed", "model_type": model_type,
                "detail": f"the {SUPPORTED_ARCHITECTURES[model_type]} reads this architecture, but this model is not in "
                          "the reviewed catalog (licence, files, hashes and chat template unchecked), so it cannot "
                          "be installed with asble pull"}
    return {"status": "not supported", "model_type": model_type or "unknown",
            "detail": "Asble's engine has no importer for this architecture" if model_type else
            "the Hub lists no architecture for it"}


class HubClient:
    """One page per call; ``transport`` lets tests supply an httpx transport."""

    def __init__(self, home: Home, *, endpoint: str | None = None, ttl: float = DEFAULT_TTL, transport: Any = None,
                 timeout: float = 20.0, sleep: Callable[[float], None] = time.sleep,
                 notice: Callable[[str], None] | None = None) -> None:
        self.home = home
        self.endpoint = (endpoint or hf_endpoint()).rstrip("/")
        self.ttl = ttl
        self.transport = transport
        self.timeout = timeout
        self.sleep = sleep
        self.notice = notice  # told when a 429 makes the client wait

    # ------------------------------------------------------------------ fetching and caching
    def _cache_path(self, url: str) -> Any:
        return self.home.hub_cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")

    def _get(self, path: str, params: list[tuple[str, str]], *, refresh: bool = False) -> tuple[Any, str | None, str, bool, float]:
        """``(data, next cursor URL, URL, from cache, fetched at)``."""
        import httpx

        url = f"{self.endpoint}{path}" + (("?" + urllib.parse.urlencode(params)) if params else "")
        cache = self._cache_path(url)
        if not refresh:
            cached = read_json(cache, None) if cache.exists() else None
            if isinstance(cached, dict) and time.time() - float(cached.get("fetched_at", 0)) < self.ttl:
                return cached.get("data"), cached.get("next"), url, True, float(cached["fetched_at"])
        waited = False
        while True:
            try:
                with httpx.Client(timeout=self.timeout, transport=self.transport, follow_redirects=True,
                                  headers={"user-agent": USER_AGENT, "accept": "application/json"}) as client:
                    response = client.get(url)
            except httpx.HTTPError as exc:
                raise PlatformError(f"could not reach {urllib.parse.urlparse(url).hostname}: "
                                    f"{exc.__class__.__name__}") from exc
            if response.status_code != 429:
                break
            wait = retry_after(response.headers)
            if waited or wait > MAX_RETRY_WAIT:
                raise PlatformError(f"the Hub is rate-limiting these requests and asks to wait {_wait_words(wait)}; "
                                    "try again then (cached answers still work)")
            if self.notice:
                self.notice(f"(the Hub asks to wait {_wait_words(wait)} before the next request; waiting)")
            self.sleep(wait)
            waited = True
        if response.status_code == 404:
            raise PlatformError(f"the Hub has nothing at {url} (HTTP 404)")
        if response.status_code == 401:
            raise PlatformError("the Hub needs a login for this (a gated or private model); Asble sends no token here")
        if response.status_code != 200:
            raise PlatformError(f"the Hub answered HTTP {response.status_code}")
        try:
            data = response.json()
        except ValueError as exc:
            raise PlatformError("the Hub answered something that is not JSON") from exc
        next_url = response.links.get("next", {}).get("url")
        now = time.time()
        write_json(cache, {"fetched_at": now, "url": url, "next": next_url, "data": data})
        return data, next_url, url, False, now

    # ------------------------------------------------------------------ listing
    def models(self, *, category: str | None = None, search: str | None = None, sort: str = "trending",
               limit: int = 20, cursor: str | None = None, refresh: bool = False, license: str | None = None,
               max_bytes: int | None = None, max_params: int | None = None) -> HubPage:
        """One page of models.  ``license``, ``max_bytes`` and ``max_params`` are checked on the page (the
        licence is also asked of the Hub); give them again with ``cursor`` for the next page."""
        if not 1 <= limit <= MAX_LIMIT:
            raise PlatformError(f"limit is 1..{MAX_LIMIT}")
        for name, value in (("--max-size", max_bytes), ("--max-params", max_params)):
            if value is not None and value <= 0:
                raise PlatformError(f"{name} must be more than zero")
        licence = check_license(license) if license else None
        if cursor:
            parsed = urllib.parse.urlparse(cursor)
            if f"{parsed.scheme}://{parsed.netloc}" != self.endpoint or parsed.path != "/api/models":
                raise PlatformError("that cursor is not a Hub model-list cursor")
            params = urllib.parse.parse_qsl(parsed.query)
            if not any(key in ("expand", "expand[]") for key, _value in params):  # a cursor from before sizes
                params += [("expand[]", e) for e in EXPAND]
            query = _query_of(params)
        else:
            query = dict(CATEGORIES.get(category or "", {}))
            if category and category not in CATEGORIES:
                query = {"search": category}
            if search:
                query["search"] = search
            if sort not in SORTS:
                raise PlatformError(f"sort is one of {', '.join(SORTS)}")
            query.update(sort=SORTS[sort], direction="-1", limit=str(limit))
            filters = [query.pop("filter")] if "filter" in query else []
            if licence:
                filters.append(f"license:{licence}")
            hub_side = [("num_parameters", f"min:0,max:{max_params}")] if max_params is not None else []
            params = [*query.items(), *(("filter", f) for f in filters), *hub_side,
                      *(("expand[]", e) for e in EXPAND)]
            query = _query_of(params)
        data, next_url, url, cached, fetched = self._get("/api/models", params, refresh=refresh)
        items = [_summary(item, self.endpoint) for item in data if isinstance(item, dict)] if isinstance(data, list) else []
        checks = {key: value for key, value in (("license", licence), ("max_bytes", max_bytes),
                                                ("max_params", max_params)) if value is not None}
        kept, left_out = _keep(items, checks)
        return HubPage(kept, next_url, query, url, cached, fetched, checks, left_out)

    def inspect(self, model_id: str, *, refresh: bool = False) -> dict[str, Any]:
        model_id = check_model_id(model_id)
        data, _next, url, cached, fetched = self._get(f"/api/models/{model_id}", [("blobs", "true")], refresh=refresh)
        info = as_dict(data)
        card = as_dict(info.get("cardData"))
        files = []
        total = 0
        for sibling in info.get("siblings") or []:
            if not isinstance(sibling, dict):
                continue
            size = sibling.get("size") or as_dict(sibling.get("lfs")).get("size")
            if isinstance(size, int):
                total += size
            files.append({"name": sibling.get("rfilename"), "size": size,
                          "sha256": as_dict(sibling.get("lfs")).get("sha256")})
        safetensors = as_dict(info.get("safetensors"))
        config = as_dict(info.get("config"))
        return {"id": model_id, "url": f"{self.endpoint}/{model_id}", "source_url": url, "cached": cached,
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(fetched)),
                "author": info.get("author"), "revision": info.get("sha"), "last_modified": info.get("lastModified"),
                "license": card.get("license") or next((t[8:] for t in info.get("tags") or [] if str(t).startswith(
                    "license:")), None), "gated": info.get("gated") or False, "pipeline": info.get("pipeline_tag"),
                "library": info.get("library_name"), "downloads": info.get("downloads"), "likes": info.get("likes"),
                "architectures": config.get("architectures"), "model_type": config.get("model_type"),
                "parameters": safetensors.get("total"), "base_model": card.get("base_model"),
                "languages": card.get("language"), "files": files, "total_bytes": total or None,
                "compatibility": compatibility(model_id, info),
                "note": "facts as the Hub reports them; the model card is the publisher's own description"}

    def providers(self, model_id: str, *, refresh: bool = False) -> dict[str, Any]:
        model_id = check_model_id(model_id)
        data, _next, url, cached, _fetched = self._get(f"/api/models/{model_id}",
                                                       [("expand[]", "inferenceProviderMapping")], refresh=refresh)
        mapping = as_dict(data).get("inferenceProviderMapping")
        entries: list[dict[str, Any]] = []
        if isinstance(mapping, dict):
            entries = [{"provider": name, **as_dict(value)} for name, value in mapping.items()]
        elif isinstance(mapping, list):
            entries = [as_dict(value) for value in mapping]
        rows = [{"provider": e.get("provider"), "status": e.get("status"), "task": e.get("task"),
                 "provider_model_id": e.get("providerId")} for e in entries]
        return {"id": model_id, "source_url": url, "cached": cached, "providers": rows,
                "note": "a provider listed here may be unavailable, and requests through it are billed to the "
                        "token's Hugging Face account; Asble sends nothing to a provider unless you add it and turn "
                        "external routing on"}

    def collections(self, *, search: str | None = None, limit: int = 20, refresh: bool = False) -> dict[str, Any]:
        if not 1 <= limit <= MAX_LIMIT:
            raise PlatformError(f"limit is 1..{MAX_LIMIT}")
        params = [("limit", str(limit)), ("sort", "trending")] + ([("q", search)] if search else [])
        data, next_url, url, cached, _fetched = self._get("/api/collections", params, refresh=refresh)
        items = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            slug = str(item.get("slug") or "")
            items.append({"slug": slug, "title": item.get("title"), "owner": as_dict(item.get("owner")).get("name"),
                          "upvotes": item.get("upvotes"), "items": len(item.get("items") or []),
                          "url": f"{self.endpoint}/collections/{slug}"})
        return {"items": items, "next_cursor": next_url, "source_url": url, "cached": cached}


class Favorites:
    """Models the owner marked, kept in ``hub/favorites.json`` (nothing is downloaded)."""

    def __init__(self, home: Home) -> None:
        self.path = home.favorites_path

    def all(self) -> list[dict[str, Any]]:
        data = read_json(self.path, {"models": []})
        models = as_dict(data).get("models")
        return [m for m in models if isinstance(m, dict)] if isinstance(models, list) else []

    def add(self, model_id: str, note: str = "") -> dict[str, Any]:
        model_id = check_model_id(model_id)
        models = [m for m in self.all() if m.get("id") != model_id]
        entry = {"id": model_id, "note": note[:200], "added_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        write_json(self.path, {"models": [*models, entry]})
        return entry

    def remove(self, model_id: str) -> bool:
        model_id = check_model_id(model_id)
        models = self.all()
        kept = [m for m in models if m.get("id") != model_id]
        write_json(self.path, {"models": kept})
        return len(kept) != len(models)

    def dump(self) -> str:
        return json.dumps(self.all(), indent=2)
