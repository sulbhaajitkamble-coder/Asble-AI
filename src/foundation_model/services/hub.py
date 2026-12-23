"""Model discovery on the Hugging Face Hub, through its public REST API.

``search``, ``trending``, ``popular`` and ``recent`` list models one page at a time (the Hub's
own cursor pagination: never thousands of records at once); ``inspect`` reads one model's card
data and files; ``providers`` lists the Inference Providers the Hub shows for a model; and
``collections`` lists curated collections.  Answers are cached under ``cache/hub`` for an hour.

What the Hub says is reported as the Hub's data, with the original URL.  Two things are never
assumed from it: that a model can be loaded by Asble (only the reviewed catalog can be installed;
:func:`compatibility` says why a model is or is not), and that a provider listed for a model is
free or available (requests through providers are billed to the token's account).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

from foundation_model.app.catalog import CATALOG, hf_endpoint
from foundation_model.services.paths import Home, PlatformError, as_dict, read_json, write_json

__all__ = ["CATEGORIES", "Favorites", "HubClient", "HubPage", "check_model_id", "compatibility"]

USER_AGENT = "asble-hub/1.0"
DEFAULT_TTL = 3600.0
MAX_LIMIT = 100
_MODEL_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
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


@dataclass
class HubPage:
    items: list[dict[str, Any]]
    next_cursor: str | None
    query: dict[str, str]
    source_url: str
    cached: bool
    fetched_at: float

    def to_dict(self) -> dict[str, Any]:
        return {"items": self.items, "next_cursor": self.next_cursor, "query": self.query, "source_url": self.source_url,
                "cached": self.cached, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.fetched_at))}


def _summary(item: dict[str, Any], base: str) -> dict[str, Any]:
    model_id = str(item.get("id") or item.get("modelId") or "")
    return {"id": model_id, "url": f"{base}/{model_id}", "downloads": item.get("downloads"), "likes": item.get("likes"),
            "trending_score": item.get("trendingScore"), "pipeline": item.get("pipeline_tag"),
            "last_modified": item.get("lastModified") or item.get("createdAt"), "gated": item.get("gated") or False,
            "library": item.get("library_name"), "in_asble_catalog": _catalog_name(model_id)}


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
                 timeout: float = 20.0) -> None:
        self.home = home
        self.endpoint = (endpoint or hf_endpoint()).rstrip("/")
        self.ttl = ttl
        self.transport = transport
        self.timeout = timeout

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
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport, follow_redirects=True,
                              headers={"user-agent": USER_AGENT, "accept": "application/json"}) as client:
                response = client.get(url)
        except httpx.HTTPError as exc:
            raise PlatformError(f"could not reach {urllib.parse.urlparse(url).hostname}: {exc.__class__.__name__}") from exc
        if response.status_code == 404:
            raise PlatformError(f"the Hub has nothing at {url} (HTTP 404)")
        if response.status_code == 401:
            raise PlatformError("the Hub needs a login for this (a gated or private model); Asble sends no token here")
        if response.status_code == 429:
            raise PlatformError("the Hub is rate-limiting these requests; wait a minute (cached answers still work)")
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
               limit: int = 20, cursor: str | None = None, refresh: bool = False) -> HubPage:
        if not 1 <= limit <= MAX_LIMIT:
            raise PlatformError(f"limit is 1..{MAX_LIMIT}")
        if cursor:
            parsed = urllib.parse.urlparse(cursor)
            if f"{parsed.scheme}://{parsed.netloc}" != self.endpoint or parsed.path != "/api/models":
                raise PlatformError("that cursor is not a Hub model-list cursor")
            params = urllib.parse.parse_qsl(parsed.query)
            query = dict(params)
        else:
            query = dict(CATEGORIES.get(category or "", {}))
            if category and category not in CATEGORIES:
                query = {"search": category}
            if search:
                query["search"] = search
            if sort not in SORTS:
                raise PlatformError(f"sort is one of {', '.join(SORTS)}")
            query.update(sort=SORTS[sort], direction="-1", limit=str(limit))
            params = list(query.items())
        data, next_url, url, cached, fetched = self._get("/api/models", params, refresh=refresh)
        items = [_summary(item, self.endpoint) for item in data if isinstance(item, dict)] if isinstance(data, list) else []
        return HubPage(items, next_url, query, url, cached, fetched)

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
