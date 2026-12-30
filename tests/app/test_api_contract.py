"""The API guide's promise (docs/API_GUIDE.md, "Versions and compatibility"): the endpoint table lists
exactly the endpoints the server has, and every error code the guide names is still sent.  So an
endpoint or a code cannot disappear, or appear, without the guide changing with it."""

from __future__ import annotations

import re
from pathlib import Path

from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.paths import Home

REPO = Path(__file__).resolve().parents[2]
GUIDE = (REPO / "docs" / "API_GUIDE.md").read_text(encoding="utf-8")


def _section(title: str) -> str:
    return GUIDE.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def test_the_endpoint_table_lists_exactly_the_servers_endpoints(tmp_path: Path) -> None:
    app = create_server_app(ServerContext(Home(tmp_path / "home"), PlatformSettings(location_label="vps",
                                                                                     preload=False)))
    served = {(method, route.path) for route in app.routes for method in getattr(route, "methods", None) or ()}
    listed = set(re.findall(r"^\| (GET|POST|PUT|PATCH|DELETE) \| `([^`]+)`", _section("Endpoints"), re.M))
    assert len(listed) >= 20
    assert served - listed == set(), "endpoints the guide does not list"
    assert listed - served == set(), "endpoints the guide lists that the server no longer has"
    assert app.openapi_url is None and app.docs_url is None  # the schema is asble api openapi, not an endpoint


def test_every_error_code_the_guide_names_is_still_sent() -> None:
    source = "\n".join(p.read_text(encoding="utf-8") for p in (REPO / "src" / "foundation_model" / "services").glob(
        "*.py"))
    named = set(re.findall(r"`([a-z]+(?:_[a-z]+)+)`", _section("Errors") + _section("Authentication")))
    assert {"invalid_api_key", "expired_api_key", "insufficient_scope", "model_not_found", "out_of_memory",
            "server_stopping"} <= named
    missing = sorted(code for code in named if f'"{code}"' not in source)
    assert missing == [], f"codes the guide names that the server no longer sends: {missing}"


def test_the_policy_and_the_update_check_use_the_same_mark() -> None:
    from foundation_model.services.update import BREAKING_PREFIX

    policy = _section("Versions and compatibility")
    assert f"`{BREAKING_PREFIX}`" in policy and "asble update --check" in policy
