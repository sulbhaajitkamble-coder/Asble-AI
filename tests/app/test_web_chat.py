"""The browser chat page (``/chat``): served under a strict policy, holding no key and no inline
code, shipped in the package, and working in a real browser.

The browser test drives the page in headless Chromium (Node's Playwright, tests/app/web_chat_browser.cjs)
against the real uvicorn server, with a stand-in for the model's writing as in
tests/app/test_stream_disconnect.py.  It is skipped where Node or its Playwright is missing."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import pytest
import tomllib
from fastapi.testclient import TestClient

from foundation_model.generation.streaming import StreamChunk
from foundation_model.runtime.inference import InferenceRuntime
from foundation_model.services import web_chat
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.usage import UsageLedger

REPO = Path(__file__).resolve().parents[2]
BROWSER = Path(__file__).with_name("web_chat_browser.cjs")
BASE = "http://127.0.0.1:8000"


def _client(home: Home, **settings: Any) -> tuple[TestClient, ServerContext]:
    ctx = ServerContext(home, PlatformSettings(preload=False, location_label="vps", **settings))
    return TestClient(create_server_app(ctx), base_url=BASE, raise_server_exceptions=False), ctx


# ---------------------------------------------------------------------------------- the files
def test_the_page_and_its_files_are_served_under_a_strict_policy(tiny_store: Any) -> None:
    client, _ctx = _client(Home(tiny_store.home, store=tiny_store))
    expected = {"/chat": "text/html; charset=utf-8", "/chat/chat.js": "text/javascript; charset=utf-8",
                "/chat/chat.css": "text/css; charset=utf-8"}
    for path, media in expected.items():
        response = client.get(path)
        assert response.status_code == 200 and response.headers["content-type"] == media, path
        assert response.headers["content-security-policy"] == web_chat.POLICY
        assert response.headers.get_list("x-frame-options") == ["DENY"]
        assert response.headers.get_list("cache-control") == ["no-store"]
        assert response.headers["cross-origin-opener-policy"] == "same-origin"
        assert response.content == (web_chat.WEB_DIR / web_chat.PAGES[path][0]).read_bytes()
    policy = dict(part.split(" ", 1) for part in web_chat.POLICY.split("; "))
    assert policy["default-src"] == "'none'" and policy["script-src"] == "'self'"  # no inline or foreign code
    assert policy["connect-src"] == "'self'" and policy["frame-ancestors"] == "'none'"
    root = client.get("/", follow_redirects=False)
    assert root.status_code == 307 and root.headers["location"] == "/chat"


def test_the_page_holds_no_key_no_inline_code_and_never_writes_html() -> None:
    html = (web_chat.WEB_DIR / "chat.html").read_text(encoding="utf-8")
    script = (web_chat.WEB_DIR / "chat.js").read_text(encoding="utf-8")
    assert re.findall(r"<script\b[^>]*>", html) == ['<script src="/chat/chat.js" defer>']
    assert "</script>" in html and not re.search(r"<script[^>]*>[^<]+</script>", html)  # no inline code
    assert not re.search(r"\son\w+=|\sstyle=|javascript:", html)  # no handlers or styles in the markup
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function",
                      "localStorage", "document.cookie"):
        assert forbidden not in script, forbidden
    for text in (html, script, (web_chat.WEB_DIR / "chat.css").read_text(encoding="utf-8")):
        assert not re.search(r"asb_[A-Za-z0-9]{8}", text) and "http://" not in text and "https://" not in text
    assert "allow_external: false" in script  # this page asks for the server's own models only


def test_the_package_ships_the_page() -> None:
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = data["tool"]["setuptools"]["package-data"]["foundation_model.services"]
    files = sorted(p.name for p in web_chat.WEB_DIR.iterdir() if p.is_file())
    assert files == ["chat.css", "chat.html", "chat.js"]
    assert all(any(fnmatch(f"web/{name}", pattern) for pattern in patterns) for name in files), patterns


def test_the_page_can_be_turned_off(tiny_store: Any) -> None:
    client, _ctx = _client(Home(tiny_store.home, store=tiny_store), web_chat=False)
    assert [client.get(path).status_code for path in ("/", "/chat", "/chat/chat.js")] == [404, 404, 404]
    with pytest.raises(PlatformError, match="web_chat is true or false"):
        PlatformSettings(web_chat="yes").validate()  # type: ignore[arg-type]


def test_page_loads_are_not_counted_as_requests(tiny_store: Any) -> None:
    client, ctx = _client(Home(tiny_store.home, store=tiny_store))
    for path in ("/", "/chat", "/chat/chat.js", "/chat/chat.css"):
        client.get(path, follow_redirects=False)
    client.get("/v1/models")  # no key: a refusal, which is counted
    assert ctx.error_counts() == {"401": 1}


def test_missing_files_are_reported_and_the_api_still_works(tiny_store: Any, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web_chat, "WEB_DIR", tmp_path / "web")
    client, _ctx = _client(Home(tiny_store.home, store=tiny_store))
    page = client.get("/chat")
    assert page.status_code == 503 and "files are missing from this installation" in page.text
    assert client.get("/health").json()["status"] == "ok"


# ---------------------------------------------------------------------------------- in a browser
def _browser_available() -> str | None:
    node = shutil.which("node")
    if node is None:
        return "Node is not installed"
    probe = subprocess.run([node, "-e", "require('playwright')"], capture_output=True, text=True, timeout=60)
    return None if probe.returncode == 0 else "Node's Playwright is not installed"


@contextlib.contextmanager
def _server(home: Home) -> Iterator[str]:
    import uvicorn

    from foundation_model.services.serverctl import uvicorn_config

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ctx = ServerContext(home, PlatformSettings(port=port, preload=False, location_label="vps"))
    server = uvicorn.Server(uvicorn_config(create_server_app(ctx), "127.0.0.1", port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=15)


def test_a_conversation_in_a_real_browser(tiny_store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = _browser_available()
    if missing:
        pytest.skip(missing)
    home = Home(tiny_store.home, store=tiny_store)
    token = KeyStore(home.keys_path).create("browser", ["chat"])[1]
    prompts: list[str] = []

    def stand_in(self: Any, prompt_ids: Any, chat_config: Any, **options: Any) -> Iterator[StreamChunk]:
        prompt = self.tokenizer.decode(list(prompt_ids))
        prompts.append(prompt)
        asked = prompt.rsplit("<|im_start|>user", 1)[-1]  # the newest question only
        if "long story" in asked:
            pieces, delay = ["once "] * 400, 0.05  # 20 s unless it is stopped
        elif "show html" in asked:
            pieces, delay = ["Here: ", "<b>bold</b> ", "<img src=x onerror=alert(1)> ", "done. "], 0.0
        else:
            pieces, delay = ["Hello ", "from ", "the ", "tiny ", "model. "], 0.0
        for index, piece in enumerate(pieces):
            time.sleep(delay)
            yield StreamChunk(piece, token_ids=[1], completion_tokens=index + 1,
                              finish_reason="stop" if index + 1 == len(pieces) else None)

    monkeypatch.setattr(InferenceRuntime, "stream_prepared", stand_in)
    with _server(home) as url:
        done = subprocess.run(["node", str(BROWSER), url, token], capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, done.stderr[-3000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])

    refused = "console: Failed to load resource: the server responded with a status of 401 (Unauthorized)"
    assert seen["problems"] == [refused]  # the browser's own line for the wrong key below, and nothing else
    assert seen["violations"] == [] and seen["phoneViolations"] == []  # nothing the page's policy had to block
    assert seen["title"] == "Asble chat" and seen["insecureBannerHidden"]  # loopback: no warning
    assert seen["wrongKey"] == "missing or invalid API key" and seen["wrongKeyStored"] == 0
    assert seen["keyLeftInField"] == ""
    values = [value for value, _text in seen["models"]]
    assert seen["selected"] in values and not any(text.endswith("(external)") for _v, text in seen["models"])

    first = seen["first"]
    assert first["content"].strip() == "Hello from the tiny model." and first["error"] == ""
    assert first["route"].startswith("vps · ") and re.fullmatch(r"\d+ tokens in \d+\.\d s", first["facts"])
    assert any("trained" in note for note in first["notes"])  # who made the model, said once
    assert not any("trained" in note for note in seen["second"]["notes"])
    assert "Hello from the tiny model." in prompts[1]  # the conversation so far goes with each question

    html = seen["html"]  # shown as text: the tags are characters, not elements
    assert html["content"].strip() == "Here: <b>bold</b> <img src=x onerror=alert(1)> done."
    assert html["elementsInContent"] == 0

    stopped = seen["stopped"]
    assert seen["stopVisibleWhileWriting"] and stopped["stopHidden"]
    assert "stopped: the rest of this answer was not written" in stopped["notes"]
    assert 0 < stopped["content"].count("once") < 400

    assert seen["quiet"]["notes"][-1] == "not stored: this request left no line in the usage ledger"
    assert seen["bubbles"] == 10  # five questions and five answers
    assert seen["restoredAfterReload"] and seen["storedAfterSignOut"] == 0

    assert seen["phone"]["content"].strip() == "Hello from the tiny model."
    assert seen["phoneLayout"] == {"overflow": 0, "sendInside": True}

    rows = UsageLedger(home.usage_dir).records()  # a line for each answer but the do-not-store one; 499: stopped
    assert sorted((r["endpoint"], r["status"]) for r in rows) == [("chat-stream", 200)] * 4 + [("chat-stream", 499)]
