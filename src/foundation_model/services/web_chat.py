"""The browser chat page (``/chat``): three static files that talk to this server's own API.

The page is the same on every server and holds no key, no model and no setting.  Its script asks
for an API key with the chat scope, keeps it in the tab (in memory, or in the tab's session storage
when the owner ticks "remember"), and sends it as ``Authorization: Bearer`` with each request to
``/v1/models`` and ``/v1/chat/completions``.  No cookie is set, so another site cannot make the
browser send the key (no cross-site request forgery).  Answers are shown as text, never as HTML,
under a Content-Security-Policy that lets the page load only its own script and style and talk only
to this server.  It asks for this server's own models only (``allow_external`` is always false).

The server serves it unless ``web_chat`` is false; the files ship inside the package
(``services/web``, listed in pyproject.toml's package data).  tests/app/test_web_chat.py runs the page
in a real browser."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse, Response

__all__ = ["HEADERS", "PAGES", "PATHS", "POLICY", "WEB_DIR", "add_routes"]

WEB_DIR = Path(__file__).with_name("web")
PAGES = {"/chat": ("chat.html", "text/html; charset=utf-8"),
         "/chat/chat.js": ("chat.js", "text/javascript; charset=utf-8"),
         "/chat/chat.css": ("chat.css", "text/css; charset=utf-8")}
PATHS = frozenset({"/", *PAGES})  # page loads, not API requests: the server's status counts leave them out
POLICY = "; ".join(("default-src 'none'", "script-src 'self'", "style-src 'self'", "connect-src 'self'",
                    "img-src 'self' data:", "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'"))
HEADERS = {"Content-Security-Policy": POLICY, "Cross-Origin-Opener-Policy": "same-origin",
           "Cross-Origin-Resource-Policy": "same-origin",
           "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()"}


def add_routes(app: FastAPI) -> None:
    """Serve the page's files at :data:`PAGES`, and send ``/`` to ``/chat``.  The files are read once,
    here; if they are missing (an installation without the package's data files), ``/chat`` says so
    and the API itself works as before."""
    try:
        files = {path: ((WEB_DIR / name).read_bytes(), media) for path, (name, media) in PAGES.items()}
    except OSError as exc:
        missing = (f"The chat page's files are missing from this installation ({exc.strerror}: {exc.filename}). "
                   "The API works; reinstall Asble to get the page back.\n").encode()
        files = {path: (missing, "text/plain; charset=utf-8") for path in PAGES}
        status = 503
    else:
        status = 200

    def page(path: str) -> Callable[[], Awaitable[Response]]:
        content, media = files[path]

        async def serve() -> Response:
            return Response(content, status_code=status, media_type=media, headers=HEADERS)

        return serve

    for path in PAGES:
        app.add_api_route(path, page(path), methods=["GET"], include_in_schema=False)

    async def root() -> RedirectResponse:
        return RedirectResponse("/chat", status_code=307)

    app.add_api_route("/", root, methods=["GET"], include_in_schema=False)
