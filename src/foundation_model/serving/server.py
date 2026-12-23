"""Run the API with uvicorn (blocking).  Defaults to 127.0.0.1."""

from __future__ import annotations

from foundation_model.runtime.inference import InferenceRuntime
from foundation_model.serving.settings import ServerSettings


def serve(runtime: InferenceRuntime, settings: ServerSettings | None = None) -> None:
    import uvicorn

    from foundation_model.serving.app import create_app

    settings = settings or ServerSettings()
    app = create_app(runtime, settings)  # validates settings (auth for non-loopback hosts)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level="info",
        proxy_headers=False,
        server_header=False,
        timeout_keep_alive=5,
        limit_concurrency=settings.max_concurrent_requests * 4,
    )
