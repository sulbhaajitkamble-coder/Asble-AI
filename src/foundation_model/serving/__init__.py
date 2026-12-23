"""Local HTTP API (FastAPI): OpenAI-compatible where practical, loopback-only by default."""

from foundation_model.serving.settings import ServerSettings

__all__ = ["ServerSettings", "create_app", "serve"]


def __getattr__(name: str):  # type: ignore[no-untyped-def]
    if name == "create_app":
        from foundation_model.serving.app import create_app

        return create_app
    if name == "serve":
        from foundation_model.serving.server import serve

        return serve
    raise AttributeError(name)
